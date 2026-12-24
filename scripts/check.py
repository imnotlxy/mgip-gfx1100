#!/usr/bin/env python3
"""Smoke-test a running server. Only the Python standard library is needed."""
import argparse
import base64
import struct
import zlib
import http.client
import json
import os
import time
import urllib.parse

parser = argparse.ArgumentParser()
parser.add_argument('url', nargs='?', default='http://127.0.0.1:8080')
parser.add_argument('--long', action='store_true', help='also run the synthetic 113K prompt twice')
parser.add_argument('--prefix-cache', action='store_true', help='require repeated prompts to be cached')
parser.add_argument('--suite', action='store_true', help='include writing and longer coding samples')
args = parser.parse_args()
url = urllib.parse.urlsplit(args.url)
conn = http.client.HTTPConnection(url.hostname, url.port, timeout=2400)
headers = {'Content-Type': 'application/json'}
if 'MGIP_GFX1100_API_KEY' in os.environ:
    headers['Authorization'] = 'Bearer ' + os.environ['MGIP_GFX1100_API_KEY']


def request(method, path, data=None, expected=200):
    conn.request(method, path, None if data is None else json.dumps(data), headers)
    res = conn.getresponse()
    if res.status != expected:
        raise RuntimeError(f'{res.status} {res.read().decode()}')
    if res.headers.get_content_type() == 'text/event-stream':
        events = [json.loads(line[6:]) for line in res if line.startswith(b'data: ')]
        assert [e['sequence_number'] for e in events] == list(range(len(events)))
        assert events[0]['type'] == 'response.created'
        result = events[-1]['response']
        assert events[-1]['type'] == 'response.' + result['status']
        for i, item in enumerate(result['output']):
            parts = [e for e in events if e.get('output_index') == i]
            assert parts[0]['type'] == 'response.output_item.added'
            assert parts[-1]['type'] == 'response.output_item.done' and parts[-1]['item'] == item
            if item['type'] == 'reasoning':
                assert item['content'][0]['type'] == 'reasoning_text'
                assert all(e['type'] == 'response.reasoning_text.delta' for e in parts if 'delta' in e)
            deltas = ''.join(e['delta'] for e in parts if 'delta' in e)
            assert deltas == (item['arguments'] if item['type'] == 'function_call' else item['content'][0]['text'])
        return result
    return json.loads(res.read())


def run(prompt, n=96, **kwargs):
    start = time.monotonic()
    data = dict(input=prompt, max_output_tokens=n, **kwargs)
    r = request('POST', '/v1/responses', data)
    elapsed = time.monotonic() - start
    u = r['usage']
    assert u['output_tokens'] <= n
    item = r['output'][-1]
    body = item.get('arguments') if item['type'] == 'function_call' else item['content'][0]['text']
    print(f"{u['input_tokens']} in ({u['input_tokens_details']['cached_tokens']} cached), "
          f"{u['output_tokens']} out, {elapsed:.3f}s end-to-end: {body[:60]!r}", flush=True)
    return r


def image_part(rgb):
    # Deterministic RGB PNG without network access or Pillow.
    def chunk(kind, data):
        return struct.pack('>I', len(data)) + kind + data + struct.pack('>I', zlib.crc32(kind + data))
    png = b'\x89PNG\r\n\x1a\n'
    png += chunk(b'IHDR', struct.pack('>IIBBBBB', 64, 64, 8, 2, 0, 0, 0))
    png += chunk(b'IDAT', zlib.compress((b'\0' + bytes(rgb) * 64) * 64)) + chunk(b'IEND', b'')
    return dict(type='input_image', detail='auto', image_url='data:image/png;base64,' + base64.b64encode(png).decode())


def check_visual_tools():
    user = dict(role='user', content='Name the color of the image returned by read. One English word.')
    call = dict(type='function_call', name='read', arguments='{"path":"test.png"}', call_id='call_img')
    output = dict(type='function_call_output', call_id='call_img')
    text = dict(type='input_text', text='Read image successfully.')
    red, blue = image_part((255, 0, 0)), image_part((0, 0, 255))
    for invalid in [None, 17, [text, {'type': 'input_image', 'image_url': 'data:image/png;base64,!'}],
                    [text, {'type': 'input_file'}]]:
        bad = dict(output, output=invalid)
        err = request('POST', '/v1/responses', dict(input=[user, call, bad], stream=True), 400)['error']
        assert err['param'] == 'input[2].output' + ('[1]' if isinstance(invalid, list) else ''), err
    for invalid in [[user], [user, call, dict(output, output='ok')], [user, call, call]]:
        err = request('POST', '/v1/responses', dict(input=invalid + [dict(output, output='ok')]), 400)['error']
        assert err['param'].endswith('.call_id'), err
    history = [user, call, dict(output, output=[text, red])]
    first = run(history, 32, stream=True, store=True)
    assert 'red' in first['output'][-1]['content'][0]['text'].lower()
    repeat = run(history, 32)
    assert repeat['output'][-1]['content'] == first['output'][-1]['content']
    if args.prefix_cache:
        assert repeat['usage']['input_tokens_details']['cached_tokens'] == first['usage']['input_tokens']
    # Identical tokens and geometry, different pixels: must never reuse red KV.
    other = run([user, call, dict(output, output=[text, blue])], 32, store=True)
    assert other['usage']['input_tokens_details']['cached_tokens'] == 0
    assert 'blue' in other['output'][-1]['content'][0]['text'].lower()
    # Independent stored turns survive each other. Replay the first after deleting the second.
    assert request('DELETE', '/v1/responses/' + other['id'])['deleted']
    assert request('GET', '/v1/responses/' + first['id'])['id'] == first['id']
    again = run('Repeat the color.', 32, previous_response_id=first['id'], stream=True)
    assert 'red' in again['output'][-1]['content'][0]['text'].lower()
    assert request('DELETE', '/v1/responses/' + first['id'])['deleted']
    # previous_response_id must restore the pending call and keep error paths
    # relative to the new request, not the prepended history.
    read = dict(type='function', name='read', description='Read an image file.',
                parameters=dict(type='object', properties={'path': {'type': 'string'}}, required=['path']))
    pending = run('Read test.png and name its color in one English word.', tools=[read],
                  tool_choice='required', store=True, stream=True)
    result = dict(output, call_id=pending['output'][-1]['call_id'])
    invalid = dict(input=[dict(result, output=[{'type': 'input_image'}])], previous_response_id=pending['id'])
    err = request('POST', '/v1/responses', invalid, 400)['error']
    assert err['param'] == 'input[0].output[0]', err
    answer = run([dict(result, output=[blue])], 32, previous_response_id=pending['id'], stream=True)
    assert 'blue' in answer['output'][-1]['content'][0]['text'].lower()
    assert request('DELETE', '/v1/responses/' + pending['id'])['deleted']


assert request('GET', '/health')['status'] == 'ok'
assert request('GET', '/v1/models')['data'][0]['id'] == 'Muse-Glimmer-1.5-30B-INT4'
request('POST', '/v1/responses', {'input': [], 'max_output_tokens': 0}, 400)
check_visual_tools()
r = run('What is 7 times 8? Just the number.', 12, store=True, stream=True)
assert '56' in r['output'][0]['content'][0]['text']
path = '/v1/responses/' + r['id']
assert request('GET', path)['id'] == r['id']
run('Add one to that number.', 12, previous_response_id=r['id'])
assert request('DELETE', path)['deleted']
request('GET', path, expected=404)
weather = {'type': 'function', 'name': 'get_weather', 'description': 'Find the weather in a city.',
           'parameters': {'type': 'object', 'properties': {'city': {'type': 'string'}}, 'required': ['city']}}
# Pi sends tools even on normal text turns and replays reasoning items verbatim.
question = 'What is 127 times 243? Answer with only the number.'
r = run(question, 512, tools=[weather], reasoning={'effort': 'high', 'summary': 'auto'}, stream=True)
assert r['output'][0]['type'] == 'reasoning' and r['output'][0]['content'][0]['text']
assert r['usage']['output_tokens_details']['reasoning_tokens'] > 0
assert r['output'][-1]['type'] == 'message'
history = [dict(role='user', content=question), *r['output'], dict(role='user', content='Add two.')]
r = run(history, 64, tools=[weather], reasoning={'effort': 'none'}, stream=True)
assert all(item['type'] != 'reasoning' for item in r['output'])
assert r['usage']['output_tokens_details']['reasoning_tokens'] == 0
r = run(question, 24, reasoning={'effort': 'high'})
assert r['output'][0]['type'] == 'reasoning' and r['output'][0]['status'] == 'incomplete'
assert r['usage']['output_tokens_details']['reasoning_tokens'] > 0
r = run('What is the weather in Paris?', tools=[weather], tool_choice='required', stream=True)
assert r['output'][0]['name'] == 'get_weather'
assert 'Paris' in json.loads(r['output'][0]['arguments'])['city']
r = run('What is the weather in Paris?', tools=[weather], store=True, stream=True)
assert all(m.get('phase') == 'commentary' for m in r['output'][:-1])
call = r['output'][-1]
assert call['type'] == 'function_call' and call['name'] == 'get_weather'
answer = run([dict(type='function_call_output', call_id=call['call_id'], output='19 C, sunny')],
             previous_response_id=r['id'], tools=[weather])
assert '19' in answer['output'][-1]['content'][0]['text']
run('Name one planet.', 16, temperature=0.7, top_p=0.9, seed=42)
code = 'Write a Python function for binary search.'
for prompt in [code, '用中文介绍一下北京。']:
    a = run(prompt)
    b = run(prompt, stream=True)
    assert a['output'][0]['content'] == b['output'][0]['content']
    if args.prefix_cache:
        assert b['usage']['input_tokens_details']['cached_tokens'] == b['usage']['input_tokens']
if args.suite:
    run('Write a short essay about the benefits of reading.', 192)
    run('写一篇关于阅读的好处的短文。', 192)
    run(code, 256)
    run('Write a Rust program that implements a thread pool using only the standard library.', 256)
if args.long:
    p = 'The following log is just padding. Ignore it.\n' + ' 0'*56476 + '\nEnd of log. ' + code
    a = run(p)
    b = run(p)
    assert a['output'][0]['content'] == b['output'][0]['content']
    if args.prefix_cache:
        assert b['usage']['input_tokens_details']['cached_tokens'] == b['usage']['input_tokens']
