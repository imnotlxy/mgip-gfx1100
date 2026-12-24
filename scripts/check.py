#!/usr/bin/env python3
"""Smoke-test a running server. Only the Python standard library is needed."""
import argparse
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


assert request('GET', '/health')['status'] == 'ok'
assert request('GET', '/v1/models')['data'][0]['id'] == 'Muse-Glimmer-1.5-30B-INT4'
request('POST', '/v1/responses', {'input': [], 'max_output_tokens': 0}, 400)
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
