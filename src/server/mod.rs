//! Single-stream HTTP server implementing a subset of the OpenAI Responses API.

pub mod input;
pub mod tools;

use crate::{
    engine::{Output, generate},
    model::Model,
};
use anyhow::{Result, ensure};
use input::Input;
use serde_json::{Value, json};
use std::{
    io::{Read, Write},
    net::SocketAddr,
    time::{SystemTime, UNIX_EPOCH},
};
use tiny_http::{Method, Request, Response, Server};
use tokenizers::Tokenizer;
use tools::Reply;

const NAME: &str = "Muse-Glimmer-1.5-30B-INT4";
const MAX_BODY: u64 = 24 << 20;

fn reply(req: Request, status: u16, body: Value) -> Result<()> {
    req.respond(
        Response::from_string(body.to_string())
            .with_header(
                "Content-Type: application/json"
                    .parse::<tiny_http::Header>()
                    .unwrap(),
            )
            .with_status_code(status),
    )?;
    Ok(())
}

fn error(req: Request, status: u16, msg: &str) -> Result<()> {
    let kind = if status >= 500 {
        "server_error"
    } else {
        "invalid_request_error"
    };
    reply(
        req,
        status,
        json!({"error": {"message": msg, "type": kind, "code": null, "param": null}}),
    )
}

/// Retains at most one explicitly stored response (`store: true`) in memory.
struct Stored {
    response: Value,
    messages: Vec<Value>,
}

struct Turn {
    input: Input,
    history: Option<Vec<Value>>,
    previous: Value,
}

fn parse(
    req: &mut Request,
    tok: &Tokenizer,
    limit: usize,
    stored: Option<&Stored>,
) -> Result<Turn> {
    let mut bytes = Vec::new();
    req.as_reader().take(MAX_BODY + 1).read_to_end(&mut bytes)?;
    ensure!(bytes.len() as u64 <= MAX_BODY, "request exceeds 24 MiB");

    let mut v: Value = serde_json::from_slice(&bytes)?;
    ensure!(v.is_object(), "expected a request object");
    ensure!(v["model"].is_null() || v["model"] == NAME, "unknown model");

    let store = match v.get("store") {
        None => false,
        Some(s) => s
            .as_bool()
            .ok_or_else(|| anyhow::anyhow!("expected store boolean"))?,
    };
    let previous = v["previous_response_id"].take();
    let mut history = None;

    if store || !previous.is_null() {
        let mut messages = if previous.is_null() {
            vec![]
        } else {
            let prior = stored
                .filter(|s| s.response["id"] == previous)
                .ok_or_else(|| anyhow::anyhow!("unknown previous_response_id"))?;
            prior.messages.clone()
        };
        match v["input"].take() {
            Value::String(s) => messages.push(json!({"role": "user", "content": s})),
            Value::Array(items) if !items.is_empty() => messages.extend(items),
            _ => anyhow::bail!("expected input text or messages"),
        }
        ensure!(
            serde_json::to_vec(&messages)?.len() as u64 <= MAX_BODY,
            "stored conversation exceeds 24 MiB"
        );
        v["input"] = Value::Array(messages);
    }

    let input = Input::parse(&v, tok, limit)?;
    if store && let Value::Array(items) = v["input"].take() {
        history = Some(items);
    }

    Ok(Turn {
        input,
        history,
        previous,
    })
}

struct Stream {
    writer: Box<dyn Write + Send>,
    seq: u64,
}

impl Stream {
    fn start(req: Request) -> Result<Self> {
        let mut writer = req.into_writer();
        write!(
            writer,
            "HTTP/1.1 200 OK\r\nContent-Type: text/event-stream\r\nCache-Control: no-cache\r\nTransfer-Encoding: chunked\r\n\r\n"
        )?;
        Ok(Self { writer, seq: 0 })
    }

    fn send(&mut self, name: &str, mut payload: Value) -> Result<()> {
        payload["type"] = name.into();
        payload["sequence_number"] = self.seq.into();
        self.seq += 1;
        let event = format!("event: {name}\ndata: {payload}\n\n");
        write!(self.writer, "{:x}\r\n{event}\r\n", event.len())?;
        self.writer.flush()?;
        Ok(())
    }

    fn end(mut self) -> Result<()> {
        self.writer.write_all(b"0\r\n\r\n")?;
        self.writer.flush()?;
        Ok(())
    }
}

#[derive(Default)]
struct Stats {
    requests: u64,
    input: u64,
    cached: u64,
    output: u64,
    blocks: u64,
    prefill: f64,
    decode: f64,
}

impl Stats {
    fn record(&mut self, out: &Output) {
        self.requests += 1;
        self.input += out.input_count as u64;
        self.cached += out.cached as u64;
        self.output += out.count as u64;
        self.blocks += out.blocks;
        self.prefill += out.prefill_secs;
        self.decode += out.decode_secs;
    }

    fn render(&self) -> String {
        format!(
            "mgip_responses_total {}\nmgip_input_tokens_total {}\nmgip_cached_tokens_total {}\nmgip_output_tokens_total {}\nmgip_decode_blocks_total {}\nmgip_prefill_seconds_total {}\nmgip_decode_seconds_total {}\n",
            self.requests,
            self.input,
            self.cached,
            self.output,
            self.blocks,
            self.prefill,
            self.decode
        )
    }
}

/// Handle health/metrics/auth on the acceptor thread so they stay responsive
/// during long prefills, then forward inference requests to the GPU thread.
fn accept(
    req: Request,
    key: Option<&str>,
    limit: usize,
    tx: &std::sync::mpsc::SyncSender<Request>,
    stats: &std::sync::Mutex<Stats>,
) -> Result<()> {
    if let Some(k) = key
        && !req.headers().iter().any(|h| {
            h.field.equiv("Authorization") && h.value.as_str().strip_prefix("Bearer ") == Some(k)
        })
    {
        return error(req, 401, "invalid bearer token");
    }

    match (req.method(), req.url()) {
        (&Method::Get, "/health") => {
            reply(req, 200, json!({"status": "ok", "context_tokens": limit}))
        }
        (&Method::Get, "/v1/models") => reply(
            req,
            200,
            json!({"object": "list", "data": [{"id": NAME, "object": "model", "created": 0, "owned_by": "local"}]}),
        ),
        (&Method::Get, "/metrics") => {
            let text = stats.lock().unwrap().render();
            req.respond(Response::from_string(text))?;
            Ok(())
        }
        _ => match tx.try_send(req) {
            Ok(()) => Ok(()),
            Err(std::sync::mpsc::TrySendError::Full(req)) => {
                error(req, 429, "single-stream queue is full")
            }
            Err(std::sync::mpsc::TrySendError::Disconnected(req)) => {
                error(req, 503, "inference worker stopped")
            }
        },
    }
}

fn handle(
    mut req: Request,
    m: &mut Model,
    tok: &Tokenizer,
    stored: &mut Option<Stored>,
    stats: &std::sync::Mutex<Stats>,
) -> Result<()> {
    match (req.method(), req.url()) {
        (&Method::Get | &Method::Delete, path) if path.starts_with("/v1/responses/") => {
            let id = &path[14..];
            let Some(item) = stored.as_ref().filter(|s| s.response["id"] == id) else {
                return error(req, 404, "unknown response");
            };
            if req.method() == &Method::Get {
                return reply(req, 200, item.response.clone());
            }
            let result = json!({"id": id, "object": "response.deleted", "deleted": true});
            *stored = None;
            return reply(req, 200, result);
        }
        (&Method::Post, "/v1/responses") => {}
        _ => return error(req, 404, "unknown endpoint"),
    }

    let Turn {
        input,
        history,
        previous,
    } = match parse(&mut req, tok, m.limit, stored.as_ref()) {
        Ok(i) => i,
        Err(e) => return error(req, 400, &e.to_string()),
    };

    let now = SystemTime::now().duration_since(UNIX_EPOCH)?;
    let mid = format!("msg_{}", now.as_nanos());
    let mut result = json!({
        "id": format!("resp_{:032x}", rand::random::<u128>()),
        "object": "response",
        "created_at": now.as_secs(),
        "status": "in_progress",
        "model": NAME,
        "output": [],
        "usage": null,
        "error": null,
        "incomplete_details": null,
        "temperature": input.temperature,
        "top_p": input.top_p,
        "max_output_tokens": input.max,
        "parallel_tool_calls": false,
        "tools": input.tools.definitions,
        "tool_choice": input.tools.choice,
        "store": history.is_some(),
        "previous_response_id": previous,
    });
    let mut message = json!({
        "id": mid,
        "type": "message",
        "role": "assistant",
        "status": "in_progress",
        "content": [],
    });
    let mut part = json!({"type": "output_text", "text": "", "annotations": [], "logprobs": []});
    let mut request = Some(req);

    let mut stream = if input.stream {
        let mut s = Stream::start(request.take().unwrap())?;
        for name in ["response.created", "response.in_progress"] {
            s.send(name, json!({"response": result}))?;
        }
        if !input.tools.enabled() {
            s.send(
                "response.output_item.added",
                json!({"output_index": 0, "item": message}),
            )?;
            s.send(
                "response.content_part.added",
                json!({"item_id": mid, "output_index": 0, "content_index": 0, "part": part}),
            )?;
        }
        Some(s)
    } else {
        None
    };

    let out = generate(m, tok, &input, |delta| {
        if !input.tools.enabled()
            && let Some(s) = &mut stream
        {
            s.send(
                "response.output_text.delta",
                json!({"item_id": mid, "output_index": 0, "content_index": 0, "delta": delta, "logprobs": []}),
            )?;
        }
        Ok(())
    });
    let out = out.and_then(|mut o| {
        let item = if input.tools.enabled() {
            input.tools.finish(&o.text, o.stopped)?
        } else {
            Reply::Text(std::mem::take(&mut o.text))
        };
        Ok((o, item))
    });

    let (out, item) = match out {
        Ok(o) => o,
        Err(e) => {
            if let Some(mut s) = stream {
                s.send(
                    "error",
                    json!({"code": "server_error", "message": e.to_string(), "param": null}),
                )?;
                return s.end();
            }
            return error(request.unwrap(), 500, &e.to_string());
        }
    };

    stats.lock().unwrap().record(&out);
    let status = if out.stopped {
        "completed"
    } else {
        "incomplete"
    };
    if !out.stopped {
        result["incomplete_details"] = json!({"reason": "max_output_tokens"});
    }

    let mut items = Vec::new();
    for (i, text) in out.commentary.iter().enumerate() {
        let id = format!("{mid}_{i}");
        let mut note = json!({"id":id,"type":"message","role":"assistant","phase":"commentary","status":"in_progress","content":[]});
        let mut body = part.clone();
        if let Some(s) = &mut stream {
            s.send(
                "response.output_item.added",
                json!({"output_index":i,"item":note}),
            )?;
            s.send(
                "response.content_part.added",
                json!({"item_id":id,"output_index":i,"content_index":0,"part":body}),
            )?;
            s.send(
                "response.output_text.delta",
                json!({"item_id":id,"output_index":i,"content_index":0,"delta":text,"logprobs":[]}),
            )?;
        }
        body["text"] = json!(text);
        note["content"] = json!([body]);
        note["status"] = "completed".into();
        if let Some(s) = &mut stream {
            s.send(
                "response.output_text.done",
                json!({"item_id":id,"output_index":i,"content_index":0,"text":text,"logprobs":[]}),
            )?;
            s.send(
                "response.content_part.done",
                json!({"item_id":id,"output_index":i,"content_index":0,"part":body}),
            )?;
            s.send(
                "response.output_item.done",
                json!({"output_index":i,"item":note}),
            )?;
        }
        items.push(note);
    }
    let index = items.len();
    match item {
        Reply::Text(text) => {
            if input.tools.enabled()
                && let Some(s) = &mut stream
            {
                s.send(
                    "response.output_item.added",
                    json!({"output_index": index, "item": message}),
                )?;
                s.send(
                    "response.content_part.added",
                    json!({"item_id": mid, "output_index": index, "content_index": 0, "part": part}),
                )?;
                s.send(
                    "response.output_text.delta",
                    json!({"item_id": mid, "output_index": index, "content_index": 0, "delta": text, "logprobs": []}),
                )?;
            }
            part["text"] = text.into();
            message["content"] = json!([part]);
        }
        Reply::Call { name, arguments } => {
            let id = format!("fc_{}", now.as_nanos());
            message = json!({
                "id": id,
                "call_id": format!("call_{:032x}", rand::random::<u128>()),
                "type": "function_call",
                "name": name,
                "arguments": "",
                "status": "in_progress",
            });
            if let Some(s) = &mut stream {
                s.send(
                    "response.output_item.added",
                    json!({"output_index": index, "item": message}),
                )?;
                s.send(
                    "response.function_call_arguments.delta",
                    json!({"item_id": id, "output_index": index, "delta": arguments}),
                )?;
                s.send(
                    "response.function_call_arguments.done",
                    json!({"item_id": id, "output_index": index, "arguments": arguments, "name": name}),
                )?;
            }
            message["arguments"] = arguments.into();
        }
    }

    message["status"] = status.into();
    result["status"] = status.into();
    items.push(message.clone());
    result["output"] = json!(items);
    result["usage"] = json!({
        "input_tokens": out.input_count,
        "output_tokens": out.count,
        "total_tokens": out.input_count + out.count,
        "input_tokens_details": {"cached_tokens": out.cached},
        "output_tokens_details": {"reasoning_tokens": out.reasoning_tokens},
    });

    if let Some(mut messages) = history {
        messages.extend(items);
        *stored = Some(Stored {
            response: result.clone(),
            messages,
        });
    }

    if let Some(mut s) = stream {
        if message["type"] == "message" {
            s.send(
                "response.output_text.done",
                json!({"item_id": mid, "output_index": index, "content_index": 0, "text": part["text"], "logprobs": []}),
            )?;
            s.send(
                "response.content_part.done",
                json!({"item_id": mid, "output_index": index, "content_index": 0, "part": part}),
            )?;
        }
        s.send(
            "response.output_item.done",
            json!({"output_index": index, "item": message}),
        )?;
        s.send(&format!("response.{status}"), json!({"response": result}))?;
        s.end()
    } else {
        reply(request.unwrap(), 200, result)
    }
}

pub fn serve(addr: SocketAddr, m: &mut Model, tok: &Tokenizer) -> Result<()> {
    let key = std::env::var("MGIP_GFX1100_API_KEY")
        .ok()
        .filter(|s| !s.is_empty());
    if key.is_none() && !addr.ip().is_loopback() {
        eprintln!("WARNING: non-loopback API without authentication; set MGIP_GFX1100_API_KEY");
    }

    let server = Server::http(addr).map_err(anyhow::Error::from_boxed)?;
    eprintln!("listening on http://{}", server.server_addr());

    let mut stored = None;
    let stats = std::sync::Mutex::new(Stats::default());
    let limit = m.limit;
    let (tx, rx) = std::sync::mpsc::sync_channel(1);

    std::thread::scope(|scope| {
        let stats = &stats;
        scope.spawn(move || {
            for req in server.incoming_requests() {
                if let Err(e) = accept(req, key.as_deref(), limit, &tx, stats) {
                    eprintln!("accept: {e}");
                }
            }
        });
        for req in rx {
            if let Err(e) = handle(req, m, tok, &mut stored, stats) {
                eprintln!("request: {e}");
            }
        }
    });
    Ok(())
}
