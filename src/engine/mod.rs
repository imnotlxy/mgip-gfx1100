//! Autoregressive and adaptive speculative decoding loop.

mod sampling;

use crate::{model::Model, server::input::Input};
use anyhow::Result;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct Output {
    pub text: String,
    pub commentary: Vec<String>,
    pub reasoning_tokens: usize,
    pub count: usize,
    pub stopped: bool,
    pub cached: usize,
    pub input_count: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub blocks: u64,
}

const EOM: u32 = 200007;
const EOT: u32 = 200008;
const EOS: u32 = 200001;

// A turn can contain several messages. Only the final one is a reply or tool call.
// The Responses endpoint is single-call, so yield control on the first invocation.
fn boundary(id: u32, text: &mut String, commentary: &mut Vec<String>) -> bool {
    if id != EOM {
        return matches!(id, EOT | EOS);
    }
    match crate::server::tools::message(text) {
        Some(("self", _)) => (),
        Some(("commentary", body)) => commentary.push(body.to_owned()),
        _ => return true,
    }
    text.clear();
    false
}

/// Restrict only message headers. Encode each complete header so BPE merges
/// such as `=self` remain valid, including after an intermediate message.
#[derive(Default)]
struct Headers {
    options: Vec<Vec<u32>>,
    prefix: Vec<u32>,
    logits: Vec<f32>,
    active: bool,
}

impl Headers {
    fn new(input: &Input, tok: &Tokenizer) -> Result<Self> {
        let mut h = Self::default();
        if input.tools.enabled() {
            let encode = |s: &str| {
                tok.encode(s, false)
                    .map(|e| e.get_ids().to_vec())
                    .map_err(anyhow::Error::from_boxed)
            };
            h.prefix = encode(input.tools.header())?;
            for n in input.tools.recipients() {
                let ids = encode(&format!("<|start|>assistant to={n}<|message|>"))?;
                anyhow::ensure!(ids.starts_with(&h.prefix), "invalid assistant header");
                h.options.push(ids);
            }
            h.active = true;
        }
        Ok(h)
    }

    fn constrain(&mut self, proposed: u32, fetch: impl FnOnce(&mut Vec<f32>)) -> u32 {
        if !self.active {
            if proposed == EOM && !self.options.is_empty() {
                self.prefix.clear();
                self.active = true;
            }
            return proposed;
        }
        let mut valid = self
            .options
            .iter()
            .filter_map(|ids| ids.strip_prefix(self.prefix.as_slice())?.first().copied());
        let chosen = if valid.clone().any(|id| id == proposed) {
            proposed
        } else {
            let first = valid.next().expect("nonempty recipient prefix");
            if valid.clone().all(|id| id == first) {
                first
            } else {
                fetch(&mut self.logits);
                valid.fold(first, |a, b| {
                    if self.logits[b as usize] > self.logits[a as usize] {
                        b
                    } else {
                        a
                    }
                })
            }
        };
        self.prefix.push(chosen);
        self.active = !self.options.contains(&self.prefix);
        chosen
    }
}

/// Choose speculative verification width from cumulative acceptance rate.
/// A verification step costs ~30 ms vs ~20 ms for a single target step, so
/// stay at 16 when advancing >= 3 tok/round, shrink to 8 above 1.6, and fall
/// back to target-only decoding below 1.6 after a 4-round warmup.
fn draft_width(rounds: usize, advanced: usize) -> usize {
    if rounds < 4 || advanced >= rounds * 3 {
        16
    } else if advanced * 5 < rounds * 8 {
        1
    } else {
        8
    }
}

pub fn generate(
    model: &mut Model,
    tok: &Tokenizer,
    input: &Input,
    mut emit: impl FnMut(&str) -> Result<()>,
) -> Result<Output> {
    let start = Instant::now();
    let (first, cached, row) = model.prefill(&input.tokens, &input.media)?;
    let len = input.tokens.len();
    let mut text = String::new();
    let mut headers = Headers::new(input, tok)?;

    let mut sampler = sampling::Sampler::new(input.temperature, input.top_p, input.seed);
    let mut next = sampler.pick(first, |dst| model.logits(row, dst))?;
    next = headers.constrain(next, |dst| model.logits(row, dst));
    let prefill_secs = start.elapsed().as_secs_f64();
    eprintln!(
        "prefill {len} tokens ({cached} cached) in {:.2} ms",
        prefill_secs * 1000.
    );

    let tools = input.tools.enabled();
    let mut decoder = tok.decode_stream(!tools);
    let mut commentary = Vec::new();
    let mut reasoning_tokens = 0;
    let mut segment_start = 0;
    let mut count = 0;
    let mut steps = 0;
    let mut output = |t, index| -> Result<bool> {
        if matches!(t, EOM | EOT | EOS) {
            if !tools {
                return Ok(true);
            }
            if matches!(crate::server::tools::message(&text), Some(("self", _))) {
                reasoning_tokens += index - segment_start;
            }
            segment_start = index + 1;
            decoder = tok.decode_stream(false);
            return Ok(boundary(t, &mut text, &mut commentary));
        }
        if let Some(s) = decoder.step(t).map_err(anyhow::Error::from_boxed)? {
            if !tools {
                emit(&s)?;
            }
            text += &s;
        }
        Ok(false)
    };
    let mut stopped = output(next, count)?;
    if !stopped {
        count += 1;
    }

    let mut cap = if model.has_draft() { 16 } else { 1 };
    let mut draft_rounds = 0usize;
    let mut advanced = 0usize;
    let start = Instant::now();

    while count < input.max && !stopped {
        let pos = len + count - 1;
        let before = count;
        let width = (input.max - count).min(cap);
        let verifying = width > 1;
        let (candidates, verified) = model.decode(next, pos, width)?;
        let candidates = &candidates[..width];
        steps += 1;

        // Emit the target's correction (or bonus token), stopping at the first mismatch.
        for (j, v) in verified.into_iter().enumerate() {
            next = sampler.pick(v, |dst| model.logits(j, dst))?;
            next = headers.constrain(next, |dst| model.logits(j, dst));
            stopped = output(next, count)?;
            if stopped {
                break;
            }
            count += 1;
            if candidates.get(j + 1) != Some(&next) {
                break;
            }
        }

        if verifying {
            draft_rounds += 1;
            advanced += count - before;
            // Dropping to width 1 is terminal for this request because draft KV stops updating.
            if !model.force_draft {
                cap = draft_width(draft_rounds, advanced);
            }
        }
    }

    let elapsed = start.elapsed().as_secs_f64();
    if draft_rounds != 0 {
        eprintln!(
            "DFlash-2: {draft_rounds} rounds, {advanced} tokens advanced, {} target-only steps",
            steps - draft_rounds as u64
        );
    }
    eprintln!(
        "decode {steps} blocks, {count} output tokens, {:.2} t/s (excluding first token)",
        count.saturating_sub(1) as f64 / elapsed
    );

    Ok(Output {
        text,
        count,
        stopped,
        commentary,
        reasoning_tokens,
        cached,
        input_count: len,
        prefill_secs,
        decode_secs: elapsed,
        blocks: steps,
    })
}

#[test]
fn constrain_only_headers() {
    let mut headers = Headers {
        options: vec![vec![1, 2, 4], vec![1, 3, 4]],
        prefix: vec![1],
        active: true,
        ..Default::default()
    };
    assert_eq!(headers.constrain(0, |v| *v = vec![9., 0., 1., 2.]), 3);
    assert_eq!(headers.constrain(0, |_| panic!()), 4);
    assert_eq!(headers.constrain(7, |_| panic!()), 7);
    assert_eq!(headers.constrain(EOM, |_| panic!()), EOM);
    assert_eq!(headers.constrain(0, |_| panic!()), 1);
    assert_eq!(headers.constrain(2, |_| panic!()), 2);
}

#[test]
fn message_boundaries() {
    let mut notes = vec![];
    let mut text = String::from(" to=self<|message|>hidden");
    assert!(!boundary(EOM, &mut text, &mut notes));
    assert!(text.is_empty() && notes.is_empty());
    text.push_str("<|start|>assistant to=commentary<|message|>update");
    assert!(!boundary(EOM, &mut text, &mut notes));
    assert_eq!(notes, ["update"]);
    text.push_str("<|start|>assistant to=user<|message|>done");
    assert!(boundary(EOT, &mut text, &mut notes));
}

#[test]
fn adaptive_draft_width() {
    assert_eq!(draft_width(3, 3), 16);
    assert_eq!(draft_width(4, 6), 1);
    assert_eq!(draft_width(5, 8), 8);
    assert_eq!(draft_width(5, 15), 16);
}
