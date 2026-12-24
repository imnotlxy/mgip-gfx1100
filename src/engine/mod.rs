//! Autoregressive and tree-based speculative decoding loop.

mod sampling;

use crate::{model::Model, server::input::Input};
use anyhow::Result;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct Output {
    pub text: String,
    pub function: bool,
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
#[derive(Clone, Copy, PartialEq, Eq, Debug)]
pub enum Channel {
    Reasoning,
    Commentary,
    Answer,
    Function,
}

impl Channel {
    fn parse(text: &str) -> Option<Self> {
        Some(match crate::server::tools::message(text)?.0 {
            "self" => Self::Reasoning,
            "commentary" => Self::Commentary,
            "user" => Self::Answer,
            _ => Self::Function,
        })
    }

    fn continues(self, token: u32) -> bool {
        token == EOM && matches!(self, Self::Reasoning | Self::Commentary)
    }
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
        if input.tools.routed() {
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

pub fn generate(
    model: &mut Model,
    tok: &Tokenizer,
    input: &Input,
    mut emit: impl FnMut(Channel, Option<&str>) -> Result<()>,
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

    let routed = input.tools.routed();
    let mut decoder = tok.decode_stream(!routed);
    let mut channel = (!routed).then_some(Channel::Answer);
    let mut reasoning_tokens = 0;
    let mut count = 0;
    let mut steps = 0;
    let visible =
        |c| c != Channel::Function && (c != Channel::Reasoning || input.tools.return_reasoning());
    let mut output = |t| -> Result<bool> {
        if matches!(t, EOM | EOT | EOS) {
            let Some(c) = channel else { return Ok(true) };
            if !c.continues(t) {
                return Ok(true);
            }
            if visible(c) {
                emit(c, None)?;
            }
            text.clear();
            channel = None;
            decoder = tok.decode_stream(false);
            return Ok(false);
        }
        if channel == Some(Channel::Reasoning) {
            reasoning_tokens += 1;
        }
        if let Some(s) = decoder.step(t).map_err(anyhow::Error::from_boxed)? {
            if let Some(c) = channel {
                if visible(c) {
                    emit(c, Some(&s))?;
                }
                if c == Channel::Function {
                    text += &s;
                }
            } else {
                text += &s;
                channel = Channel::parse(&text);
                if channel.is_some_and(|c| c != Channel::Function) {
                    text.clear();
                }
            }
        }
        Ok(false)
    };
    let mut stopped = output(next)?;
    if !stopped {
        count += 1;
    }

    let cap = if model.has_draft() { 16 } else { 1 };
    let mut draft_rounds = 0usize;
    let mut advanced = 0usize;
    let start = Instant::now();

    while count < input.max && !stopped {
        let pos = len + count - 1;
        let before = count;
        let width = (input.max - count).min(cap);
        let verifying = width > 1;
        // Spend more nodes on siblings below four tokens per round; never exit speculation.
        let broad = advanced < draft_rounds * 4;
        let (tree, verified) = model.decode(next, pos, width, broad)?;
        steps += 1;

        // Only the target selects tokens. A matching child has already been verified.
        let mut row = 0;
        loop {
            next = sampler.pick(verified[row], |dst| model.logits(row, dst))?;
            next = headers.constrain(next, |dst| model.logits(row, dst));
            stopped = output(next)?;
            if stopped {
                break;
            }
            count += 1;
            let Some(child) = tree.child(row, next) else {
                break;
            };
            row = child;
        }

        if verifying {
            if !stopped && count < input.max {
                model.commit(&tree, row, pos);
            }
            draft_rounds += 1;
            advanced += count - before;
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
        function: channel == Some(Channel::Function),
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
    assert_eq!(Channel::parse(" to=self"), None);
    assert_eq!(
        Channel::parse(" to=self<|message|>"),
        Some(Channel::Reasoning)
    );
    assert_eq!(
        Channel::parse("<|start|>assistant to=commentary<|message|>"),
        Some(Channel::Commentary)
    );
    assert!(Channel::Reasoning.continues(EOM));
    assert!(!Channel::Function.continues(EOM));
    assert!(!Channel::Answer.continues(EOT));
}
