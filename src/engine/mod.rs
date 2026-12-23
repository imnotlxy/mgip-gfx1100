//! Autoregressive and adaptive speculative decoding loop.

mod sampling;

use crate::{model::Model, server::input::Input};
use anyhow::Result;
use std::time::Instant;
use tokenizers::Tokenizer;

pub struct Output {
    pub text: String,
    pub count: usize,
    pub stopped: bool,
    pub cached: usize,
    pub input_count: usize,
    pub prefill_secs: f64,
    pub decode_secs: f64,
    pub blocks: u64,
}

/// Model end-of-turn / end-of-message / end-of-text token IDs.
fn is_stop_token(id: u32) -> bool {
    matches!(id, 200001 | 200007 | 200008)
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
    let (mut first, cached, mut row) = model.prefill(&input.tokens, &input.media)?;
    let mut len = input.tokens.len();
    let mut text = input
        .tools
        .route(model, tok, &mut len, &mut first, &mut row)?;
    anyhow::ensure!(
        len + input.max <= model.limit,
        "context length exceeded after routing"
    );

    let mut sampler = sampling::Sampler::new(input.temperature, input.top_p, input.seed);
    let mut next = sampler.pick(first, |dst| model.logits(row, dst))?;
    let prefill_secs = start.elapsed().as_secs_f64();
    eprintln!(
        "prefill {len} tokens ({cached} cached) in {:.2} ms",
        prefill_secs * 1000.
    );

    let mut decoder = tok.decode_stream(true);
    let mut count = 0;
    let mut steps = 0;
    let mut output = |t| -> Result<()> {
        if let Some(s) = decoder.step(t).map_err(anyhow::Error::from_boxed)? {
            emit(&s)?;
            text += &s;
        }
        Ok(())
    };
    if !is_stop_token(next) {
        output(next)?;
        count = 1;
    }

    let mut cap = if model.has_draft() { 16 } else { 1 };
    let mut draft_rounds = 0usize;
    let mut advanced = 0usize;
    let start = Instant::now();

    while count < input.max && !is_stop_token(next) {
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
            if is_stop_token(next) {
                break;
            }
            output(next)?;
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
        stopped: is_stop_token(next),
        cached,
        input_count: len,
        prefill_secs,
        decode_secs: elapsed,
        blocks: steps,
    })
}

#[test]
fn adaptive_draft_width() {
    assert_eq!(draft_width(3, 3), 16);
    assert_eq!(draft_width(4, 6), 1);
    assert_eq!(draft_width(5, 8), 8);
    assert_eq!(draft_width(5, 15), 16);
}
