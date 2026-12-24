//! Request parsing, chat prompt formatting, and image/video patchification.

use super::tools::{self, Tools};
use crate::model::vision::MAX_GROUPS;
use anyhow::{Context, Result, bail, ensure};
use base64::{Engine, engine::general_purpose::STANDARD};
use image::{ImageReader, Limits, RgbImage, imageops::FilterType};
use serde_json::Value;
use std::io::Cursor;
use tokenizers::Tokenizer;

#[derive(Clone, PartialEq)]
pub struct FrameGroup {
    pub pixels: std::sync::Arc<[f32]>,
    pub width: usize,
    pub height: usize,
    pub pool: usize,
}

impl FrameGroup {
    pub fn tokens(&self) -> usize {
        self.width * self.height / (4 * self.pool * self.pool)
    }
}

pub struct Input {
    pub tokens: Vec<u32>,
    pub tools: Tools,
    pub media: Vec<FrameGroup>,
    pub max: usize,
    pub stream: bool,
    pub temperature: f32,
    pub top_p: f64,
    pub seed: Option<u64>,
}

/// Decode a local video file at 2 fps into base64 PNG frames (CLI `--video` only).
pub fn video_file(path: &std::path::Path) -> Result<Value> {
    use image::ImageEncoder;

    let output = std::process::Command::new("ffmpeg")
        .args([
            "-nostdin",
            "-loglevel",
            "error",
            "-protocol_whitelist",
            "file,pipe",
            "-i",
        ])
        .arg(path.canonicalize()?)
        .args([
            "-map",
            "0:v:0",
            "-vf",
            "fps=2,scale=224:224:flags=lanczos",
            "-frames:v",
            "33",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "pipe:1",
        ])
        .output()
        .context("ffmpeg is required for --video")?;
    ensure!(
        output.status.success(),
        "ffmpeg: {}",
        String::from_utf8_lossy(&output.stderr)
    );

    let (images, tail) = output.stdout.as_chunks::<{ 224 * 224 * 3 }>();
    ensure!(
        tail.is_empty() && (1..=MAX_GROUPS * 2).contains(&images.len()),
        "expected 1 to 32 frames after sampling at 2 fps"
    );

    let mut frames = Vec::new();
    for rgb in images {
        let mut png = vec![];
        image::codecs::png::PngEncoder::new(&mut png).write_image(
            rgb,
            224,
            224,
            image::ExtendedColorType::Rgb8,
        )?;
        frames.push(format!("data:image/png;base64,{}", STANDARD.encode(png)));
    }
    Ok(serde_json::json!({"type": "input_video", "frames": frames}))
}

fn frame(uri: &str, high: bool) -> Result<RgbImage> {
    let (kind, b64) = uri
        .split_once(',')
        .context("image_url must be a base64 data URL")?;
    ensure!(
        kind.starts_with("data:image/") && kind.ends_with(";base64"),
        "expected a base64 image"
    );

    let mut reader = ImageReader::new(Cursor::new(STANDARD.decode(b64)?)).with_guessed_format()?;
    let mut limits = Limits::default();
    limits.max_image_width = Some(8192);
    limits.max_image_height = Some(8192);
    limits.max_alloc = Some(128 << 20);
    reader.limits(limits);

    let image = reader.decode()?;
    let (w, h) = if !high {
        (224, 224)
    } else if image.width() * 2 > image.height() * 3 {
        (448, 224)
    } else if image.height() * 2 > image.width() * 3 {
        (224, 448)
    } else {
        (448, 448)
    };
    Ok(image.resize_exact(w, h, FilterType::Lanczos3).into_rgb8())
}

/// Flatten each 14x14 temporal pair in `(frame, channel, y, x)` order normalized to `[-1, 1]`.
fn patchify(a: &RgbImage, b: &RgbImage, pool: usize) -> FrameGroup {
    let width = a.width() / 14;
    let height = a.height() / 14;
    let mut data = Vec::with_capacity((width * height) as usize * 1176);
    for y in 0..height {
        for x in 0..width {
            for frame in [a, b] {
                for c in 0..3 {
                    for dy in 0..14 {
                        for dx in 0..14 {
                            data.push(
                                frame.get_pixel(x * 14 + dx, y * 14 + dy)[c] as f32 / 127.5 - 1.,
                            );
                        }
                    }
                }
            }
        }
    }
    FrameGroup {
        pixels: data.into(),
        width: width as usize,
        height: height as usize,
        pool,
    }
}

pub(super) fn escape(text: &str) -> String {
    text.replace("<|", "< |")
        .replace("<image>", "< image>")
        .replace("<video>", "< video>")
}

/// Keep the JSON path separate from the diagnostic so Responses clients can
/// locate malformed parts without logging the prompt or base64 payload.
#[derive(Debug)]
pub(super) struct Param(pub String);

impl std::fmt::Display for Param {
    fn fmt(&self, f: &mut std::fmt::Formatter<'_>) -> std::fmt::Result {
        f.write_str(&self.0)
    }
}

pub(super) fn content(value: &Value, media: &mut Vec<FrameGroup>, path: &str) -> Result<String> {
    if let Some(s) = value.as_str() {
        return Ok(escape(s));
    }

    let mut body = String::new();
    let parts = value
        .as_array()
        .context("expected text or a list of content parts")
        .with_context(|| Param(path.into()))?;
    for (i, part) in parts.iter().enumerate() {
        append_part(part, media, &mut body).with_context(|| Param(format!("{path}[{i}]")))?;
    }
    Ok(body)
}

fn append_part(part: &Value, media: &mut Vec<FrameGroup>, body: &mut String) -> Result<()> {
    match part["type"].as_str() {
        Some("input_text" | "output_text") => {
            body.push_str(&escape(part["text"].as_str().context("missing text")?))
        }
        Some("input_image") => {
            ensure!(media.len() < MAX_GROUPS, "too many images");
            let high = match &part["detail"] {
                Value::Null => true,
                Value::String(s) if matches!(s.as_str(), "auto" | "high" | "original") => true,
                Value::String(s) if s == "low" => false,
                _ => bail!("invalid image detail"),
            };
            let img = frame(
                part["image_url"].as_str().context("missing image_url")?,
                high,
            )
            .context("invalid image_url (expected a base64 PNG, JPEG or WebP data URL)")?;
            let group = patchify(&img, &img, 1);
            body.push_str("<|image_start|>");
            body.push_str(&"<|patch|>".repeat(group.tokens()));
            media.push(group);
            body.push_str("<|image_end|>");
        }
        Some("input_video") => {
            let frames = part["frames"]
                .as_array()
                .context("input_video.frames must contain 2 fps image data URLs")?;
            ensure!(
                !frames.is_empty() && frames.len().div_ceil(2) + media.len() <= MAX_GROUPS,
                "invalid number of video frames"
            );
            body.push_str("<|vid_start|>");
            for (i, pair) in frames.chunks(2).enumerate() {
                if i > 0 {
                    body.push_str("<|vid_frame_separator|>");
                }
                let a = frame(pair[0].as_str().context("invalid frame")?, false)?;
                let b = if pair.len() == 1 {
                    a.clone()
                } else {
                    frame(pair[1].as_str().context("invalid frame")?, false)?
                };
                let group = patchify(&a, &b, 2);
                body.push_str(&format!("Time: {i}.0s"));
                body.push_str(&"<|video|>".repeat(group.tokens()));
                media.push(group);
            }
            body.push_str("<|vid_end|>");
        }
        Some("input_file") => bail!("input_file is not supported; use input_text or input_image"),
        _ => bail!(
            "unsupported content part; expected input_text, output_text, input_image or input_video"
        ),
    }
    Ok(())
}

impl Input {
    pub fn parse(req: &Value, tok: &Tokenizer, limit: usize) -> Result<Self> {
        Self::parse_with_history(req, tok, limit, 0)
    }

    pub(super) fn parse_with_history(
        req: &Value,
        tok: &Tokenizer,
        limit: usize,
        prior_len: usize,
    ) -> Result<Self> {
        let tools = Tools::parse(req)?;
        ensure!(
            req["previous_response_id"].is_null(),
            "pass message history in input"
        );

        let number = |key: &str, default: f64| {
            if req[key].is_null() {
                Ok(default)
            } else {
                req[key].as_f64().with_context(|| format!("invalid {key}"))
            }
        };
        let temperature = number("temperature", 0.)?;
        let top_p = number("top_p", 1.)?;
        ensure!(
            (0.0..=2.0).contains(&temperature) && top_p > 0. && top_p <= 1.,
            "temperature must be 0..2 and top_p in (0,1]"
        );

        let seed = req
            .get("seed")
            .map(|v| v.as_u64().context("invalid seed"))
            .transpose()?;
        let max = match req.get("max_output_tokens") {
            Some(v) => v.as_u64().context("invalid max_output_tokens")? as usize,
            None => 512,
        };
        ensure!(max > 0 && max <= limit, "invalid max_output_tokens");
        let stream = match req.get("stream") {
            Some(v) => v.as_bool().context("expected stream boolean")?,
            None => false,
        };

        let mut media = vec![];
        let mut text = String::from("<|begin_of_text|><|start|>system<|message|>");
        let first = &req["input"][0];
        let merge_first =
            tools.routed() && matches!(first["role"].as_str(), Some("system" | "developer"));
        if tools.routed() {
            text += "You are an open source large language model trained by Meta Superintelligence Labs\n\nKnowledge cutoff: 2026-02-28.\n\n";
        }
        if let Some(s) = req["instructions"].as_str() {
            text += &escape(s);
            text += "\n\n";
        }
        if merge_first {
            text += &content(&first["content"], &mut media, "input[0].content")?;
            text += "\n\n";
        }
        text += &tools.system();
        text += "<|eot|>";

        match &req["input"] {
            Value::String(s) => text += &format!("<|start|>user<|message|>{}<|eot|>", escape(s)),
            Value::Array(messages) if !messages.is_empty() => {
                let mut calls = std::collections::HashMap::new();
                for (i, m) in messages.iter().enumerate().skip(usize::from(merge_first)) {
                    let consecutive = messages.get(i + 1).is_some_and(|next| {
                        next["type"] == "function_call"
                            || next["type"] == "reasoning"
                            || next["role"] == "assistant"
                    });
                    // Report indexes relative to the request, not the prepended stored turn.
                    let i = i.saturating_sub(prior_len);
                    if let Some(s) = tools::history(m, &mut calls, consecutive, &mut media, i)? {
                        text += &s;
                        continue;
                    }
                    let role = match m["role"].as_str() {
                        Some("user") => "user",
                        Some("assistant") if m["phase"] == "commentary" || consecutive => {
                            "assistant to=commentary"
                        }
                        Some("assistant") => "assistant to=user",
                        Some("system") => "system",
                        Some("developer") => "developer",
                        _ => {
                            return Err(anyhow::anyhow!("unsupported message role or item type")
                                .context(Param(format!("input[{i}]"))));
                        }
                    };
                    let end = if role == "assistant to=commentary" {
                        "<|eom|>"
                    } else {
                        "<|eot|>"
                    };
                    text += &format!(
                        "<|start|>{role}<|message|>{}{end}",
                        content(&m["content"], &mut media, &format!("input[{i}].content"))?
                    );
                }
            }
            _ => bail!("input must be a string or nonempty list of messages"),
        }
        text += tools.header();

        let enc = tok.encode(text, false).map_err(anyhow::Error::from_boxed)?;
        let tokens = enc.get_ids().to_vec();
        ensure!(
            tokens.len() + max <= limit,
            "context length exceeded: {} + {max} > {limit}",
            tokens.len()
        );
        // 200091 (<|patch|>) and 200092 (<|video|>) must match the encoded vision tokens.
        ensure!(
            tokens
                .iter()
                .filter(|&&t| matches!(t, 200091 | 200092))
                .count()
                == media.iter().map(FrameGroup::tokens).sum::<usize>(),
            "media placeholder mismatch"
        );

        Ok(Self {
            tokens,
            tools,
            media,
            max,
            stream,
            temperature: temperature as f32,
            top_p,
            seed,
        })
    }
}

#[test]
fn patch_order() {
    let a = RgbImage::from_pixel(224, 224, image::Rgb([255, 0, 0]));
    let b = RgbImage::from_pixel(224, 224, image::Rgb([0, 255, 0]));
    let p = patchify(&a, &b, 1).pixels;
    assert_eq!(p.len(), 1176 * 256);
    assert_eq!([p[0], p[196], p[588], p[784]], [1., -1., -1., 1.]);
}
