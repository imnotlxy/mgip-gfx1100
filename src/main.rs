mod engine;
mod gpu;
mod model;
mod server;

use anyhow::Result;
use clap::Parser;
use model::Model;
use serde_json::json;
use server::input::{self, Input};
use std::{io::Write, net::SocketAddr, path::PathBuf, time::Instant};
use tokenizers::Tokenizer;

#[derive(Parser)]
#[command(about = "Muse Glimmer 1.5 INT4 for AMD gfx1100")]
struct Args {
    /// Main model directory.
    #[arg(long)]
    model: PathBuf,
    /// Optional DFlash-2 draft model directory (enables speculative decoding).
    #[arg(long)]
    draft: Option<PathBuf>,
    /// Keep proposing 16 tokens even when speculative decoding has low acceptance.
    #[arg(long, requires = "draft")]
    force_draft: bool,
    /// Snapshot the last text prompt's sliding rings inside the KV budget.
    #[arg(long)]
    prefix_cache: bool,
    #[arg(long, default_value_t = 1280)]
    kv_cache_mib: usize,
    #[arg(long, default_value = "127.0.0.1:8080")]
    listen: SocketAddr,
    /// Generate once instead of starting the HTTP server.
    #[arg(long)]
    prompt: Option<String>,
    #[arg(long, requires = "prompt")]
    image: Option<PathBuf>,
    /// Decode up to 32 frames at 2 fps using a local ffmpeg executable.
    #[arg(long, requires = "prompt")]
    video: Option<PathBuf>,
    #[arg(long, default_value_t = 128)]
    max_output_tokens: usize,
    #[arg(long, default_value_t = 0.)]
    temperature: f32,
    #[arg(long, default_value_t = 1.)]
    top_p: f64,
}

fn main() -> Result<()> {
    let args = Args::parse();
    let start = Instant::now();
    let tok = Tokenizer::from_file(args.model.join("tokenizer.json"))
        .map_err(anyhow::Error::from_boxed)?;
    let mut model = Model::load(
        &args.model,
        args.kv_cache_mib,
        args.draft.as_deref(),
        args.prefix_cache,
    )?;
    model.force_draft = args.force_draft;
    eprintln!(
        "gfx1100 ready in {:.2}s; DFlash-2: {}",
        start.elapsed().as_secs_f64(),
        args.draft.is_some()
    );

    if let Some(s) = args.prompt {
        let mut content = vec![];
        if let Some(path) = args.image {
            use base64::Engine;
            let data = base64::engine::general_purpose::STANDARD.encode(std::fs::read(path)?);
            content.push(json!({"type":"input_image","image_url":format!("data:image/unknown;base64,{data}")}));
        }
        if let Some(path) = args.video {
            content.push(input::video_file(&path)?);
        }
        content.push(json!({"type":"input_text","text":s}));

        let input = Input::parse(
            &json!({
                "input": [{"role": "user", "content": content}],
                "max_output_tokens": args.max_output_tokens,
                "temperature": args.temperature,
                "top_p": args.top_p,
            }),
            &tok,
            model.limit,
        )?;
        engine::generate(&mut model, &tok, &input, |s| {
            print!("{s}");
            std::io::stdout().flush()?;
            Ok(())
        })?;
        println!();
        Ok(())
    } else {
        server::serve(args.listen, &mut model, &tok)
    }
}
