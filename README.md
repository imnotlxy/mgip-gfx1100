# mgip-gfx1100

English | [中文](README.zh-CN.md)

**Muse Glimmer Inference Program** — a pure-Rust single-stream inference program for **Muse Glimmer 1.5 30B (INT4)** on **AMD Radeon RX 7900 XTX (`gfx1100`)**, with tree-based **DFlash-2** speculative decoding and native image/video vision support.

Both the host runtime (direct ROCr/HSA AQL submission) and the `#![no_std]` `amdgcn` GPU kernels are written in Rust with no HIP or C++ wrapper.

## Usage

### Prerequisites & Build

- AMD `gfx1100` GPU with ROCr/HSA runtime, `ld.lld` (override path with `ROCM_LLVM_BIN`), and `/dev/kfd` access.
- Stable Rust toolchain for the host binary and a nightly toolchain with `rust-src` for GPU kernels (override with `MGIP_GFX1100_GPU_TOOLCHAIN`):

```sh
rustup toolchain install nightly --profile minimal --component rust-src
cargo build --release --locked
```

### CLI

Pass `--model <PATH>` for the main weights and optionally `--draft <PATH>` to enable DFlash-2 speculative decoding. `--video` requires a local `ffmpeg` binary.

```sh
# Single-prompt generation
./target/release/mgip-gfx1100 --model /path/to/model --draft /path/to/draft --prompt 'Write a Python function for binary search.' --max-output-tokens 96
./target/release/mgip-gfx1100 --model /path/to/model --image screenshot.png --prompt 'Read the number in the bottom right.'
./target/release/mgip-gfx1100 --model /path/to/model --video clip.mp4 --prompt 'What happens in this video?'

# Start the Responses API server
./target/release/mgip-gfx1100 --model /path/to/model --draft /path/to/draft --listen 127.0.0.1:8080 --kv-cache-mib 1280 --prefix-cache
```

| Flag | Default | Description |
|---|---|---|
| `--model <PATH>` | **(required)** | Main model directory |
| `--draft <PATH>` | **(disabled)** | Specify the draft model directory to enable DFlash-2 tree verification. |
| `--kv-cache-mib <N>` | `1280` | VRAM budget (MiB) for KV caches and optional prefix snapshot |
| `--prefix-cache` | `false` | Cache sliding-window state for repeated text prompt prefixes |
| `--listen <ADDR>` | `127.0.0.1:8080` | Server bind address (set `MGIP_GFX1100_API_KEY` for Bearer auth) |
| `--prompt <TEXT>` | — | Run a single generation and exit (supports `--image`, `--video`) |

Minimum `--kv-cache-mib` with DFlash-2 enabled:

| Mode | 32K | 128K | 256K | 512K | 1M |
|---|---:|---:|---:|---:|---:|
| Standard | 249 | 639 | 1159 | 2199 | 4279 |
| `--prefix-cache` | 368 | 758 | 1278 | 2318 | 4398 |

### Responses API

Supports a subset of `/v1/responses` (text, `input_image`, `input_video`, SSE `stream`, `reasoning`, `store`, `previous_response_id`, function tools), plus `GET /health`, `GET /v1/models`, and `GET /metrics`.

For Pi, use `openai-responses`, set `reasoning: true` on the model and select a thinking level other than off. Send e.g. `"reasoning":{"effort":"high"}`. Muse maps `low`, `medium`, `high`, `xhigh` to strengths 8, 32, 256, 512 (not token limits). `minimal` aliases `low`; `none` disables the reasoning channel. Omitting `reasoning` keeps reasoning out of the response.

Generated reasoning is returned verbatim as `reasoning` items with `reasoning_text` content parts. Replay these items in `input`. Even with tools, reasoning and messages stream via `response.reasoning_text.delta` and `response.output_text.delta`; function arguments are sent after parsing. No separate summaries or encrypted content are generated. `store` also retains any returned reasoning.

```sh
curl -N http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B-INT4","input":"Write a binary search in Rust.","max_output_tokens":256,"stream":true}'
```

### Tests

```sh
cargo test --release -- --include-ignored
python3 scripts/check.py http://127.0.0.1:8080 --prefix-cache --suite
```

## Benchmarks

**AMD Radeon RX 7900 XTX (`gfx1100`)**, Ubuntu 26.10, release build, `--kv-cache-mib 1280`, no prefix cache. All three modes use the INT4 target and greedy decoding (`temperature = 0`). For each prompt and mode, we report the median of three sequential, non-streaming requests to a warmed-up local server. Decode throughput is `(output_tokens - 1) / decode_seconds`, excluding prefill and the first token. Speedup is tree throughput divided by target-only throughput.

### Decode Mode Comparison (tok/s)

| Prompt | Input tokens | Output tokens | Target-only | Chain | Tree (`--draft`) | Speedup |
|---|---:|---:|---:|---:|---:|---:|
| Python binary search (limit 96) | 29 | 96 | 56.64 | 374.33 | 421.58 | 7.44× |
| Rust thread pool | 36 | 256 | 56.16 | 185.52 | 223.22 | 3.97× |
| Introduce Beijing (Chinese) | 27 | 96 | 56.70 | 52.55 | 66.14 | 1.17× |
| Short essay on reading (Chinese) | 30 | 192 | 56.45 | 47.21 | 60.09 | 1.06× |
| Short essay on reading (English) | 31 | 192 | 56.46 | 80.91 | 107.05 | 1.90× |
| **First five combined** | — | 832 | **56.41** | **84.02** | **106.48** | **1.89×** |
| Python binary search (limit 256, EOS) | 29 | 141 | 56.14 | 412.08 | 451.26 | 8.04× |
| Padded prompt + Python binary search | 2,079 | 96 | 53.61 | 218.20 | 252.94 | 4.72× |

### End-to-End Latency

Times include prefill and the full HTTP response, but not model loading. The 2,079-token prompt saw a 4.70× decode speedup but only a 1.37× end-to-end speedup.

| Prompt | Target-only (s) | DFlash-2 (s) | Draft rounds |
|---|---:|---:|---:|
| Python binary search (limit 96) | 1.767 | 0.317 | 8 |
| Rust thread pool | 4.651 | 1.265 | 40 |
| Introduce Beijing (Chinese) | 1.765 | 1.564 | 52 |
| Short essay on reading (Chinese) | 3.472 | 3.325 | 112 |
| Short essay on reading (English) | 3.473 | 1.889 | 62 |
| Python binary search (limit 256, EOS) | 2.583 | 0.404 | 11 |
| Padded prompt + Python binary search | 4.896 | 3.563 | 12 |

The short prompts are from [`scripts/check.py`](scripts/check.py) (`--suite`). The padded prompt was `"The following log is padding. Ignore it.\n" + " 0" * 1018 + "\nEnd of log. " + code`, where `code` is the Python binary search prompt.

### Context Capacity

With `--kv-cache-mib 4398 --prefix-cache`, the main model, vision encoder, and DFlash-2 all remain resident with **1,048,576 tokens** of KV capacity on a single 24 GiB RX 7900 XTX (~22.47 GiB total VRAM used).
