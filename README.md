# mgip-gfx1100

English | [中文](README.zh-CN.md)

**Muse Glimmer Inference Program** — a pure-Rust single-stream inference program for **Muse Glimmer 1.5 30B (INT4)** on **AMD Radeon RX 7900 XTX (`gfx1100`)**, with adaptive **DFlash-2** speculative decoding and native image/video vision support.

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
| `--model <PATH>` | *(required)* | Main model directory |
| `--draft <PATH>` | *(disabled)* | DFlash-2 draft model directory (enables speculative decoding) |
| `--force-draft` | `false` | Always propose 16 tokens without adaptive fallback (requires `--draft`) |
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

Supports a subset of `/v1/responses` (text, `input_image`, `input_video`, SSE `stream`, `store`, `previous_response_id`, function tools), plus `GET /health`, `GET /v1/models`, and `GET /metrics`.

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

Measured on **AMD Radeon RX 7900 XTX (`gfx1100`)**, Ubuntu 26.10, `--release`, `--kv-cache-mib 1280`, greedy decoding (`temperature = 0`).

Decode throughput is `(output_tokens - 1) / decode_seconds` (excluding first token). All three decode modes produce byte-identical outputs across all prompts.

### Decode Mode Comparison (tok/s)

| Prompt | Output | Target-only | `--force-draft` | Adaptive (`--draft`) |
|---|---:|---:|---:|---:|
| Python binary search | 96 | 51.02 | 354.84 | **353.90** |
| Introduce Beijing (Chinese) | 96 | 51.06 | 49.93 | **51.01** |
| Rust thread pool | 256 | 50.82 | 187.51 | **187.09** |
| Short essay on reading (Chinese) | 192 | 50.77 | 44.63 | **50.30** |
| Short essay on reading (English) | 192 | 50.82 | 75.65 | **77.93** |
| 2079-token prompt + Python | 96 | 49.17 | 274.84 | **273.60** |

### Adaptive DFlash-2 Breakdown (Cold Cache)

| Prompt | Output | Draft Rounds | Target-Only Steps | Decode (tok/s) | End-to-End |
|---|---:|---:|---:|---:|---:|
| Python binary search (`max = 96`) | 96 | 9 | 0 | 351.42 | 0.359 s |
| Python binary search (`max = 256`, EOS) | 141 | 12 | 0 | 385.76 | 0.452 s |
| Rust thread pool | 256 | 45 | 0 | 187.22 | 1.477 s |
| Short essay on reading (English) | 192 | 83 | 1 | 77.99 | 2.538 s |
| Short essay on reading (Chinese) | 192 | 4 | 187 | 50.33 | 3.847 s |
| Introduce Beijing (Chinese) | 96 | 4 | 89 | 50.93 | 1.955 s |

### Context Capacity

With `--kv-cache-mib 4398 --prefix-cache`, the main model, vision encoder, and DFlash-2 all remain resident with **1,048,576 tokens** of KV capacity on a single 24 GiB RX 7900 XTX (~22.47 GiB total VRAM used).
