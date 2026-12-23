# mgip-gfx1100

English | [中文](README.zh-CN.md)

**Muse Glimmer Inference Program** — a pure-Rust single-stream inference program for **Muse Glimmer 1.5 30B (INT4)** on **AMD Radeon RX 7900 XTX (`gfx1100`)**, with fixed-width **DFlash-2** speculative decoding and native image/video vision support.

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
| `--draft <PATH>` | **(disabled)** | Enable DFlash-2 for the whole request. Verify up to 16 positions per round, limited by the remaining output budget. Omit for target-only decoding. |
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

**AMD Radeon RX 7900 XTX (`gfx1100`)**, Ubuntu 26.10, release build, `--kv-cache-mib 1280`, no prefix cache. Both modes use the INT4 target and greedy decoding (`temperature = 0`). `--draft` adds the official INT4 DFlash-2 assistant with a fixed 16-position block.

Each value is the median of three sequential, non-streaming requests to a warmed-up local server. Decode throughput is `(output_tokens - 1) / decode_seconds`, excluding prefill and the first token. Speedup compares DFlash-2 with target-only decoding; below 1× means speculation was slower.

### Decode Mode Comparison (tok/s)

| Prompt | Input tokens | Output tokens | Target-only | DFlash-2 (`--draft`) | Speedup |
|---|---:|---:|---:|---:|---:|
| Python binary search (limit 96) | 29 | 96 | 56.49 | 370.31 | 6.56× |
| Python binary search (limit 256, EOS) | 29 | 141 | 55.88 | 407.59 | 7.29× |
| Rust thread pool | 36 | 256 | 56.01 | 195.77 | 3.50× |
| Introduce Beijing (Chinese) | 27 | 96 | 56.46 | 51.97 | 0.92× |
| Short essay on reading (Chinese) | 30 | 192 | 56.24 | 46.68 | 0.83× |
| Short essay on reading (English) | 31 | 192 | 56.28 | 79.06 | 1.40× |
| Padded prompt + Python binary search | 2,079 | 96 | 53.43 | 216.11 | 4.04× |

### End-to-End Latency

Times include prefill and the full HTTP response, but not model loading. The 2,079-token prompt saw a 4.04× decode speedup but only a 1.35× end-to-end speedup.

| Prompt | Target-only (s) | DFlash-2 (s) | Draft rounds |
|---|---:|---:|---:|
| Python binary search (limit 96) | 1.771 | 0.347 | 9 |
| Python binary search (limit 256, EOS) | 2.595 | 0.434 | 12 |
| Rust thread pool | 4.664 | 1.415 | 45 |
| Introduce Beijing (Chinese) | 1.772 | 1.918 | 64 |
| Short essay on reading (Chinese) | 3.485 | 4.182 | 141 |
| Short essay on reading (English) | 3.484 | 2.507 | 83 |
| Padded prompt + Python binary search | 4.892 | 3.615 | 14 |

For each case, all six responses had identical output text. The short prompts are from [`scripts/check.py`](scripts/check.py) (`--suite`). The padded prompt was `"The following log is padding. Ignore it.\n" + " 0" * 1018 + "\nEnd of log. " + code`, where `code` is the Python binary search prompt.

### Context Capacity

With `--kv-cache-mib 4398 --prefix-cache`, the main model, vision encoder, and DFlash-2 all remain resident with **1,048,576 tokens** of KV capacity on a single 24 GiB RX 7900 XTX (~22.47 GiB total VRAM used).
