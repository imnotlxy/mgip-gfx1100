# mgip-gfx1100

[English](README.md) | 中文

**Muse Glimmer Inference Program** —— 面向 **AMD Radeon RX 7900 XTX（`gfx1100`）** 的 **Muse Glimmer 1.5 30B（INT4）** 纯 Rust 单流推理程序，支持自适应 **DFlash-2** 推测解码以及原生图像/视频视觉输入。

宿主调度（直接通过 ROCr/HSA 提交 AQL）与 `#![no_std]` `amdgcn` GPU 算子均使用 Rust 编写，无 HIP 或 C++ 封装。

## 用法

### 环境与构建

- AMD `gfx1100` 显卡、ROCr/HSA 运行时、`ld.lld`（可通过 `ROCM_LLVM_BIN` 指定目录）以及 `/dev/kfd` 访问权限。
- 宿主程序使用默认 Rust 工具链，GPU 算子需要带 `rust-src` 的 nightly 工具链（可通过 `MGIP_GFX1100_GPU_TOOLCHAIN` 指定）：

```sh
rustup toolchain install nightly --profile minimal --component rust-src
cargo build --release --locked
```

### 命令行

通过 `--model <PATH>` 指定主模型目录，可选传入 `--draft <PATH>` 启用 DFlash-2 推测解码。`--video` 需要本机安装 `ffmpeg`。

```sh
# 单次推理
./target/release/mgip-gfx1100 --model /path/to/model --draft /path/to/draft --prompt 'Write a Python function for binary search.' --max-output-tokens 96
./target/release/mgip-gfx1100 --model /path/to/model --image screenshot.png --prompt '读出右下角的数字。'
./target/release/mgip-gfx1100 --model /path/to/model --video clip.mp4 --prompt '视频中有什么？'

# 启动 Responses API 服务
./target/release/mgip-gfx1100 --model /path/to/model --draft /path/to/draft --listen 127.0.0.1:8080 --kv-cache-mib 1280 --prefix-cache
```

| 参数 | 默认值 | 说明 |
|---|---|---|
| `--model <PATH>` | *（必填）* | 主模型权重目录 |
| `--draft <PATH>` | *（不启用）* | DFlash-2 草稿模型目录（传入后启用推测解码） |
| `--force-draft` | `false` | 固定每轮推测 16 个位置，不触发自适应回退（需配合 `--draft`） |
| `--kv-cache-mib <N>` | `1280` | KV 缓存及前缀快照的显存预算（MiB） |
| `--prefix-cache` | `false` | 缓存纯文本提示前缀的滑窗状态 |
| `--listen <ADDR>` | `127.0.0.1:8080` | 监听地址（设置 `MGIP_GFX1100_API_KEY` 启用 Bearer 鉴权） |
| `--prompt <TEXT>` | — | 单次生成后退出（可配合 `--image`、`--video`） |

启用 DFlash-2 时的最低 `--kv-cache-mib`：

| 模式 | 32K | 128K | 256K | 512K | 1M |
|---|---:|---:|---:|---:|---:|
| 默认 | 249 | 639 | 1159 | 2199 | 4279 |
| `--prefix-cache` | 368 | 758 | 1278 | 2318 | 4398 |

### Responses API

支持 `/v1/responses` 子集（文本、`input_image`、`input_video`、SSE `stream`、`store`、`previous_response_id`、函数调用），以及 `GET /health`、`GET /v1/models`、`GET /metrics`。

```sh
curl -N http://127.0.0.1:8080/v1/responses \
  -H 'Content-Type: application/json' \
  -d '{"model":"Muse-Glimmer-1.5-30B-INT4","input":"写一段 Rust 二分查找。","max_output_tokens":256,"stream":true}'
```

### 测试

```sh
cargo test --release -- --include-ignored
python3 scripts/check.py http://127.0.0.1:8080 --prefix-cache --suite
```

## 性能实测

测试环境：**AMD Radeon RX 7900 XTX（`gfx1100`）**，Ubuntu 26.10，`--release`，`--kv-cache-mib 1280`，贪心解码（`temperature = 0`）。

解码速度按 `（实际输出 token 数 − 1）/ 首 token 后的解码秒数` 计算。三种解码模式在全部用例下的输出文本逐字节一致。

### 解码模式对照（token/s）

| 用例 | 输出 token | 基础解码 | `--force-draft` | 自适应（`--draft`） |
|---|---:|---:|---:|---:|
| Python 二分查找 | 96 | 51.02 | 354.84 | **353.90** |
| 介绍北京 | 96 | 51.06 | 49.93 | **51.01** |
| Rust 线程池 | 256 | 50.82 | 187.51 | **187.09** |
| 中文阅读短文 | 192 | 50.77 | 44.63 | **50.30** |
| 英文阅读短文 | 192 | 50.82 | 75.65 | **77.93** |
| 2079-token 提示后写 Python | 96 | 49.17 | 274.84 | **273.60** |

### 自适应 DFlash-2 明细（冷缓存）

| 用例 | 输出 token | 推测轮数 | 基础解码步数 | 解码（token/s） | 端到端 |
|---|---:|---:|---:|---:|---:|
| Python 二分查找（上限 96） | 96 | 9 | 0 | 351.42 | 0.359 s |
| Python 二分查找（上限 256，生成到结束） | 141 | 12 | 0 | 385.76 | 0.452 s |
| Rust 线程池 | 256 | 45 | 0 | 187.22 | 1.477 s |
| 英文阅读短文 | 192 | 83 | 1 | 77.99 | 2.538 s |
| 中文阅读短文 | 192 | 4 | 187 | 50.33 | 3.847 s |
| 介绍北京 | 96 | 4 | 89 | 50.93 | 1.955 s |

### 上下文容量

使用 `--kv-cache-mib 4398 --prefix-cache` 时，主模型、视觉编码器与 DFlash-2 同时常驻显存，单张 24 GiB RX 7900 XTX 可分配 **1,048,576 token** KV 缓存容量（总显存占用约 22.47 GiB）。
