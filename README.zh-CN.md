# mgip-gfx1100

[English](README.md) | 中文

**Muse Glimmer Inference Program** —— 面向 **AMD Radeon RX 7900 XTX（`gfx1100`）** 的 **Muse Glimmer 1.5 30B（INT4）** 纯 Rust 单流推理程序，支持固定宽度 **DFlash-2** 推测解码以及原生图像/视频视觉输入。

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
| `--model <PATH>` | **（必填）** | 主模型权重目录 |
| `--draft <PATH>` | **（不启用）** | 指定草稿模型目录，全程启用 DFlash-2。每轮验证 16 个位置，剩余输出预算不足时按预算缩短。不传则仅使用主模型。 |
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

测试环境：**AMD Radeon RX 7900 XTX（`gfx1100`）**，Ubuntu 26.10，Release 构建，`--kv-cache-mib 1280`，关闭前缀缓存。两种模式均使用 INT4 主模型和贪心解码（`temperature = 0`）。传入 `--draft` 后使用官方 INT4 DFlash-2 草稿模型，固定宽度为 16。

本地服务预热后，串行发送非流式请求，每个用例在每种模式下各测 3 次，取中位数。解码速度按 `（实际输出 token 数 − 1）/ 首 token 后的解码秒数` 计算，不含预填充和首 token。加速比为推测解码速度除以基础解码速度，低于 1× 表示开启推测解码后更慢。

### 解码模式对照（token/s）

| 用例 | 输入 token | 输出 token | 基础解码 | DFlash-2（`--draft`） | 加速比 |
|---|---:|---:|---:|---:|---:|
| Python 二分查找（上限 96） | 29 | 96 | 56.49 | 370.31 | 6.56× |
| Python 二分查找（上限 256，生成至 EOS） | 29 | 141 | 55.88 | 407.59 | 7.29× |
| Rust 线程池 | 36 | 256 | 56.01 | 195.77 | 3.50× |
| 介绍北京 | 27 | 96 | 56.46 | 51.97 | 0.92× |
| 中文阅读短文 | 30 | 192 | 56.24 | 46.68 | 0.83× |
| 英文阅读短文 | 31 | 192 | 56.28 | 79.06 | 1.40× |
| 长提示后写 Python 二分查找 | 2,079 | 96 | 53.43 | 216.11 | 4.04× |

### 端到端耗时

从发出 HTTP 请求计时到收到完整响应，包含预填充，不含模型加载。输入 2,079 个 token 时，解码加速比为 4.04×，但端到端加速比仅为 1.35×。

| 用例 | 基础解码（秒） | DFlash-2（秒） | 推测轮数 |
|---|---:|---:|---:|
| Python 二分查找（上限 96） | 1.771 | 0.347 | 9 |
| Python 二分查找（上限 256，生成至 EOS） | 2.595 | 0.434 | 12 |
| Rust 线程池 | 4.664 | 1.415 | 45 |
| 介绍北京 | 1.772 | 1.918 | 64 |
| 中文阅读短文 | 3.485 | 4.182 | 141 |
| 英文阅读短文 | 3.484 | 2.507 | 83 |
| 长提示后写 Python 二分查找 | 4.892 | 3.615 | 14 |

每个用例的 6 次响应均输出相同文本。短提示词来自 [`scripts/check.py`](scripts/check.py) 的 `--suite` 用例。长提示词为 `"The following log is padding. Ignore it.\n" + " 0" * 1018 + "\nEnd of log. " + code`，其中 `code` 为 Python 二分查找提示词。

### 上下文容量

使用 `--kv-cache-mib 4398 --prefix-cache` 时，主模型、视觉编码器与 DFlash-2 同时常驻显存，单张 24 GiB RX 7900 XTX 可分配 **1,048,576 token** KV 缓存容量（总显存占用约 22.47 GiB）。
