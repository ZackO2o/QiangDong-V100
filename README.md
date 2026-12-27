<div align="center">

<img src="assets/hero-banner.png" alt="QiangDong-V100 Banner" width="100%"/>

<br/>

# ⚡ QiangDong-V100 `v1.0.0`

**Volta Never Dies. Pure-Rust + Native `sm_70` CUDA Inference Engine Built From Scratch for Dual Tesla V100-32GB.**

*1,048,576 Context · 195.8 tok/s Concurrent · 100.0% Hot MoE in VRAM · Full-HD Vision OCR · 662 / 662 Zero-Spill SASS · Zero External Rust Crates*

<p>
  <a href="https://github.com/ZackO2o/QiangDong-V100/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-F5B700?style=for-the-badge&logo=github" alt="Release v1.0.0"/></a>
  <img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20(662%2F662%200--Spill)-00E5FF?style=for-the-badge&logo=nvidia&logoColor=000" alt="Volta sm_70"/>
  <img src="https://img.shields.io/badge/Rust-Zero%20External%20Crates-F97316?style=for-the-badge&logo=rust&logoColor=fff" alt="Pure Rust"/>
  <img src="https://img.shields.io/badge/Context-1%2C048%2C576%20(1M)-10B981?style=for-the-badge" alt="1M Context"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-A855F7?style=for-the-badge" alt="MIT + NO CLAUDE License"/></a>
</p>

<p>
  <b>🌐 Language:</b>
  &nbsp; <b>English</b> &nbsp;|&nbsp;
  <a href="README_ZH.md">简体中文</a> &nbsp;|&nbsp;
  <a href="README_JA.md">日本語</a>
</p>

</div>

---

> **Everyone told you 2017 Tesla V100 PCIe cards with `P2P = 0` and no BF16/FP8 Tensor Cores belong in a museum.**
>
> **We disagreed — and wrote an inference engine from bare metal.**
>
> **QiangDong-V100 `v1.0.0`** turns **two affordable Tesla V100 PCIe 32GB GPUs** on an old Dual-Socket X99 workstation into a **1M-context, Full-HD multimodal, 195.8 tok/s speculative production inference powerhouse** — with **100.0% of all 512 MoE experts hot in HBM2**, **zero external Rust crates**, and **662 out of 662 Volta `sm_70` kernels verified at `0 bytes stack / 0 bytes register spill`**.

---

## 🔥 At-a-Glance Highlights (`v1.0.0` Verified on Real Dual-V100 Silicon)

| Headline Metric | Verified Result (`2× V100 PCIe 32GB`) | Engineering Mechanism |
| :--- | :--- | :--- |
| **Peak Multi-User Throughput (C4)** | **`195.8 tok/s`** (`51.8 tok/s/user`, `92.9%` accept) | `DFly2.1` + Closed-Form Dinkelbach + Hetero-`S` Packing |
| **Single-Stream Code Decode (C1)** | **`119.3 – 131.3 tok/s`** (`113.4 tok/s` @ `T=0.6`, `TVD=0`) | Direct-`Q8_1` `DFly2.1` + 6-Gram Boost + Lossless Verify |
| **Peak Cold Prefill / Warm Prefix Reuse** | **`1,142.4 tok/s`** · **`108.3 ms` (`200.0×`)** / **`413.2 ms` (`307.8×`)** | Layer-Major `2048` HMMA + 4-Slot Longest-Prefix KV Cache |
| **Maximum Native Context Window** | **`1,048,576` tokens (1M)** (`128K Dual-NIAH PASS` @ `28.7 tok/s`) | `34 B/tok` Pooled Indexer + `8.45 GB` Host-RAM Paged `Q8_0` KV |
| **MoE VRAM Residency (Even at 1M!)** | **`100.0% Hot` (`20,992 / 20,992` experts, `SOA=41L`)** | Zero PCIe expert swap in BOTH `4×32K` and `1×1M` modes |
| **Full-HD Multimodal Vision OCR** | **`1920×1080` (`2,138` tok) — `100%` Verbatim OCR + 3D Pos** | `SigLIP2` `O(1)` 6 MiB Flash-MHA + Exact Interleaved `IM-RoPE` |
| **Volta `sm_70` Kernel Craft** | **`662 / 662` Kernels `0 B Stack / 0 B Spill`** | Clean-room CUDA 12.4 + Pure Rust (`0` warnings, `19/19` tests) |
| **API Compatibility** | **OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`** | Live SSE, Native Tool Calls, Vision Base64/URL, Thinking Guard |

---

## 📊 Real-Silicon Benchmark Dashboard

<div align="center">
  <img src="assets/benchmarks.png" alt="QiangDong-V100 Real Silicon Benchmarks" width="100%"/>
</div>

### 1. Single-Stream (C1) & Multi-User Concurrency (C2 / C4) — `4×32K (128K)` Production Mode

> Measured end-to-end over live HTTP SSE on `Hy4.1-flash-Unbound-v1.0-IQ2_M` (42L: 12 DSA + 30 SWA-512, 512E Top-16 LatentMoE, `DFly2.1` 5L drafter, `SigLIP2` 27L vision, 4L RAM-Engram).

| Workload | Concurrency | Prompt / Gen | TTFT | Pure Decode / Aggregate TPS | Per-User TPS | `DFly2.1` Accept | Notes |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **Code Gen (`T=0.0`, Peak / 512 tok)** | `C1` | `48 / 512` | `185.0 ms` | **`119.3 – 131.3 tok/s`** | `119.3 – 131.3` | `66.8%` | Python RB-Tree, lossless |
| **Code Gen (`T=0.6`, `TVD=0`)** | `C1` | `48 / 512` | `18.4 ms`* | **`113.4 tok/s`** | `113.4` | `63.3%` | Mathematically exact sampling |
| **High-Think Math (`Collatz 60`)** | `C1` | `39 / 773` | `155.3 ms` | **`107.7 tok/s`** | `107.7` | `60.6%` | Exact `19` / `111 & 9232` |
| **High-Think Complex SVG (`Pelican`)** | `C1` | `~40 / 5400` | — | **`103.5 tok/s`** (E2E) | `103.5` | — | `finish=stop`, `8,117 B` valid XML |
| **8K Long-Context Decode (Top-2048)** | `C1` | `8,268 / 256` | `9.85 s` | **`84.6 – 91.5 tok/s`** | `91.5` | `74.7%` | Sparse DSA Top-2048 |
| **16K Long-Context Decode (Top-2048)** | `C1` | `16,496 / 256` | `21.71 s` | **`77.8 – 78.6 tok/s`** | `78.6` | `69.7%` | **`+37.7%`** vs dense (`57.1 tok/s`) |
| **SigLIP2 Vision (`256×256` / `512×512`)** | `C1` | `117 / 317` | `266 / 438 ms` | **`77.6 / 74.3 tok/s`** | `77.6 / 74.3` | `49.2 / 51.1%` | Live Base64 PNG/JPEG |
| **CN / EN Prose (`T=0.0` / `T=0.6`)** | `C1` | `46 / 512` | `147.0 ms` | **`57.8 / 51.1 tok/s`** | `57.8 / 51.1` | `21.7 / 14.9%` | EN Prose `56.5 tok/s` |
| **C2 Code Concurrent (`T=0.0`)** | `C2` | `2 × 256` | `274.1 ms` | **`147.6 tok/s`** | **`84.2 tok/s`** | `70.1%` | Wall `3.47 s` |
| **C4 Code Concurrent (`T=0.0`)** | `C4` | `4 × 256` | **`166.9 ms`** | **`195.8 tok/s`** | **`51.8 tok/s`** | **`92.9%`** | Wall `5.23 s`, peak scaling |
| **C4 Heterogeneous Mixed (4 Tasks)** | `C4` | `1,152 tok` | `359.7 ms` | **`153.1 tok/s`** | **`46.4 tok/s`** | `72.1%` | Code + CN + EN + Think Math |
| **C4 CN Prose Concurrent (`T=0.6`)** | `C4` | `4 × 256` | `372.7 ms` | **`139.4 tok/s`** | **`38.1 tok/s`** | `46.1%` | Wall `7.35 s`, stochastic `TVD=0` |

*\*Warm prefix cache hit following the identical `T=0.0` prompt.*

### 2. Cold Prefill Scaling, Warm Prefix Reuse, 1M Context & Full-HD Vision

| Mode / Test Case | Context / Resolution | Cold TTFT / Latency | Throughput / Speedup | Verification Result |
| :--- | :---: | ---: | ---: | :--- |
| **HBM2 Prefill (`525` → `2,086` tok)** | `4×32K` Mode | `504.9 ms` → `1.83 s` | **`1,039.7` → `1,142.4 tok/s`** | Peak Layer-Major `2048` HMMA |
| **HBM2 Prefill (`4K` / `8K` / `16K` / `28.4K`)** | `4×32K` Mode | `4.28s` / `9.69s` / `21.67s` / `41.05s` | **`968.8` / `851.7` / `760.6` / `691.6 tok/s`** | Sustained long-doc prefill |
| **16.5K Multi-Turn Warm Prefix Reuse** | `4×32K` Mode | **`108.3 ms`** (vs `21.66 s`) | **`200.0×` Faster** | Zero-replay exact KV hit |
| **1M Mode Boot & Residency (`--ctx 1048576`)** | `1×1,048,576` | **`20.03 s`** boot | **`100.0% Hot MoE`** (`5.75 GiB` free VRAM) | GPU0 `29.85` / GPU1 `27.86 GiB` + `8.45 GB` RAM |
| **1M Mode 64K Dual-NIAH + Warm Reuse** | `62,351 tok` | `127.18 s` → **`413.2 ms`** | **`490.2 tok/s`** pp · `30.4 tok/s` dec · **`307.8×`** | 100% exact recall (`SOLARIS-VORTEX-6149` & `HELIOS-CIPHER-8275`) |
| **1M Mode 128K Dual-NIAH + Decode** | `124,609 tok` | `357.59 s` | **`348.5 tok/s`** pp · **`28.7 tok/s`** dec | 100% exact recall (`QUANTUM-FALCON-9047` & `COSMOS-QUARTZ-2618`) |
| **High-Res Multi-Line Table OCR + 4-Corner** | `1280×960` (`1,294 tok`) | **`4.47 s`** | `EXACT_OCR = True` | 4/4 lines verbatim + 4/4 corners exact |
| **Full-HD Document OCR + 4-Corner** | `1920×1080` (`2,138 tok`) | **`9.59 s`** | `EXACT_OCR = True` | 4/4 lines (`\|`, decimals, `%`) + 4/4 corners exact |

> **Dual-Architecture Bonus**: QiangDong-V100 also natively executes **`qwen4exp`** (`Swift-1.5-Qwen3.8-Flash-Next-IQ3_S`, 48L GDN+QSA, 512K YaRN + Qwen3-VL Vision) at up to **`2,524.8 tok/s` cold prefill (`pp4096`)**, **`14,565 tok/s` 8U shared-prefix prefill**, **`149.3 tok/s` C1**, and **`366.8 tok/s` 8U concurrent steady-state**!

---

## 🖥️ Verified Hardware Configuration & Roofline

QiangDong-V100 is engineered specifically for **commodity Dual-V100 PCIe servers without NVLink (`P2P = 0`)**:

| Component | Exact Reference Hardware | Measured Real-Silicon Roofline |
| :--- | :--- | :--- |
| **GPUs** | `2× NVIDIA Tesla V100 PCIe 32GB HBM2` (`sm_70`, 80 SMs each) | **`63.46 GiB`** usable HBM2 · **`1,515 – 1,583 GB/s`** STREAM copy · **`198.1 TFLOPS`** FP16→FP32 WMMA |
| **GPU Topology** | Cross-QPI `SYS` (`GPU 0 → NUMA 0`, `GPU 1 → NUMA 1`, **`P2P = 0`**) | PCIe Gen3 ×16 **`21.18 / 22.13 GB/s`** agg H2D/D2H · Pinned Mailbox **`15.16 µs/hop`** (`2.55×` faster than `cudaMemcpyPeer`) |
| **CPU** | Dual-Socket Intel Xeon E5 Haswell-EP (X99, `24–32` cores / `48` threads, AVX2+FMA3) | Socket-0 engine pinning + parallel AVX2/FMA3 Engram & `O(N)` LUT host gather |
| **Host Memory** | **`256 GB` Dual-NUMA DDR3-1333 ECC RAM** (`128 GB` per socket) | Hosts 4L `RAM-IQ4_NL` Engram (`0.00 ms` stall) + **`8.45 GB`** (`3.3%`) for full **1M** Paged `Q8_0` DSA KV |
| **Software Stack** | Ubuntu Linux · CUDA 12.4 (`nvcc sm_70`) · GCC 13 · Rust Stable | **Zero external Cargo crates** · `RUSTFLAGS='-D warnings'` 0 warnings · **`662/662` 0-spill SASS** |

---

## 🏗️ System Architecture

<div align="center">
  <img src="assets/architecture.png" alt="QiangDong-V100 Dual-GPU Asymmetric Architecture" width="100%"/>
</div>

### Why Dual V100 PCIe (`P2P = 0`) Runs Like a Modern Data-Center Cluster

1. **Asymmetric `TP=2` MLA + `EP=2` `100.0%` Hot LatentMoE (`SOA=41L`)**:
   - All **20,992 / 20,992** experts (`GPU 0: 10,250`, `GPU 1: 10,742`) remain permanently resident in HBM2 in Structure-of-Arrays (`IQ2_S_SOA` / `IQ3_S_SOA`) layout — **zero PCIe expert swapping** even in full **1,048,576-token** mode!
   - LPT-sorted Direct-Grid scheduling places heavy multi-token experts ahead of single-token experts on Volta's GigaThread scheduler with zero atomic cursor contention.
2. **`3.55×` `Q8_1` Cross-QPI DMA Relay**:
   - Because `P2P = 0` across Dual-Socket QPI, QiangDong quantizes cross-GPU activations to `Q8_1` (`3.55×` smaller than FP32) and transfers them through dual-slot pinned host mailboxes overlapped with Tensor Core execution (`15.16 µs/hop` vs `38.67 µs` `cudaMemcpyPeer`). GPU 1 consumes `Q8_1` directly without re-quantizing.
3. **`34 B/tok` Pooled `Q8_0` DSA Indexer + 1M Auto-Tiered Host-RAM KV**:
   - Compressing every 4 consecutive indexer keys into a single `136 B` `Q8_0` pooled vector (`34 B/tok`) fits ALL 12 DSA layers for **1,048,576 tokens into just `427.8 MiB` on GPU 0**.
   - When total context exceeds `131,072`, DSA KV automatically tiers to **`8.45 GB`** of pinned Host RAM while an **`O(N)` zero-sort thread-local LUT** gathers only the Top-2048 selected pages per step — keeping `100%` of VRAM free for Hot MoE and boosting 64K prefill from `245.6` to **`490.2 tok/s`**.
4. **`O(1)` 6 MiB Volta Flash-MHA Vision + Exact Interleaved 3D `IM-RoPE`**:
   - Replaces `O(N²)` 112 MiB ViT attention scratch with a `6 MiB` tiled Volta Tensor Core Flash-MHA (`BH=4, BQ=256, BK=512`), supporting up to **`2048×2048`** (`4,160` visual tokens) with Catmull-Rom bicubic resizing and Hy4.1's exact interleaved 3D `IM-RoPE` (`pair_idx < 30 ? (pair_idx % 3) : 0`, sections `[12, 10, 10]`).

---

## ⚙️ End-to-End Runtime Execution Logic

<div align="center">
  <img src="assets/runtime-flow.png" alt="QiangDong-V100 Runtime Execution Logic" width="100%"/>
</div>

Every request executes through a deterministic **6-stage zero-CPU-sync pipeline**:

1. **Multimodal & Dual-API Ingress (`01`)**: Accepts OpenAI (`/v1/chat/completions`) and Anthropic (`/v1/messages`) requests with native tool schemas, thinking controls, and Base64/URL images. Images run through Catmull-Rom bicubic resize → `SigLIP2` `O(1)` Flash-MHA → exact interleaved 3D `IM-RoPE`.
2. **4-Slot Prefix KV Match (`02`)**: Hashes incoming tokens against all 4 active continuous-batching slots. Multi-turn conversations and shared system prompts hit the warm KV cache (`16.5K` in **`108.3 ms`**, `64K` in **`413.2 ms`**) and only prefill the unseen suffix.
3. **Interleaved Layer-Major Sparse Prefill (`03`)**: Processes unseen tokens in `2048`-token chunks using Volta `HMMA.884` Tensor Cores, 2-stage overlapped `RAM-IQ4_NL` Engram prefetch (`0.00 ms` stall), and the `34 B/tok` Pooled Indexer (auto-tiering KV to Host RAM above `128K`).
4. **Adaptive Draft Proposal (`04`)**: For active users (`C1–C4`), Direct-`Q8_1` `DFly2.1` (5L) + `Q4_0_SOA` Draft LM generates candidate tokens in `2.46–2.75 ms`, guided by Closed-Form Dinkelbach + Online PAV acceptance calibration and a `< 1 µs` 6-gram copy-jump booster.
5. **Dual-GPU Target Verification (`05`)**: Verifies `1 + K` tokens per user in a single Dual-GPU forward pass — using zero-overhead CUDA Graph replay at `<= 2048` ctx and constant-cost `O(2048)` Sparse Top-2048 MLA at `> 2048 .. 1M` ctx (`+37.7%` faster at 16K).
6. **Mathematically Lossless `TVD=0` Verify & SSE Stream (`06`)**: Executes exact speculative rejection sampling (`TVD = 0` for both `T=0` and `T>0`), enforces Graceful Thinking Budget Forcing (`</think>` sentinel so complex reasoning never truncates mid-thought), commits accepted KV pages, and streams OpenAI/Anthropic SSE deltas immediately.

---

## 🚀 Quick Start (Build & Deploy)

### 1. Clone & Build on Dual-V100 Linux

```bash
git clone https://github.com/ZackO2o/QiangDong-V100.git
cd QiangDong-V100

# Optional: Tune X99 Dual-Xeon + PCIe 4096B MaxReadReq + GPU persistence
sudo bash scripts/hw_tune_x99.sh

# One-command build: 662/662 0-Spill sm_70 SASS audit + zero-warning Rust + 19/19 tests
RUSTFLAGS='-D warnings' bash scripts/build_v100.sh
```

### 2. Launch Modes (`Hy4.1-flash-Unbound-v1.0-IQ2_M`)

```bash
# Mode A (Recommended Production): 4-User Concurrent x 32K = 128K HBM2 + Full-HD Vision
# Boot: ~13.9s | 100.0% Hot MoE | Peak 195.8 tok/s C4 / 131.3 tok/s C1 / 1,142.4 tok/s Prefill
./target/release/qiangdong serve \
  /data/models/hy41-unbound-iq2m/Hy4.1-flash-Unbound-v1.0-IQ2_M-00001-of-00002.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 4 --ctx 131072

# Mode B (1M Mega-Context): 1,048,576-Token Auto-Tiered Host-RAM DSA KV + 100.0% Hot MoE
# Boot: ~20.0s | GPU0 29.85 GiB / GPU1 27.86 GiB + 8.45 GB Host RAM | 128K Dual-NIAH PASS @ 28.7 tok/s
./target/release/qiangdong serve \
  /data/models/hy41-unbound-iq2m/Hy4.1-flash-Unbound-v1.0-IQ2_M-00001-of-00002.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 1 --ctx 1048576
```

*(Sidecar files in the same model folder — `DFly2.1` drafter, `engram-IQ4_NL`, and `mmproj` SigLIP2 — are auto-discovered at startup. See [`deploy/qiangdong.service`](deploy/qiangdong.service) for systemd production setup.)*

### 3. OpenAI & Anthropic API Examples

<details>
<summary><b>OpenAI Python SDK (Chat, Streaming, Vision & Tool Calling)</b></summary>

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")

# Streaming Chat / Code / Reasoning
stream = client.chat.completions.create(
    model="Hy4.1-flash-Unbound-v1.0-IQ2_M",
    messages=[{"role": "user", "content": "Implement a lock-free ring buffer in Rust."}],
    temperature=0.6,
    max_tokens=2048,
    stream=True,
)
for chunk in stream:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

</details>

<details>
<summary><b>Anthropic Messages API (<code>/v1/messages</code>) & Health / Metrics</b></summary>

```bash
# Health check
curl http://127.0.0.1:8080/health
# -> {"status":"ok","engine":"QiangDong-v1.0.0"}

# Anthropic /v1/messages (streaming thinking + tool_use)
curl http://127.0.0.1:8080/v1/messages \
  -H "Content-Type: application/json" \
  -H "anthropic-version: 2023-06-01" \
  -d '{
    "model": "Hy4.1-flash-Unbound-v1.0-IQ2_M",
    "max_tokens": 1024,
    "messages": [{"role": "user", "content": "Explain Volta HMMA.884 in 3 bullet points."}]
  }'
```

</details>

---

## 📁 Project Structure

```text
QiangDong-V100/
├── csrc/                      # 100% original Volta sm_70 CUDA kernels (662/662 0-spill) + AVX2 C++
│   ├── qd_kernels_hy41.cu     # Hy4.1 MLA, 34B/tok Pooled Indexer, 1M LUT Gather, SigLIP2 Flash-MHA, IM-RoPE
│   ├── qd_kernels_tp2.cu      # Cross-QPI P2P=0 Q8_1 DMA Relay & Dual-Slot Pinned Mailboxes
│   ├── qd_kernels_quant.cu    # IQ2_M/IQ3_S/Q4_0_SOA/Q6_K/Q8_0/Q8_1 Volta Warp-32 & HMMA kernels
│   ├── qd_kernels_prefill_hmma.cu # Grouped Volta HMMA.884 Tensor Core Prefill GEMM
│   ├── qd_kernels_qwen4exp.cu # Secondary qwen4exp (GDN + QSA + 512K YaRN) kernels
│   └── qd_cpu_moe.cpp         # Dual-NUMA AVX2+FMA3 Engram & Host-RAM helpers
├── crates/                    # Zero external Rust crates (std-only!)
│   ├── qd-core/               # Tensor math, quantization layouts, RFC 8259 JSON
│   ├── qd-io/                 # Zero-copy THP mmap GGUF v3 / Safetensors loader
│   ├── qd-tokenizer/          # Pure-Rust BPE (Hy4.1 & Qwen), UTF-8 streaming decoder
│   ├── qd-kernels/            # Safe FFI bindings to libqd_cuda.a
│   ├── qd-spec/               # Closed-form Dinkelbach, Online PAV, 6-Gram, TVD=0 sampler
│   ├── qd-model/              # Hy4.1 + Qwen4Exp engines, SigLIP2 vision, DFly2.1 drafter
│   └── qd-cli/                # Unified binary: probe, inspect, run, bench, serve (HTTP+SSE)
├── scripts/                   # build_v100.sh, audit_sass.sh, hw_tune_x99.sh
├── deploy/                    # Systemd production unit (qiangdong.service)
├── assets/                    # Hero banner, architecture, runtime flow & benchmark charts
├── ARCHITECTURE.md            # Deep-dive technical specification
└── LICENSE                    # MIT + NO CLAUDE License (MITNC-1.0)
```

---

## 📜 License

This project is licensed under the **MIT + NO CLAUDE License (`MITNC-1.0`)** — see [`LICENSE`](LICENSE) for the complete terms.

- Permissive MIT rights (use, copy, modify, merge, publish, distribute, sublicense, sell).
- Explicit restriction prohibiting use of the Software or its derivatives by Anthropic PBC, Claude, or Anthropic-owned AI products/training pipelines.

---

<div align="center">
  <b>Built with bare-metal Volta CUDA & Pure Rust. Zero shortcuts. Zero spills.</b><br/>
  If QiangDong-V100 gave your Tesla V100s a second life, drop a ⭐ on GitHub!
</div>
