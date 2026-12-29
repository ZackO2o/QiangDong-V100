<div align="center">

<img src="assets/hero-banner.png" alt="QiangDong-V100 Banner" width="100%"/>

<br/>

# ⚡ QiangDong-V100 `v1.0.0`

**Volta 永不为奴！百分百原创纯 Rust（零第三方 Crate）+ 原生 `sm_70` CUDA 双卡 Tesla V100 旗舰推理引擎**

*C4 JSON 387.2 / 代码 323.7 tok/s · C1 JSON 222.0 / 代码 169.0 / 散文 101.3 tok/s (全量 28.8GB PLE) · Agent 55.2 ms · 16K 2,864.7 / 64K 2,505.8 / 132K 1,999.4 tok/s Prefill · 64K 解码 60.8–62.7 tok/s · 1M 上下文 · 821 / 821 零溢出 SASS*

<p>
  <a href="https://github.com/ZackO2o/QiangDong-V100/releases/tag/v1.0.0"><img src="https://img.shields.io/badge/Release-v1.0.0-F5B700?style=for-the-badge&logo=github" alt="Release v1.0.0"/></a>
  <img src="https://img.shields.io/badge/CUDA-Volta%20sm__70%20(821%2F821%200--Spill)-00E5FF?style=for-the-badge&logo=nvidia&logoColor=000" alt="Volta sm_70"/>
  <img src="https://img.shields.io/badge/Rust-零外部依赖%20Zero%20Crates-F97316?style=for-the-badge&logo=rust&logoColor=fff" alt="Pure Rust"/>
  <img src="https://img.shields.io/badge/Context-512K%20%2F%201M%20原生-10B981?style=for-the-badge" alt="512K / 1M Context"/>
  <a href="LICENSE"><img src="https://img.shields.io/badge/License-MITNC--1.0-A855F7?style=for-the-badge" alt="MIT + NO CLAUDE License"/></a>
</p>

<p>
  <b>🌐 语言切换：</b>
  &nbsp; <a href="README.md">English</a> &nbsp;|&nbsp;
  <b>简体中文</b> &nbsp;|&nbsp;
  <a href="README_JA.md">日本語</a>
</p>

</div>

---

> **人人都说：2017 年的 Tesla V100 PCIe 没 NVLink（`P2P = 0`）、没 BF16/FP8 Tensor Core，早就该进博物馆了。**
>
> **我们偏不信邪——直接从零行手搓了一整套裸金属推理引擎！**
>
> **QiangDong-V100 `v1.0.0`** 把一台老旧双路 X99 主板上的 **两张高性价比 Tesla V100 PCIe 32GB**，直接压榨成了极简轻量化、原生支持 **`Swift-1.5-Qwen3.8-Flash-Next` + `Hy4.1` 双架构** 的生产级 AI 算力怪兽：四路并发飙至 **JSON `387.2 tok/s`（人均 `96.8`）/ 代码 `323.7 tok/s`（人均 `80.9`）**、单路（全量 28.8 GB Layer-1 PLE 记忆激活）**JSON `222.0` / 代码 `169.0` / 散文 `101.3 tok/s`**、Agent 3K 热前缀首字 **`55.2 ms`**、原生 48 张量 QSA 块稀疏 Top-512 将 **`16K` / `24.9K` / `64K` / `132K` 冷 Prefill 推至 `2,864.7` / `2,797.7` / `2,505.8` / `1,999.4 tok/s`（132K 暴涨 `+45.6%`）**，**64K 长文解码达 `60.8–62.7 tok/s`**，支持 **1,048,576（1M）超长上下文** 与 **1920×1080 全高清视觉 OCR**，纯 Rust **零第三方 Crate、零死内核、零死封装、零警告**，**`821 / 821` 个全活用 Volta `sm_70` 内核全部通过 `0 bytes stack / 0 bytes register spill` 严格 SASS 审计！**

---

## 🔥 一眼看懂核心成绩（双卡 V100 实机 100% 实测）

| 核心维度 | 双卡 V100 实测数据 (`2× V100 PCIe 32GB`) | 核心自研黑科技 |
| :--- | :--- | :--- |
| **Qwen3.8-Flash 四路并发 (C4)** | **JSON `387.2`**（人均 **`96.8`**）· **代码 `323.7`**（人均 **`80.9`**）· **散文 `223.4 tok/s`** | 4-Token 共享专家去重 + 128-bit MT-BF16 GEMV + 12 节点 `TreeWY` |
| **Qwen3.8-Flash 单路无损解码 (`PLE=1L`)** | **散文 `101.3`** · **代码 `169.0`** · **JSON `203.0 / 222.0 tok/s`**（`TVD=0`） | 全量 28.8 GB mmap Layer-1 PLE (`MADV_HUGEPAGE`) + 向量化 BF16 + `TreeWY` |
| **Qwen3.8-Flash 64K 稀疏解码与视觉** | **`64K` 解码 `60.8–62.7 tok/s`** · **视觉 `150.9 tok/s`** · **16K/64K/132K NIAH 100%** | 原生 48 张量 QSA 块稀疏 Top-512（`34 B/tok`, `102 MiB/卡`）+ Qwen3-VL |
| **零 PCIe 显存 L1 前缀缓存** | **Agent `3K` 热复用 `55.2 ms`** (`34.6×`) · **`32K` 多轮 `200.2 ms`** (`66.9×`) | VRAM L1 GDN+PLE 缓存 + 零 PCIe QSA 跳过 + `2K` 2-Chunk 切分 |
| **Qwen3.8-Flash 冷 Prefill (2K → 132K)** | **`2K`: `1,907.5`** · **`16K`: `2,864.7`** · **`24.9K`: `2,797.7`** · **`64K`: `2,505.8`** · **`132K`: `1,999.4 tok/s`** | 稠密 HMMA (`<=28K`) + 零同步块稀疏 Top-512 (`>28K`, 132K `+45.6%`) |
| **Hy4.1 1M 百万上下文与 1080P OCR** | **`1,048,576` (1M) `100.0%` 全热专家** · **`1920×1080` 逐字零误差 OCR** | `34 B/tok` 池化 Indexer + `8.45 GB` 主机内存 KV + `O(1)` Flash-MHA |
| **Volta `sm_70` 内核品质与长稳** | **`821 / 821` 全零溢出 (`0 Spill`)** · **`26/26`** 单测 · **6/6 防死循环全通** | 原生 CUDA 12.4 + 纯 Rust（零外部依赖，零死 FFI，`0` 警告） |
| **生产级 API 协议兼容** | **OpenAI `/v1/chat/completions` + Anthropic `/v1/messages`** | SSE 流式、工具防死循环、`/tokenize`、视觉 Base64/URL、思考防截断 |

---

## 📊 实机全维度性能总览图

<div align="center">
  <img src="assets/benchmarks.png" alt="QiangDong-V100 双卡 V100 实机性能总览" width="100%"/>
</div>

### 1. 旗舰模型 `Swift-1.5-Qwen3.8-Flash-Next`（`qwen4exp`，512K YaRN + Qwen3-VL 视觉）

> 全部数据均在真实 HTTP SSE 服务下端到端实测（`Swift-1.5-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S`，48 层 GDN+QSA 混合架构，12 节点 `TreeWY` 投机树、4-Token 共享专家去重、零 PCIe VRAM L1 前缀缓存，`--batch 4 --ctx 524288`），严格数学无损（`TVD=0`），通过 **`56 / 56` 全链路生产 QA**。

| 测试场景 | 并发 | 配置 / 上下文 | 首字 TTFT / 提速 | **实测吞吐** | 核心亮点 |
| :--- | :---: | :---: | ---: | ---: | :--- |
| **单路散文（英文 / 中文，`T=0.0`, `PLE=1L`）** | `C1` | `256 tok` | `114.7 / 103.7 ms` | **`101.3` / `98.5 tok/s`** | 128-bit MT-BF16 + 锁页乒乓 DMA + `TreeWY` |
| **单路代码 / 默认思考（`T=0.0`）** | `C1` | `256 / 512 tok` | `103.1 / 100.4 ms` | **`169.0` / `128.4 tok/s`** | 纯解码（端到端 `158.8` / `125.5`），`TVD=0` |
| **单路结构化 JSON（`T=0.0` / `T=0.6`）** | `C1` | `256 tok` | `104.6 / 105.8 ms` | **`203.0` / `222.0 tok/s`** | 峰值 `228.2 tok/s`，`TreeWY` (`K=11`) |
| **C2 / C4 代码并发（`2×256` / `4×256`）** | `C2` / `C4` | `512 / 1,024 tok` | `163.1 / 200.7 ms` | **`216.6` / `323.7 tok/s`** | 人均 `108.3` / **`80.9 tok/s`**，4-Token MoE 去重 |
| **C4 JSON / 散文并发（`4×256`）** | `C4` | `4 × 256` | `211.3 / 187.5 ms` | **`387.2` / `223.4 tok/s`** | 人均 **`96.8`** / `55.9 tok/s`，零 OOM |
| **64K 长文稀疏解码（`128 tok`）与视觉** | `C1` | `64K` / `Qwen3-VL` | — | **`60.8–62.7`** / **`150.9 tok/s`** | CUDA 图化 `__dp4a` Top-512 稀疏解码 + BF16 视觉 |
| **Agent `3K` 热前缀 / `32K` 多轮追问** | `C1` | `3,023` / `32,768 tok` | **`55.2 ms`** / **`200.2 ms`** | **`34.6×`** / **`66.9×` 提速** | 零 PCIe VRAM L1 (`vram_l1_slots=1`) + QSA 跳过 |
| **冷 Prefill（`2K` / `8K` / `16K` / `24.9K`）** | `C1` | `2K–24.9K` | `1.07s` / `3.03s` / `5.60s` / `8.91s` | **`1,907.5` / `2,652.5` / `2,864.7` / `2,797.7 tok/s`** | `2K` 2-Chunk 切分 (`+7.0%`) + 稠密 HMMA (`<=28K`) |
| **超长冷 Prefill（`64K` / `132K`）+ NIAH** | `C1` | `64K` / `132K` | `25.55s` / `66.04s` | **`2,505.8` / `1,999.4 tok/s`** | 132K **`+45.6%`** · `16K/64K/132K` NIAH 100% PASS |

### 2. `Hy4.1-flash-Unbound` — C1 单路与 C2 / C4 多路并发实测（`4×32K = 128K`）

> 全部数据均在真实 HTTP SSE 服务下端到端实测，目标模型为 **`Hy4.1-flash-Unbound-v1.0-IQ2_M`**（42 层：12×DSA + 30×SWA-512，512E Top-16 LatentMoE，配套 `DFly2.1` 5 层草稿模型、`SigLIP2` 27 层视觉编码器及 4 层 RAM-Engram）。

| 测试场景 | 并发 | 输入 / 输出 | 首字 TTFT | **纯 Decode / 聚合吞吐** | 单用户速度 | `DFly2.1` 接受率 | 实测结论 |
| :--- | :---: | :---: | ---: | ---: | ---: | ---: | :--- |
| **代码生成（红黑树, `T=0.0`）** | `C1` | `48 / 512` | `185.0 ms` | **`119.3 – 131.3 tok/s`** | `119.3 – 131.3` | `66.8%` | 完整可运行代码 |
| **代码生成（`T=0.6`, 严格 `TVD=0`）** | `C1` | `48 / 512` | `18.4 ms`* | **`113.4 tok/s`** | `113.4` | `63.3%` | 随机采样数学零偏差 |
| **高思考数学（`Collatz 60`）** | `C1` | `39 / 773` | `155.3 ms` | **`107.7 tok/s`** | `107.7` | `60.6%` | 精确答出 `19` / `111 & 9232` |
| **高思考复杂 SVG（`Pelican`）** | `C1` | `~40 / 5400` | — | **`103.5 tok/s`** (E2E) | `103.5` | — | `finish=stop`，`8,117 B` 合法 XML |
| **8K 长上下文 Decode（Top-2048）** | `C1` | `8,268 / 256` | `9.85 s` | **`84.6 – 91.5 tok/s`** | `91.5` | `74.7%` | 稀疏注意力稳定提速 |
| **16K 长上下文 Decode（Top-2048）** | `C1` | `16,496 / 256` | `21.71 s` | **`77.8 – 78.6 tok/s`** | `78.6` | `69.7%` | 较稠密（`57.1`）暴涨 **`+37.7%`** |
| **SigLIP2 视觉理解（`256` / `512`）** | `C1` | `117 / 317` | `266 / 438 ms` | **`77.6 / 74.3 tok/s`** | `77.6 / 74.3` | `49.2 / 51.1%` | 实时 Base64 图文问答 |
| **中文散文（《江南春雨》`T=0` / `0.6`）** | `C1` | `46 / 512` | `147.0 ms` | **`57.8 / 51.1 tok/s`** | `57.8 / 51.1` | `21.7 / 14.9%` | 英文长文 `56.5 tok/s` |
| **C2 双路代码并发（`T=0.0`）** | `C2` | `2 × 256` | `274.1 ms` | **`147.6 tok/s`** | **`84.2 tok/s`** | `70.1%` | 墙钟仅 `3.47 s` |
| **C4 四路代码并发（`T=0.0`）** | `C4` | `4 × 256` | **`166.9 ms`** | **`195.8 tok/s`** | **`51.8 tok/s`** | **`92.9%`** | 墙钟 `5.23 s`，并发天花板 |
| **C4 四路异构混合（代码+中+英+数学）** | `C4` | `1,152 tok` | `359.7 ms` | **`153.1 tok/s`** | **`46.4 tok/s`** | `72.1%` | 真实多任务混跑不掉速 |
| **C4 四路中文散文（`T=0.6`）** | `C4` | `4 × 256` | `372.7 ms` | **`139.4 tok/s`** | **`38.1 tok/s`** | `46.1%` | 墙钟 `7.35 s`，零降智 |

*\*注：`T=0.6` 紧随同 Prompt `T=0.0` 命中前缀缓存，故首字 TTFT 低至 `18.4 ms`。*

### 3. `Hy4.1-flash-Unbound` — 长上下文 Prefill、热前缀加速、1M 百万上下文与全高清视觉实测

| 测试项目 | 上下文 / 分辨率 | 耗时 / 首字 | 实测吞吐 / 提速比 | 实测验证结果 |
| :--- | :---: | ---: | ---: | :--- |
| **HBM2 冷 Prefill（`525` → `2,086` tok）** | `4×32K` 模式 | `504.9 ms` → `1.83 s` | **`1,039.7` → `1,142.4 tok/s`** | Layer-Major `2048` 峰值区间 |
| **HBM2 长文 Prefill（`4K`/`8K`/`16K`/`28.4K`）** | `4×32K` 模式 | `4.28s`/`9.69s`/`21.67s`/`41.05s` | **`968.8`/`851.7`/`760.6`/`691.6 tok/s`** | 长文档稳态高吞吐 |
| **16.5K 多轮对话热前缀复用** | `4×32K` 模式 | **`108.3 ms`**（冷启动 `21.66 s`） | **`200.0×` 极速提速** | 0-Replay 精确复用 |
| **1M 满配启动与显存驻留（`--ctx 1048576`）** | `1×1,048,576` | 启动 **`20.03 s`** | **`100.0% Hot MoE`**（余 `5.75 GiB` 显存） | GPU0 `29.85` / GPU1 `27.86 GiB` + `8.45 GB` RAM |
| **1M 模式 64K 双针 NIAH + 热前缀复用** | `62,351 tok` | `127.18 s` → **`413.2 ms`** | **`490.2 tok/s`** pp · `30.4 tok/s` dec · **`307.8×`** | 逐字命中 `SOLARIS-VORTEX-6149` & `HELIOS-CIPHER-8275` |
| **1M 模式 128K 双针 NIAH + Decode** | `124,609 tok` | `357.59 s` | **`348.5 tok/s`** pp · **`28.7 tok/s`** dec | 逐字命中 `QUANTUM-FALCON-9047` & `COSMOS-QUARTZ-2618` |
| **高清多行表格 OCR + 四角空间定位** | `1280×960` (`1,294 tok`) | **`4.47 s`** | `EXACT_OCR = True` | 4 行数据 100% 逐字零误差 + 四角全对 |
| **Full-HD 文档截图 OCR + 四角定位** | `1920×1080` (`2,138 tok`) | **`9.59 s`** | `EXACT_OCR = True` | 竖线/小数点/百分号 100% 逐字精确 |

---

## 🖥️ 硬件配置说明（真实实测主机档案）

QiangDong-V100 专为 **无 NVLink（`P2P = 0`）的平民级双卡 V100 PCIe 节点** 深度定制：

| 硬件部件 | 实机精确配置 | 实测物理极限（Roofline） |
| :--- | :--- | :--- |
| **双 GPU** | `2× NVIDIA Tesla V100 PCIe 32GB HBM2`（`sm_70`，每卡 80 SMs） | 可用显存 **`63.46 GiB`** · HBM2 实测 **`1,515 – 1,583 GB/s`** · FP16→FP32 实测 **`198.1 TFLOPS`** |
| **双卡互联拓扑** | 跨 QPI `SYS`（`GPU 0 → NUMA 0`，`GPU 1 → NUMA 1`，**`P2P = 0`**） | PCIe Gen3 ×16 聚合 **`21.18 / 22.13 GB/s`** · 锁页邮箱 **`15.16 µs/hop`**（比 `cudaMemcpyPeer` 快 **`2.55×`**） |
| **CPU** | 双路 Intel Xeon E5 Haswell-EP（X99，`24–32` 核 / `48` 线程，AVX2+FMA3） | 主控绑定 Socket-0 + 多核并行 AVX2/FMA3 Engram 查表与 `O(N)` LUT 汇聚 |
| **主机内存** | **`256 GB` 双路 NUMA DDR3-1333 ECC 内存**（每路 `128 GB`） | 托管 4 层 `RAM-IQ4_NL` Engram（**`0.00 ms`** 停顿）+ 仅占 **`8.45 GB`**（`3.3%`）即可承载 **1M 完整 DSA KV** |
| **编译与运行栈** | Ubuntu Linux · CUDA 12.4 (`sm_70`) · GCC 13 · Rust Stable | **零外部 Cargo 依赖** · `RUSTFLAGS='-D warnings'` 零警告 · **`821/821` 全零溢出 SASS** |

---

## 🏗️ 软硬件协同架构图

<div align="center">
  <img src="assets/architecture.png" alt="QiangDong-V100 双卡非对称系统架构图" width="100%"/>
</div>

### 五大反常识硬核突破：如何把老 V100 榨干到最后一滴算力？

1. **非对称 `TP=2` MLA + `EP=2` 全热 `100.0%` LatentMoE（`SOA=41L`）**：
   - 将全部 **20,992 / 20,992** 个专家按 `IQ2_S_SOA / IQ3_S_SOA` 结构化阵列永久锁定在双卡 HBM2 显存中（GPU0 `10,250` + GPU1 `10,742`），**无论 `4×32K` 还是 `1×1M` 模式均彻底消灭 PCIe 专家换入**！
   - LPT 排序直发网格（Direct-Grid）让 Volta 硬件 GigaThread 调度器优先拉起多 Token 重负载专家，零原子锁竞争。
2. **`3.55×` `Q8_1` 跨 QPI 锁页邮箱中继（攻克 `P2P = 0` 死穴）**：
   - 针对无 NVLink 双路主板，直接将跨卡激活值压缩为 `Q8_1`（体积仅为 FP32 的 `1 / 3.55`），通过双槽锁页主机邮箱配合 `cudaStreamWaitEvent` 异步搬运（`15.16 µs/hop`），完全隐藏在 Tensor Core 计算背后，GPU 1 直接消费 `Q8_1` 省去二次量化！
3. **`34 B/tok` 池化 `Q8_0` Indexer + 1M 自动分层主机内存 KV**：
   - 将每 4 个相邻 Token 的 Indexer Key 池化为单个 `136 B` `Q8_0` 向量（仅 **`34 B/tok`**），**1M（`1,048,576`）全量 12 层 Indexer 仅占 GPU 0 `427.8 MiB` 显存！**
   - 当总上下文超过 `131,072` 时，自动切换至 **`8.45 GB`** 主机锁页 `Q8_0` DSA KV，并通过 **`O(N)` 零排序线程局部查找表（LUT）** 每步仅汇聚 Top-2048 个稀疏页——64K 冷 Prefill 直接翻倍至 **`490.2 tok/s`**，同时双卡显存依然保持 `100.0%` 全热专家并富余 **`5.75 GiB`**！
4. **`O(1)` 6 MiB Volta Flash-MHA 视觉塔 + 精确交错 3D `IM-RoPE`**：
   - 用 `6 MiB` 恒定显存分块 Volta Tensor Core Flash-MHA 替代 `112 MiB` 的 `O(N²)` 注意力缓冲，原生支持高达 **`2048×2048`**（`4,160` 视觉 Token），叠加 Catmull-Rom 双三次插值与 Hy4.1 原生交错 3D `IM-RoPE`（`pair_idx < 30 ? (pair_idx % 3) : 0`，维度段 `[12, 10, 10]`），在 `1920×1080` 全高清多行表格图上实现 **100% 逐字零误差 OCR**！
5. **12 节点 `TreeWY` 无损投机 + 4-Token 共享专家去重 + 零 PCIe VRAM L1 缓存（`qwen4exp`）**：
   - 将原生树状投机验证升级至 **12 节点（`K=11`，零新增主模型显存）**，依据双卡 V100 精确斜率（`+2.40 ms/节点`）标定门控，并配合单项 LRU 有界 CUDA Graph 缓存彻底消灭图抖动。
   - 128-bit 向量化 MoE 核函数（`IQ3_S`/`IQ3_XXS`/`IQ2_S`/`IQ4_NL`）全部升级为 **4-Token 共享专家去重（`base += 4`）**，HBM2 重复读直接减半且保持 0-Spill；`80×512` 单遍融合 GR+RMSNorm+`Q8_1` 核函数每步狂省 **`241` 次内核启动**；2 槽零 PCIe VRAM L1 缓存叠加 `62%` 双卡非对称 Prefill 切分（`99.4%` 双卡并行重叠），把 Agent 2.5K 首字压至 **`49.5 ms`**！

---

## ⚙️ 端到端运行逻辑全景图

<div align="center">
  <img src="assets/runtime-flow.png" alt="QiangDong-V100 端到端运行逻辑流程图" width="100%"/>
</div>

每一条用户请求在引擎内部严格遵循 **6 阶段零 CPU 阻塞流水线**：

1. **双协议接入与高清视觉编码（Stage `01`）**：原生解析 OpenAI（`/v1/chat/completions`）与 Anthropic（`/v1/messages`）请求、工具 Schema 及思考模式。若包含图片，经 Catmull-Rom 双三次缩放 → `SigLIP2` `O(1)` Flash-MHA → 精确交错 3D `IM-RoPE` 生成时空视觉嵌入。
2. **4 槽最长前缀 KV 精确匹配（Stage `02`）**：在 4 个连续批处理槽位中执行 Token 最长前缀匹配；多轮追问或共享长系统提示词直接命中热缓存（`16.5K` 仅 **`108.3 ms`**，`64K` 仅 **`413.2 ms`**），仅把新增后缀送入预填充。
3. **Layer-Major 稀疏预填充（Stage `03`）**：以 `2048`-token 分块驱动 Volta `HMMA.884` 矩阵核心，同步隐藏 2 阶段 `RAM-IQ4_NL` Engram 异步预取（`0.00 ms` 停顿）；`34 B/tok` 池化 Indexer 实时筛选 Top-2048 DSA 页面，超 `128K` 自动无缝切入主机内存分页 KV。
4. **自适应投机草稿生成（Stage `04`）**：针对当前活跃批（`C1–C4`），Direct-`Q8_1` `DFly2.1` + `Q4_0_SOA` 草稿头仅需 `2.46–2.75 ms` 即可生成候选序列；结合闭式 Dinkelbach + 在线 PAV 动态校准每路最优草稿长度 `K`，并由 `< 1 µs` 6-Gram 模式匹配加速代码/JSON/SVG 复制续写。
5. **双卡目标模型单步验证（Stage `05`）**：一次前向并行验证 `1 + K` 个 Token —— `<= 2048` 上下文走零启动开销双卡 CUDA Graph 快车道，`> 2048 .. 1M` 自动切入恒定 `O(2048)` 稀疏 MLA（16K 解码飙升 **`+37.7%`**，128K 稳定 `28.7 tok/s`）。
6. **数学严格 `TVD=0` 无损验证与流式吐字（Stage `06`）**：执行严格投机拒绝采样（无论 `T=0` 还是 `T>0`，输出分布与原模型**数学完全一致、绝不降智**）；内置**优雅思考预算兜底**（接近 `max_tokens` 时在 `<think>` 内平滑插入 `</think>`，彻底消灭长推理截断）；提交已接受 KV 并实时推送 SSE 增量。

---

## 🚀 快速上手（一键编译与生产部署）

### 1. 克隆与一键编译（Ubuntu 双卡 V100）

```bash
git clone https://github.com/ZackO2o/QiangDong-V100.git
cd QiangDong-V100

# 可选：针对双路 X99 + 双 V100 做底层 PCIe 4096B 与核频调优
sudo bash scripts/hw_tune_x99.sh

# 一键编译：原生 sm_70 CUDA + 785/785 零溢出 SASS 强审计 + 纯 Rust 零警告 + 25/25 单测
RUSTFLAGS='-D warnings' bash scripts/build_v100.sh
```

### 2. 三大黄金启动模式（`Swift-1.5-Qwen3.8-Flash-Next` & `Hy4.1`）

```bash
# 模式 A（旗舰 Qwen3.8-Flash）：4 路并发 × 512K YaRN + Qwen3-VL 视觉 + 12 节点 TreeWY
# C4 峰值 321.7 tok/s / JSON 241.4 / 代码 174.9 / 散文 134.5 / Agent 2.5K 46.9 ms / Prefill 2,725.9 tok/s
./target/release/qiangdong serve \
  /data/models/swift15-iq3s/Swift-Qwen3.8-Flash-Next-GSQ-RCO-abliterated-IQ3_S-00001-of-00002.gguf \
  --mmproj /data/models/qwen38-flash-next/mmproj-Qwen3.8-Flash-Next-BF16.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 4 --ctx 524288

# 模式 B（Hy4.1 日常生产）：4 路并发 × 32K = 128K 全显存 HBM2 + 全高清视觉
# 启动 13.9s | 100.0% 热专家 | C4 峰值 195.8 tok/s / C1 131.3 tok/s / Prefill 1,142.4 tok/s
./target/release/qiangdong serve \
  /data/models/hy41-unbound-iq2m/Hy4.1-flash-Unbound-v1.0-IQ2_M-00001-of-00002.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 4 --ctx 131072

# 模式 C（Hy4.1 1M 百万超长上下文）：1,048,576 自动分层主机内存 KV + 依然 100.0% 热专家！
# 启动 20.0s | GPU0 29.85 GiB / GPU1 27.86 GiB + 8.45 GB 内存 | 128K 双针 NIAH PASS @ 28.7 tok/s
./target/release/qiangdong serve \
  /data/models/hy41-unbound-iq2m/Hy4.1-flash-Unbound-v1.0-IQ2_M-00001-of-00002.gguf \
  --bind 0.0.0.0:8080 --gpus 0,1 --batch 1 --ctx 1048576
```

*(同目录下的 `DFly2.1` 草稿模型、`engram-IQ4_NL` 与 `mmproj` 视觉权重会自动识别加载；生产常驻服务配置见 [`deploy/qiangdong.service`](deploy/qiangdong.service)。)*

### 3. OpenAI / Anthropic 接口对接示例

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="not-needed")

resp = client.chat.completions.create(
    model="Hy4.1-flash-Unbound-v1.0-IQ2_M",
    messages=[{"role": "user", "content": "用 Rust 写一个无锁环形队列，并说明内存序选择。"}],
    temperature=0.6,
    max_tokens=2048,
    stream=True,
)
for chunk in resp:
    delta = chunk.choices[0].delta
    if getattr(delta, "reasoning_content", None):
        print(delta.reasoning_content, end="", flush=True)
    if delta.content:
        print(delta.content, end="", flush=True)
```

---

## 📜 开源协议

本项目采用 **MIT + NO CLAUDE License (`MITNC-1.0`)** 协议开源，详见 [`LICENSE`](LICENSE)。

- 保留完整的 MIT 宽松商用、修改与分发权利；
- 明确禁止 Anthropic PBC、Claude 及 Anthropic 旗下 AI 产品或训练管线使用本软件及其衍生代码。

---

<div align="center">
  <b>从零行手搓 Volta 裸金属 CUDA 与纯 Rust，零捷径，零溢出，百分百实机验证。</b><br/>
  如果 QiangDong-V100 让你的老 V100 重获新生，欢迎点亮一颗 ⭐ Star！
</div>
