# QiangDong-V100 `v1.0.0` — Volta (`sm_70`) System & Kernel Architecture

## 1. Silicon-First Design Principles (`2× V100 PCIe 32GB` + `Dual-Xeon X99`)

Unlike Hopper/Blackwell (`sm_90`/`sm_120a`) or NVLink SXM clusters, a commodity dual-V100 PCIe X99 node has an asymmetric silicon profile measured directly on bare metal:

- **Aggregate HBM2 Bandwidth**: **`1,515 – 1,583 GB/s`** (`795 GB/s` GPU 0 + `720–791 GB/s` GPU 1 real STREAM copy) — massive advantage for GPU-resident quantized weights.
- **Aggregate FP16 Tensor Core**: **`198.1 TFLOPS`** (`99.1 + 99.0 TFLOPS` real `hmma.884` FP16→FP32).
- **No Native BF16 / FP8 / FP4 / INT8 Tensor Cores**: Every linear op either dequantizes quantized weights (`IQ2_S_SOA`, `IQ3_S_SOA`, `IQ2_M`, `Q4_0_SOA`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `IQ4_NL`, `BF16`) on-the-fly in registers for FP32-accumulated decode GEMV, or unpacks into padded shared-memory tiles for `wmma::mma_sync` `16×16×16` prefill GEMM.
- **Cross-QPI `SYS` Topology (`cudaDeviceCanAccessPeer = 0`)**:
  - `GPU 0` (`NUMA 0`) and `GPU 1` (`NUMA 1`) sit on opposite sockets with **no PCIe P2P**.
  - Direct `cudaMemcpyPeer` across QPI takes **`38.67 µs`**, whereas QiangDong's **Dual-Stream Pinned Mailbox** takes **`15.16 µs/hop`** (**`2.55×` faster**), combined with **`3.55×` smaller `Q8_1` relay** so GPU 1 skips re-quantization.
- **Dual-NUMA `256 GB` DDR3-1333 ECC Host**: Rather than running heavy MoE GEMMs on the CPU, QiangDong keeps **`100.0%` of MoE experts hot in V100 HBM2 (`SOA=41L`)** and uses Host RAM strictly for two memory-bound tiers:
  1. **4-Layer `RAM-IQ4_NL` Engram Tables** via 2-Stage Overlapped Async H2D (`0.00 ms` critical-path stall).
  2. **Auto-Tiered 1,048,576-Token (1M) Paged `Q8_0` DSA KV Cache** (`8.45 GB` pinned RAM) via an `O(N)` zero-sort thread-local LUT gather.

---

## 2. Zero-Crate Pure Rust Workspace (`RUSTFLAGS='-D warnings'`, `19/19` Tests)

| Crate | Responsibility |
| :--- | :--- |
| `qd-core` | Model configs (`Hy41Config`, `Qwen4ExpConfig`), GGML/SOA dtype byte-math, exclusive memory planner, RFC 8259 JSON parser/serializer |
| `qd-io` | Zero-copy Linux `mmap` (`MADV_HUGEPAGE` THP), multi-shard GGUF v3, sidecar auto-discovery (`DFly2.1`, `engram-IQ4_NL`, `mmproj`), Safetensors |
| `qd-tokenizer` | Pure-Rust Byte-Level BPE (`hy_v4` + `qwen4exp`), UTF-8 streaming decoder, tool-call & `preserved_thinking` chat templates |
| `qd-kernels` | Safe FFI bridge to `libqd_cuda.a` (`664 / 664` Volta `sm_70` kernels verified `0 B stack / 0 B spill`) |
| `qd-spec` | Closed-Form Dinkelbach + Online PAV draft length optimizer, 6-Gram `propose_after` booster, Suffix Automaton, strict `TVD=0` speculative sampler |
| `qd-model` | Dual-architecture execution engines: flagship **`hy_v4_flash`** (`Hy4.1-flash-Unbound-v1.0` + `SigLIP2` + `DFly2.1`) and **`qwen4exp`** (`Swift-1.5-Qwen3.8-Flash-Next` + `Qwen3-VL` + `MTP`) |
| `qd-cli` | Unified `qiangdong` binary (`probe`, `inspect`, `plan`, `run`, `bench`, `serve` OpenAI + Anthropic HTTP/1.1 + SSE server) |

---

## 3. Flagship `hy_v4_flash` (`Hy4.1-flash-Unbound-v1.0-IQ2_M`) Execution Architecture

### Layer Stack (42 Layers: `12` DSA + `30` SWA-512)
1. **4-Stream Scale-Invariant iHC**: Single-pass 1024-thread fused `rmsnorm_hc_post_add_to_q8_1` (`32 regs`, 0-spill).
2. **Asymmetric `TP=2` Gated Absorbed MLA + `2×`-Ring SWA-512**:
   - Heads split across GPU 0 (`0..15`) and GPU 1 (`16..31`) using Direct-`Q8_1` QKV projections and FP16 Volta Tensor Core Flash-Attention.
   - `30` SWA-512 layers maintain a non-aliasing `2×` ring buffer per slot; `12` DSA layers use `Q8_0` KV (`704 B/tok`) plus a **`34 B/tok` 4-token Pooled `Q8_0` Indexer Cache** (`427.8 MiB` total on GPU 0 for full **1,048,576** tokens across all 12 layers).
3. **Sparse Top-2048 Selection & 1M Auto-Tiering**:
   - At `<= 2048` context: zero-launch-overhead CUDA Graph fast path.
   - At `> 2048` context: Volta `HMMA` tiled pooled indexer (`BM=32, BP=16384`) selects Top-2048 DSA pages for both Prefill and Decode/Verify (`+37.7%` decode speedup at 16K: `57.1 → 78.6 tok/s`).
   - When `slots × slot_ctx > 131,072` (e.g., `--batch 1 --ctx 1048576`), DSA KV automatically tiers to **`8.45 GB`** of pinned Host RAM and gathers only the selected Top-2048 pages through an `O(N)` direct thread-local LUT (`490.2 tok/s` 64K prefill, `28.7 tok/s` 128K decode).
4. **EP=2 `100.0%` Hot LatentMoE (`512E Top-16`, `SOA=41L`)**:
   - `10,250` experts on GPU 0 + `10,742` experts on GPU 1 = **`20,992 / 20,992` (`100.0%`)** HBM2-resident in BOTH `4×32K` and `1×1M` modes.
   - 2-bucket LPT sorting into Volta GigaThread Direct-Grid executes multi-token experts first with zero atomic cursor contention.
5. **2-Stage Overlapped `RAM-IQ4_NL` 4-Layer Engram**:
   - Async pinned H2D prefetch overlaps completely behind GPU attention (`0.00 ms` critical-path stall).
6. **Multimodal `SigLIP2` 27L Vision Tower (`<= 2048×2048`) + Exact Interleaved 3D `IM-RoPE`**:
   - Catmull-Rom antialiased bicubic resize feeds a `6 MiB` `O(1)`-scratch tiled Volta Tensor Core Flash-MHA (`BH=4, BQ=256, BK=512`), saving `106+ MiB` vs `O(N²)` scratch while emitting up to `4,160` visual tokens.
   - Exact interleaved 3D `IM-RoPE` (`pair_idx < 30 ? (pair_idx % 3) : 0`, matching `dimension_sections = [12, 10, 10, 0]`) guarantees 100% verbatim OCR & 4-corner spatial fidelity on `1920×1080` Full-HD images.
7. **Continuous-Batching Speculative Engine (`C1–C4`)**:
   - Direct-`Q8_1` 5-layer `DFly2.1` + `Q4_0_SOA` Draft LM Head (`2.46 ms` @ `B=4`, `2.75 ms` @ `B=1`) paired with Closed-Form Dinkelbach + Online PAV acceptance calibration, 6-Gram `propose_after` copy-jump, heterogeneous-`S` batch packing (`195.8 tok/s` C4 Code at `92.9%` acceptance), strict `TVD=0` rejection sampling, and Graceful Thinking Budget Forcing (`</think>` sentinel).

---

## 4. Secondary Supported Architecture: `qwen4exp` (`Swift-1.5-Qwen3.8-Flash-Next`)

QiangDong-V100 retains full native support for the 48-layer `qwen4exp` hybrid architecture (`36L` Gated DeltaNet + `12L` QSA + 4-stream mHC + Layer-1 PLE N-Gram + 512E Top-10 MoE + 47-dim Control Vector + 27L Qwen3-VL Vision + 512K YaRN `2.00×` + TreeWY MTP), achieving up to `2,524.8 tok/s` cold prefill, `14,565 tok/s` 8U shared-prefix prefill, `149.3 tok/s` C1, and `366.8 tok/s` 8U concurrent steady-state on Dual V100.

---

## 5. Strict Quality & Verification Gates

Every build runs `scripts/build_v100.sh`, which enforces:
1. **`scripts/audit_sass.sh`**: `cuobjdump --dump-resource-usage` across all compiled objects — **`664 / 664` kernels MUST report `0 bytes stack` and `0 bytes spill`** on `sm_70`.
2. **`RUSTFLAGS='-D warnings' cargo build --release --workspace`**: Zero Rust warnings, zero external crates.
3. **`cargo test --release --workspace`**: `19 / 19` unit tests PASS.
