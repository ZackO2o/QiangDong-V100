# QiangDong-V100 `v1.0.0` — Volta (`sm_70`) System & Kernel Architecture

## 1. Silicon-First Design Principles (`2× V100 PCIe 32GB` + `Dual-Xeon X99`)

Unlike Hopper/Blackwell (`sm_90`/`sm_120a`) or NVLink SXM clusters, a commodity dual-V100 PCIe X99 node has an asymmetric silicon profile measured directly on bare metal:

- **Aggregate HBM2 Bandwidth**: **`1,515 – 1,583 GB/s`** (`795 GB/s` GPU 0 + `720–791 GB/s` GPU 1 real STREAM copy) — massive advantage for GPU-resident quantized weights.
- **Aggregate FP16 Tensor Core**: **`198.1 TFLOPS`** (`99.1 + 99.0 TFLOPS` real `hmma.884` FP16→FP32).
- **No Native BF16 / FP8 / FP4 / INT8 Tensor Cores**: Every linear op either dequantizes quantized weights (`IQ2_S_SOA`, `IQ3_S_SOA`, `IQ3_XXS`, `IQ2_M`, `Q4_0_SOA`, `Q4_K`, `Q5_K`, `Q6_K`, `Q8_0`, `Q8_1`, `IQ4_NL`, `BF16`) on-the-fly in registers for FP32-accumulated decode GEMV, or unpacks into padded shared-memory tiles for `wmma::mma_sync` `16×16×16` prefill GEMM.
- **Volta L1/TEX Coalescing Hardware Rule**: Volta merges duplicate lane addresses in L1/TEX in a single cycle; uniform `ld.global.cs` across warps outperforms predicated `lane < 4` + `__shfl_sync` relays which stall on Volta's MIO pipe.
- **Cross-QPI `SYS` Topology (`cudaDeviceCanAccessPeer = 0`)**:
  - `GPU 0` (`NUMA 0`) and `GPU 1` (`NUMA 1`) sit on opposite sockets with **no PCIe P2P**.
  - Direct `cudaMemcpyPeer` across QPI takes **`38.67 µs`**, whereas QiangDong's **Dual-Stream Pinned Mailbox** takes **`15.16 µs/hop`** (**`2.55×` faster**), combined with **`3.55×` smaller `Q8_1` relay** so GPU 1 skips re-quantization.
- **Dual-NUMA `256 GB` DDR3-1333 ECC Host**: QiangDong keeps **`100.0%` of MoE experts hot in V100 HBM2** and uses Host RAM strictly for:
  1. **Zero-Stall Overlapped Engram Tables** (`RAM-IQ4_NL`, `0.00 ms` critical-path stall).
  2. **Auto-Tiered 1,048,576-Token (1M) Paged `Q8_0` DSA KV Cache** (`8.45 GB` pinned RAM) via an `O(N)` zero-sort thread-local LUT gather.
  3. **Warm L2 Conversation Park Cache** backing the 2-slot **Zero-PCIe VRAM L1** prefix cache.

---

## 2. Zero-Crate Pure Rust Workspace (`RUSTFLAGS='-D warnings'`, `26/26` Tests)

| Crate | Responsibility |
| :--- | :--- |
| `qd-core` | Model configs (`Qwen4ExpConfig`, `Hy41Config`), GGML/SOA dtype byte-math, exclusive memory planner, RFC 8259 JSON parser/serializer |
| `qd-io` | Zero-copy Linux `mmap` (`MADV_HUGEPAGE` THP), multi-shard GGUF v3, sidecar auto-discovery (`DFly2.1`, `engram-IQ4_NL`, `mmproj`), Safetensors |
| `qd-tokenizer` | Pure-Rust Byte-Level BPE (`qwen35` + `hy_v4`), UTF-8 streaming decoder, native tool-call & `preserved_thinking` chat templates |
| `qd-kernels` | Safe FFI bridge to `libqd_cuda.a` (**`821 / 821`** live Volta `sm_70` kernels verified `0 B stack / 0 B spill`, `195/195` live FFI functions) |
| `qd-spec` | 12-Node `DualConfTreeGate` renewal-rate tree controller, Closed-Form Dinkelbach + Online PAV, TAGE/RAS/SAM/6-Gram hybrid drafter, strict `TVD=0` Stateless Gumbel-Max sampler, `ThinkingGuard` + code-fence-aware `BilingualSoftLoopGuard` |
| `qd-model` | Dual-architecture execution engines: **`qwen4exp`** (`Swift-1.5-Qwen3.8-Flash-Next` + `Qwen3-VL` + `12-Node TreeWY MTP`) and **`hy_v4_flash`** (`Hy4.1-flash-Unbound-v1.0` + `SigLIP2` + `DFly2.1`) |
| `qd-cli` | Unified `qiangdong` binary (`probe`, `inspect`, `plan`, `run`, `bench`, `serve` OpenAI + Anthropic HTTP/1.1 + SSE + `/tokenize` + `/detokenize` + `/v1/messages/count_tokens`) |

---

## 3. Flagship Architecture A: `qwen4exp` (`Swift-1.5-Qwen3.8-Flash-Next`, 512K YaRN + Qwen3-VL)

### Layer Stack (48 Layers: `36L` Gated DeltaNet + `12L` QSA + `512E` Top-10 MoE + 4-Stream mHC)
1. **12-Node `TreeWY` Lossless Speculative Decoding (`K=11`, Zero Extra Main-Model VRAM)**:
   - Extends `QdTreeMeta[12]`, `QdSlotPtrs16`, `QdSlotLens16`, `qd_gdn_conv1d_silu_tree`, `qd_gdn_recurrent_step_tree_f16s`, `qd_qsa_tree_attn_dmeta`, and `qd_q8_kv_compact_rows` to verify up to 12 draft tree nodes in one dual-GPU pass with zero additional main-model KV allocation.
   - Calibrated directly to Dual-V100's exact measured tree slope (`T(1) = 15.2 ms`, linear slope **`+2.40 ms/node`**, `node_cost = 0.165`, `round_cost = 0.032`) with bounded single-entry LRU CUDA Graph caches (`tree_graphs = 14`, `decode_graphs = 20`, `prefill_graphs = 12`) preserving `>200 MiB` free VRAM headroom on GPU 1 even after full multi-suite stress.
2. **4-Token Shared-Expert Deduplication (128-bit Vectorized MoE)**:
   - All 4 hot 128-bit MoE kernels (`IQ3_S`, `IQ3_XXS`, `IQ2_S`, `IQ4_NL`) process `base += 4` tokens per weight load, halving HBM2 weight re-reads whenever 3–4 tokens route to a shared expert while maintaining **0 bytes register spill** — lifting C4 concurrent throughput to **`319.9 tok/s` (`80.0 tok/s/user`)**.
3. **512-Thread Single-Pass Fused GR + RMSNorm + `Q8_1` Pipeline (`-241` Launches/Step)**:
   - `qd_gr_up_gated_mean_mt_k320_q8_soa_kernel` (`80 × 512`, 16 warps = 32 cols single pass) fuses `Q8_1` output quantization (`-97` launches).
   - `qd_gr_inject_norm_q8_inj_mt_kernel` fuses GR inject + RMSNorm + `Q8_1` + deterministic `[M, 4, 4]` `hc_inject` partials (`-96` launches).
   - `qd_gdn_post_norm_gate_kernel` (`-36` launches) & `qd_qsa_apply_sigmoid_gate_q8` (`-12` launches, also wired into `MtpDrafter::forward_tree_step`) fuse `Q8_1` directly.
   - HMMA.884 FlashAttention-2 threshold lowered from `M >= 32` to **`M >= 16`**.
4. **Zero-PCIe VRAM L1 Prefix Cache + `62%` Asymmetric Dual-GPU Prefill Split**:
   - Retains `vram_l1_slots = 2` FP16 GDN + PLE prefix snapshots in HBM2 (`0.06 ms` D2D restore vs `6 ms` PCIe H2D) plus `slot_kv_state` append-only QSA KV skip.
   - Extends invariant early prefix boundary detection past `# Tools` and `<|im_start|>user\n`, pairs with `62%` asymmetric dual-GPU prefill chunk splitting (`99.4%` GPU 0 / GPU 1 overlap) and dedicated `prefill_graphs` cache — cutting Agent `2.5K # Tools` New-Session TTFT to **`49.5 ms`** (**`31.7×`**) and 32K Multi-Turn Follow-up TTFT (`<think>` stripped) to **`200.2 ms`** (**`66.9×`**).
5. **Native 48-Tensor QSA Block-Sparse Top-512 Indexer (`34 B/tok`) + 128-bit MT-BF16 GEMV + Zero-Copy Layer-1 PLE (`28.8 GB` mmap)**:
   - Wires the full `per_layer_token_embd.weight` (`IQ4_NL`, cached raw mmap slice + Linux `MADV_HUGEPAGE` THP + ping-pong pinned DMA `h_emb_pin`/`h_ple_pin`), 128-bit `uint4` Multi-Token `BF16` GEMV (`qd_gemv_bf16_mt_kernel<1..12>` & `sk4`, verified `max_err <= 2.24e-5`), and `2K` 2-chunk prefill splitting (`1,907.5 tok/s`, `+7.0%`).
   - Loads all 48 native `blk.{3,7,...,47}.indexer.{q_proj,k_proj,q_norm,k_norm}` tensors (`19.2 MiB/GPU`) + `34 B/tok` pooled `Q8_0` indexer cache (`102 MiB/GPU` for full 512K ctx): dense per-KV-head cuBLAS HMMA (`qb=1024 kv=2048`) serves `<= 28K` (`2,864.7 tok/s` @ `16K`, `2,797.7 tok/s` @ `24.9K`), switching cleanly above `28K` to zero-sync 2-pass IEEE-754 Radix Top-512 (`QB_S=512`) + 1:1 thread-mapped 12-token block-level skip-rescale `__dp4a` GQA-12 sparse prefill (**`2,505.8 tok/s`** @ `64K`, **`1,999.4 tok/s`** @ `132K`, **`+45.6%`** vs dense, **100% NIAH recall at 16K/64K/132K**!) and CUDA-Graphed sparse decode (**`60.8–62.7 tok/s`** @ `64K`!).
   - Applies exact `YaRN=1.00x` RoPE on native `<= 262K` context and enforces interrupted-history & 2-tool ping-pong loop protection across OpenAI + Anthropic + SSE (`6/6` live PASS).

---

## 4. Flagship Architecture B: `hy_v4_flash` (`Hy4.1-flash-Unbound-v1.0-IQ2_M`, 1M Context + 1080P OCR)

### Layer Stack (42 Layers: `12` DSA + `30` SWA-512 + `512E` Top-16 LatentMoE)
1. **4-Stream Scale-Invariant iHC**: Single-pass 1024-thread fused `rmsnorm_hc_post_add_to_q8_1` (`32 regs`, 0-spill).
2. **Asymmetric `TP=2` Gated Absorbed MLA + `2×`-Ring SWA-512**: Heads split across GPU 0 (`0..15`) and GPU 1 (`16..31`) using Direct-`Q8_1` QKV projections and FP16 Tensor Core Flash-Attention.
3. **`34 B/tok` Pooled `Q8_0` DSA Indexer + 1M Auto-Tiered Host-RAM KV**:
   - 4-token compressed indexer pool fits ALL 12 DSA layers for **1,048,576 tokens into `427.8 MiB` on GPU 0**.
   - Above `131,072` total context, DSA KV auto-tiers to **`8.45 GB`** pinned Host RAM with `O(N)` zero-sort LUT Top-2048 gather (`490.2 tok/s` 64K prefill, `28.7 tok/s` 128K Dual-NIAH decode) while keeping `100.0%` (`20,992 / 20,992`) MoE experts hot in VRAM.
4. **`O(1)` 6 MiB Volta Flash-MHA `SigLIP2` Vision (`<= 2048×2048`) + Exact Interleaved 3D `IM-RoPE`**:
   - Saves `106+ MiB` vs `O(N²)` scratch while achieving `100%` verbatim OCR & 4-corner spatial fidelity on `1920×1080` Full-HD documents.
5. **Continuous-Batching `DFly2.1` + Closed-Form Dinkelbach + Online PAV (`C1–C4`)**: Drives `195.8 tok/s` C4 Code (`92.9%` accept) and `131.3 tok/s` C1 Code with strict `TVD = 0`.

---

## 5. Strict Quality & Verification Gates

Every build executes `scripts/build_v100.sh`, enforcing:
1. **`scripts/audit_sass.sh`**: `cuobjdump --dump-sass` across `target/libqd_cuda.a` — **`821 / 821` Volta `sm_70` kernels MUST report `0` `LDL` and `0` `STL` local/stack spill instructions** (`0` dead/unlaunched kernels, `0` `nvcc` warnings).
2. **`RUSTFLAGS='-D warnings' cargo build --release --workspace`**: Zero Rust warnings, zero external crates.
3. **`cargo test --release --workspace`**: **`26 / 26`** unit tests PASS.
4. **Live Production QA (`56 / 56`)**: 18-scenario gauntlet (code, math, SVG, strict JSON, streaming & multi-tool calls, Anthropic thinking, vision JPEG/BMP/RGBA, 32K C4 stress, RFC 9112 smuggling) + 16-scenario agentic/tool suite + 12-scenario edge-case suite + 10-scenario real-user E2E workflow.
