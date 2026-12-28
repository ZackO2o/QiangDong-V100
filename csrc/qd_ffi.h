// QiangDong v1.0.0 — Clean C ABI between Pure Rust runtime and Native Volta (sm_70) CUDA Engine
#pragma once
#include <stdint.h>
#include <stddef.h>

#ifdef __cplusplus
extern "C" {
#endif

enum QdDType {
    QD_F32    = 0,
    QD_F16    = 1,
    QD_Q4_0   = 2,
    QD_Q4_1   = 3,
    QD_Q5_0   = 6,
    QD_Q5_1   = 7,
    QD_Q8_0   = 8,
    QD_Q2_K    = 10,
    QD_Q3_K    = 11,
    QD_Q4_K    = 12,
    QD_Q5_K    = 13,
    QD_Q6_K    = 14,
    QD_IQ2_XXS = 16,
    QD_IQ2_XS  = 17,
    QD_IQ3_XXS = 18,
    QD_IQ4_NL  = 20,
    QD_IQ3_S   = 21,
    QD_IQ2_S   = 22,
    QD_IQ4_XS  = 23,
    QD_BF16    = 30,
    QD_Q2_0    = 42,
    QD_W4NL64  = 100,
    QD_Q8_0_SOA = 101,
    QD_Q4_0_SOA = 102,
    QD_Q6_K_SOA   = 103,
    QD_IQ2_S_SOA  = 104,
    QD_IQ3_XXS_SOA = 105,
    QD_IQ3_S_SOA  = 106
};

typedef struct QdDeviceInfo {
    int device_id;
    int major;
    int minor;
    int sm_count;
    int pci_bus_id;
    uint64_t total_mem_bytes;
    uint64_t free_mem_bytes;
    char name[128];
} QdDeviceInfo;

typedef struct QdRuntimeHandle QdRuntimeHandle;

// ---- Device & Runtime Lifecycle ----
int qd_get_device_count(int* out_count);
int qd_get_device_info(int device_id, QdDeviceInfo* out_info);
int qd_get_mem_info(QdRuntimeHandle* rt, int gpu_slot, uint64_t* out_free, uint64_t* out_total);
QdRuntimeHandle* qd_runtime_init(int num_gpus, const int* gpu_ids);
void qd_runtime_destroy(QdRuntimeHandle* rt);
int qd_runtime_sync_all(QdRuntimeHandle* rt);
int qd_runtime_sync_gpu(QdRuntimeHandle* rt, int gpu_slot);
int qd_runtime_p2p_enabled(const QdRuntimeHandle* rt);

// ---- Memory Management ----
void* qd_malloc_gpu(QdRuntimeHandle* rt, int gpu_slot, size_t bytes);
void  qd_free_gpu(QdRuntimeHandle* rt, int gpu_slot, void* ptr);
void* qd_malloc_pinned(size_t bytes);
void  qd_free_pinned(void* ptr);
int   qd_memcpy_h2d(QdRuntimeHandle* rt, int gpu_slot, void* dst_gpu, const void* src_host, size_t bytes, int async_dma);
int   qd_memcpy_h2d_nosync(QdRuntimeHandle* rt, int gpu_slot, void* dst_gpu, const void* src_host, size_t bytes);
int   qd_memcpy_d2h(QdRuntimeHandle* rt, int gpu_slot, void* dst_host, const void* src_gpu, size_t bytes);
int   qd_memcpy_d2h_nosync(QdRuntimeHandle* rt, int gpu_slot, void* dst_host, const void* src_gpu, size_t bytes);
int   qd_memcpy_d2d(QdRuntimeHandle* rt, int gpu_slot, void* dst_gpu, const void* src_gpu, size_t bytes);
int   qd_qsa_split_norm_rope(QdRuntimeHandle* rt, int gpu_slot, const float* q_full, float* q_out, float* gate_out, float* k, const float* q_norm_w, const float* k_norm_w, const int32_t* pos, int M, int n_heads, int n_kv_heads, int head_dim, int rope_dim, float freq_base, float eps);
int   qd_memset_gpu(QdRuntimeHandle* rt, int gpu_slot, void* dst_gpu, int value, size_t bytes);

// ---- Core Quantized Linear (Auto-Dispatches sm_70 Warp-GEMV for M<16, Volta WMMA.884 Tiled GEMM for M>=16!) ----
int qd_linear_forward(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const void* weight_gpu,
    int weight_dtype,
    const float* x_gpu,      // [M, K]
    float* y_gpu,            // [M, N]
    int M, int N, int K,
    int add_to_y
);

// Extended quantized linear with optional x_fp16 cache reuse (skips redundant f32->fp16 across Q/K/V, gate/up!)
int qd_linear_forward_ex(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const void* weight_gpu,
    int weight_dtype,
    const float* x_gpu,
    float* y_gpu,
    int M, int N, int K,
    float scale,
    int add_to_y,
    int reuse_x_fp16
);

// Scaled accumulate variant for M=1 zero-sync MoE down_proj: Y += scale * (X * W^T)
int qd_linear_forward_scaled(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const void* weight_gpu,
    int weight_dtype,
    const float* x_gpu,
    float* y_gpu,
    int M, int N, int K,
    float scale,
    int add_to_y
);

// Fast pinned-staged cold weight upload (copies pageable mmap -> pinned ring -> async PCIe DMA!)
int qd_upload_cold_via_pinned(
    QdRuntimeHandle* rt,
    int gpu_slot,
    void* dst_gpu,
    const void* src_pageable,
    size_t bytes
);

// ---- Exact qwen4exp Architecture Kernels (Batched M >= 1) ----
int qd_per_stream_rmsnorm_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* x,          // [M, hc, H]
    const float* w,          // [hc * H]
    float* out,              // [M, hc, H]
    int M, int hc, int H, float eps
);

// Fused 4-stream RMSNorm + optional FP16 mirror (into d_x_fp16) + optional N=4 hc_inject dot product!
// Saves 38.4 GB of HBM2 traffic per pp4096 chunk!
int qd_gr_norm_inject_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* h4,         // [M, 4, H]
    const float* w_norm,     // [4, H]
    const float* w_inject,   // [4, 4*H] F32 or NULL
    float* xn_out,           // [M, 4, H]
    float* inj_out,          // [M, 4] or NULL
    int M, int hc, int H, float eps, int write_x_fp16
);

// Fused Post-GR-Inject + Next-Sublayer 4-Stream RMSNorm + Optional FP16 Mirror + Optional N=4 hc_inject!
// Eliminates 95 x 160 MiB = 15.2 GB HBM2 re-reads at pp4096 AND 95 kernel launches!
int qd_gr_inject_and_next_norm_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4,               // [M, 4, H] updated in-place
    const float* sub_out,    // [M, H]
    const float* prev_inj,   // [M, 4] (race-free even if prev_inj == next_inj_out!)
    const float* next_w_norm,// [4, H]
    const float* next_w_inj, // [4, 4*H] or NULL
    float* xn_out,           // [M, 4, H]
    float* next_inj_out,     // [M, 4] or NULL
    int M, int hc, int H, float eps, int write_x_fp16
);

// Fused M=1 Decode: Optional gr_inject_add + Per-Stream RMSNorm + Direct Q8_1 Quantize (into d_x_fp16)!
int qd_gr_inject_norm_q8_m1(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4,               // [4, H]
    const float* sub_out,    // [H] or NULL
    const float* prev_inj,   // [4] or NULL
    const float* w_norm,     // [4, H]
    float* xn_out,           // [4, H]
    int hc, int H, float eps, int write_q8
);

// Fused Multi-Token GR: Optional prev_inj_part + gr_inject_add + Per-Stream RMSNorm + Q8_1 Quantize + Next hc_inject Partials!
int qd_gr_inject_norm_q8_inj_mt(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4,                  // [M, 4, H]
    const float* sub_out,       // [M, H] or NULL
    const float* prev_inj,      // [M, 4] or [M, 4, 4] (if prev_inj_is_part != 0) or NULL
    const float* w_norm,        // [4, H]
    const float* next_w_inj,    // [4, 4*H] F32 or NULL
    float* xn_out,              // [M, 4, H]
    float* next_inj_part_out,   // [M, 4, 4] or NULL
    int M, int hc, int H, float eps, int write_q8, int prev_inj_is_part
);
int qd_gr_inject_add_part_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4,
    const float* sub_out,
    const float* inject_part,   // [M, 4, 4] deterministic partials
    int M, int hc, int H
);
int qd_qsa_apply_sigmoid_gate_q8(
    QdRuntimeHandle* rt, int gpu_slot,
    float* attn_out,
    const float* gate,
    int n
);
int qd_gr_up_gated_mean_mt_q8_soa_ex(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_up_q8_soa,
    const float* gr_lo_in,
    const float* xn,
    float* hidden_out,
    int M, int hc, int H, int K, int write_q8
);
int qd_moe_hot_grouped_from_router(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* router_logits_gpu,
    const void* const* exp_gate_ptrs_gpu,
    const void* const* exp_up_ptrs_gpu,
    const void* const* exp_down_ptrs_gpu,
    const uint8_t* exp_gpu_slot_gpu,
    int target_gpu,
    int gate_dtype, int down_dtype,
    const float* x_gpu,
    float* act_gpu,
    float* accum_gpu,
    int M, int E, int K_used, int H, int FFN
);

// Per-Layer CUDA Graph Capture & Replay (collapses ~1,200 M=1 launches/tok -> ~72!)
int qd_graph_begin_capture(QdRuntimeHandle* rt, int gpu_slot);
int qd_graph_end_capture(QdRuntimeHandle* rt, int gpu_slot, void** out_exec);
int qd_graph_launch(QdRuntimeHandle* rt, int gpu_slot, void* graph_exec);
void qd_graph_destroy(QdRuntimeHandle* rt, int gpu_slot, void* graph_exec);

int qd_silu_scale_inplace_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* x, float scale, int n
);

int qd_gr_gated_mean_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* xn,         // [M, hc, H]
    const float* up_logits,  // [M, hc, H]
    float* mixed_out,        // [M, H]
    int M, int hc, int H
);

int qd_gr_inject_add_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4,               // [M, hc, H] in-place
    const float* sub_out,    // [M, H]
    const float* inject_logits, // [M, hc] (raw logits -> sigmoid applied inside kernel!)
    int M, int hc, int H
);

// Fast GPU broadcast: emb[M, H] -> h4[M, hc, H] (cuts PCIe H2D embedding upload 4x & saves ~130 ms on pp4096!)
int qd_broadcast_emb_to_h4_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* emb,        // [M, H]
    float* h4_out,           // [M, hc, H]
    int M, int hc, int H
);

int qd_ple_inject(
    QdRuntimeHandle* rt, int gpu_slot,
    float* hidden, const float* ple_emb, const float* gate_scale,
    int M, int H
);

// GDN (36L): GGML-native [4, C] (k + 4*c) Conv1D + SiLU + Exact DeltaNet Recurrence
int qd_gdn_conv1d_silu(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in,     // [M, C]
    const float* conv_w,     // [4, C] GGML ne0=4 fast (k + 4*c)
    float* conv_state,       // [3, C]
    float* qkv_out,          // [M, C]
    int M, int C, int K_conv
);

int qd_gdn_recurrent_step(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv,        // [M, 10240]
    const float* alpha_raw,  // [M, 48]
    const float* beta_raw,   // [M, 48]
    const float* gate_in,    // [M, 6144]
    const float* ssm_a,      // [48] (already negative in GGUF!)
    const float* ssm_dt_bias,// [48]
    const float* ssm_norm_w, // [128]
    float* ssm_state,        // [48, 128, 128]
    float* out,              // [M, 6144]
    int M, int num_heads, int head_dim, int qk_groups, float eps
);

// QSA (12L): Interleaved [Q, gate] Split + QK-Norm/RoPE + Q8_0 KV + Causal Batched Prefill/Decode Attn + Gate
int qd_qsa_split_q_gate(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_full,     // [M, n_heads, 2 * head_dim]
    float* q_out,            // [M, n_heads, head_dim]
    float* gate_out,         // [M, n_heads, head_dim]
    int M, int n_heads, int head_dim
);

int qd_qsa_apply_sigmoid_gate(
    QdRuntimeHandle* rt, int gpu_slot,
    float* attn_out,         // [M, n_heads * head_dim] in-place
    const float* gate,       // [M, n_heads * head_dim]
    int n
);

// QK-Norm + Partial RoPE (with optional YaRN context extension for 512K!)
void qd_set_rope_yarn(float scale, int orig_ctx);
int qd_qk_norm_mrope(
    QdRuntimeHandle* rt, int gpu_slot,
    float* q, float* k, const float* q_norm_w, const float* k_norm_w,
    const int32_t* pos_thw, int M, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, float freq_base, float eps
);

int qd_qk_norm_rope(
    QdRuntimeHandle* rt, int gpu_slot,
    float* q, float* k,
    const float* q_norm_w, const float* k_norm_w,
    const int32_t* pos,
    int M, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, float freq_base, float eps
);

int qd_q8_kv_append(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* k_in, const float* v_in,
    void* k_cache_q8, void* v_cache_q8,
    const int32_t* pos,
    int M, int n_kv_heads, int head_dim
);

// Causal Batched Attention over Q8_0 KV Cache (works for BOTH M=1 decode AND M=512..2048 prefill!)
int qd_qsa_causal_attn(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q,          // [M, n_heads, head_dim]
    const void* k_cache_q8,
    const void* v_cache_q8,
    float* out,              // [M, n_heads, head_dim]
    int M, int start_pos, int n_heads, int n_kv_heads, int head_dim
);

// MoE 512E Top-10 Router, Shared Expert Scalar Gate, Grouped Gather/Scatter-Add
int qd_moe_router_topk(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* router_logits,
    int32_t* topk_ids, float* topk_weights,
    int M, int E, int K
);

int qd_silu_mul_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* gate, const float* up, float* out, int n
);

int qd_shared_expert_gate_scale(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* x,          // [M, H]
    const float* w_gate_inp, // [H] F32
    float* sh_out,           // [M, H] in-place scaled by sigmoid(dot(x[m], w))
    int M, int H
);

int qd_gather_rows_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* src,        // [M_total, D]
    const int32_t* indices,  // [count]
    float* dst,              // [count, D]
    int count, int D
);

int qd_scatter_add_weighted_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* src,        // [count, D]
    const int32_t* indices,  // [count]
    const float* weights,    // [count]
    float* dst,              // [M_total, D] accumulated
    int count, int D
);

int qd_control_vector_steer(
    QdRuntimeHandle* rt, int gpu_slot,
    float* hidden, const float* dir_vec, float alpha,
    int M, int H
);

// Dual-V100 NUMA-Aware TP=2 / EP=2 Collectives (Zero-Copy Pinned FP16 Fast Paths!)
int qd_tp2_allreduce_sum_f32(
    QdRuntimeHandle* rt,
    float* buf_gpu0,
    float* buf_gpu1,
    int count
);

// Fast pinned FP16 mirror: GPU 0 -> GPU 1 (and optionally fills x_host_out on CPU with ZERO extra D2H!)
int qd_mirror_gpu0_to_gpu1_f32(
    QdRuntimeHandle* rt,
    const float* src_gpu0,
    float* dst_gpu1,
    float* x_host_out, // optional (may be NULL)
    int count
);

// v6.0 Zero-VRAM Async Overlapped Mirror (runs concurrently with GPU 0 SharedExpert + Router + TopK!)
int qd_mirror_gpu0_to_gpu1_async_start(
    QdRuntimeHandle* rt,
    const float* src_gpu0,
    float* dst_gpu1,
    int count
);
int qd_mirror_gpu0_to_gpu1_async_wait(QdRuntimeHandle* rt);

// One-way FP16 EP=2 reduce: GPU 0 d_accum += GPU 1 d_accum (+ optional CPU cold expert output!)
// 4x less PCIe traffic than full FP32 AllReduce!
int qd_reduce_gpu1_into_gpu0_f32(
    QdRuntimeHandle* rt,
    float* accum_gpu0,
    const float* accum_gpu1,    // optional if only folding CPU output
    const float* cpu_cold_host, // optional (may be NULL)
    int count
);

// 24-Core AVX2+FMA Direct-From-mmap CPU Cold Expert Engine (0 PCIe weight copies!)
int qd_cpu_moe_cold_f32(
    const float* x_host,
    float* out_host,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* job_eids,
    const int32_t* job_offsets,
    const int32_t* job_counts,
    const int32_t* packed_tok_idx,
    const float* packed_tok_w,
    int num_jobs, int M, int H, int FFN
);

// Dual-Socket NUMA 50/50 Row-Split Cold Expert Pool + Persistent 24-Core Physical-Only Worker Pool!
// Splits every cold expert's rows 50% on NUMA Node 0 (cores 0..11) and 50% on NUMA Node 1 (cores 12..23)
// for ~2x DDR3 bandwidth, 0 cross-QPI snooping, and M-grouped 4-token AVX2 register reuse!
typedef struct QdNumaColdPool QdNumaColdPool;

QdNumaColdPool* qd_numa_cold_pool_create(int num_layers, int num_experts);
int qd_numa_cold_pool_add_layer(
    QdNumaColdPool* pool,
    int layer,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* cold_eids, int num_cold,
    int H, int FFN
);
void qd_numa_cold_pool_destroy(QdNumaColdPool* pool);
int qd_cpu_moe_cold_numa_f32(
    QdNumaColdPool* pool,
    int layer,
    const float* x_host,
    float* out_host,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* job_eids,
    const int32_t* job_offsets,
    const int32_t* job_counts,
    const int32_t* packed_tok_idx,
    const float* packed_tok_w,
    int num_jobs, int M, int H, int FFN
);

// TRUE Dual-GPU Concurrent Double-Buffered Cold Expert Pipeline (2x PCIe Gen3 x16 = 21.2 GB/s!)
// Launches 2 parallel host threads (GPU 0 even cold experts, GPU 1 odd cold experts) with 2-slot
// dma_stream/compute_stream cudaEvent overlap — ZERO cudaStreamSynchronize stalls!
typedef struct QdColdGpuScratch {
    const float* d_hidden;
    float* d_gather_x;
    float* d_gate;
    float* d_up;
    float* d_act;
    float* d_down_out;
    float* d_accum;
    const int32_t* d_tok_idx;
    const float* d_tok_w;
    void* d_cold_gate[2];
    void* d_cold_up[2];
    void* d_cold_down[2];
    int32_t max_rows;
} QdColdGpuScratch;

int qd_dispatch_cold_moe_dual_gpu(
    QdRuntimeHandle* rt,
    const QdColdGpuScratch* sc0,
    const QdColdGpuScratch* sc1, // NULL if single-GPU or no GPU1 work
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* g0_eids, const int32_t* g0_offs, const int32_t* g0_cnts, int g0_num,
    const int32_t* g1_eids, const int32_t* g1_offs, const int32_t* g1_cnts, int g1_num,
    int H, int FFN
);

// INTERLEAVED Dual-GPU Hot + Cold MoE Pipeline:
// Interleaves 1 double-buffered cold DMA expert with H_batch hot experts per GPU in 2 parallel
// host threads so dma_streams[0..1] (21.2 GB/s) and compute_streams[0..1] overlap ~100%!
typedef struct QdHotJob {
    const void* gate_ptr;
    const void* up_ptr;
    const void* down_ptr;
    int32_t off;
    int32_t cnt;
} QdHotJob;

int qd_dispatch_moe_interleaved_dual_gpu(
    QdRuntimeHandle* rt,
    const QdColdGpuScratch* sc0,
    const QdColdGpuScratch* sc1,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const QdHotJob* g0_hot, int g0_hot_num,
    const int32_t* g0_ceids, const int32_t* g0_coffs, const int32_t* g0_ccnts, int g0_cold_num,
    const QdHotJob* g1_hot, int g1_hot_num,
    const int32_t* g1_ceids, const int32_t* g1_coffs, const int32_t* g1_ccnts, int g1_cold_num,
    // Optional 3rd concurrent CPU AVX2 thread for small-cnt tail cold experts during Prefill!
    const float* cpu_x_host, float* cpu_out_host,
    const int32_t* cpu_eids, const int32_t* cpu_offs, const int32_t* cpu_cnts,
    const int32_t* cpu_tok_idx, const float* cpu_tok_w, int cpu_num, int M,
    int H, int FFN
);

typedef struct QdM1HotBatch {
    const void* gate_ptrs[10];
    const void* up_ptrs[10];
    const void* down_ptrs[10];
    float       scales[10];
    int32_t     count;
} QdM1HotBatch;

// 2-Launch Fused M=1 Hot MoE (Q4_K dp4a gate+up+SiLU fused -> Q5_1 dp4a down+weighted_accum fused!)
// Replaces up to 40 kernel launches/layer with 2 launches per GPU (10x launch reduction!)
int qd_moe_hot_m1_q4k_q51(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const QdM1HotBatch* batch,
    const float* x_gpu,      // [H]
    float* act_gpu,          // [count * FFN]
    float* accum_gpu,        // [H] accumulated in-place
    int H, int FFN
);

// Fused M=1 Gated Residual helpers (eliminates 192 launches/tok + d_gr_up HBM2 round-trips!)
int qd_gr_up_gated_mean_m1_q8_soa(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const void* w_up_q8_soa, // [hc*H, K] Q8_0_SOA
    const float* gr_lo_in,   // [K] raw pre-SiLU gr_lo -> fused SiLU(x/hc) + Q8_1 quantize!
    const float* xn,         // [hc, H]
    float* hidden_out,       // [H]
    int hc, int H, int K
);

// Fused M=1 Shared Expert Gate+Up+SiLU (Q8_0_SOA __dp4a! Eliminates d_gate/d_up + 96 launches/tok!)
int qd_shexp_m1_gate_up_silu_q8_soa(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const void* w_gate_q8_soa,
    const void* w_up_q8_soa,
    const float* x_gpu,      // [H]
    float* act_out,          // [FFN]
    int H, int FFN
);

// Fast GPU Greedy Argmax (returns u32 token ID in 8 us -> downloads 4 bytes instead of 1 MiB!)
int qd_argmax_f32(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const float* logits_gpu, // [n]
    int n,
    uint32_t* out_idx
);

// Zero-Wait Background Dual-PCIe Cold Expert Layer Prefetcher (Exploit #1!)
// Streams ALL ~120 cold experts of Layer L into GPU 0 & GPU 1 HBM2 during GPU 0's idle 21.8 ms PCIe window!
typedef struct QdPrefetchColdBuffers {
    void* d_gate[2];
    void* d_up[2];
    void* d_down[2];
    int   max_slots_per_gpu;
} QdPrefetchColdBuffers;

int qd_prefetch_cold_start(
    QdRuntimeHandle* rt,
    const QdPrefetchColdBuffers* bufs,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    size_t gate_exp_bytes,
    size_t up_exp_bytes,
    size_t down_exp_bytes,
    const int32_t* g0_eids, int g0_num,
    const int32_t* g1_eids, int g1_num
);

int qd_prefetch_cold_wait(QdRuntimeHandle* rt);

int qd_mark_moe_done(QdRuntimeHandle* rt);

// 7-Launch Dual-Stream Fused [Gate; Up] N=1280 Volta cuBLAS HMMA.884 MoE Expert Runner
int qd_moe_run_expert_fused_hmma(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const QdColdGpuScratch* sc,
    const void* gate_ptr,
    const void* up_ptr,
    const void* down_ptr,
    int gate_dtype, int up_dtype, int down_dtype,
    int off, int cnt, int H, int FFN,
    int stream_idx
);

// Standalone Roofline Self-Test
int qd_self_bench(
    QdRuntimeHandle* rt,
    double* out_hbm2_gbs_gpu0,
    double* out_hbm2_gbs_gpu1,
    double* out_wmma_tflops_gpu0,
    double* out_tp2_allreduce_us
);

// =========================================================================
// v7.0: 2-STAGE LAYER SPLIT + 8-SLOT 2-GROUP PIPELINED BATCHING PRIMITIVES
// =========================================================================

// Value-passed slot pointer & position arrays (up to 8 concurrent slots/group -> 0 H2D pointer copy!)
typedef struct QdSlotPtrs8 {
    void* p[8];
} QdSlotPtrs8;

typedef struct QdSlotLens8 {
    int32_t v[8];
} QdSlotLens8;

typedef struct QdSlotLens16 {
    int32_t v[16];
} QdSlotLens16;

// Value-passed 16-pointer table for Batched Speculative GDN snapshots (B<=4 users x K<=4 snaps = 16!)
typedef struct QdSlotPtrs16 {
    void* p[16];
} QdSlotPtrs16;

// v10.0: Single-sync Batched Greedy Argmax across M <= 32 rows [M, V]
int qd_argmax_batch_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits_gpu, int M, int V,
    uint32_t* out_idxs_host
);

// v10.0: Single-Launch Batched Speculative Q8_0 KV Append (B <= 4 slots x S <= 5 tokens/slot = M <= 20)
int qd_q8_kv_append_batch_spec(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* k_in, const float* v_in, // [B * S, n_kv_heads, head_dim]
    QdSlotPtrs8 k_caches, QdSlotPtrs8 v_caches,
    QdSlotLens8 start_positions,
    int B, int S, int n_kv_heads, int head_dim
);

// v10.0: Single-Launch Batched Speculative Causal QSA Attention (__dp4a Q8_1xQ8_0, B <= 4 x S <= 5)
int qd_qsa_batch_spec_attn(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, // [B * S, n_heads, head_dim]
    QdSlotPtrs8 k_caches, QdSlotPtrs8 v_caches,
    QdSlotLens8 start_positions, // token (bi, s) attends to 0 .. start_positions[bi] + s
    float* out, // [B * S, n_heads, head_dim]
    int B, int S, int n_heads, int n_kv_heads, int head_dim
);

// v10.0: Single-Launch Batched Speculative GDN Conv1D + SiLU WITH per-slot per-step rollback snaps!
int qd_gdn_conv1d_silu_batch_spec(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in, const float* conv_w,
    QdSlotPtrs8 conv_states, QdSlotPtrs16 conv_snaps,
    float* qkv_out, int B, int S, int C
);

// v10.0: Single-Launch Batched Speculative GDN Recurrence WITH per-slot per-step rollback snaps!
int qd_gdn_recurrent_step_batch_spec(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    QdSlotPtrs8 ssm_states, QdSlotPtrs16 ssm_snaps,
    float* out, int B, int S, int num_heads, int head_dim, int qk_groups, float eps
);

// Single-Launch Batched Q8_0 KV Append across B <= 8 independent slots!
int qd_q8_kv_append_batch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* k_in, const float* v_in, // [B, n_kv_heads, head_dim]
    QdSlotPtrs8 k_caches, QdSlotPtrs8 v_caches,
    QdSlotLens8 positions,
    int B, int n_kv_heads, int head_dim
);

// Single-Launch Batched QSA Decode Attention across B <= 8 independent slots (each with own KV & seq_len)!
int qd_qsa_batch_decode_attn(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, // [B, n_heads, head_dim]
    QdSlotPtrs8 k_caches, QdSlotPtrs8 v_caches,
    QdSlotLens8 seq_lens, // causal_len = pos[b] + 1 for each slot b
    float* out, // [B, n_heads, head_dim]
    int B, int n_heads, int n_kv_heads, int head_dim
);

// Single-Launch Batched GDN Conv1D + SiLU across B <= 8 independent slots (1 token per slot)!
int qd_gdn_conv1d_silu_batch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in,  // [B, C]
    const float* conv_w,  // [C, 4]
    QdSlotPtrs8 conv_states, // each [3, C]
    float* qkv_out,       // [B, C]
    int B, int C
);

// Single-Launch Batched GDN Recurrent Step across B <= 8 independent slots (1 token per slot, 192*B blocks!)
int qd_gdn_recurrent_step_batch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv,        // [B, 10240]
    const float* alpha_raw,  // [B, 48]
    const float* beta_raw,   // [B, 48]
    const float* gate_in,    // [B, 6144]
    const float* ssm_a,      // [48]
    const float* ssm_dt_bias,// [48]
    const float* ssm_norm_w, // [128]
    QdSlotPtrs8 ssm_states,  // each [48, 128, 128]
    float* out,              // [B, 6144]
    int B, int num_heads, int head_dim, int qk_groups, float eps
);

// Single-Launch Multi-Step GDN Conv1D + Recurrence WITH In-Kernel Per-Step Rollback Snapshots (M <= 5)!
int qd_gdn_conv1d_silu_snap(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in, const float* conv_w,
    float* conv_state, QdSlotPtrs8 conv_snaps, float* qkv_out,
    int M, int C
);
int qd_gdn_recurrent_step_snap(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    float* ssm_state, QdSlotPtrs8 ssm_snaps, float* out,
    int M, int num_heads, int head_dim, int qk_groups, float eps
);

// Fused Multi-Token (M = 1..5) GR Inject + RMSNorm + Direct Q8_1 Quantize (dim3(4, M) blocks!)
int qd_gr_inject_norm_q8_mt(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4, const float* sub_out, const float* prev_inj,
    const float* w_norm, float* xn_out,
    int M, int hc, int H, float eps, int write_q8
);

// Fused Multi-Token (M = 1..5) GR Up + Sigmoid + Mean (Q8_0_SOA __dp4a)
int qd_gr_up_gated_mean_mt_q8_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_up_q8_soa,
    const float* gr_lo_in, const float* xn, float* hidden_out,
    int M, int hc, int H, int K
);

// v8.0 Zero-Thread Small-Payload Async Mirror & Fused Single-Sync Overlapped Relay (GPU0 -> GPU1!)
int qd_mirror_small_start(QdRuntimeHandle* rt, const float* src_gpu0, int count);
int qd_mirror_small_finish(QdRuntimeHandle* rt, float* dst_gpu1, float* x_host_out, int count);
int qd_relay_topk_g0_to_g1(QdRuntimeHandle* rt, const int32_t* ids_g0, const float* w_g0, int32_t* ids_g1, float* w_g1, int count);
int qd_relay_hidden_and_topk_start(QdRuntimeHandle* rt, const float* hidden_g0, int hidden_count, const int32_t* ids_g0, const float* w_g0, int topk_count, int hidden_already_started);
int qd_relay_hidden_and_topk_finish(QdRuntimeHandle* rt, float* hidden_g1, int hidden_count, int32_t* ids_g1, float* w_g1, int topk_count);

// Fast Single-Handoff GPU 0 -> GPU 1 Activation Transfer for 2-Stage Layer Split (~12 us for 4-slot h4!)
int qd_stage_handoff_gpu0_to_gpu1_f32(
    QdRuntimeHandle* rt,
    const float* src_gpu0,
    float* dst_gpu1,
    int count
);
// Overlapped dma_streams[0] Read-Only Mirror for Solo TP=2 Trunk (d_hidden -> GPU 1 concurrently with GPU 0 compute!)
int qd_mirror_tp2_readonly_g0_to_g1(
    QdRuntimeHandle* rt,
    const float* src_gpu0,
    float* dst_gpu1,
    int count
);

// Elementwise in-place GPU vector add: dst[i] += src[i] on ANY gpu_slot (for folding SocketColdPool output!)
int qd_add_f32_inplace(
    QdRuntimeHandle* rt,
    int gpu_slot,
    float* dst_gpu,
    const float* src_gpu,
    int count
);

// Lock-Free Per-Socket 12-Core NUMA-Local Cold Expert Pool!
// Socket 0 (cores 0..11, NUMA 0 DDR3) serves GPU 0 Stage 0 (L0..24) CONCURRENTLY with
// Socket 1 (cores 12..23, NUMA 1 DDR3) serving GPU 1 Stage 1 (L25..47) -> ZERO lock contention, ZERO QPI!
typedef struct QdSocketColdPool QdSocketColdPool;

// Generic 2-Launch Fused Hot-MoE for IQ3_S / IQ3_XXS / IQ2_S / Q2_0 / IQ4_XS + IQ4_NL / Q2_0
int qd_moe_hot_m1_iq(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const QdM1HotBatch* batch,
    int gate_dtype, int down_dtype,
    const float* x_gpu,
    float* act_gpu,
    float* accum_gpu,
    int H, int FFN
);

// v10.0 Single-Plan Grouped Multi-Token (M <= 20, up to 200 entries) Fused Hot-MoE (4 launches total per GPU per layer!):
// Reads every shared expert ONCE across all hitting tokens, 0 gather/scatter, 0 atomics!
typedef struct QdGroupedMoEPlan {
    int num_jobs;              // unique hot experts on this GPU (<= 680)
    int num_entries;           // total (expert, token) assignments (<= 680)
    int M;                     // tokens in verify/batch window (1..68)
    int num_c1;                // compacted cnt==1 jobs at [0..num_c1), cnt>=2 at [num_c1..num_jobs)
    const void* gate_ptrs[680];
    const void* up_ptrs[680];
    const void* down_ptrs[680];
    int32_t job_off[680];      // start offset into entry_tok for job j
    int32_t job_cnt[680];      // number of tokens hitting job j (1..68)
    int32_t entry_tok[680];    // token index (0..M-1) for flat entry e
    float   entry_scale[680];  // router weight for flat entry e
    // Per-token reverse map for Q2_0 / Q5_1 Down+Accum
    int32_t tok_cnt[68];
    const void* tok_down_ptrs[68][10];
    int32_t tok_act_idx[68][10];
    float   tok_scales[68][10];
} QdGroupedMoEPlan;

int qd_moe_hot_grouped(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const QdGroupedMoEPlan* plan_host,
    int gate_dtype, int down_dtype,
    const float* x_gpu,        // [M, H]
    float* act_gpu,            // [num_entries, FFN]
    float* accum_gpu,          // [M, H]
    int H, int FFN
);

// v8.0 Zero-Sync GPU-Built Grouped MoE for 100%-VRAM-Resident Layers (0 topk D2H, 0 CPU loops, 0 plan H2D!)
int qd_moe_hot_grouped_from_topk(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const int32_t* topk_ids_gpu,
    const float* topk_w_gpu,
    const void* const* exp_gate_ptrs_gpu,
    const void* const* exp_up_ptrs_gpu,
    const void* const* exp_down_ptrs_gpu,
    const uint8_t* exp_gpu_slot_gpu,
    int target_gpu,
    int gate_dtype, int down_dtype,
    const float* x_gpu,
    float* act_gpu,
    float* accum_gpu,
    int M, int E, int K_used, int H, int FFN
);

// v11.0 Single-Launch Fused Grouped Volta HMMA.884 In-Register Dequant MoE Prefill (M >= 16, 0 FP16 weight write!)
int qd_moe_prefill_hmma_from_topk(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const int32_t* topk_ids_gpu,
    const float* topk_w_gpu,
    const void* const* exp_gate_ptrs_gpu,
    const void* const* exp_up_ptrs_gpu,
    const void* const* exp_down_ptrs_gpu,
    const uint8_t* exp_gpu_slot_gpu,
    int target_gpu,
    int gate_dtype, int down_dtype,
    const float* x_gpu,
    float* accum_gpu,
    int M, int E, int K_used, int H, int FFN
);

// v11.0 Fast Cross-GPU TopK Mirror (GPU 0 -> GPU 1 via pinned staging, up to M=4096 x 10 = 40960 entries!)
int qd_mirror_topk_g0_to_g1(
    QdRuntimeHandle* rt,
    const int32_t* ids_g0, const float* w_g0,
    int32_t* ids_g1, float* w_g1,
    int topk_count
);

// MTP Runtime Helpers (pruned CJK vocab LM head, BF16->Q8_0_SOA, input fuse, argmax+prob)
int qd_gather_raw_rows(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src, const uint32_t* row_ids_gpu, void* dst,
    int num_rows, size_t row_bytes
);
int qd_bf16_to_q8_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_bf16_gpu, void* dst_soa_gpu,
    int N, int K
);
int qd_mtp_add_streams_broadcast(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* h2, const float* e2, float* R_out,
    int T, int hc, int H
);
int qd_argmax_prob_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits_gpu, int V,
    uint32_t* out_idx_host, float* out_prob_host
);
// v10.0: Gather & requantize selected Q6_K LM head rows -> Volta 128-bit Q4_0_SOA (4.5 bpw, ~3.5x faster MTP draft head!)
int qd_q6_k_rows_to_q4_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_q6k_gpu, const uint32_t* row_ids_gpu, void* dst_q4_0_soa_gpu,
    int num_rows, int K
);
// v10.0: Bit-exact 0-extra-VRAM Volta 64/128-bit aligned Q6_K -> Q6_K_SOA repack & SOA->Q4_0_SOA draft head gather!
int qd_q6_k_to_q6_k_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_q6k_gpu, void* dst_q6k_soa_gpu,
    int N, int K
);
int qd_q6_k_soa_rows_to_q4_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_q6k_soa_gpu, int total_src_rows,
    const uint32_t* row_ids_gpu, void* dst_q4_0_soa_gpu,
    int num_rows, int K
);
// v10.0 Pass #15: In-place 0-byte-overhead GPU SOA repack for IQ2_S / IQ3_XXS / IQ3_S experts!
int qd_repack_iq_experts_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    int src_dtype, void* experts_gpu,
    int num_experts, int FFN, int H
);
// v10.0: Single-sync Batched Argmax + Exact Softmax Probability across B <= 8 rows [B, V]
int qd_argmax_prob_batch_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits_gpu, int B, int V,
    uint32_t* out_idx_host, float* out_prob_host
);
// v10.0 Graph-Capturable Argmax / Argmax+Prob Split Launch + Readback!
int qd_argmax_batch_launch(QdRuntimeHandle* rt, int gpu_slot, const float* logits_gpu, int M, int V);
int qd_argmax_batch_readback(QdRuntimeHandle* rt, int gpu_slot, int M, uint32_t* out_idxs_host);
int qd_argmax_val_batch_readback(QdRuntimeHandle* rt, int gpu_slot, int M, uint32_t* out_idxs_host, float* out_vals_host);
int qd_argmax_prob_batch_launch(QdRuntimeHandle* rt, int gpu_slot, const float* logits_gpu, int B, int V);
int qd_argmax_prob_batch_readback(QdRuntimeHandle* rt, int gpu_slot, int B, uint32_t* out_idx_host, float* out_prob_host);
// v10.0 Pass #17: Zero-Cost Top-2 Softmax (finds 2nd-best token & prob during exact same softmax pass!)
int qd_argmax_top2_prob_batch_launch(QdRuntimeHandle* rt, int gpu_slot, const float* logits_gpu, int B, int V);
int qd_argmax_top2_prob_batch_readback(
    QdRuntimeHandle* rt, int gpu_slot, int B,
    uint32_t* out_idx1_host, float* out_prob1_host,
    uint32_t* out_idx2_host, float* out_prob2_host
);

// v1.0.0: 12-Node TreeWY Dynamic Confidence Speculative Tree Metadata (GPU-resident for CUDA Graphs!)
typedef struct QdTreeMeta {
    int32_t parents[12];   // parents[0] = -1, parents[m] in 0..m-1
    int32_t anc_masks[12]; // bit dt set iff tree node dt (0..tree_len-1) is an ancestor of query m (incl. self)
    int32_t kv_slots[12];  // KV cache write position for query m
    int32_t rope_pos[12];  // RoPE position for query m
    int32_t tree_base;     // base KV position of tree root (for graphed MTP tree attention)
    int32_t tree_len;      // active tree KV length (1..12)
    int32_t r_src[2];      // parent residual index (-1 = d_r_root, >=0 = d_r_tree[idx])
    int32_t r_dst[2];      // destination residual index in d_r_tree
} QdTreeMeta;

int qd_gdn_conv1d_silu_tree(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in, const float* conv_w,
    float* conv_state, QdSlotPtrs16 conv_snaps,
    const QdTreeMeta* d_meta,
    float* qkv_out, int M, int C
);
int qd_gdn_recurrent_step_tree(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    float* ssm_state, QdSlotPtrs16 ssm_snaps,
    const QdTreeMeta* d_meta,
    float* out, int M, int num_heads, int head_dim, int qk_groups, float eps
);
int qd_qsa_tree_attn(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, const void* k_cache_q8, const void* v_cache_q8,
    const QdTreeMeta* d_meta,
    float* out, int M_q, int tree_base, int tree_len,
    int n_heads, int n_kv_heads, int head_dim
);
int qd_q8_kv_compact_rows(
    QdRuntimeHandle* rt, int gpu_slot,
    void* k_cache_q8, void* v_cache_q8,
    int start_pos, QdSlotLens16 src_offsets, int count,
    int n_kv_heads, int head_dim
);

// v10.0 Full-Stage CUDA Graph Metadata & Graph-Capturable Multi-Slot Batch / MTP Kernels!
typedef struct QdBatchStepMeta {
    int32_t slot_ids[8];   // active slot indices (0..7) for bi = 0..B-1
    int32_t start_pos[8];  // starting sequence position for bi = 0..B-1
    int32_t pos_flat[24];  // flattened RoPE positions [M] (bi * S + s)
} QdBatchStepMeta;

int qd_q8_kv_append_batch_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* k_in, const float* v_in,
    void* const* d_k_table, void* const* d_v_table,
    const QdBatchStepMeta* d_meta,
    int B, int S, int n_kv_heads, int head_dim
);
int qd_qsa_batch_attn_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q,
    void* const* d_k_table, void* const* d_v_table,
    const QdBatchStepMeta* d_meta,
    float* out,
    int B, int S, int n_heads, int n_kv_heads, int head_dim, int split_k
);
int qd_gdn_conv1d_silu_batch_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in, const float* conv_w,
    void* const* d_conv_table, void* const* d_conv_snap_table, int max_snaps,
    const QdBatchStepMeta* d_meta,
    float* qkv_out, int B, int S, int C
);
int qd_gdn_recurrent_step_batch_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    void* const* d_ssm_table, void* const* d_ssm_snap_table, int max_snaps,
    const QdBatchStepMeta* d_meta,
    float* out, int B, int S, int num_heads, int head_dim, int qk_groups, float eps
);
int qd_qsa_decode_m1_dpos(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, const void* k_cache, const void* v_cache,
    const int32_t* d_pos, float* out,
    int n_heads, int n_kv_heads, int head_dim, int split_k
);

QdSocketColdPool* qd_socket_cold_pool_create(int socket_id, int num_layers, int num_experts);
int qd_socket_cold_pool_add_layer(
    QdSocketColdPool* pool, int layer,
    const uint8_t* gate_raw, const uint8_t* up_raw, const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* cold_eids, int num_cold,
    int H, int FFN
);
void qd_socket_cold_pool_destroy(QdSocketColdPool* pool);
int qd_cpu_moe_cold_socket_f32(
    QdSocketColdPool* pool, int layer,
    const float* x_host, float* out_host,
    const uint8_t* gate_raw, const uint8_t* up_raw, const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* job_eids, const int32_t* job_offsets, const int32_t* job_counts,
    const int32_t* packed_tok_idx, const float* packed_tok_w,
    int num_jobs, int M, int H, int FFN
);

// v8.5 Native Volta (sm_70) Qwen3-VL Vision Encoder (ViT + 2D M-RoPE + HMMA.884 Attention)
int qd_vit_bf16_to_fp16(QdRuntimeHandle* rt, int gpu_slot, const void* src_bf16, void* dst_fp16, size_t n);
int qd_vit_layernorm_f32(QdRuntimeHandle* rt, int gpu_slot, const float* x, const float* w, const float* b, float* y, int M, int D, float eps);
int qd_vit_gelu_f32(QdRuntimeHandle* rt, int gpu_slot, float* x, size_t n);
int qd_vit_add_residual_f32(QdRuntimeHandle* rt, int gpu_slot, float* dst, const float* src, size_t n);
int qd_vit_linear_fp16_f32(QdRuntimeHandle* rt, int gpu_slot, const void* w_fp16, const float* bias_f32, const float* x_f32, float* y_f32, int M, int N, int K);
int qd_vit_linear_fused_fp16_f32(QdRuntimeHandle* rt, int gpu_slot, const void* w_fp16, const float* bias_f32, const float* x_f32, float* y_f32, float* res_dst_f32, int apply_gelu, int M, int N, int K);
int qd_vit_mha_2d_rope(QdRuntimeHandle* rt, int gpu_slot, const float* qkv_f32, const int32_t* pos_yx, void* qkv_fp16_buf, float* out_f32, int N, int n_heads, int head_dim);

// v10.0 Pass #20: Fused Split-K=4 IQ4_XS SharedExpert Gate+Up+SiLU & TP=2 Top2-LSE Softmax!
int qd_shexp_mt_gate_up_silu_iq4_xs(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_gate, const void* w_up,
    const float* x_gpu, float* act_out,
    int M, int H, int FFN
);
int qd_argmax_top2_lse_batch_launch(QdRuntimeHandle* rt, int gpu_slot, const float* logits_gpu, int B, int V);
int qd_argmax_top2_lse_batch_readback(
    QdRuntimeHandle* rt, int gpu_slot, int B,
    uint32_t* out_idx1_host, float* out_val1_host,
    uint32_t* out_idx2_host, float* out_val2_host,
    float* out_sume_host
);

// v10.0 Pass #21: BF16->Q4_0_SOA MTP Dense Quantizer, FP16 GDN Rollback Snapshots, & Graphed TreeWY Helpers!
int qd_bf16_to_q4_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_bf16_gpu, void* dst_q4_0_soa_gpu,
    int N, int K
);
int qd_q8_0_soa_to_q4_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_q8_0_soa_gpu, void* dst_q4_0_soa_gpu,
    int N, int K
);
int qd_gdn_recurrent_step_tree_f16s(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    float* ssm_state, QdSlotPtrs16 ssm_snaps_f16,
    const QdTreeMeta* d_meta,
    float* out, int M, int num_heads, int head_dim, int qk_groups, float eps
);
int qd_unpack_f16_to_f32_bulk(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_f16, float* dst_f32, size_t count
);
int qd_pack_f32_to_f16_bulk(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* src_f32, void* dst_f16, size_t count
);
int qd_mtp_tree_gather_r(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* d_r_root, const float* d_r_tree, float* d_r_out,
    const QdTreeMeta* d_meta, int B, int hc_dim
);
int qd_mtp_tree_scatter_r(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* d_r_in, float* d_r_tree,
    const QdTreeMeta* d_meta, int B, int hc_dim
);
int qd_qsa_tree_attn_dmeta(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, const void* k_cache_q8, const void* v_cache_q8,
    const QdTreeMeta* d_meta,
    float* out, int M_q, int n_heads, int n_kv_heads, int head_dim, int split_k
);

// v10.0 Pass #25: Pre-Capture MoE SMEM Carveout Init + Strided Q4_0_SOA (Script-Aware Dual-Band FR-Spec!)
int qd_moe_init_carveouts(QdRuntimeHandle* rt, int gpu_slot);
int qd_linear_q4_0_soa_strided(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* weight_gpu, int total_rows, int active_rows, int K,
    const float* x_gpu, float* y_gpu, int M
);

// v12.0: 0-ULP Mathematically Certified Q4_0_SOA -> Q6_K_SOA Target LM Head (CUDA-Graph Safe!)
int qd_build_cert_q4_from_q6k_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_q6k_soa_gpu,
    void* dst_q4_0_soa_gpu,
    float* dst_r_norm_gpu,
    int V, int K
);
int qd_cert_lmhead_argmax_q4_q6k_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_q4_soa_gpu,
    const float* row_r_norm_gpu,
    const void* w_q6k_soa_gpu,
    const float* x_gpu,
    int M, int V, int K
);
int qd_cert_lmhead_read_surv_counts(
    QdRuntimeHandle* rt, int gpu_slot, int M, int32_t* out_counts_host
);

// =========================================================================
// v13.0: 100% Original Volta (sm_70) Hy4.1-flash (`hy_v4_flash`) + DFly2.1 Kernels
// =========================================================================

// Universal Linear supporting ALL Hy4.1 dtypes (Q2_K, Q3_K, Q4_K, Q5_K, Q6_K, Q8_0, Q8_0_SOA,
// IQ2_S, IQ3_XXS, IQ3_S, IQ4_XS, IQ4_NL, BF16, F16, F32) with Volta HMMA.884 Tensor Core Prefill!
int qd_hy41_linear_forward(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* weight_gpu, int weight_dtype,
    const float* x_gpu, float* y_gpu,
    int M, int N, int K,
    float scale, int add_to_y, int reuse_x_fp16
);

// Standard single-stream RMSNorm: out[m, d] = x[m, d] * rsqrt(mean(x^2) + eps) * w[d]
int qd_hy41_rmsnorm_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* x, const float* w, float* out,
    int M, int D, float eps
);

// 4-Stream iHC primitives
int qd_hy41_hc_init_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* embd, float* h4, int M, int hc, int H
);
int qd_hy41_hc_pre_reduce_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* h4,      // [M, hc, H]
    const float* mixes,   // [M, 2*hc]
    const float* hc_scale,// [2]
    const float* hc_base, // [2*hc]
    float* cur_out,       // [M, H]
    float* post_out,      // [M, hc]
    int M, int hc, int H, float hc_eps, float hc_mag
);
int qd_hy41_hc_post_add_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4,            // [M, hc, H] in-place
    const float* sub_out, // [M, H]
    const float* post,    // [M, hc]
    int M, int hc, int H
);
int qd_hy41_hc_head_reduce_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* h4,      // [M, hc, H]
    const float* mixes,   // [M, hc]
    const float* hc_scale,// [1]
    const float* hc_base, // [hc]
    float* cur_out,       // [M, H]
    int M, int hc, int H, float hc_eps
);

// 4-Layer Engram injection primitives
int qd_hy41_engram_pre_norm_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* rows_in,      // [M, n_cols, head_dim]
    const float* lookup_norm,  // [n_cols, head_dim]
    const float* valid,        // [M, n_cols]
    float* out,                // [M, n_cols * head_dim]
    int M, int n_cols, int head_dim
);
int qd_hy41_engram_fuse_delta_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4,                 // [M, hc, H] updated in-place
    const float* kv_proj,      // [M, hc+1, H]
    const float* kv_bias,      // [hc+1, H]
    const float* egate,        // [hc, H]
    const float* pre_gamma,    // [H]
    const float* hc_scale,     // [hc, H]
    const float* valid,        // [M, n_cols]
    int M, int hc, int H, int n_cols
);

// Gated MLA + Interleaved-to-NeoX RoPE + Absorbed Batched Tensor Core GEMM + SWA Ring / DSA Sparse Attention
int qd_hy41_split_q_and_rope_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_full,       // [M, n_head * (nope + rot)]
    float* q_nope_out,         // [n_head, M, nope] (head-major for strided batched GEMM!)
    float* q_pe_out,           // [M, n_head, rot] (rotated)
    const int32_t* pos_gpu,    // [M]
    int M, int n_head, int nope, int rot, float freq_base
);
int qd_hy41_kv_norm_rope_write_fp16(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* kv_a,         // [M, kv_rank + rot]
    const float* kv_a_norm_w,  // [kv_rank]
    void* kv_cache_fp16,       // [cap, kv_rank + rot] FP16
    const int32_t* pos_gpu,    // [M]
    int M, int kv_rank, int rot, float rms_eps, float freq_base,
    int is_swa, int swa_window
);
// Batched Volta FP16 Tensor Core MLA projection:
//   absorb_q:   [n_head, M, nope] x [n_head, kv_rank, nope]^T -> q_abs [M, n_head, kv_rank+rot] (concatenating q_pe!)
//   unabsorb_v: [n_head, M, kv_rank] x [n_head, v_dim, kv_rank]^T -> out [M, n_head * v_dim]
int qd_hy41_mla_absorb_q_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_nope_hm,    // [n_head, M, nope]
    const float* q_pe,         // [M, n_head, rot]
    const void* wk_b_gpu, int wk_b_dtype, // [n_head, kv_rank, nope] in GGML [nope, kv_rank, n_head]
    float* q_cur_out,          // [M, n_head, kv_rank + rot]
    int M, int n_head, int nope, int kv_rank, int rot
);
int qd_hy41_mla_unabsorb_v_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* attn_latent,  // [M, n_head, kv_rank]
    const void* wv_b_gpu, int wv_b_dtype, // [n_head, v_dim, kv_rank] in GGML [kv_rank, v_dim, n_head]
    float* attn_out,           // [M, n_head * v_dim]
    int M, int n_head, int kv_rank, int v_dim
);
// Online-Softmax Absorbed MLA Attention with exact attn_sinks[n_head]
// Supports SWA 512-ring (when is_swa=1) AND DSA full/sparse (sel_indices=NULL => attend 0..pos_m, or Top-K sparse list)
int qd_hy41_mla_attn_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_cur,        // [M, n_head, kv_rank + rot]
    const void* kv_cache_fp16, // [cap, kv_rank + rot] FP16
    const float* attn_sinks,   // [n_head]
    const int32_t* pos_gpu,    // [M]
    const int32_t* sel_idx,    // [M, n_sel] or NULL for full causal / SWA
    int n_sel,
    float* out_latent,         // [M, n_head, kv_rank]
    int M, int n_head, int kv_rank, int rot, float kq_scale,
    int is_swa, int swa_window
);
int qd_hy41_sigmoid_mul_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* attn_io, const float* gate, size_t n
);

// DSA 4-way K-Pool Indexer: write [iv; ig] to cache + pool-select Top-K cells when seq_len > top_k
int qd_hy41_indexer_write_fp16(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* iv, const float* ig,
    void* lid_cache_fp16,      // [cap, 2 * idx_dim] FP16
    const int32_t* pos_gpu,
    int M, int idx_dim
);
int qd_hy41_indexer_select_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* iq_raw,       // [M, idx_heads * idx_dim]
    const float* iweights,     // [M, idx_heads]
    const void* lid_cache_fp16,// [cap, 2 * idx_dim] FP16
    const float* kpool_ape,    // [kpool, idx_dim]
    const float* comp_norm_w,  // [idx_dim]
    const int32_t* pos_gpu,    // [M]
    int32_t* sel_out,          // [M, top_k]
    int M, int total_kv, int idx_heads, int idx_dim, int rot, int kpool, int top_k,
    float rms_eps, float freq_base
);

// LatentMoE (512E Top-16 Sigmoid+Bias, swiglu_clamp=10.0, Dual-V100 EP=2)
int qd_hy41_moe_router_top16_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits,       // [M, E]
    const float* exp_bias,     // [E]
    int32_t* topk_ids,         // [M, K]
    float* topk_w,             // [M, K]
    int M, int E, int K_used, float weights_scale, int weights_norm
);
int qd_hy41_silu_mul_clamp_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* gate, const float* up, float* out, size_t n, float clamp_limit
);
// Universal Dual-V100 EP=2 LatentMoE Runner (works for M=1..4096, ALL dtypes Q2_K/Q3_K/Q4_K/Q5_K/Q6_K/IQ2_S/IQ3_XXS/IQ3_S/IQ4_XS/IQ4_NL/Q8_0!)
// For M<=16: fused multi-expert __dp4a/warp-GEMV + swiglu_clamp!
// For M>16 : grouped Volta cuBLAS HMMA.884 FP16 Tensor Core GEMM!
int qd_hy41_moe_ep_forward(
    QdRuntimeHandle* rt, int gpu_slot,
    const int32_t* topk_ids_host,  // [M * K_used]
    const float*   topk_w_host,    // [M * K_used]
    const void* const* exp_gate_ptrs_host, // [E] NULL if expert not on this GPU
    const void* const* exp_up_ptrs_host,
    const void* const* exp_down_ptrs_host,
    int gate_dtype, int up_dtype, int down_dtype,
    const float* x_gpu,            // [M, H_lat]
    float* accum_gpu,              // [M, H_lat] (zeroed before or accumulated)
    float* scratch_gpu,            // reusable GPU scratch [max_tok * (H_lat + 3*FFN)]
    int M, int E, int K_used, int H_lat, int FFN, float clamp_limit
);

// Fast GPU-Side Embedding Lookup for Q8_0 / BF16 / F16 / F32 token_embd
int qd_hy41_embed_lookup_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* embd_gpu, int embd_dtype,
    const int32_t* token_ids_gpu,
    float* out_gpu,
    int M, int H
);

// Dual-V100 EP=2 Latent Activation Transfer (ONLY 1536 FP16 = 3 KiB/tok over pinned host!)
int qd_hy41_bcast_gpu0_to_gpu1_f32(
    QdRuntimeHandle* rt,
    const float* src_gpu0, float* dst_gpu1, int count
);
int qd_hy41_reduce_gpu1_into_gpu0_f32(
    QdRuntimeHandle* rt,
    float* dst_gpu0, const float* src_gpu1, int count
);

// Native DFly2.1 Block-Diffusion Fusion & Low-Rank Correction Helpers
int qd_hy41_dfly2_fuse_anchor_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* emb_block,    // [width, H]
    const float* fused_eh,     // [H]
    const float* gate0, const float* gate1, const float* gate2, // [H] (gate1/2 optional)
    float* out_block,          // [width, H]
    int width, int H
);
int qd_hy41_add_scaled_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* dst, const float* src, float scale, size_t n
);

// v13.1 High-Speed Volta (sm_70) Hy4.1-flash Extensions:
// 1. Zero-Sync GPU-Side Grouped __dp4a LatentMoE Decode (M = 1..16, IQ2_S_SOA / IQ3_*_SOA / Q3_K / Q4_K / IQ4_*)
int qd_hy41_moe_decode_from_topk(
    QdRuntimeHandle* rt, int gpu_slot,
    const int32_t* topk_ids_gpu,   // [M * K_used]
    const float*   topk_w_gpu,     // [M * K_used]
    const void* const* exp_gate_ptrs_gpu, // [E]
    const void* const* exp_up_ptrs_gpu,   // [E]
    const void* const* exp_down_ptrs_gpu, // [E]
    const uint8_t* exp_gpu_slot_gpu,      // [E]
    int target_gpu,
    int gate_dtype, int up_dtype, int down_dtype,
    const float* x_gpu,            // [M, H_lat]
    float* accum_gpu,              // [M, H_lat] (accumulated into!)
    float* scratch_gpu,            // reusable GPU scratch
    int M, int E, int K_used, int H_lat, int FFN, float clamp_limit
);

// 2. Single-Launch Grouped Volta HMMA.884 In-Register Dequant MoE Prefill (H_lat=1536, FFN=1536, swiglu_clamp=10.0)
int qd_moe_prefill_hmma_hy41(
    QdRuntimeHandle* rt, int gpu_slot,
    const int32_t* topk_ids_gpu,
    const float*   topk_w_gpu,
    const void* const* exp_gate_ptrs_gpu,
    const void* const* exp_up_ptrs_gpu,
    const void* const* exp_down_ptrs_gpu,
    const uint8_t* exp_gpu_slot_gpu,
    int target_gpu,
    int gate_dtype, int down_dtype,
    const float* x_gpu,
    float* accum_gpu,
    int M, int E, int K_used, int H_lat, int FFN, float clamp_limit
);

// 3. Multi-Slot Concurrent Batch (B = 1..8) MLA KV Write / Attn / Indexer Write
int qd_hy41_kv_norm_rope_write_batch_fp16(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* kv_a,             // [B, kv_rank + rot]
    const float* kv_a_norm_w,      // [kv_rank]
    QdSlotPtrs8 kv_caches_fp16,    // B pointers to [cap, kv_rank + rot] FP16
    const int32_t* pos_gpu,        // [B]
    int B, int kv_rank, int rot, float rms_eps, float freq_base,
    int is_swa, int swa_window
);
int qd_hy41_mla_attn_batch_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_cur,            // [B, n_head, kv_rank + rot]
    QdSlotPtrs8 kv_caches_fp16,    // B pointers
    const float* attn_sinks,       // [n_head]
    const int32_t* pos_gpu,        // [B]
    float* out_latent,             // [B, n_head, kv_rank]
    int B, int n_head, int kv_rank, int rot, float kq_scale,
    int is_swa, int swa_window
);
int qd_hy41_indexer_write_batch_fp16(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* iv, const float* ig,
    QdSlotPtrs8 lid_caches_fp16,
    const int32_t* pos_gpu,
    int B, int idx_dim
);

// 4. Native SigLIP2 Bidirectional ViT MHA (pure Volta cuBLAS HMMA.884!) & Spatial 2x2 Merge
int qd_hy41_vit_mha_bidir(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_f32, const float* k_f32, const float* v_f32, // [N, dim] each
    void* scratch_fp16,                                         // >= 3 * N * dim * 2 + N * N * 4 bytes
    float* out_f32,                                             // [N, dim]
    int N, int n_heads, int head_dim
);

int qd_hy41_dequant_to_q8_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_gpu, int src_dtype,
    void* dst_q8_0_soa_gpu, int N, int K
);

// v14.0 Hy4.1 TP=2 Head-Parallel MLA Zero-CPU-Sync Cross-GPU Relay & Reduce
int qd_hy41_relay_f32_g0_to_g1(QdRuntimeHandle* rt, const float* src_g0, float* dst_g1, int count);
int qd_hy41_reduce_f32_g1_to_g0(QdRuntimeHandle* rt, float* dst_g0, const float* src_g1, int count);
int qd_hy41_relay_i32_g0_to_g1(QdRuntimeHandle* rt, const int32_t* src_g0, int32_t* dst_g1, int count);

// v14.1 C1/C4 Fused iHC + Batched DFly2.1 Speculative C4 Kernels
int qd_hy41_hc_pre_reduce_rmsnorm_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* h4, const float* mixes, const float* hc_scale, const float* hc_base, const float* norm_w,
    float* cur_out, float* post_out, int M, int hc, int H, float hc_eps, float hc_mag, float rms_eps
);
int qd_hy41_rmsnorm_hc_post_add_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4, const float* sub_out, const float* norm_w, const float* post,
    int M, int hc, int H, float rms_eps
);
int qd_hy41_dfly2_fuse_anchor_batch_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* emb_block, const float* fused_eh,
    const float* gate0, const float* gate1, const float* gate2,
    float* out_block, int B, int S, int H
);
int qd_hy41_kv_norm_rope_write_batch_spec_fp16(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* kv_a, const float* kv_a_norm_w, QdSlotPtrs8 kv_caches_fp16,
    const int32_t* pos_gpu, int B, int S, int kv_rank, int rot, float rms_eps, float freq_base,
    int is_swa, int swa_window
);
int qd_hy41_mla_attn_batch_spec_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_cur, QdSlotPtrs8 kv_caches_fp16, const float* attn_sinks,
    const int32_t* pos_gpu, float* out_latent,
    int B, int S, int n_head, int kv_rank, int rot, float kq_scale,
    int is_swa, int swa_window
);
int qd_hy41_indexer_write_batch_spec_fp16(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* iv, const float* ig, QdSlotPtrs8 lid_caches_fp16,
    const int32_t* pos_gpu, int B, int S, int idx_dim
);
// v17.0 Zero-CPU-Sync Fused DFly2.1 Logit-Correction Add + Online Softmax-Top1 Confidence + Exact Gumbel-Max (T>0) / Argmax (T=0)
int qd_hy41_dfly2_add_argmax_to_i32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* base_logits, const float* corr_logits,
    int32_t* step_ids_out, int32_t* all_drafts_out,
    float* all_probs_out, float* all_conf_out,
    const float* temps_gpu, const uint64_t* seeds_gpu,
    int B, int K, int j_slot, int vocab_size
);
// v15.0 Fused Post-RMSNorm + iHC Post-Add -> Next Q8_1 + Fused MT Shared-Expert Gate+Up+SiLU Q8_0_SOA!
int qd_hy41_rmsnorm_hc_post_add_to_q8_1_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4, const float* sub_out, const float* norm_w, const float* post,
    int M, int hc, int H, float rms_eps
);
int qd_hy41_shexp_mt_gate_up_silu_q8_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_gate_soa, const void* w_up_soa,
    const float* x_gpu, float* act_out,
    int M, int H, int FFN, int reuse_x_q8
);
// v15.1 Fused MLA RMSNorm->Q8_1 (before wq_b) & Sigmoid-Mul->Q8_1 (before wo)!
int qd_hy41_rmsnorm_to_q8_1_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* x, const float* w, float* out,
    int M, int D, float eps
);
int qd_hy41_sigmoid_mul_to_q8_1_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* attn_in, const float* gate, size_t n
);
// v16.0 Fused iHC Pre-Reduce+RMSNorm->Q8_1 + 3.55x Smaller Q8_1 Hardware DMA Relay (GPU0 -> GPU1)!
int qd_hy41_hc_pre_reduce_rmsnorm_to_q8_1_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* h4, const float* mixes, const float* hc_scale, const float* hc_base, const float* norm_w,
    float* cur_out, float* post_out, int M, int hc, int H, float hc_eps, float hc_mag, float rms_eps
);
int qd_hy41_relay_q8_1_g0_to_g1(QdRuntimeHandle* rt, int elems);
int qd_hy41_wait_dma0_on_compute0(QdRuntimeHandle* rt);
int qd_pin_current_thread_to_gpu(QdRuntimeHandle* rt, int gpu_slot);

// =========================================================================
// v18.0: 3D M-RoPE [12,10,10] + Pre-Compressed Q8_0 Pool Cache (34 B/tok)
//        + Tiled 1M Volta Indexer Select + Sparse Decode/Verify MLA
//        + Tiered Host-RAM Paged 1M Q8_0 DSA KV!
// =========================================================================
int qd_hy41_split_q_and_mrope_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_full, float* q_nope_hm, float* q_pe_out,
    const int32_t* pos_gpu, const int32_t* mrope_pos3_gpu,
    int M, int n_head, int nope, int rot, float freq_base
);
int qd_hy41_kv_norm_mrope_write_fp16(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* kv_a, const float* kv_a_norm_w, void* kv_cache_fp16,
    const int32_t* pos_gpu, const int32_t* mrope_pos3_gpu,
    int M, int kv_rank, int rot, float rms_eps, float freq_base,
    int is_swa, int swa_window
);
int qd_hy41_kv_norm_mrope_write_batch_fp16(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* kv_a, const float* kv_a_norm_w, QdSlotPtrs8 kv_caches_fp16,
    const int32_t* pos_gpu, const int32_t* mrope_pos3_gpu,
    int B, int kv_rank, int rot, float rms_eps, float freq_base,
    int is_swa, int swa_window
);
int qd_hy41_mla_attn_batch_sel_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_cur, QdSlotPtrs8 kv_caches_fp16, const float* attn_sinks,
    const int32_t* pos_gpu, const int32_t* sel_idx, int n_sel,
    float* out_latent, int B, int n_head, int kv_rank, int rot, float kq_scale,
    int is_swa, int swa_window
);
int qd_hy41_mla_attn_batch_spec_sel_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_cur, QdSlotPtrs8 kv_caches_fp16, const float* attn_sinks,
    const int32_t* pos_gpu, const int32_t* sel_idx, int n_sel,
    float* out_latent, int B, int S, int n_head, int kv_rank, int rot, float kq_scale,
    int is_swa, int swa_window
);
int qd_hy41_indexer_pool_write_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* iv, const float* ig,
    void* tail_buf_q8, void* pool_cache_q8,
    const float* kpool_ape, const float* comp_norm_w,
    const int32_t* pos_gpu, int M, int idx_dim, int rot, int kpool,
    float rms_eps, float freq_base
);
int qd_hy41_indexer_pool_write_batch_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* iv, const float* ig,
    QdSlotPtrs8 tail_bufs_q8, QdSlotPtrs8 pool_caches_q8,
    const float* kpool_ape, const float* comp_norm_w,
    const int32_t* pos_gpu, int B, int S, int idx_dim, int rot, int kpool,
    float rms_eps, float freq_base
);
int qd_hy41_indexer_select_pooled_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* iq_raw, const float* iweights, const void* pool_cache_q8,
    const int32_t* pos_gpu, int32_t* sel_out_gpu, int32_t* h_sel_out_opt,
    int M, int total_kv, int idx_heads, int idx_dim, int rot, int kpool, int top_k,
    float freq_base
);
int qd_malloc_pinned_host(size_t bytes, void** out_ptr);
void qd_free_pinned_host(void* ptr);
int qd_hy41_host_kv_gather_pack(
    QdRuntimeHandle* rt,
    const void* host_kv_q8,
    void* host_stage_q8,
    void* gpu0_stage_q8,
    void* gpu1_stage_q8,
    const int32_t* h_sel_in,
    int32_t* sel_out_g0,
    int32_t* sel_out_g1,
    int M, int top_k, int max_staged_rows,
    int* out_n_unique
);
int qd_hy41_mask_tool_logits_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* logits, int n_rows, int vocab_size
);

// Lossless Volta sm_70 Acceleration:
// 1. Fused Mixed IQ4_XS Gate + Q4_K Up + SiLU SharedExpert (M = 1..8, leaves Q8_1 x live for Router reuse!)
int qd_shexp_mt_gate_up_silu_iq4xs_q4k(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_gate_iq4xs, const void* w_up_q4k,
    const float* x_gpu, float* act_out,
    int M, int H, int FFN
);

// 2. Load-time F32 -> 128-bit Q8_0_SOA GPU converter (Router ffn_gate_inp.weight -> Volta __dp4a!)
int qd_f32_to_q8_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* src_f32_gpu, void* dst_soa_gpu,
    int N, int K
);

// 3. GPU-Side Top-64 Exact-Full-V-LSE Stateless Gumbel-Max Batch Sampler (80 B PCIe readback, CUDA-Graph safe!)
typedef struct QdSampleMeta {
    float    inv_temp[24]; // <= 0.0f => exact greedy argmax
    float    top_p[24];
    int32_t  top_k[24];
    uint64_t seed[24];
    uint64_t abs_pos[24];
} QdSampleMeta;

int qd_sample_batch_gumbel_launch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits_gpu,
    const QdSampleMeta* d_sample_meta,
    int M, int V
);

int qd_sample_batch_gumbel_readback(
    QdRuntimeHandle* rt, int gpu_slot,
    int M, uint32_t* out_idxs_host
);

#ifdef __cplusplus
}
#endif
