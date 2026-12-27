// QiangDong — Volta (sm_70) Common Device Primitives & Exact GGML Block Definitions
#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cublas_v2.h>
#include <stdint.h>
#include "qd_ffi.h"

// Strict sm_70 compatibility checks & warp reduction helpers
static __device__ __forceinline__ float qd_warp_sum(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v += __shfl_down_sync(0xFFFFFFFFu, v, off);
    }
    return v;
}

static __device__ __forceinline__ float qd_warp_max(float v) {
    #pragma unroll
    for (int off = 16; off > 0; off >>= 1) {
        v = fmaxf(v, __shfl_down_sync(0xFFFFFFFFu, v, off));
    }
    return v;
}

static __device__ __forceinline__ float qd_silu(float x) {
    return x / (1.0f + __expf(-x));
}

static __device__ __forceinline__ float qd_bf16_to_f32(uint16_t raw) {
    uint32_t bits = ((uint32_t)raw) << 16;
    return __uint_as_float(bits);
}

static __device__ __forceinline__ float qd_f16_bits_to_f32(uint16_t raw) {
    return __half2float(__ushort_as_half(raw));
}

// Volta (sm_70) PTX Cache-Streaming (L2 Evict-First) Loads/Stores:
// Marks single-use streaming weights so they do NOT evict hot activations/accumulators from Volta's 6 MiB L2!
// Plain asm(...) on pure read-only loads lets ptxas freely hoist/pipeline LDG.E.CS across dp4a/fmaf instructions!
static __device__ __forceinline__ int4 qd_ldcs_i4(const int4* p) {
    int4 v;
    asm("ld.global.cs.v4.s32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint4 qd_ldcs_u4(const uint4* p) {
    uint4 v;
    asm("ld.global.cs.v4.u32 {%0,%1,%2,%3}, [%4];\n"
        : "=r"(v.x), "=r"(v.y), "=r"(v.z), "=r"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ float4 qd_ldcs_f4(const float4* p) {
    float4 v;
    asm("ld.global.cs.v4.f32 {%0,%1,%2,%3}, [%4];\n"
        : "=f"(v.x), "=f"(v.y), "=f"(v.z), "=f"(v.w) : "l"(p));
    return v;
}

static __device__ __forceinline__ void qd_stcs_f4(float4* p, float4 v) {
    asm volatile("st.global.cs.v4.f32 [%0], {%1,%2,%3,%4};\n"
                 :: "l"(p), "f"(v.x), "f"(v.y), "f"(v.z), "f"(v.w));
}

static __device__ __forceinline__ uint2 qd_ldcs_u2(const uint2* p) {
    uint2 v;
    asm("ld.global.cs.v2.u32 {%0,%1}, [%2];\n"
        : "=r"(v.x), "=r"(v.y) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint32_t qd_ldcs_u32(const uint32_t* p) {
    uint32_t v;
    asm("ld.global.cs.u32 %0, [%1];\n" : "=r"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint16_t qd_ldcs_u16(const uint16_t* p) {
    uint16_t v;
    asm("ld.global.cs.u16 %0, [%1];\n" : "=h"(v) : "l"(p));
    return v;
}

static __device__ __forceinline__ uint8_t qd_ldcs_u8(const uint8_t* p) {
    uint32_t v;
    asm("ld.global.cs.u8 %0, [%1];\n" : "=r"(v) : "l"(p));
    return (uint8_t)v;
}

static __device__ __forceinline__ float qd_ldcs_f32(const float* p) {
    float v;
    asm("ld.global.cs.f32 %0, [%1];\n" : "=f"(v) : "l"(p));
    return v;
}

// Exact GGML quantization block binary layouts (packed)
struct __align__(2) QdBlockQ8_0 {
    uint16_t d;      // FP16 scale
    int8_t   qs[32]; // 32 signed 8-bit quants
};
static_assert(sizeof(QdBlockQ8_0) == 34, "QdBlockQ8_0 must be 34 bytes");

struct __align__(2) QdBlockQ5_1 {
    uint16_t d;      // FP16 scale
    uint16_t m;      // FP16 min
    uint8_t  qh[4];  // 5th bits (32 bits)
    uint8_t  qs[16]; // low 4 bits (32 nibbles)
};
static_assert(sizeof(QdBlockQ5_1) == 24, "QdBlockQ5_1 must be 24 bytes");

struct __align__(2) QdBlockQ2_K {
    uint8_t  scales[16];
    uint8_t  qs[64];
    uint16_t d;
    uint16_t dmin;
};
static_assert(sizeof(QdBlockQ2_K) == 84, "QdBlockQ2_K must be 84 bytes");

struct __align__(2) QdBlockQ3_K {
    uint8_t  hmask[32];
    uint8_t  qs[64];
    uint8_t  scales[12];
    uint16_t d;
};
static_assert(sizeof(QdBlockQ3_K) == 110, "QdBlockQ3_K must be 110 bytes");

struct __align__(2) QdBlockQ4_K {
    uint16_t d;          // super-block scale (FP16)
    uint16_t dmin;       // super-block min (FP16)
    uint8_t  scales[12]; // 6-bit packed scales & mins for 8 sub-blocks
    uint8_t  qs[128];    // 256 4-bit quants
};
static_assert(sizeof(QdBlockQ4_K) == 144, "QdBlockQ4_K must be 144 bytes");

struct __align__(2) QdBlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
static_assert(sizeof(QdBlockQ5_K) == 176, "QdBlockQ5_K must be 176 bytes");

struct __align__(2) QdBlockIQ4_NL {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(QdBlockIQ4_NL) == 18, "QdBlockIQ4_NL must be 18 bytes");

struct __align__(2) QdBlockQ6_K {
    uint8_t  ql[128];
    uint8_t  qh[64];
    int8_t   scales[16];
    uint16_t d;
};
static_assert(sizeof(QdBlockQ6_K) == 210, "QdBlockQ6_K must be 210 bytes");

struct __align__(2) QdBlockIQ4_XS {
    uint16_t d;
    uint16_t scales_h;
    uint8_t  scales_l[4];
    uint8_t  qs[128];
};
static_assert(sizeof(QdBlockIQ4_XS) == 136, "QdBlockIQ4_XS must be 136 bytes");

struct __align__(2) QdBlockQ2_0 {
    uint16_t d;
    uint8_t  qs[16];
};
static_assert(sizeof(QdBlockQ2_0) == 18, "QdBlockQ2_0 must be 18 bytes");

struct __align__(2) QdBlockIQ2_S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  scales[8];
};
static_assert(sizeof(QdBlockIQ2_S) == 82, "QdBlockIQ2_S must be 82 bytes");

struct __align__(2) QdBlockIQ3_XXS {
    uint16_t d;
    uint8_t  qs[96];
};
static_assert(sizeof(QdBlockIQ3_XXS) == 98, "QdBlockIQ3_XXS must be 98 bytes");

struct __align__(2) QdBlockIQ3_S {
    uint16_t d;
    uint8_t  qs[64];
    uint8_t  qh[8];
    uint8_t  signs[32];
    uint8_t  scales[4];
};
static_assert(sizeof(QdBlockIQ3_S) == 110, "QdBlockIQ3_S must be 110 bytes");

struct __align__(2) QdBlockW4NL64 {
    uint16_t d;
    uint8_t  qs[32];
};
static_assert(sizeof(QdBlockW4NL64) == 34, "QdBlockW4NL64 must be 34 bytes");

// Exact GGML IQ4_NL 16-entry nonlinear codebook (stored in __device__ L1/Tex read-only memory — NEVER __constant__,
// which 16-way serializes divergent warp nibble lookups on Volta sm_70!)
__device__ static const int8_t QD_IQ4_NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static __device__ __forceinline__ void qd_get_scale_min_k4(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

// Runtime context shared across .cu compilation units
struct QdRuntimeHandle {
    int num_gpus;
    int gpu_ids[4];
    int p2p_enabled;
    cudaStream_t compute_streams[4];
    cudaStream_t moe_stream2[4];
    cudaStream_t dma_streams[4];
    cudaEvent_t  dma_done[4][2];
    cudaEvent_t  comp_done[4][2];
    cudaEvent_t  mirror_done[4][2];
    cudaEvent_t  dma_ring_done[4][8];
    cudaEvent_t  pref_done[4];
    cudaEvent_t  moe_comp_done[4];
    cudaEvent_t  moe2_start[4];
    cudaEvent_t  moe2_done[4];
    int          moe_comp_recorded[4];
    cublasHandle_t cublas[4];
    cublasHandle_t moe_cublas2[4];
    // Per-GPU reusable FP16 scratch for 180 TFLOPS Volta cuBLAS HMMA.884 Prefill GEMM!
    half* d_w_fp16[4];
    size_t w_fp16_elems;
    half* d_x_fp16[4];
    size_t x_fp16_elems;
    // Per-GPU argmax scratch (256 partial max vals + indices + 1 final u32)
    float*    d_argmax_vals[4];
    uint32_t* d_argmax_idxs[4];
    // Per-GPU Split-K FlashDecoding scratch (M<=8, 24 heads x 16 splits x 256)
    float* d_attn_split_o[4];
    float* d_attn_split_ml[4]; // [2 * M * 24 * 16] (m_max, l_sum)
    // Lock-free pinned staging buffers for cross-QPI TP2 AllReduce & double-buffered cold DMA
    float* h_tp2_stage0;
    float* h_tp2_stage1;
    size_t tp2_stage_floats;
    uint8_t* h_cold_pin[4];
    size_t cold_pin_bytes;
    size_t cold_pin_cursor[4];
    // Per-GPU 4 MiB pinned ring for ZERO-STALL race-free small H2D uploads on compute_streams[g]!
    uint8_t* h_small_pin[4];
    size_t small_pin_bytes;
    size_t small_pin_cursor[4];
    // v16.0-B Dual-GPU Event-DAG CUDA Graph capture state (avoids cross-capture isolation waits!)
    int capturing_graph;
    int cap_seen_m10;
    int cap_seen_m00;
};

extern "C" void qd_fast_memcpy_mt(void* dst, const void* src, size_t bytes);
extern "C" void qd_unpack_fp16_to_f32_host_mt(const uint16_t* src, float* dst, size_t n);
extern "C" void qd_add_f32_into_fp16_host_mt(uint16_t* fp16_io, const float* add_f32, size_t n);
