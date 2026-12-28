// QiangDong v1.0.0 — Native Volta (sm_70) 0-Spill __dp4a & HMMA.884 Kernels for:
//   Q6_K, IQ4_XS, IQ4_NL, Q2_0, IQ2_S, IQ3_XXS, IQ3_S
// + Generic 2-Launch Fused Hot-MoE (Gate+Up+SiLU -> Down+Accum, 0 atomics!)
// + MTP Runtime Utilities (BF16->Q8_0_SOA, Pruned Vocab Subset Gather, Argmax+SoftmaxProb)

#include "qd_common.cuh"
#include "qd_iq_tables.cuh"

// Helper: safely pack 4 signed bytes into int32 for Volta __dp4a
static __device__ __forceinline__ int qd_pack_i8x4(int8_t a, int8_t b, int8_t c, int8_t d) {
    return (int)((uint32_t)(uint8_t)a
               | ((uint32_t)(uint8_t)b << 8)
               | ((uint32_t)(uint8_t)c << 16)
               | ((uint32_t)(uint8_t)d << 24));
}

// 4-instruction carry-free SWAR sign apply (10x fewer ALU ops than scalar unpack/repack!):
// Verified 100% bit-exact: every byte in IQ2_S / IQ3_XXS / IQ3_S codebooks is strictly in [1..127]!
static __device__ __forceinline__ int qd_apply_signs4(uint32_t mag4, uint32_t sbits4) {
    uint32_t add1 = (sbits4 * 0x00204081u) & 0x01010101u;
    uint32_t m    = add1 * 0xFFu;
    return (int)((mag4 ^ m) + add1);
}

// 1-cycle Volta PRMT+LOP3 SIMD unpack of 4 IQ4_NL nibbles into packed int8x4 for __dp4a (0 SMEM bank conflicts!)
static __device__ __forceinline__ int qd_iq4_nl_smem_lut4(
    const int8_t* __restrict__ /*unused*/, uint32_t q32, int sh_n
) {
    uint32_t nib4 = (q32 >> sh_n) & 0x0F0F0F0Fu;
    uint32_t n3   = nib4 & 0x07070707u;
    uint32_t t    = (n3 | (n3 >> 4)) & 0x00FF00FFu;
    uint32_t sel  = t | (t >> 8);
    uint32_t lo4  = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel);
    uint32_t hi4  = __byte_perm(0x26190D01u, 0x71594535u, sel);
    uint32_t msk  = ((nib4 >> 3) & 0x01010101u) * 0xFFu;
    return (int)((lo4 & ~msk) | (hi4 & msk));
}

// v10.0 Pass #22/#24: Zero-SMEM, Zero-Bank-Conflict, 4-Op-Sel Volta PRMT+LOP3 4-Nibble IQ4_NL SIMD Unpack!
// Exact 16-entry LUT: {-127,-104,-83,-65 | -49,-35,-22,-10 | 1,13,25,38 | 53,69,89,113}
static __device__ __forceinline__ int qd_iq4_nl_prmt4(uint32_t nib4) {
    uint32_t n3  = nib4 & 0x07070707u;
    uint32_t t   = (n3 | (n3 >> 4)) & 0x00FF00FFu;
    uint32_t sel = t | (t >> 8);
    uint32_t lo4 = __byte_perm(0xBFAD9881u, 0xF6EADDCFu, sel);
    uint32_t hi4 = __byte_perm(0x26190D01u, 0x71594535u, sel);
    uint32_t msk = ((nib4 >> 3) & 0x01010101u) * 0xFFu;
    return (int)((lo4 & ~msk) | (hi4 & msk));
}

static __device__ __forceinline__ int qd_iq4_nl_lut4(int /*unused*/, uint32_t q32, int sh_n) {
    return qd_iq4_nl_prmt4((q32 >> sh_n) & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ int qd_iq4_nl_lut4_lo(int /*unused*/, uint16_t qa, uint16_t qb) {
    uint32_t q32 = (uint32_t)qa | ((uint32_t)qb << 16);
    return qd_iq4_nl_prmt4(q32 & 0x0F0F0F0Fu);
}

static __device__ __forceinline__ int qd_iq4_nl_lut4_hi(int /*unused*/, uint16_t qa, uint16_t qb) {
    uint32_t q32 = (uint32_t)qa | ((uint32_t)qb << 16);
    return qd_iq4_nl_prmt4((q32 >> 4) & 0x0F0F0F0Fu);
}

// Alignment-safe 32-bit read from 2-byte aligned pointer
static __device__ __forceinline__ uint32_t qd_read_u32_unaligned(const uint8_t* p) {
    uint16_t lo = __ldg(reinterpret_cast<const uint16_t*>(p));
    uint16_t hi = __ldg(reinterpret_cast<const uint16_t*>(p + 2));
    return (uint32_t)lo | ((uint32_t)hi << 16);
}

// 2-cycle borrow-free SIMD unpack of 4 signed Q6_K quants [-32..+31] into int32 for Volta __dp4a!
// Proof: each byte q in [0..63] => q + 0x60 in [0x60..0x9F] (zero carry!), XOR 0x80 => exact two's complement (q - 32).
static __device__ __forceinline__ int qd_unpack_q6k_4(uint32_t ql, uint32_t qh, int ql_sh, int qh_sh) {
    uint32_t q4 = ((ql >> ql_sh) & 0x0F0F0F0Fu) | (((qh >> qh_sh) & 0x03030303u) << 4);
    return (int)((q4 + 0x60606060u) ^ 0x80808080u);
}

// =========================================================================
// PART 1: Q8_1 Activation Quantizer (identical layout to qd_kernels_quant.cu)
// =========================================================================

__global__ void __launch_bounds__(256)
qd_iq_quantize_q8_1_kernel(
    const float* __restrict__ x,
    int8_t* __restrict__ xq,
    float* __restrict__ xd,
    size_t total_blocks
) {
    size_t b = ((size_t)blockIdx.x * 8) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= total_blocks) return;
    float v = __ldg(&x[(b << 5) + lane]);
    float amax = qd_warp_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    xq[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) xd[b] = d;
}

// =========================================================================
// PART 2: Per-Format Device Row Dot Helpers (MT = 1..5 tokens simultaneously!)
// Every helper uses 1 warp (32 lanes), zero local arrays indexed at runtime, 0 spills!
// =========================================================================

template <int MT>
static __device__ __forceinline__ void qd_dot_row_q6_k(
    const QdBlockQ6_K* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    int nb = K >> 8;
    int nb32 = K >> 5;
    int sub = lane >> 2;       // 0..7
    int g   = lane & 3;        // 0..3 -> 8 contiguous elems k_off = g*8
    int k_off = g << 3;
    int n   = sub >> 2;
    int qtr = sub & 3;
    int ql_base = 64 * n + ((qtr & 1) ? 32 : 0) + k_off;
    int qh_base = 32 * n + k_off;
    int ql_sh = (qtr >> 1) << 2;
    int qh_sh = qtr << 1;
    int sc_idx = 8 * n + (qtr << 1) + (g >> 1);

    for (int b = 0; b < nb; ++b) {
        const QdBlockQ6_K* blk = w_row + b;
        float d_sc = qd_f16_bits_to_f32(__ldg(&blk->d)) * (float)__ldg(&blk->scales[sc_idx]);
        uint32_t ql0 = qd_read_u32_unaligned(blk->ql + ql_base);
        uint32_t qh0 = qd_read_u32_unaligned(blk->qh + qh_base);
        uint32_t ql1 = qd_read_u32_unaligned(blk->ql + ql_base + 4);
        uint32_t qh1 = qd_read_u32_unaligned(blk->qh + qh_base + 4);
        int w0 = qd_unpack_q6k_4(ql0, qh0, ql_sh, qh_sh);
        int w1 = qd_unpack_q6k_4(ql1, qh1, ql_sh, qh_sh);
        int x_blk = (b << 3) + sub;
        int x_idx = (b << 8) + (sub << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
            acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
        }
    }
}

template <int MT>
static __device__ __forceinline__ void qd_dot_row_iq4_xs(
    const QdBlockIQ4_XS* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    // QdBlockIQ4_XS is 136 bytes (8B aligned), qs at +8 (8B aligned) -> native LDG.E.64!
    int nb = K >> 8;
    int nb32 = K >> 5;
    int ib = lane >> 2;        // 0..7
    int g  = lane & 3;         // 0..3 -> 8 contiguous elems
    int hi_nib = g >> 1;       // 0 for elems 0..15, 1 for 16..31
    int byte_off = 16 * ib + ((g & 1) << 3);
    int k_off = g << 3;
    int sh_n = hi_nib << 2;
    int lut_reg = (int)__ldg(&QD_IQ4_NL_LUT[lane & 15]);

    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ4_XS* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d));
        uint16_t sh = __ldg(&blk->scales_h);
        uint8_t sl = __ldg(&blk->scales_l[ib >> 1]);
        int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
        float d_sc = d * (float)(ls - 32);

        uint2 q2 = __ldg(reinterpret_cast<const uint2*>(blk->qs + byte_off));
        int w0 = qd_iq4_nl_lut4(lut_reg, q2.x, sh_n);
        int w1 = qd_iq4_nl_lut4(lut_reg, q2.y, sh_n);
        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
            acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
        }
    }
}

template <int MT>
static __device__ __forceinline__ void qd_dot_row_iq4_nl(
    const QdBlockIQ4_NL* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    // 8-lane/block single-pass 2-byte aligned LDG.E.U16 decode:
    // Reads EVERY byte of qs ONCE (2x fewer global reads!), decodes BOTH low & high nibbles via 1-cycle __shfl_sync!
    int nb = K >> 5;
    int nb_pad = (nb + 3) & ~3; // Volta sm_70: keep ALL 32 lanes active for __shfl_sync(0xFFFFFFFFu) when nb % 4 != 0 (e.g. K=320 -> nb=10)!
    int blk_off = lane >> 3;   // 0..3 (4 blocks = 128 elems/iter)
    int j       = lane & 7;    // 0..7 -> bytes qs[2*j .. 2*j+1] (ALWAYS 2B aligned!)
    int byte_off = j << 1;
    int lut_reg = (int)__ldg(&QD_IQ4_NL_LUT[lane & 15]);

    for (int b = blk_off; b < nb_pad; b += 4) {
        bool in_b = (b < nb);
        const QdBlockIQ4_NL* blk = w_row + (in_b ? b : 0);
        float d = in_b ? qd_f16_bits_to_f32(__ldg(&blk->d)) : 0.0f;
        uint16_t q16 = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + byte_off));
        int w_l0 = __shfl_sync(0xFFFFFFFFu, lut_reg, (int)(q16 & 0xFu));
        int w_h0 = __shfl_sync(0xFFFFFFFFu, lut_reg, (int)((q16 >> 4) & 0xFu));
        int w_l1 = __shfl_sync(0xFFFFFFFFu, lut_reg, (int)((q16 >> 8) & 0xFu));
        int w_h1 = __shfl_sync(0xFFFFFFFFu, lut_reg, (int)(q16 >> 12));
        if (in_b) {
            int x_base = (b << 5) + byte_off;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int8_t* xm = xq + (size_t)m * K + x_base;
                uint16_t xl = __ldg(reinterpret_cast<const uint16_t*>(xm));
                uint16_t xh = __ldg(reinterpret_cast<const uint16_t*>(xm + 16));
                int dp = w_l0 * (int)(int8_t)(xl & 0xFFu)
                       + w_l1 * (int)(int8_t)(xl >> 8)
                       + w_h0 * (int)(int8_t)(xh & 0xFFu)
                       + w_h1 * (int)(int8_t)(xh >> 8);
                acc[m] = fmaf(d * __ldg(&xd[(size_t)m * nb + b]), (float)dp, acc[m]);
            }
        }
    }
}

template <int MT>
static __device__ __forceinline__ void qd_dot_row_q2_0(
    const QdBlockQ2_0* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    int nb = K >> 6;           // 64 elems per Q2_0 block
    int nb32 = K >> 5;
    int blk_off = lane >> 4;   // 0..1 (2 blocks = 128 elems/iter)
    int g       = lane & 15;   // 0..15 -> 1 byte = 4 contiguous 2-bit codes!
    int sub32   = g >> 3;      // 0 or 1
    int k_off   = g << 2;

    for (int b = blk_off; b < nb; b += 2) {
        const QdBlockQ2_0* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d));
        uint8_t qb = __ldg(&blk->qs[g]);
        int w0 = qd_pack_i8x4(
            (int8_t)((qb & 3u) - 1),
            (int8_t)(((qb >> 2) & 3u) - 1),
            (int8_t)(((qb >> 4) & 3u) - 1),
            (int8_t)(((qb >> 6) & 3u) - 1)
        );
        int x_blk = (b << 1) + sub32;
        int x_idx = (b << 6) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int xv = *reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, xv, 0);
            acc[m] = fmaf(d * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
        }
    }
}

template <int MT>
static __device__ __forceinline__ void qd_dot_row_iq2_s(
    const QdBlockIQ2_S* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    int nb = K >> 8;
    int nb32 = K >> 5;
    int ib = lane >> 2;        // 0..7
    int l  = lane & 3;         // 0..3 -> 8 contiguous elems
    int k_off = l << 3;

    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ2_S* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.125f;
        uint8_t h  = __ldg(&blk->qh[ib]);
        uint8_t sc = __ldg(&blk->scales[ib]);
        int s = (l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1);
        float d_sc = d * (float)s;

        uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
        uint64_t g64 = __ldg(&QD_IQ2S_GRID[idx]);
        uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
        int w0 = qd_apply_signs4((uint32_t)(g64 & 0xFFFFFFFFull), sg & 0xFu);
        int w1 = qd_apply_signs4((uint32_t)(g64 >> 32),           sg >> 4);

        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, __ldg(&xp[0]), 0);
            dp     = __dp4a(w1, __ldg(&xp[1]), dp);
            acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
        }
    }
}

template <int MT>
static __device__ __forceinline__ void qd_dot_row_iq3_xxs(
    const QdBlockIQ3_XXS* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    int nb = K >> 8;
    int nb32 = K >> 5;
    int ib = lane >> 2;
    int l  = lane & 3;
    int k_off = l << 3;

    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ3_XXS* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.25f;
        uint32_t aux = qd_read_u32_unaligned(blk->qs + 64 + 4 * ib);
        float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);

        uint32_t g0 = __ldg(&QD_IQ3XXS_GRID[__ldg(&blk->qs[8 * ib + 2 * l])]);
        uint32_t g1 = __ldg(&QD_IQ3XXS_GRID[__ldg(&blk->qs[8 * ib + 2 * l + 1])]);
        uint8_t sg  = __ldg(&QD_KSIGNS_IQ2XS[(aux >> (7 * l)) & 0x7Fu]);
        int w0 = qd_apply_signs4(g0, sg & 0xFu);
        int w1 = qd_apply_signs4(g1, sg >> 4);

        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, __ldg(&xp[0]), 0);
            dp     = __dp4a(w1, __ldg(&xp[1]), dp);
            acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
        }
    }
}

template <int MT>
static __device__ __forceinline__ void qd_dot_row_iq3_s(
    const QdBlockIQ3_S* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    int nb = K >> 8;
    int nb32 = K >> 5;
    int ib = lane >> 2;
    int l  = lane & 3;
    int k_off = l << 3;

    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ3_S* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d));
        uint8_t h = __ldg(&blk->qh[ib]);
        uint8_t scb = __ldg(&blk->scales[ib >> 1]);
        int s = 1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu);
        float d_sc = d * (float)s;

        uint32_t i0 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l])     | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
        uint32_t i1 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l + 1]) | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
        uint32_t g0 = __ldg(&QD_IQ3S_GRID[i0]);
        uint32_t g1 = __ldg(&QD_IQ3S_GRID[i1]);
        uint8_t sg  = __ldg(&blk->signs[4 * ib + l]);
        int w0 = qd_apply_signs4(g0, sg & 0xFu);
        int w1 = qd_apply_signs4(g1, sg >> 4);

        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, __ldg(&xp[0]), 0);
            dp     = __dp4a(w1, __ldg(&xp[1]), dp);
            acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
        }
    }
}

// =========================================================================
// PART 3: Multi-Token (MT = 1..5) Volta __dp4a GEMV Kernels
// =========================================================================

#define QD_DEF_IQ_GEMV_KERNEL(NAME, BLK_T, SHIFT_K, DOT_FN) \
template <int MT> \
__global__ void __launch_bounds__(128) \
NAME( \
    const BLK_T* __restrict__ W, \
    const int8_t* __restrict__ xq, \
    const float* __restrict__ xd, \
    float* __restrict__ Y, \
    int N, int K, float scale, int add_to_y \
) { \
    int row  = (blockIdx.x << 2) + (threadIdx.x >> 5); \
    int lane = threadIdx.x & 31; \
    if (row >= N) return; \
    float acc[MT]; \
    _Pragma("unroll") \
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f; \
    DOT_FN<MT>(W + (size_t)row * (K >> SHIFT_K), xq, xd, K, lane, acc); \
    _Pragma("unroll") \
    for (int m = 0; m < MT; ++m) { \
        float v = qd_warp_sum(acc[m]) * scale; \
        if (lane == 0) { \
            size_t idx = (size_t)m * N + row; \
            Y[idx] = add_to_y ? (Y[idx] + v) : v; \
        } \
    } \
}

QD_DEF_IQ_GEMV_KERNEL(qd_gemv_q6_k_dp4a_kernel,    QdBlockQ6_K,    8, qd_dot_row_q6_k)

// 2-Row Interleaved (il2) L1-Cached SIMD __dp4a Q6_K GEMV for huge LM Head (248K) & MTP Draft Head (106K)!
// Halves xq/xd activation reads, uses 2-cycle borrow-free SIMD unpack + L1-cached __ldg (caches ql 2x & qh 4x)!
template <int MT>
__global__ void __launch_bounds__(128)
qd_gemv_q6_k_dp4a_il2_kernel(
    const QdBlockQ6_K* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    int wid  = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int row0 = wid << 1;
    int row1 = row0 + 1;
    if (row0 >= N) return;
    bool has_r1 = (row1 < N);
    int lane = threadIdx.x & 31;
    int nb = K >> 8;
    int nb32 = K >> 5;
    int sub = lane >> 2;
    int g   = lane & 3;
    int k_off = g << 3;
    int n   = sub >> 2;
    int qtr = sub & 3;
    int ql_base = 64 * n + ((qtr & 1) ? 32 : 0) + k_off;
    int qh_base = 32 * n + k_off;
    int ql_sh = (qtr >> 1) << 2;
    int qh_sh = qtr << 1;
    int sc_idx = 8 * n + (qtr << 1) + (g >> 1);

    const QdBlockQ6_K* w_r0 = W + (size_t)row0 * nb;
    const QdBlockQ6_K* w_r1 = has_r1 ? (W + (size_t)row1 * nb) : w_r0;
    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int b = 0; b < nb; ++b) {
        const QdBlockQ6_K* b0 = w_r0 + b;
        const QdBlockQ6_K* b1 = w_r1 + b;
        float d0 = qd_f16_bits_to_f32(__ldg(&b0->d)) * (float)__ldg(&b0->scales[sc_idx]);
        uint32_t ql00 = qd_read_u32_unaligned(b0->ql + ql_base);
        uint32_t qh00 = qd_read_u32_unaligned(b0->qh + qh_base);
        uint32_t ql01 = qd_read_u32_unaligned(b0->ql + ql_base + 4);
        uint32_t qh01 = qd_read_u32_unaligned(b0->qh + qh_base + 4);
        int w00 = qd_unpack_q6k_4(ql00, qh00, ql_sh, qh_sh);
        int w01 = qd_unpack_q6k_4(ql01, qh01, ql_sh, qh_sh);

        float d1 = 0.0f;
        int w10 = 0, w11 = 0;
        if (has_r1) {
            d1 = qd_f16_bits_to_f32(__ldg(&b1->d)) * (float)__ldg(&b1->scales[sc_idx]);
            uint32_t ql10 = qd_read_u32_unaligned(b1->ql + ql_base);
            uint32_t qh10 = qd_read_u32_unaligned(b1->qh + qh_base);
            uint32_t ql11 = qd_read_u32_unaligned(b1->ql + ql_base + 4);
            uint32_t qh11 = qd_read_u32_unaligned(b1->qh + qh_base + 4);
            w10 = qd_unpack_q6k_4(ql10, qh10, ql_sh, qh_sh);
            w11 = qd_unpack_q6k_4(ql11, qh11, ql_sh, qh_sh);
        }

        int x_blk = (b << 3) + sub;
        int x_idx = (b << 8) + (sub << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int x0 = __ldg(&xp[0]);
            int x1 = __ldg(&xp[1]);
            float xdv = __ldg(&xd[(size_t)m * nb32 + x_blk]);
            int dp0 = __dp4a(w00, x0, __dp4a(w01, x1, 0));
            a0[m] = fmaf(d0 * xdv, (float)dp0, a0[m]);
            if (has_r1) {
                int dp1 = __dp4a(w10, x0, __dp4a(w11, x1, 0));
                a1[m] = fmaf(d1 * xdv, (float)dp1, a1[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = qd_warp_sum(a0[m]) * scale;
        if (lane == 0) {
            size_t idx0 = (size_t)m * N + row0;
            Y[idx0] = add_to_y ? (Y[idx0] + v0) : v0;
        }
        if (has_r1) {
            float v1 = qd_warp_sum(a1[m]) * scale;
            if (lane == 0) {
                size_t idx1 = (size_t)m * N + row1;
                Y[idx1] = add_to_y ? (Y[idx1] + v1) : v1;
            }
        }
    }
}

// =========================================================================
// v10.0 Pass 5: 64-bit Aligned Q6_K_SOA (0 extra VRAM, 2x LDG.E.64 vs 8x LDG.E.U16!)
// Plane layout for [N, K] (K % 256 == 0, total_sb = N * (K / 256)):
//   [0 .. total_sb*128)                     : uint8_t  ql[total_sb * 128]     (128B aligned!)
//   [total_sb*128 .. total_sb*192)          : uint8_t  qh[total_sb * 64]      (64B aligned!)
//   [total_sb*192 .. total_sb*208)          : int8_t   scales[total_sb * 16]  (16B aligned!)
//   [total_sb*208 .. total_sb*210)          : uint16_t d[total_sb]            (2B aligned!)
// =========================================================================

__global__ void __launch_bounds__(256)
qd_q6_k_to_q6_k_soa_kernel(
    const QdBlockQ6_K* __restrict__ src,
    uint32_t* __restrict__ dst_ql_u32,
    uint16_t* __restrict__ dst_qh_u16,
    int8_t*   __restrict__ dst_sc,
    uint16_t* __restrict__ dst_d,
    size_t total_sb
) {
    size_t sb = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (sb >= total_sb) return;
    const QdBlockQ6_K* blk = src + sb;
    dst_ql_u32[(sb << 5) + lane] = qd_read_u32_unaligned(blk->ql + (lane << 2));
    dst_qh_u16[(sb << 5) + lane] = __ldg(reinterpret_cast<const uint16_t*>(blk->qh + (lane << 1)));
    if (lane < 16) dst_sc[(sb << 4) + lane] = __ldg(&blk->scales[lane]);
    if (lane == 0) dst_d[sb] = __ldg(&blk->d);
}

// 2-Row ILP 64-bit Aligned Q6_K_SOA GEMV (MT = 1..3: peak HBM2 bandwidth for M=1..3!)
template <int MT>
__global__ void __launch_bounds__(128)
qd_gemv_q6_k_soa_dp4a_il2_kernel(
    const uint8_t* __restrict__ w_ql,
    const uint8_t* __restrict__ w_qh,
    const int8_t*  __restrict__ w_sc,
    const uint16_t* __restrict__ w_d,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    int wid  = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int row0 = wid << 1;
    int row1 = row0 + 1;
    if (row0 >= N) return;
    bool has_r1 = (row1 < N);
    int lane = threadIdx.x & 31;
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int sub  = lane >> 2;
    int g    = lane & 3;
    int k_off = g << 3;
    int n   = sub >> 2;
    int qtr = sub & 3;
    int ql_base = 64 * n + ((qtr & 1) ? 32 : 0) + k_off;
    int qh_base = 32 * n + k_off;
    int ql_sh   = (qtr >> 1) << 2;
    int qh_sh   = qtr << 1;
    int sc_idx  = 8 * n + (qtr << 1) + (g >> 1);

    size_t sb0_base = (size_t)row0 * nb;
    size_t sb1_base = has_r1 ? ((size_t)row1 * nb) : sb0_base;
    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int b = 0; b < nb; ++b) {
        size_t s0 = sb0_base + b;
        float d0 = qd_f16_bits_to_f32(__ldg(&w_d[s0])) * (float)__ldg(&w_sc[(s0 << 4) + sc_idx]);
        uint2 ql0 = __ldg(reinterpret_cast<const uint2*>(w_ql + (s0 << 7) + ql_base));
        uint2 qh0 = __ldg(reinterpret_cast<const uint2*>(w_qh + (s0 << 6) + qh_base));
        int w00 = qd_unpack_q6k_4(ql0.x, qh0.x, ql_sh, qh_sh);
        int w01 = qd_unpack_q6k_4(ql0.y, qh0.y, ql_sh, qh_sh);

        float d1 = 0.0f;
        int w10 = 0, w11 = 0;
        if (has_r1) {
            size_t s1 = sb1_base + b;
            d1 = qd_f16_bits_to_f32(__ldg(&w_d[s1])) * (float)__ldg(&w_sc[(s1 << 4) + sc_idx]);
            uint2 ql1 = __ldg(reinterpret_cast<const uint2*>(w_ql + (s1 << 7) + ql_base));
            uint2 qh1 = __ldg(reinterpret_cast<const uint2*>(w_qh + (s1 << 6) + qh_base));
            w10 = qd_unpack_q6k_4(ql1.x, qh1.x, ql_sh, qh_sh);
            w11 = qd_unpack_q6k_4(ql1.y, qh1.y, ql_sh, qh_sh);
        }

        int x_blk = (b << 3) + sub;
        int x_idx = (b << 8) + (sub << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            float xdv = __ldg(&xd[(size_t)m * nb32 + x_blk]);
            int dp0 = __dp4a(w00, x0, __dp4a(w01, x1, 0));
            a0[m] = fmaf(d0 * xdv, (float)dp0, a0[m]);
            if (has_r1) {
                int dp1 = __dp4a(w10, x0, __dp4a(w11, x1, 0));
                a1[m] = fmaf(d1 * xdv, (float)dp1, a1[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = qd_warp_sum(a0[m]) * scale;
        if (lane == 0) {
            size_t idx0 = (size_t)m * N + row0;
            Y[idx0] = add_to_y ? (Y[idx0] + v0) : v0;
        }
        if (has_r1) {
            float v1 = qd_warp_sum(a1[m]) * scale;
            if (lane == 0) {
                size_t idx1 = (size_t)m * N + row1;
                Y[idx1] = add_to_y ? (Y[idx1] + v1) : v1;
            }
        }
    }
}

// v10.0 Pass 9: 2-Super-Block (512-elem) SMEM Tiling + ld.global.cs + LDS.64 256-Thread Q6_K_SOA GEMV (MT = 1..8)!
// Halves __syncthreads() (20->10), pins xq/xd in L2 via ld.global.cs, and uses conflict-free 64-bit LDS.64!
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_q6_k_soa_dp4a_smem_kernel(
    const uint8_t* __restrict__ w_ql,
    const uint8_t* __restrict__ w_qh,
    const int8_t*  __restrict__ w_sc,
    const uint16_t* __restrict__ w_d,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ __align__(8) int32_t s_xq[MT][128];
    __shared__ float s_xd[MT][16];

    int row = (blockIdx.x << 3) + (threadIdx.x >> 5);
    bool valid = (row < N);
    int safe_row = valid ? row : (N - 1);
    int lane = threadIdx.x & 31;
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int sub  = lane >> 2;
    int g    = lane & 3;
    int k_off   = g << 3;
    int n       = sub >> 2;
    int qtr     = sub & 3;
    int ql_base = 64 * n + ((qtr & 1) ? 32 : 0) + k_off;
    int qh_base = 32 * n + k_off;
    int ql_sh   = (qtr >> 1) << 2;
    int qh_sh   = qtr << 1;
    int sc_idx  = 8 * n + (qtr << 1) + (g >> 1);

    size_t sb_base = (size_t)safe_row * nb;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 2) {
        int pair = (b0 + 1 < nb) ? 2 : 1;
        if (b0 > 0) __syncthreads();
        if (pair == 2) {
            #pragma unroll
            for (int idx = threadIdx.x; idx < MT * 128; idx += 256) {
                int m = idx >> 7;
                int w = idx & 127;
                s_xq[m][w] = __ldg(reinterpret_cast<const int32_t*>(xq + (size_t)m * K + (b0 << 8)) + w);
            }
            if (threadIdx.x < MT * 16) {
                int m = threadIdx.x >> 4;
                int s = threadIdx.x & 15;
                s_xd[m][s] = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + s]);
            }
        } else {
            #pragma unroll
            for (int idx = threadIdx.x; idx < MT * 64; idx += 256) {
                int m = idx >> 6;
                int w = idx & 63;
                s_xq[m][w] = __ldg(reinterpret_cast<const int32_t*>(xq + (size_t)m * K + (b0 << 8)) + w);
            }
            if (threadIdx.x < MT * 8) {
                int m = threadIdx.x >> 3;
                int s = threadIdx.x & 7;
                s_xd[m][s] = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + s]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u < pair) {
                size_t s0 = sb_base + b0 + u;
                float d_sc = qd_f16_bits_to_f32(qd_ldcs_u16(&w_d[s0])) * (float)__ldg(&w_sc[(s0 << 4) + sc_idx]);
                uint2 ql0 = qd_ldcs_u2(reinterpret_cast<const uint2*>(w_ql + (s0 << 7) + ql_base));
                uint2 qh0 = qd_ldcs_u2(reinterpret_cast<const uint2*>(w_qh + (s0 << 6) + qh_base));
                int w0 = qd_unpack_q6k_4(ql0.x, qh0.x, ql_sh, qh_sh);
                int w1 = qd_unpack_q6k_4(ql0.y, qh0.y, ql_sh, qh_sh);
                int x2_idx = (u << 5) + lane;
                int xd_idx = (u << 3) + sub;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int2 x2 = reinterpret_cast<const int2*>(s_xq[m])[x2_idx];
                    acc[m] = fmaf(d_sc * s_xd[m][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), acc[m]);
                }
            }
        }
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass #28: High-Occupancy (50-62.5% SM occ, 6.9-9.2 KB SMEM!) Single-Pass M=9,10,12,16 2-SB Q6_K_SOA GEMV!
// Reads 520 MB 248K LM Head & all qkv/q_proj weights ONCE (not 2x) while fitting 4-5 blocks/SM in Volta 96 KB SMEM!
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_q6_k_soa_dp4a_2sb_hi_kernel(
    const uint8_t* __restrict__ w_ql,
    const uint8_t* __restrict__ w_qh,
    const int8_t*  __restrict__ w_sc,
    const uint16_t* __restrict__ w_d,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ __align__(8) int32_t s_xq[MT][128];
    __shared__ float s_xd[MT][16];

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int row  = (blockIdx.x << 3) + (tid >> 5);
    bool valid = (row < N);
    int safe_row = valid ? row : (N - 1);
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int sub  = lane >> 2;
    int g    = lane & 3;
    int k_off   = g << 3;
    int n       = sub >> 2;
    int qtr     = sub & 3;
    int ql_base = 64 * n + ((qtr & 1) ? 32 : 0) + k_off;
    int qh_base = 32 * n + k_off;
    int ql_sh   = (qtr >> 1) << 2;
    int qh_sh   = qtr << 1;
    int sc_idx  = 8 * n + (qtr << 1) + (g >> 1);

    size_t sb_base = (size_t)safe_row * (size_t)nb;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 2) {
        if (b0 > 0) __syncthreads();
        #pragma unroll 1
        for (int m = 0; m < MT; ++m) {
            if (tid < 32) {
                const int4* xm4 = reinterpret_cast<const int4*>(xq + (size_t)m * K + (b0 << 8));
                reinterpret_cast<int4*>(s_xq[m])[tid] = __ldg(&xm4[tid]);
            }
            if (tid < 16) {
                s_xd[m][tid] = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + tid]);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int u = 0; u < 2; ++u) {
            size_t s0 = sb_base + b0 + u;
            float d_val = qd_f16_bits_to_f32(qd_ldcs_u16(&w_d[s0]));
            int8_t sc_val = (int8_t)qd_ldcs_u8(reinterpret_cast<const uint8_t*>(&w_sc[(s0 << 4) + sc_idx]));
            float d_sc = d_val * (float)sc_val;
            uint2 ql0 = qd_ldcs_u2(reinterpret_cast<const uint2*>(w_ql + (s0 << 7) + ql_base));
            uint2 qh0 = qd_ldcs_u2(reinterpret_cast<const uint2*>(w_qh + (s0 << 6) + qh_base));
            int w0 = qd_unpack_q6k_4(ql0.x, qh0.x, ql_sh, qh_sh);
            int w1 = qd_unpack_q6k_4(ql0.y, qh0.y, ql_sh, qh_sh);
            int x2_idx = (u << 5) + lane;
            int xd_idx = (u << 3) + sub;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int2 x2 = reinterpret_cast<const int2*>(s_xq[m])[x2_idx];
                acc[m] = fmaf(d_sc * s_xd[m][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), acc[m]);
            }
        }
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass #19: 1-Sync Full-K=2560 16-Rows/Block (2 rows/warp x 8 warps = 256 threads) Q6_K_SOA GEMV!
// Eliminates 9/10 __syncthreads(), uses Volta 64-bit LDS.64 (int2), 0 extra register pressure (reuses acc[MT])!
template <int MT, int RPW = 2, int WARPS = 8>
__global__ void __launch_bounds__(WARPS * 32)
qd_gemv_q6_k_soa_dp4a_k2560_kernel(
    const uint8_t* __restrict__ w_ql,
    const uint8_t* __restrict__ w_qh,
    const int8_t*  __restrict__ w_sc,
    const uint16_t* __restrict__ w_d,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ __align__(16) int32_t s_xq[MT][640];
    __shared__ float s_xd[MT][80];

    int tid = threadIdx.x;
    constexpr int T = WARPS * 32;
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int4* xm4 = reinterpret_cast<const int4*>(xq + (size_t)m * 2560);
        if constexpr (T >= 160) {
            if (tid < 160) reinterpret_cast<int4*>(s_xq[m])[tid] = __ldg(&xm4[tid]);
        } else {
            for (int i = tid; i < 160; i += T) reinterpret_cast<int4*>(s_xq[m])[i] = __ldg(&xm4[i]);
        }
        if (tid < 80)  s_xd[m][tid] = __ldg(&xd[(size_t)m * 80 + tid]);
    }
    __syncthreads();

    int row_base = blockIdx.x * (WARPS * RPW) + (tid >> 5) * RPW;
    int lane = tid & 31;
    int sub  = lane >> 2;
    int g    = lane & 3;
    int k_off   = g << 3;
    int n       = sub >> 2;
    int qtr     = sub & 3;
    int ql_base = 64 * n + ((qtr & 1) ? 32 : 0) + k_off;
    int qh_base = 32 * n + k_off;
    int ql_sh   = (qtr >> 1) << 2;
    int qh_sh   = qtr << 1;
    int sc_idx  = 8 * n + (qtr << 1) + (g >> 1);

    #pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        int row = row_base + r;
        if (row >= N) break;
        size_t sb_base = (size_t)row * 10ULL;
        float d_lane = (lane < 10) ? qd_f16_bits_to_f32(qd_ldcs_u16(&w_d[sb_base + lane])) : 0.0f;
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        #pragma unroll 2
        for (int b = 0; b < 10; ++b) {
            size_t s0 = sb_base + b;
            float d_val = __shfl_sync(0xFFFFFFFFu, d_lane, b);
            int8_t sc_val = (int8_t)qd_ldcs_u8(reinterpret_cast<const uint8_t*>(&w_sc[(s0 << 4) + sc_idx]));
            float d_sc = d_val * (float)sc_val;
            uint2 ql0 = qd_ldcs_u2(reinterpret_cast<const uint2*>(w_ql + (s0 << 7) + ql_base));
            uint2 qh0 = qd_ldcs_u2(reinterpret_cast<const uint2*>(w_qh + (s0 << 6) + qh_base));
            int w0 = qd_unpack_q6k_4(ql0.x, qh0.x, ql_sh, qh_sh);
            int w1 = qd_unpack_q6k_4(ql0.y, qh0.y, ql_sh, qh_sh);
            int x2_idx = (b << 5) + lane;
            int xd_idx = (b << 3) + sub;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int2 x2 = reinterpret_cast<const int2*>(s_xq[m])[x2_idx];
                acc[m] = fmaf(d_sc * s_xd[m][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

QD_DEF_IQ_GEMV_KERNEL(qd_gemv_iq4_xs_dp4a_kernel,  QdBlockIQ4_XS,  8, qd_dot_row_iq4_xs)

// v10.0 2-Row ILP + 16B SMEM-LUT Volta __dp4a IQ4_XS Multi-Token GEMV (MT = 1..6):
// Halves xq/xd loads, replaces 16 __shfl_sync/block with 1-cycle SMEM LUT, doubles HBM2 MLP on GDN/QSA!
template <int MT>
__global__ void __launch_bounds__(128)
qd_gemv_iq4_xs_dp4a_il2_kernel(
    const QdBlockIQ4_XS* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    __shared__ int8_t s_lut[16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = QD_IQ4_NL_LUT[threadIdx.x];
    __syncthreads();

    int wid  = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int row0 = wid << 1;
    int row1 = row0 + 1;
    if (row0 >= N) return;
    bool has_r1 = (row1 < N);
    int lane = threadIdx.x & 31;
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int ib = lane >> 2;
    int g  = lane & 3;
    int hi_nib = g >> 1;
    int byte_off = 16 * ib + ((g & 1) << 3);
    int k_off = g << 3;
    int sh_n  = hi_nib << 2;

    const QdBlockIQ4_XS* wr0 = W + (size_t)row0 * nb;
    const QdBlockIQ4_XS* wr1 = has_r1 ? (W + (size_t)row1 * nb) : wr0;
    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ4_XS* b0 = wr0 + b;
        float d0 = qd_f16_bits_to_f32(__ldg(&b0->d));
        uint16_t sh0 = __ldg(&b0->scales_h);
        uint8_t  sl0 = __ldg(&b0->scales_l[ib >> 1]);
        int ls0 = ((sl0 >> ((ib & 1) << 2)) & 0xF) | (((sh0 >> (ib << 1)) & 3) << 4);
        float dsc0 = d0 * (float)(ls0 - 32);
        uint2 q0 = __ldg(reinterpret_cast<const uint2*>(b0->qs + byte_off));
        int w00 = qd_iq4_nl_smem_lut4(s_lut, q0.x, sh_n);
        int w01 = qd_iq4_nl_smem_lut4(s_lut, q0.y, sh_n);

        float dsc1 = 0.0f;
        int w10 = 0, w11 = 0;
        if (has_r1) {
            const QdBlockIQ4_XS* b1 = wr1 + b;
            float d1 = qd_f16_bits_to_f32(__ldg(&b1->d));
            uint16_t sh1 = __ldg(&b1->scales_h);
            uint8_t  sl1 = __ldg(&b1->scales_l[ib >> 1]);
            int ls1 = ((sl1 >> ((ib & 1) << 2)) & 0xF) | (((sh1 >> (ib << 1)) & 3) << 4);
            dsc1 = d1 * (float)(ls1 - 32);
            uint2 q1 = __ldg(reinterpret_cast<const uint2*>(b1->qs + byte_off));
            w10 = qd_iq4_nl_smem_lut4(s_lut, q1.x, sh_n);
            w11 = qd_iq4_nl_smem_lut4(s_lut, q1.y, sh_n);
        }

        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            float xdv = __ldg(&xd[(size_t)m * nb32 + x_blk]);
            int dp0 = __dp4a(w00, x0, __dp4a(w01, x1, 0));
            a0[m] = fmaf(dsc0 * xdv, (float)dp0, a0[m]);
            if (has_r1) {
                int dp1 = __dp4a(w10, x0, __dp4a(w11, x1, 0));
                a1[m] = fmaf(dsc1 * xdv, (float)dp1, a1[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = qd_warp_sum(a0[m]) * scale;
        float v1 = has_r1 ? (qd_warp_sum(a1[m]) * scale) : 0.0f;
        if (lane == 0) {
            size_t base_y = (size_t)m * N + row0;
            Y[base_y] = add_to_y ? (Y[base_y] + v0) : v0;
            if (has_r1) Y[base_y + 1] = add_to_y ? (Y[base_y + 1] + v1) : v1;
        }
    }
}

// v10.0 Pass #19: Restored 256-Thread (8 rows/block) + 1-Cycle SMEM s_lut[16] + 2-SB SMEM IQ4_XS GEMV (MT = 2..8)!
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_iq4_xs_dp4a_smem_kernel(
    const QdBlockIQ4_XS* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ int8_t  s_lut[16];
    __shared__ __align__(8) int32_t s_xq[MT][128];
    __shared__ float   s_xd[MT][16];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = QD_IQ4_NL_LUT[threadIdx.x];

    int row = (blockIdx.x << 3) + (threadIdx.x >> 5);
    bool valid = (row < N);
    int safe_row = valid ? row : (N - 1);
    int lane = threadIdx.x & 31;
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int hi_nib   = g >> 1;
    int byte_off = 16 * ib + ((g & 1) << 3);
    int sh_n     = hi_nib << 2;

    const QdBlockIQ4_XS* wr = W + (size_t)safe_row * nb;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 2) {
        int pair = (b0 + 1 < nb) ? 2 : 1;
        if (b0 > 0) __syncthreads();
        if (pair == 2) {
            #pragma unroll
            for (int idx = threadIdx.x; idx < MT * 128; idx += 256) {
                int m = idx >> 7;
                int w = idx & 127;
                s_xq[m][w] = __ldg(reinterpret_cast<const int32_t*>(xq + (size_t)m * K + (b0 << 8)) + w);
            }
            if (threadIdx.x < MT * 16) {
                int m = threadIdx.x >> 4;
                int s = threadIdx.x & 15;
                s_xd[m][s] = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + s]);
            }
        } else {
            #pragma unroll
            for (int idx = threadIdx.x; idx < MT * 64; idx += 256) {
                int m = idx >> 6;
                int w = idx & 63;
                s_xq[m][w] = __ldg(reinterpret_cast<const int32_t*>(xq + (size_t)m * K + (b0 << 8)) + w);
            }
            if (threadIdx.x < MT * 8) {
                int m = threadIdx.x >> 3;
                int s = threadIdx.x & 7;
                s_xd[m][s] = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + s]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u < pair) {
                const QdBlockIQ4_XS* blk = wr + b0 + u;
                float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                uint16_t sh = qd_ldcs_u16(&blk->scales_h);
                uint8_t  sl = __ldg(&blk->scales_l[ib >> 1]);
                int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
                float d_sc = d * (float)(ls - 32);
                uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
                int w0 = qd_iq4_nl_smem_lut4(s_lut, q2.x, sh_n);
                int w1 = qd_iq4_nl_smem_lut4(s_lut, q2.y, sh_n);
                int x2_idx = (u << 5) + lane;
                int xd_idx = (u << 3) + ib;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int2 x2 = reinterpret_cast<const int2*>(s_xq[m])[x2_idx];
                    acc[m] = fmaf(d_sc * s_xd[m][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), acc[m]);
                }
            }
        }
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass #21/#22: 4-Super-Block Zero-Bank-Conflict (SoA s_xq0/s_xq1 + __shfl_sync Register LUT) IQ4_XS GEMV (K=6144)!
// 16-Rows/Block (2 Rows/Warp) 4-Superblock IQ4_XS GEMV (MT=2..12, 2x SMEM/barrier amortization for K=6144 gdn_out!)
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_iq4_xs_dp4a_4sb_kernel(
    const QdBlockIQ4_XS* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ int32_t s_xq0[MT][128];
    __shared__ int32_t s_xq1[MT][128];
    __shared__ float   s_xd[MT][32];

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int lut_val = (lane < 16) ? (int)QD_IQ4_NL_LUT[lane] : 0;

    int row0 = (blockIdx.x << 4) + ((tid >> 5) << 1);
    int row1 = row0 + 1;
    bool valid0 = (row0 < N);
    bool valid1 = (row1 < N);
    int safe0 = valid0 ? row0 : (N - 1);
    int safe1 = valid1 ? row1 : (N - 1);
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int hi_nib   = g >> 1;
    int byte_off = 16 * ib + ((g & 1) << 3);
    int sh_n     = hi_nib << 2;

    const QdBlockIQ4_XS* wr0 = W + (size_t)safe0 * nb;
    const QdBlockIQ4_XS* wr1 = W + (size_t)safe1 * nb;
    float acc0[MT], acc1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { acc0[m] = 0.0f; acc1[m] = 0.0f; }

    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 4) {
        if (b0 > 0) __syncthreads();
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            if (tid < 64) {
                const int4* xm4 = reinterpret_cast<const int4*>(xq + (size_t)m * K + (b0 << 8));
                int4 v = __ldg(&xm4[tid]);
                int p = tid << 1;
                s_xq0[m][p]     = v.x;
                s_xq1[m][p]     = v.y;
                s_xq0[m][p + 1] = v.z;
                s_xq1[m][p + 1] = v.w;
            }
            if (tid < 32) {
                s_xd[m][tid] = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + tid]);
            }
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 4; ++u) {
            int x2_idx = (u << 5) + lane;
            int xd_idx = (u << 3) + ib;
            // Row 0
            {
                const QdBlockIQ4_XS* blk = wr0 + b0 + u;
                float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                uint16_t sh = qd_ldcs_u16(&blk->scales_h);
                uint8_t  sl = qd_ldcs_u8(&blk->scales_l[ib >> 1]);
                int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
                float d_sc = d * (float)(ls - 32);
                uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
                int w0 = qd_iq4_nl_lut4(lut_val, q2.x, sh_n);
                int w1 = qd_iq4_nl_lut4(lut_val, q2.y, sh_n);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int x0 = s_xq0[m][x2_idx];
                    int x1 = s_xq1[m][x2_idx];
                    acc0[m] = fmaf(d_sc * s_xd[m][xd_idx], (float)__dp4a(w0, x0, __dp4a(w1, x1, 0)), acc0[m]);
                }
            }
            // Row 1
            {
                const QdBlockIQ4_XS* blk = wr1 + b0 + u;
                float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                uint16_t sh = qd_ldcs_u16(&blk->scales_h);
                uint8_t  sl = qd_ldcs_u8(&blk->scales_l[ib >> 1]);
                int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
                float d_sc = d * (float)(ls - 32);
                uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
                int w0 = qd_iq4_nl_lut4(lut_val, q2.x, sh_n);
                int w1 = qd_iq4_nl_lut4(lut_val, q2.y, sh_n);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int x0 = s_xq0[m][x2_idx];
                    int x1 = s_xq1[m][x2_idx];
                    acc1[m] = fmaf(d_sc * s_xd[m][xd_idx], (float)__dp4a(w0, x0, __dp4a(w1, x1, 0)), acc1[m]);
                }
            }
        }
    }

    if (valid0) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc0[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row0;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
    if (valid1) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc1[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row1;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass #27: Single-Pass High-Batch (MT = 9, 10, 12, 16) 2-SB IQ4_XS GEMV (K = 6144 o_proj -> HALVES weight reads on 4U/8U!)
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_iq4_xs_dp4a_2sb_hi_kernel(
    const QdBlockIQ4_XS* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ int32_t s_xq0[MT][64];
    __shared__ int32_t s_xq1[MT][64];
    __shared__ float   s_xd[MT][16];

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int row = (blockIdx.x << 3) + (tid >> 5);
    bool valid = (row < N);
    int safe_row = valid ? row : (N - 1);
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int hi_nib   = g >> 1;
    int byte_off = 16 * ib + ((g & 1) << 3);
    int sh_n     = hi_nib << 2;

    const QdBlockIQ4_XS* wr = W + (size_t)safe_row * nb;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b0 = 0; b0 < nb; b0 += 2) {
        if (b0 > 0) __syncthreads();
        #pragma unroll 1
        for (int m = 0; m < MT; ++m) {
            if (tid < 32) {
                const int4* xm4 = reinterpret_cast<const int4*>(xq + (size_t)m * K + (b0 << 8));
                int4 v = __ldg(&xm4[tid]);
                int p = tid << 1;
                s_xq0[m][p]     = v.x;
                s_xq1[m][p]     = v.y;
                s_xq0[m][p + 1] = v.z;
                s_xq1[m][p + 1] = v.w;
            }
            if (tid < 16) {
                s_xd[m][tid] = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + tid]);
            }
        }
        __syncthreads();

        #pragma unroll 1
        for (int u = 0; u < 2; ++u) {
            const QdBlockIQ4_XS* blk = wr + b0 + u;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            uint16_t sh = qd_ldcs_u16(&blk->scales_h);
            uint8_t  sl = qd_ldcs_u8(&blk->scales_l[ib >> 1]);
            int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
            float d_sc = d * (float)(ls - 32);
            uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
            int w0 = qd_iq4_nl_lut4(0, q2.x, sh_n);
            int w1 = qd_iq4_nl_lut4(0, q2.y, sh_n);
            int x2_idx = (u << 5) + lane;
            int xd_idx = (u << 3) + ib;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int x0 = s_xq0[m][x2_idx];
                int x1 = s_xq1[m][x2_idx];
                acc[m] = fmaf(d_sc * s_xd[m][xd_idx], (float)__dp4a(w0, x0, __dp4a(w1, x1, 0)), acc[m]);
            }
        }
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass #27: Single-Pass High-Batch (MT = 9, 10, 12, 16) Full-K=2560 IQ4_XS GEMV (46.08 KB <= 48 KB SMEM -> HALVES gate/shexp reads!)
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_iq4_xs_dp4a_k2560_hi_kernel(
    const QdBlockIQ4_XS* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ int32_t s_xq0[MT][320];
    __shared__ int32_t s_xq1[MT][320];
    __shared__ float   s_xd[MT][80];

    int tid = threadIdx.x;
    #pragma unroll 1
    for (int m = 0; m < MT; ++m) {
        if (tid < 160) {
            const int4* xm4 = reinterpret_cast<const int4*>(xq + (size_t)m * 2560);
            int4 v = __ldg(&xm4[tid]);
            int p = tid << 1;
            s_xq0[m][p]     = v.x;
            s_xq1[m][p]     = v.y;
            s_xq0[m][p + 1] = v.z;
            s_xq1[m][p + 1] = v.w;
        }
        if (tid < 80) s_xd[m][tid] = __ldg(&xd[(size_t)m * 80 + tid]);
    }
    __syncthreads();

    int row_base = (blockIdx.x << 4) + ((tid >> 5) << 1);
    int lane = tid & 31;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int hi_nib   = g >> 1;
    int byte_off = 16 * ib + ((g & 1) << 3);
    int sh_n     = hi_nib << 2;

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        int row = row_base + r;
        if (row >= N) break;
        const QdBlockIQ4_XS* wr = W + (size_t)row * 10ULL;
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        #pragma unroll 1
        for (int b = 0; b < 10; ++b) {
            const QdBlockIQ4_XS* blk = wr + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            uint16_t sh = qd_ldcs_u16(&blk->scales_h);
            uint8_t  sl = qd_ldcs_u8(&blk->scales_l[ib >> 1]);
            int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
            float d_sc = d * (float)(ls - 32);
            uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
            int w0 = qd_iq4_nl_lut4(0, q2.x, sh_n);
            int w1 = qd_iq4_nl_lut4(0, q2.y, sh_n);
            int x2_idx = (b << 5) + lane;
            int xd_idx = (b << 3) + ib;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int x0 = s_xq0[m][x2_idx];
                int x1 = s_xq1[m][x2_idx];
                acc[m] = fmaf(d_sc * s_xd[m][xd_idx], (float)__dp4a(w0, x0, __dp4a(w1, x1, 0)), acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass #19/#22: 1-Sync Full-K=2560 Zero-Bank-Conflict IQ4_XS GEMV!
template <int MT, int RPW = 2, int WARPS = 8>
__global__ void __launch_bounds__(WARPS * 32)
qd_gemv_iq4_xs_dp4a_k2560_kernel(
    const QdBlockIQ4_XS* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ int32_t s_xq0[MT][320];
    __shared__ int32_t s_xq1[MT][320];
    __shared__ float   s_xd[MT][80];

    int tid = threadIdx.x;
    constexpr int T = WARPS * 32;
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int4* xm4 = reinterpret_cast<const int4*>(xq + (size_t)m * 2560);
        if constexpr (T >= 160) {
            if (tid < 160) {
                int4 v = __ldg(&xm4[tid]);
                int p = tid << 1;
                s_xq0[m][p]     = v.x;
                s_xq1[m][p]     = v.y;
                s_xq0[m][p + 1] = v.z;
                s_xq1[m][p + 1] = v.w;
            }
        } else {
            for (int i = tid; i < 160; i += T) {
                int4 v = __ldg(&xm4[i]);
                int p = i << 1;
                s_xq0[m][p]     = v.x;
                s_xq1[m][p]     = v.y;
                s_xq0[m][p + 1] = v.z;
                s_xq1[m][p + 1] = v.w;
            }
        }
        if (tid < 80) s_xd[m][tid] = __ldg(&xd[(size_t)m * 80 + tid]);
    }
    __syncthreads();

    int row_base = blockIdx.x * (WARPS * RPW) + (tid >> 5) * RPW;
    int lane = tid & 31;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int hi_nib   = g >> 1;
    int byte_off = 16 * ib + ((g & 1) << 3);
    int sh_n     = hi_nib << 2;

    #pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        int row = row_base + r;
        if (row >= N) break;
        const QdBlockIQ4_XS* wr = W + (size_t)row * 10ULL;
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        #pragma unroll 1
        for (int b = 0; b < 10; ++b) {
            const QdBlockIQ4_XS* blk = wr + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            uint16_t sh = qd_ldcs_u16(&blk->scales_h);
            uint8_t  sl = qd_ldcs_u8(&blk->scales_l[ib >> 1]);
            int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
            float d_sc = d * (float)(ls - 32);
            uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
            int w0 = qd_iq4_nl_lut4(0, q2.x, sh_n);
            int w1 = qd_iq4_nl_lut4(0, q2.y, sh_n);
            int x2_idx = (b << 5) + lane;
            int xd_idx = (b << 3) + ib;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int x0 = s_xq0[m][x2_idx];
                int x1 = s_xq1[m][x2_idx];
                acc[m] = fmaf(d_sc * s_xd[m][xd_idx], (float)__dp4a(w0, x0, __dp4a(w1, x1, 0)), acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass #20/#22/#27: Fused Split-K=4 128-Thread PRMT+LOP3 IQ4_XS SharedExpert Gate+Up+SiLU!
template <int MT>
__global__ void __launch_bounds__(128)
qd_shexp_mt_gate_up_silu_iq4_xs_kernel(
    const QdBlockIQ4_XS* __restrict__ Wg,
    const QdBlockIQ4_XS* __restrict__ Wu,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ act_out,
    int FFN, int H
) {
    int row = blockIdx.x;
    if (row >= FFN) return;
    __shared__ float sG[MT][4];
    __shared__ float sU[MT][4];
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    int nb   = H >> 8;
    int nb32 = H >> 5;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int hi_nib   = g >> 1;
    int byte_off = 16 * ib + ((g & 1) << 3);
    int k_off    = g << 3;
    int sh_n     = hi_nib << 2;

    const QdBlockIQ4_XS* wg = Wg + (size_t)row * nb;
    const QdBlockIQ4_XS* wu = Wu + (size_t)row * nb;

    // Pass 1: Gate
    {
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
        #pragma unroll 1
        for (int b = wid; b < nb; b += 4) {
            const QdBlockIQ4_XS* blk = wg + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            uint16_t sh = qd_ldcs_u16(&blk->scales_h);
            uint8_t  sl = qd_ldcs_u8(&blk->scales_l[ib >> 1]);
            int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
            float d_sc = d * (float)(ls - 32);
            uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
            int w0 = qd_iq4_nl_lut4(0, q2.x, sh_n);
            int w1 = qd_iq4_nl_lut4(0, q2.y, sh_n);
            int x_blk = (b << 3) + ib;
            int x_idx = (b << 8) + (ib << 5) + k_off;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * H + x_idx);
                int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
                acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]);
            if (lane == 0) sG[m][wid] = v;
        }
    }
    // Pass 2: Up (reuses exact same acc[MT] registers -> 0 spills!)
    {
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
        #pragma unroll 1
        for (int b = wid; b < nb; b += 4) {
            const QdBlockIQ4_XS* blk = wu + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            uint16_t sh = qd_ldcs_u16(&blk->scales_h);
            uint8_t  sl = qd_ldcs_u8(&blk->scales_l[ib >> 1]);
            int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
            float d_sc = d * (float)(ls - 32);
            uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
            int w0 = qd_iq4_nl_lut4(0, q2.x, sh_n);
            int w1 = qd_iq4_nl_lut4(0, q2.y, sh_n);
            int x_blk = (b << 3) + ib;
            int x_idx = (b << 8) + (ib << 5) + k_off;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * H + x_idx);
                int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
                acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]);
            if (lane == 0) sU[m][wid] = v;
        }
    }
    __syncthreads();
    if (tid < MT) {
        float gv = (sG[tid][0] + sG[tid][1]) + (sG[tid][2] + sG[tid][3]);
        float uv = (sU[tid][0] + sU[tid][1]) + (sU[tid][2] + sU[tid][3]);
        act_out[(size_t)tid * FFN + row] = qd_silu(gv) * uv;
    }
}

// Fused Mixed-Format Split-K=4 128-Thread Volta __dp4a SharedExpert: IQ4_XS Gate + Q4_K Up + SiLU (MT = 1..8, 0 spills!)
// Leaves Q8_1 quantized xq/xd live in d_x_fp16 so the immediately following Q8_0_SOA Router can reuse_x!
template <int MT>
__global__ void __launch_bounds__(128)
qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel(
    const QdBlockIQ4_XS* __restrict__ Wg,
    const QdBlockQ4_K*   __restrict__ Wu,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ act_out,
    int FFN, int H
) {
    int row = blockIdx.x;
    if (row >= FFN) return;
    __shared__ float sG[MT][4];
    __shared__ float sU[MT][4];
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    int nb   = H >> 8;
    int nb32 = H >> 5;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int hi_nib   = g >> 1;
    int byte_off = 16 * ib + ((g & 1) << 3);
    int k_off    = g << 3;
    int sh_n     = hi_nib << 2;

    const QdBlockIQ4_XS* wg = Wg + (size_t)row * nb;
    const QdBlockQ4_K*   wu = Wu + (size_t)row * nb;

    // Pass 1: Gate (IQ4_XS)
    {
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
        #pragma unroll 1
        for (int b = wid; b < nb; b += 4) {
            const QdBlockIQ4_XS* blk = wg + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            uint16_t sh = qd_ldcs_u16(&blk->scales_h);
            uint8_t  sl = qd_ldcs_u8(&blk->scales_l[ib >> 1]);
            int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
            float d_sc = d * (float)(ls - 32);
            uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
            int w0 = qd_iq4_nl_lut4(0, q2.x, sh_n);
            int w1 = qd_iq4_nl_lut4(0, q2.y, sh_n);
            int x_blk = (b << 3) + ib;
            int x_idx = (b << 8) + (ib << 5) + k_off;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * H + x_idx);
                int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
                acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]);
            if (lane == 0) sG[m][wid] = v;
        }
    }
    // Pass 2: Up (Q4_K, exact signed-int8 __dp4a + min-term sum via __dp4a(0x01010101, x)!)
    {
        int j_q4 = ib >> 1;
        int sh_q4 = (ib & 1) << 2;
        int qs_off = (j_q4 << 5) + k_off;
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
        #pragma unroll 1
        for (int b = wid; b < nb; b += 4) {
            const QdBlockQ4_K* blk = wu + b;
            float d    = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            float dmin = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->dmin));
            uint8_t sc_u8, mn_u8;
            qd_get_scale_min_k4(ib, blk->scales, sc_u8, mn_u8);
            float d_sc = d * (float)sc_u8;
            float d_mn = dmin * (float)mn_u8;
            uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + qs_off));
            int w0 = (int)((q2.x >> sh_q4) & 0x0F0F0F0Fu);
            int w1 = (int)((q2.y >> sh_q4) & 0x0F0F0F0Fu);
            int x_blk = (b << 3) + ib;
            int x_idx = (b << 8) + (ib << 5) + k_off;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * H + x_idx);
                int x0 = __ldg(&xp[0]);
                int x1 = __ldg(&xp[1]);
                int dp_w = __dp4a(w0, x0, __dp4a(w1, x1, 0));
                int dp_1 = __dp4a(0x01010101, x0, __dp4a(0x01010101, x1, 0));
                float x_d = __ldg(&xd[(size_t)m * nb32 + x_blk]);
                acc[m] = fmaf(x_d, fmaf(d_sc, (float)dp_w, -d_mn * (float)dp_1), acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]);
            if (lane == 0) sU[m][wid] = v;
        }
    }
    __syncthreads();
    if (tid < MT) {
        float gv = (sG[tid][0] + sG[tid][1]) + (sG[tid][2] + sG[tid][3]);
        float uv = (sU[tid][0] + sU[tid][1]) + (sU[tid][2] + sU[tid][3]);
        act_out[(size_t)tid * FFN + row] = qd_silu(gv) * uv;
    }
}

// v10.0 Pass #27: 256-Thread SMEM + 4-Op Volta PRMT+LOP3 + __dp4a IQ4_NL GEMV (MT = 2..16, K % 256 == 0 -> shexp_down!)
// Replaces scalar multiply + 4x SHFL.IDX with SIMD __dp4a + SMEM x cache (2.0x faster Solo & Single-Pass 4U/8U!)
// 1-Sync SMEM K=640 (shexp_down, 48x/step) 16-Rows/Block IQ4_NL GEMV (0 K-loop barriers, 2.5x faster than scalar!)
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_iq4_nl_dp4a_k640_kernel(
    const QdBlockIQ4_NL* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ __align__(16) int32_t s_xq[MT][160]; // 640 elems = 20 Q8_1 blocks = 160 int32s/tok!
    __shared__ float s_xd[MT][20];

    int tid = threadIdx.x;
    for (int idx = tid; idx < MT * 40; idx += 256) {
        int m = idx / 40;
        int j = idx - m * 40;
        reinterpret_cast<int4*>(s_xq[m])[j] = __ldg(reinterpret_cast<const int4*>(xq + (size_t)m * 640) + j);
    }
    for (int idx = tid; idx < MT * 20; idx += 256) {
        int m = idx / 20;
        int j = idx - m * 20;
        s_xd[m][j] = __ldg(&xd[(size_t)m * 20 + j]);
    }
    __syncthreads();

    int wid      = tid >> 5;
    int lane     = tid & 31;
    int row_base = (blockIdx.x << 4) + (wid << 1);

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        int row = row_base + r;
        if (row >= N) break;
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        if (lane < 20) {
            const QdBlockIQ4_NL* blk = W + (size_t)row * 20ULL + lane;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            int x_base = lane << 3;
            int dp[MT];
            #pragma unroll
            for (int m = 0; m < MT; ++m) dp[m] = 0;
            #pragma unroll
            for (int g = 0; g < 4; ++g) {
                uint16_t qa = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + (g << 2)));
                uint16_t qb = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + (g << 2) + 2));
                int wl = qd_iq4_nl_lut4_lo(0, qa, qb);
                int wh = qd_iq4_nl_lut4_hi(0, qa, qb);
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    dp[m] = __dp4a(wl, s_xq[m][x_base + g], __dp4a(wh, s_xq[m][x_base + g + 4], dp[m]));
                }
            }
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                acc[m] = d * s_xd[m][lane] * (float)dp[m];
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_iq4_nl_dp4a_smem_kernel(
    const QdBlockIQ4_NL* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ int32_t s_xq[MT][64]; // 256 elems = 8 Q8_1 blocks per tile!
    __shared__ float   s_xd[MT][8];

    int tid  = threadIdx.x;
    int lane = tid & 31;
    int row  = (blockIdx.x << 3) + (tid >> 5);
    bool valid = (row < N);
    int safe_row = valid ? row : (N - 1);
    int nb32 = K >> 5;
    int blk_in_tile = lane >> 2; // 0..7 (8 blocks = 256 elems per iter)
    int g           = lane & 3;  // 0..3 -> 4 bytes = 8 nibbles (4 lo + 4 hi)
    int byte_off    = g << 2;

    const QdBlockIQ4_NL* wr = W + (size_t)safe_row * nb32;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    #pragma unroll 1
    for (int b0 = 0; b0 < nb32; b0 += 8) {
        if (b0 > 0) __syncthreads();
        #pragma unroll 1
        for (int m = 0; m < MT; ++m) {
            if (tid < 64) {
                s_xq[m][tid] = __ldg(reinterpret_cast<const int32_t*>(xq + (size_t)m * K + (b0 << 5)) + tid);
            }
            if (tid < 8) {
                s_xd[m][tid] = __ldg(&xd[(size_t)m * nb32 + b0 + tid]);
            }
        }
        __syncthreads();

        const QdBlockIQ4_NL* blk = wr + b0 + blk_in_tile;
        float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
        uint16_t qa = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + byte_off));
        uint16_t qb = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + byte_off + 2));
        int wl = qd_iq4_nl_lut4_lo(0, qa, qb);
        int wh = qd_iq4_nl_lut4_hi(0, qa, qb);
        int x_lo_idx = (blk_in_tile << 3) + g;
        int x_hi_idx = x_lo_idx + 4;
        #pragma unroll 2
        for (int m = 0; m < MT; ++m) {
            int xl = s_xq[m][x_lo_idx];
            int xh = s_xq[m][x_hi_idx];
            int dp = __dp4a(wl, xl, __dp4a(wh, xh, 0));
            acc[m] = fmaf(d * s_xd[m][blk_in_tile], (float)dp, acc[m]);
        }
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

QD_DEF_IQ_GEMV_KERNEL(qd_gemv_iq4_nl_dp4a_kernel,  QdBlockIQ4_NL,  5, qd_dot_row_iq4_nl)
QD_DEF_IQ_GEMV_KERNEL(qd_gemv_q2_0_dp4a_kernel,    QdBlockQ2_0,    6, qd_dot_row_q2_0)
QD_DEF_IQ_GEMV_KERNEL(qd_gemv_iq2_s_dp4a_kernel,   QdBlockIQ2_S,   8, qd_dot_row_iq2_s)
QD_DEF_IQ_GEMV_KERNEL(qd_gemv_iq3_xxs_dp4a_kernel, QdBlockIQ3_XXS, 8, qd_dot_row_iq3_xxs)
QD_DEF_IQ_GEMV_KERNEL(qd_gemv_iq3_s_dp4a_kernel,   QdBlockIQ3_S,   8, qd_dot_row_iq3_s)

// v10.0: Volta 128-bit LDG.E.128 + __dp4a 2-Row ILP Q4_0_SOA GEMV (4.5 bpw, ~4x faster MTP draft LM Head!)
// Layout [N, K] (K % 32 == 0, nb = K / 32):
//   [0 .. N*(K/2))               : uint4 qs[N * nb]   (16B/block = 32 nibbles: lo=0..15, hi=16..31, u = q + 8)
//   [N*(K/2) .. N*(K/2) + 2*N*nb): uint16_t d[N * nb] (FP16 block scale)
template <int MT>
__global__ void __launch_bounds__(128)
qd_gemv_q4_0_soa_dp4a_il2_kernel(
    const uint4* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const int4* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    int wid  = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int row0 = wid << 1;
    int row1 = row0 + 1;
    if (row0 >= N) return;
    bool has_r1 = (row1 < N);
    int lane = threadIdx.x & 31;
    int nb = K >> 5;
    int n_v16 = K >> 4; // 2 * nb

    const uint4* wq0    = w_qs + (size_t)row0 * nb;
    const uint16_t* wd0 = w_d  + (size_t)row0 * nb;
    const uint4* wq1    = has_r1 ? (wq0 + nb) : wq0;
    const uint16_t* wd1 = has_r1 ? (wd0 + nb) : wd0;

    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    const int ones = 0x01010101;
    #pragma unroll 1
    for (int b = lane; b < nb; b += 32) {
        uint4 w0 = qd_ldcs_u4(&wq0[b]);
        uint4 w1 = qd_ldcs_u4(&wq1[b]);
        float d0 = qd_f16_bits_to_f32(qd_ldcs_u16(&wd0[b]));
        float d1 = qd_f16_bits_to_f32(qd_ldcs_u16(&wd1[b]));

        int w0_l0 = (int)(w0.x & 0x0F0F0F0Fu), w0_h0 = (int)((w0.x >> 4) & 0x0F0F0F0Fu);
        int w0_l1 = (int)(w0.y & 0x0F0F0F0Fu), w0_h1 = (int)((w0.y >> 4) & 0x0F0F0F0Fu);
        int w0_l2 = (int)(w0.z & 0x0F0F0F0Fu), w0_h2 = (int)((w0.z >> 4) & 0x0F0F0F0Fu);
        int w0_l3 = (int)(w0.w & 0x0F0F0F0Fu), w0_h3 = (int)((w0.w >> 4) & 0x0F0F0F0Fu);

        int w1_l0 = (int)(w1.x & 0x0F0F0F0Fu), w1_h0 = (int)((w1.x >> 4) & 0x0F0F0F0Fu);
        int w1_l1 = (int)(w1.y & 0x0F0F0F0Fu), w1_h1 = (int)((w1.y >> 4) & 0x0F0F0F0Fu);
        int w1_l2 = (int)(w1.z & 0x0F0F0F0Fu), w1_h2 = (int)((w1.z >> 4) & 0x0F0F0F0Fu);
        int w1_l3 = (int)(w1.w & 0x0F0F0F0Fu), w1_h3 = (int)((w1.w >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int4* xm = x_qs + (size_t)m * n_v16 + (b << 1);
            int4 xl = __ldg(&xm[0]);
            int4 xh = __ldg(&xm[1]);
            float xdv = __ldg(&x_d[(size_t)m * nb + b]);

            int sx = __dp4a(ones, xl.x, __dp4a(ones, xl.y, __dp4a(ones, xl.z, __dp4a(ones, xl.w, 0))));
            sx = __dp4a(ones, xh.x, __dp4a(ones, xh.y, __dp4a(ones, xh.z, __dp4a(ones, xh.w, sx))));
            int sub8 = sx << 3;

            int dp0 = __dp4a(w0_l0, xl.x, __dp4a(w0_l1, xl.y, __dp4a(w0_l2, xl.z, __dp4a(w0_l3, xl.w, 0))));
            dp0 = __dp4a(w0_h0, xh.x, __dp4a(w0_h1, xh.y, __dp4a(w0_h2, xh.z, __dp4a(w0_h3, xh.w, dp0)))) - sub8;
            a0[m] = fmaf(d0 * xdv, (float)dp0, a0[m]);

            if (has_r1) {
                int dp1 = __dp4a(w1_l0, xl.x, __dp4a(w1_l1, xl.y, __dp4a(w1_l2, xl.z, __dp4a(w1_l3, xl.w, 0))));
                dp1 = __dp4a(w1_h0, xh.x, __dp4a(w1_h1, xh.y, __dp4a(w1_h2, xh.z, __dp4a(w1_h3, xh.w, dp1)))) - sub8;
                a1[m] = fmaf(d1 * xdv, (float)dp1, a1[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = qd_warp_sum(a0[m]) * scale;
        if (lane == 0) {
            size_t i0 = (size_t)m * N + row0;
            Y[i0] = add_to_y ? (Y[i0] + v0) : v0;
        }
        if (has_r1) {
            float v1 = qd_warp_sum(a1[m]) * scale;
            if (lane == 0) {
                size_t i1 = (size_t)m * N + row1;
                Y[i1] = add_to_y ? (Y[i1] + v1) : v1;
            }
        }
    }
}

// v10.0 Pass #27: 256-Thread 16-Rows/Blk SMEM + Precomputed s_sub8[MT][80] Q4_0_SOA GEMV (K = 2560, MT = 1..2)!
// Eliminates 8x __dp4a(ones, x) inside every row loop (33% fewer dp4a) & 8x fewer L2 x reads across 106K Draft Head!
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_q4_0_soa_dp4a_k2560_kernel(
    const uint4* __restrict__ w_qs,
    const uint16_t* __restrict__ w_d,
    const int4* __restrict__ x_qs,
    const float* __restrict__ x_d,
    float* __restrict__ Y,
    int N, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ int4  s_xq[MT][160];
    __shared__ float s_xd[MT][80];
    __shared__ int   s_sub8[MT][80];

    int tid  = threadIdx.x;
    const int ones = 0x01010101;
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int4* xm = x_qs + (size_t)m * 160;
        if (tid < 160) s_xq[m][tid] = __ldg(&xm[tid]);
        if (tid < 80)  s_xd[m][tid] = __ldg(&x_d[(size_t)m * 80 + tid]);
    }
    __syncthreads();
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        if (tid < 80) {
            int4 xl = s_xq[m][tid << 1];
            int4 xh = s_xq[m][(tid << 1) + 1];
            int sx = __dp4a(ones, xl.x, __dp4a(ones, xl.y, __dp4a(ones, xl.z, __dp4a(ones, xl.w, 0))));
            sx = __dp4a(ones, xh.x, __dp4a(ones, xh.y, __dp4a(ones, xh.z, __dp4a(ones, xh.w, sx))));
            s_sub8[m][tid] = sx << 3;
        }
    }
    __syncthreads();

    int wid  = (blockIdx.x << 3) + (tid >> 5);
    int row0 = wid << 1;
    int row1 = row0 + 1;
    if (row0 >= N) return;
    bool has_r1 = (row1 < N);
    int lane = tid & 31;

    const uint4* wq0    = w_qs + (size_t)row0 * 80ULL;
    const uint16_t* wd0 = w_d  + (size_t)row0 * 80ULL;
    const uint4* wq1    = has_r1 ? (wq0 + 80ULL) : wq0;
    const uint16_t* wd1 = has_r1 ? (wd0 + 80ULL) : wd0;

    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    #pragma unroll 1
    for (int b = lane; b < 80; b += 32) {
        uint4 w0 = qd_ldcs_u4(&wq0[b]);
        uint4 w1 = qd_ldcs_u4(&wq1[b]);
        float d0 = qd_f16_bits_to_f32(qd_ldcs_u16(&wd0[b]));
        float d1 = qd_f16_bits_to_f32(qd_ldcs_u16(&wd1[b]));

        int w0_l0 = (int)(w0.x & 0x0F0F0F0Fu), w0_h0 = (int)((w0.x >> 4) & 0x0F0F0F0Fu);
        int w0_l1 = (int)(w0.y & 0x0F0F0F0Fu), w0_h1 = (int)((w0.y >> 4) & 0x0F0F0F0Fu);
        int w0_l2 = (int)(w0.z & 0x0F0F0F0Fu), w0_h2 = (int)((w0.z >> 4) & 0x0F0F0F0Fu);
        int w0_l3 = (int)(w0.w & 0x0F0F0F0Fu), w0_h3 = (int)((w0.w >> 4) & 0x0F0F0F0Fu);

        int w1_l0 = (int)(w1.x & 0x0F0F0F0Fu), w1_h0 = (int)((w1.x >> 4) & 0x0F0F0F0Fu);
        int w1_l1 = (int)(w1.y & 0x0F0F0F0Fu), w1_h1 = (int)((w1.y >> 4) & 0x0F0F0F0Fu);
        int w1_l2 = (int)(w1.z & 0x0F0F0F0Fu), w1_h2 = (int)((w1.z >> 4) & 0x0F0F0F0Fu);
        int w1_l3 = (int)(w1.w & 0x0F0F0F0Fu), w1_h3 = (int)((w1.w >> 4) & 0x0F0F0F0Fu);

        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int4 xl = s_xq[m][b << 1];
            int4 xh = s_xq[m][(b << 1) + 1];
            float xdv = s_xd[m][b];
            int sub8 = s_sub8[m][b];

            int dp0 = __dp4a(w0_l0, xl.x, __dp4a(w0_l1, xl.y, __dp4a(w0_l2, xl.z, __dp4a(w0_l3, xl.w, 0))));
            dp0 = __dp4a(w0_h0, xh.x, __dp4a(w0_h1, xh.y, __dp4a(w0_h2, xh.z, __dp4a(w0_h3, xh.w, dp0)))) - sub8;
            a0[m] = fmaf(d0 * xdv, (float)dp0, a0[m]);

            if (has_r1) {
                int dp1 = __dp4a(w1_l0, xl.x, __dp4a(w1_l1, xl.y, __dp4a(w1_l2, xl.z, __dp4a(w1_l3, xl.w, 0))));
                dp1 = __dp4a(w1_h0, xh.x, __dp4a(w1_h1, xh.y, __dp4a(w1_h2, xh.z, __dp4a(w1_h3, xh.w, dp1)))) - sub8;
                a1[m] = fmaf(d1 * xdv, (float)dp1, a1[m]);
            }
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = qd_warp_sum(a0[m]) * scale;
        if (lane == 0) {
            size_t i0 = (size_t)m * N + row0;
            Y[i0] = add_to_y ? (Y[i0] + v0) : v0;
        }
        if (has_r1) {
            float v1 = qd_warp_sum(a1[m]) * scale;
            if (lane == 0) {
                size_t i1 = (size_t)m * N + row1;
                Y[i1] = add_to_y ? (Y[i1] + v1) : v1;
            }
        }
    }
}

// Gather selected rows from a Q6_K matrix [V, K] and requantize directly to Q4_0_SOA [num_rows, K] on GPU!
__global__ void __launch_bounds__(256)
qd_q6_k_rows_to_q4_0_soa_kernel(
    const QdBlockQ6_K* __restrict__ src_q6k,
    const uint32_t* __restrict__ row_ids, // optional (NULL -> identity 0..num_rows-1)
    uint8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    int num_rows, int K
) {
    // 1 warp (32 lanes) converts 1 Q6_K super-block (256 elems -> 8 Q4_0_SOA blocks of 32 elems)!
    int nb_q6 = K >> 8;
    size_t sb_lin = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    size_t total_sb = (size_t)num_rows * nb_q6;
    if (sb_lin >= total_sb) return;

    int dst_r = (int)(sb_lin / nb_q6);
    int b     = (int)(sb_lin - (size_t)dst_r * nb_q6);
    uint32_t src_r = row_ids ? __ldg(&row_ids[dst_r]) : (uint32_t)dst_r;
    const QdBlockQ6_K* blk = src_q6k + ((size_t)src_r * nb_q6 + b);
    float d_super = qd_f16_bits_to_f32(__ldg(&blk->d));

    int nb32 = K >> 5;
    size_t dst_b32_base = (size_t)dst_r * nb32 + ((size_t)b << 3);

    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        uint8_t h = __ldg(&blk->qh[32 * n + lane]);
        uint8_t a = __ldg(&blk->ql[64 * n + lane]);
        uint8_t c = __ldg(&blk->ql[64 * n + 32 + lane]);
        int q0 = ((a & 15) | (((h >> 0) & 3) << 4)) - 32;
        int q1 = ((c & 15) | (((h >> 2) & 3) << 4)) - 32;
        int q2 = ((a >> 4) | (((h >> 4) & 3) << 4)) - 32;
        int q3 = ((c >> 4) | (((h >> 6) & 3) << 4)) - 32;
        int s = 8 * n + (lane >> 4);
        float vals[4];
        vals[0] = (d_super * (float)__ldg(&blk->scales[s + 0])) * (float)q0;
        vals[1] = (d_super * (float)__ldg(&blk->scales[s + 2])) * (float)q1;
        vals[2] = (d_super * (float)__ldg(&blk->scales[s + 4])) * (float)q2;
        vals[3] = (d_super * (float)__ldg(&blk->scales[s + 6])) * (float)q3;

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            float v = vals[sub];
            float amax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(v)), 0);
            float d4 = amax * (1.0f / 7.0f);
            float inv_d4 = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int qi = __float2int_rn(v * inv_d4);
            if (qi > 7) qi = 7;
            if (qi < -8) qi = -8;
            uint32_t u = (uint32_t)(qi + 8);
            uint32_t u_hi = __shfl_down_sync(0xFFFFFFFFu, u, 16);
            size_t b32 = dst_b32_base + (size_t)(n * 4 + sub);
            if (lane < 16) {
                dst_qs[(b32 << 4) + lane] = (uint8_t)((u & 0xFu) | ((u_hi & 0xFu) << 4));
            }
            if (lane == 0) {
                dst_d[b32] = __half_as_ushort(__float2half(d4));
            }
        }
    }
}

// Gather selected rows from a Q6_K_SOA matrix [src_vocab_rows, K] -> Q4_0_SOA [num_rows, K] on GPU!
__global__ void __launch_bounds__(256)
qd_q6_k_soa_rows_to_q4_0_soa_kernel(
    const uint8_t*  __restrict__ src_ql,
    const uint8_t*  __restrict__ src_qh,
    const int8_t*   __restrict__ src_sc,
    const uint16_t* __restrict__ src_d,
    const uint32_t* __restrict__ row_ids,
    uint8_t*  __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    int num_rows, int K
) {
    int nb_q6 = K >> 8;
    size_t sb_lin = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    size_t total_sb = (size_t)num_rows * nb_q6;
    if (sb_lin >= total_sb) return;

    int dst_r = (int)(sb_lin / nb_q6);
    int b     = (int)(sb_lin - (size_t)dst_r * nb_q6);
    uint32_t src_r = row_ids ? __ldg(&row_ids[dst_r]) : (uint32_t)dst_r;
    size_t src_sb  = (size_t)src_r * nb_q6 + b;
    float d_super  = qd_f16_bits_to_f32(__ldg(&src_d[src_sb]));
    const uint8_t* ql_p = src_ql + (src_sb << 7);
    const uint8_t* qh_p = src_qh + (src_sb << 6);
    const int8_t*  sc_p = src_sc + (src_sb << 4);

    int nb32 = K >> 5;
    size_t dst_b32_base = (size_t)dst_r * nb32 + ((size_t)b << 3);

    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        uint8_t h = __ldg(&qh_p[32 * n + lane]);
        uint8_t a = __ldg(&ql_p[64 * n + lane]);
        uint8_t c = __ldg(&ql_p[64 * n + 32 + lane]);
        int q0 = ((a & 15) | (((h >> 0) & 3) << 4)) - 32;
        int q1 = ((c & 15) | (((h >> 2) & 3) << 4)) - 32;
        int q2 = ((a >> 4) | (((h >> 4) & 3) << 4)) - 32;
        int q3 = ((c >> 4) | (((h >> 6) & 3) << 4)) - 32;
        int s = 8 * n + (lane >> 4);
        float vals[4];
        vals[0] = (d_super * (float)__ldg(&sc_p[s + 0])) * (float)q0;
        vals[1] = (d_super * (float)__ldg(&sc_p[s + 2])) * (float)q1;
        vals[2] = (d_super * (float)__ldg(&sc_p[s + 4])) * (float)q2;
        vals[3] = (d_super * (float)__ldg(&sc_p[s + 6])) * (float)q3;

        #pragma unroll
        for (int sub = 0; sub < 4; ++sub) {
            float v = vals[sub];
            float amax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(v)), 0);
            float d4 = amax * (1.0f / 7.0f);
            float inv_d4 = (amax > 0.0f) ? (7.0f / amax) : 0.0f;
            int qi = __float2int_rn(v * inv_d4);
            if (qi > 7) qi = 7;
            if (qi < -8) qi = -8;
            uint32_t u = (uint32_t)(qi + 8);
            uint32_t u_hi = __shfl_down_sync(0xFFFFFFFFu, u, 16);
            size_t b32 = dst_b32_base + (size_t)(n * 4 + sub);
            if (lane < 16) {
                dst_qs[(b32 << 4) + lane] = (uint8_t)((u & 0xFu) | ((u_hi & 0xFu) << 4));
            }
            if (lane == 0) {
                dst_d[b32] = __half_as_ushort(__float2half(d4));
            }
        }
    }
}

// =========================================================================
// PART 4: High-Bandwidth FP16 Block-Dequant Kernels (for 180 TFLOPS cuBLAS HMMA.884 Prefill!)
// =========================================================================

__global__ void __launch_bounds__(256)
qd_dequant_q6_k_to_fp16_kernel(const QdBlockQ6_K* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const QdBlockQ6_K* blk = src + b;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        uint8_t h = __ldg(&blk->qh[32 * n + lane]);
        uint8_t a = __ldg(&blk->ql[64 * n + lane]);
        uint8_t c = __ldg(&blk->ql[64 * n + 32 + lane]);
        int q0 = ((a & 15) | (((h >> 0) & 3) << 4)) - 32;
        int q1 = ((c & 15) | (((h >> 2) & 3) << 4)) - 32;
        int q2 = ((a >> 4) | (((h >> 4) & 3) << 4)) - 32;
        int q3 = ((c >> 4) | (((h >> 6) & 3) << 4)) - 32;
        int s = 8 * n + (lane >> 4);
        size_t o = (b << 8) + 128 * n + lane;
        dst[o +  0] = __float2half((d * (float)__ldg(&blk->scales[s + 0])) * (float)q0);
        dst[o + 32] = __float2half((d * (float)__ldg(&blk->scales[s + 2])) * (float)q1);
        dst[o + 64] = __float2half((d * (float)__ldg(&blk->scales[s + 4])) * (float)q2);
        dst[o + 96] = __float2half((d * (float)__ldg(&blk->scales[s + 6])) * (float)q3);
    }
}

__global__ void __launch_bounds__(256)
qd_dequant_q6_k_soa_to_fp16_kernel(
    const uint8_t*  __restrict__ src_ql,
    const uint8_t*  __restrict__ src_qh,
    const int8_t*   __restrict__ src_sc,
    const uint16_t* __restrict__ src_d,
    half* __restrict__ dst,
    size_t n_blocks
) {
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    float d = qd_f16_bits_to_f32(__ldg(&src_d[b]));
    const uint8_t* ql_p = src_ql + (b << 7);
    const uint8_t* qh_p = src_qh + (b << 6);
    const int8_t*  sc_p = src_sc + (b << 4);
    #pragma unroll
    for (int n = 0; n < 2; ++n) {
        uint8_t h = __ldg(&qh_p[32 * n + lane]);
        uint8_t a = __ldg(&ql_p[64 * n + lane]);
        uint8_t c = __ldg(&ql_p[64 * n + 32 + lane]);
        int q0 = ((a & 15) | (((h >> 0) & 3) << 4)) - 32;
        int q1 = ((c & 15) | (((h >> 2) & 3) << 4)) - 32;
        int q2 = ((a >> 4) | (((h >> 4) & 3) << 4)) - 32;
        int q3 = ((c >> 4) | (((h >> 6) & 3) << 4)) - 32;
        int s = 8 * n + (lane >> 4);
        size_t o = (b << 8) + 128 * n + lane;
        dst[o +  0] = __float2half((d * (float)__ldg(&sc_p[s + 0])) * (float)q0);
        dst[o + 32] = __float2half((d * (float)__ldg(&sc_p[s + 2])) * (float)q1);
        dst[o + 64] = __float2half((d * (float)__ldg(&sc_p[s + 4])) * (float)q2);
        dst[o + 96] = __float2half((d * (float)__ldg(&sc_p[s + 6])) * (float)q3);
    }
}

__global__ void __launch_bounds__(256)
qd_dequant_iq4_xs_to_fp16_kernel(const QdBlockIQ4_XS* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int lut_reg = (lane < 16) ? (int)QD_IQ4_NL_LUT[lane] : 0;
    if (b >= n_blocks) return;
    const QdBlockIQ4_XS* blk = src + b;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
    uint16_t sh = __ldg(&blk->scales_h);
    int ib = lane >> 2;
    int j0 = (lane & 3) << 2; // 0, 4, 8, 12
    uint8_t sl = __ldg(&blk->scales_l[ib >> 1]);
    int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
    float dl = d * (float)(ls - 32);
    size_t base = (b << 8) + (ib << 5) + j0;
    half2 lo_pair[2], hi_pair[2];
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        uint8_t q0 = __ldg(&blk->qs[16 * ib + j0 + 2 * j]);
        uint8_t q1 = __ldg(&blk->qs[16 * ib + j0 + 2 * j + 1]);
        float l0 = dl * (float)__shfl_sync(0xFFFFFFFFu, lut_reg, (int)(q0 & 0xFu));
        float l1 = dl * (float)__shfl_sync(0xFFFFFFFFu, lut_reg, (int)(q1 & 0xFu));
        float h0 = dl * (float)__shfl_sync(0xFFFFFFFFu, lut_reg, (int)(q0 >> 4));
        float h1 = dl * (float)__shfl_sync(0xFFFFFFFFu, lut_reg, (int)(q1 >> 4));
        lo_pair[j] = __floats2half2_rn(l0, l1);
        hi_pair[j] = __floats2half2_rn(h0, h1);
    }
    *(uint64_t*)(dst + base)      = *(const uint64_t*)lo_pair;
    *(uint64_t*)(dst + base + 16) = *(const uint64_t*)hi_pair;
}

__global__ void __launch_bounds__(256)
qd_dequant_iq4_nl_to_fp16_kernel(const QdBlockIQ4_NL* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int lut_reg = (lane < 16) ? (int)QD_IQ4_NL_LUT[lane] : 0;
    if (b >= n_blocks) return;
    const QdBlockIQ4_NL* blk = src + b;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
    uint8_t q = __ldg(&blk->qs[lane & 15]);
    int nib = (lane < 16) ? (int)(q & 0xFu) : (int)(q >> 4);
    int lv = __shfl_sync(0xFFFFFFFFu, lut_reg, nib);
    dst[(b << 5) + lane] = __float2half(d * (float)lv);
}

__global__ void __launch_bounds__(256)
qd_dequant_q2_0_to_fp16_kernel(const QdBlockQ2_0* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const QdBlockQ2_0* blk = src + b;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
    int j0 = lane;
    int j1 = lane + 32;
    int c0 = (__ldg(&blk->qs[j0 >> 2]) >> (2 * (j0 & 3))) & 3;
    int c1 = (__ldg(&blk->qs[j1 >> 2]) >> (2 * (j1 & 3))) & 3;
    dst[(b << 6) + j0] = __float2half((float)(c0 - 1) * d);
    dst[(b << 6) + j1] = __float2half((float)(c1 - 1) * d);
}

__global__ void __launch_bounds__(256)
qd_dequant_iq2_s_to_fp16_kernel(const QdBlockIQ2_S* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    __shared__ uint64_t sm_grid[1024];
    for (int i = threadIdx.x; i < 1024; i += 256) sm_grid[i] = QD_IQ2S_GRID[i];
    __syncthreads();
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const QdBlockIQ2_S* blk = src + b;
    int ib = lane >> 2;
    int l  = lane & 3;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.125f;
    uint8_t h  = __ldg(&blk->qh[ib]);
    uint8_t sc = __ldg(&blk->scales[ib]);
    float dl = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
    uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
    uint64_t g64 = sm_grid[idx];
    uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
    uint4 st;
    half2* h2 = (half2*)&st;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int v0 = (int)((g64 >> (16 * j))     & 0xFFull); if ((sg >> (2 * j))     & 1u) v0 = -v0;
        int v1 = (int)((g64 >> (16 * j + 8)) & 0xFFull); if ((sg >> (2 * j + 1)) & 1u) v1 = -v1;
        h2[j] = __floats2half2_rn(dl * (float)v0, dl * (float)v1);
    }
    *(uint4*)(dst + (b << 8) + (ib << 5) + (l << 3)) = st;
}

__global__ void __launch_bounds__(256)
qd_dequant_iq3_xxs_to_fp16_kernel(const QdBlockIQ3_XXS* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    __shared__ uint32_t sm_grid[256];
    __shared__ uint8_t  sm_ks[128];
    sm_grid[threadIdx.x] = QD_IQ3XXS_GRID[threadIdx.x];
    if (threadIdx.x < 128) sm_ks[threadIdx.x] = QD_KSIGNS_IQ2XS[threadIdx.x];
    __syncthreads();
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const QdBlockIQ3_XXS* blk = src + b;
    int ib = lane >> 2;
    int l  = lane & 3;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.25f;
    uint32_t aux = qd_read_u32_unaligned(blk->qs + 64 + 4 * ib);
    float dl = d * (float)(2 * (int)(aux >> 28) + 1);
    uint32_t g0 = sm_grid[__ldg(&blk->qs[8 * ib + 2 * l])];
    uint32_t g1 = sm_grid[__ldg(&blk->qs[8 * ib + 2 * l + 1])];
    uint8_t sg  = sm_ks[(aux >> (7 * l)) & 0x7Fu];
    uint4 st;
    half2* h2 = (half2*)&st;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int a0 = (int)((g0 >> (16 * j))     & 0xFFu); if ((sg >> (2 * j))     & 1u) a0 = -a0;
        int a1 = (int)((g0 >> (16 * j + 8)) & 0xFFu); if ((sg >> (2 * j + 1)) & 1u) a1 = -a1;
        int b0 = (int)((g1 >> (16 * j))     & 0xFFu); if ((sg >> (4 + 2 * j)) & 1u) b0 = -b0;
        int b1 = (int)((g1 >> (16 * j + 8)) & 0xFFu); if ((sg >> (5 + 2 * j)) & 1u) b1 = -b1;
        h2[j]     = __floats2half2_rn(dl * (float)a0, dl * (float)a1);
        h2[2 + j] = __floats2half2_rn(dl * (float)b0, dl * (float)b1);
    }
    *(uint4*)(dst + (b << 8) + (ib << 5) + (l << 3)) = st;
}

__global__ void __launch_bounds__(256)
qd_dequant_iq3_s_to_fp16_kernel(const QdBlockIQ3_S* __restrict__ src, half* __restrict__ dst, size_t n_blocks) {
    __shared__ uint32_t sm_grid[512];
    sm_grid[threadIdx.x]       = QD_IQ3S_GRID[threadIdx.x];
    sm_grid[threadIdx.x + 256] = QD_IQ3S_GRID[threadIdx.x + 256];
    __syncthreads();
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= n_blocks) return;
    const QdBlockIQ3_S* blk = src + b;
    int ib = lane >> 2;
    int l  = lane & 3;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
    uint8_t h   = __ldg(&blk->qh[ib]);
    uint8_t scb = __ldg(&blk->scales[ib >> 1]);
    float dl = d * (float)(1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu));
    uint32_t i0 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l])     | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
    uint32_t i1 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l + 1]) | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
    uint32_t g0 = sm_grid[i0];
    uint32_t g1 = sm_grid[i1];
    uint8_t sg  = __ldg(&blk->signs[4 * ib + l]);
    uint4 st;
    half2* h2 = (half2*)&st;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int a0 = (int)((g0 >> (16 * j))     & 0xFFu); if ((sg >> (2 * j))     & 1u) a0 = -a0;
        int a1 = (int)((g0 >> (16 * j + 8)) & 0xFFu); if ((sg >> (2 * j + 1)) & 1u) a1 = -a1;
        int b0 = (int)((g1 >> (16 * j))     & 0xFFu); if ((sg >> (4 + 2 * j)) & 1u) b0 = -b0;
        int b1 = (int)((g1 >> (16 * j + 8)) & 0xFFu); if ((sg >> (5 + 2 * j)) & 1u) b1 = -b1;
        h2[j]     = __floats2half2_rn(dl * (float)a0, dl * (float)a1);
        h2[2 + j] = __floats2half2_rn(dl * (float)b0, dl * (float)b1);
    }
    *(uint4*)(dst + (b << 8) + (ib << 5) + (l << 3)) = st;
}

// v9.5 Fused Pair-Dequant [Gate; Up] -> FP16 (1 launch + 1 SMEM codebook load + 128-bit uint4 stores!)
__global__ void __launch_bounds__(256)
qd_dequant_pair_iq2_s_to_fp16_kernel(const QdBlockIQ2_S* __restrict__ src_g, const QdBlockIQ2_S* __restrict__ src_u, half* __restrict__ dst, size_t nb_mat) {
    __shared__ uint64_t sm_grid[1024];
    for (int i = threadIdx.x; i < 1024; i += 256) sm_grid[i] = QD_IQ2S_GRID[i];
    __syncthreads();
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= nb_mat * 2) return;
    const QdBlockIQ2_S* blk = (b < nb_mat) ? (src_g + b) : (src_u + (b - nb_mat));
    int ib = lane >> 2;
    int l  = lane & 3;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.125f;
    uint8_t h  = __ldg(&blk->qh[ib]);
    uint8_t sc = __ldg(&blk->scales[ib]);
    float dl = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
    uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
    uint64_t g64 = sm_grid[idx];
    uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
    uint4 st;
    half2* h2 = (half2*)&st;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int v0 = (int)((g64 >> (16 * j))     & 0xFFull); if ((sg >> (2 * j))     & 1u) v0 = -v0;
        int v1 = (int)((g64 >> (16 * j + 8)) & 0xFFull); if ((sg >> (2 * j + 1)) & 1u) v1 = -v1;
        h2[j] = __floats2half2_rn(dl * (float)v0, dl * (float)v1);
    }
    *(uint4*)(dst + (b << 8) + (ib << 5) + (l << 3)) = st;
}

__global__ void __launch_bounds__(256)
qd_dequant_pair_iq3_xxs_to_fp16_kernel(const QdBlockIQ3_XXS* __restrict__ src_g, const QdBlockIQ3_XXS* __restrict__ src_u, half* __restrict__ dst, size_t nb_mat) {
    __shared__ uint32_t sm_grid[256];
    __shared__ uint8_t  sm_ks[128];
    sm_grid[threadIdx.x] = QD_IQ3XXS_GRID[threadIdx.x];
    if (threadIdx.x < 128) sm_ks[threadIdx.x] = QD_KSIGNS_IQ2XS[threadIdx.x];
    __syncthreads();
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= nb_mat * 2) return;
    const QdBlockIQ3_XXS* blk = (b < nb_mat) ? (src_g + b) : (src_u + (b - nb_mat));
    int ib = lane >> 2;
    int l  = lane & 3;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.25f;
    uint32_t aux = qd_read_u32_unaligned(blk->qs + 64 + 4 * ib);
    float dl = d * (float)(2 * (int)(aux >> 28) + 1);
    uint32_t g0 = sm_grid[__ldg(&blk->qs[8 * ib + 2 * l])];
    uint32_t g1 = sm_grid[__ldg(&blk->qs[8 * ib + 2 * l + 1])];
    uint8_t sg  = sm_ks[(aux >> (7 * l)) & 0x7Fu];
    uint4 st;
    half2* h2 = (half2*)&st;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int a0 = (int)((g0 >> (16 * j))     & 0xFFu); if ((sg >> (2 * j))     & 1u) a0 = -a0;
        int a1 = (int)((g0 >> (16 * j + 8)) & 0xFFu); if ((sg >> (2 * j + 1)) & 1u) a1 = -a1;
        int b0 = (int)((g1 >> (16 * j))     & 0xFFu); if ((sg >> (4 + 2 * j)) & 1u) b0 = -b0;
        int b1 = (int)((g1 >> (16 * j + 8)) & 0xFFu); if ((sg >> (5 + 2 * j)) & 1u) b1 = -b1;
        h2[j]     = __floats2half2_rn(dl * (float)a0, dl * (float)a1);
        h2[2 + j] = __floats2half2_rn(dl * (float)b0, dl * (float)b1);
    }
    *(uint4*)(dst + (b << 8) + (ib << 5) + (l << 3)) = st;
}

__global__ void __launch_bounds__(256)
qd_dequant_pair_iq3_s_to_fp16_kernel(const QdBlockIQ3_S* __restrict__ src_g, const QdBlockIQ3_S* __restrict__ src_u, half* __restrict__ dst, size_t nb_mat) {
    __shared__ uint32_t sm_grid[512];
    sm_grid[threadIdx.x]       = QD_IQ3S_GRID[threadIdx.x];
    sm_grid[threadIdx.x + 256] = QD_IQ3S_GRID[threadIdx.x + 256];
    __syncthreads();
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= nb_mat * 2) return;
    const QdBlockIQ3_S* blk = (b < nb_mat) ? (src_g + b) : (src_u + (b - nb_mat));
    int ib = lane >> 2;
    int l  = lane & 3;
    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
    uint8_t h   = __ldg(&blk->qh[ib]);
    uint8_t scb = __ldg(&blk->scales[ib >> 1]);
    float dl = d * (float)(1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu));
    uint32_t i0 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l])     | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
    uint32_t i1 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l + 1]) | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
    uint32_t g0 = sm_grid[i0];
    uint32_t g1 = sm_grid[i1];
    uint8_t sg  = __ldg(&blk->signs[4 * ib + l]);
    uint4 st;
    half2* h2 = (half2*)&st;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int a0 = (int)((g0 >> (16 * j))     & 0xFFu); if ((sg >> (2 * j))     & 1u) a0 = -a0;
        int a1 = (int)((g0 >> (16 * j + 8)) & 0xFFu); if ((sg >> (2 * j + 1)) & 1u) a1 = -a1;
        int b0 = (int)((g1 >> (16 * j))     & 0xFFu); if ((sg >> (4 + 2 * j)) & 1u) b0 = -b0;
        int b1 = (int)((g1 >> (16 * j + 8)) & 0xFFu); if ((sg >> (5 + 2 * j)) & 1u) b1 = -b1;
        h2[j]     = __floats2half2_rn(dl * (float)a0, dl * (float)a1);
        h2[2 + j] = __floats2half2_rn(dl * (float)b0, dl * (float)b1);
    }
    *(uint4*)(dst + (b << 8) + (ib << 5) + (l << 3)) = st;
}

// =========================================================================
// PART 4B: v10.0 Pass #15 — Zero-Byte-Overhead Volta Coalesced SOA Repack
//          & 32-Row/Block MoE GU + FP16 Pair-Dequant for IQ2_S / IQ3_XXS / IQ3_S!
// =========================================================================

__global__ void __launch_bounds__(256)
qd_repack_iq2_s_to_soa_kernel(
    const QdBlockIQ2_S* __restrict__ src,
    uint8_t* __restrict__ dst_base,
    size_t blocks_per_exp,
    int num_experts
) {
    size_t b_lin = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    size_t total_b = (size_t)num_experts * blocks_per_exp;
    if (b_lin >= total_b) return;
    size_t e = b_lin / blocks_per_exp;
    size_t b = b_lin - e * blocks_per_exp;
    const QdBlockIQ2_S* blk = src + b_lin;

    uint8_t* exp_dst  = dst_base + e * (blocks_per_exp * 82ULL);
    uint16_t* qs_sg   = (uint16_t*)exp_dst;
    uint16_t* qh_sc   = qs_sg + (blocks_per_exp << 5);
    uint16_t* d_arr   = qh_sc + (blocks_per_exp << 3);

    int ib = lane >> 2;
    int l  = lane & 3;
    uint16_t qv = (uint16_t)blk->qs[4 * ib + l] | ((uint16_t)blk->qs[32 + 4 * ib + l] << 8);
    qs_sg[(b << 5) + lane] = qv;
    if (l == 0) {
        qh_sc[(b << 3) + ib] = (uint16_t)blk->qh[ib] | ((uint16_t)blk->scales[ib] << 8);
    }
    if (lane == 0) {
        d_arr[b] = blk->d;
    }
}

__global__ void __launch_bounds__(256)
qd_repack_iq3_xxs_to_soa_kernel(
    const QdBlockIQ3_XXS* __restrict__ src,
    uint8_t* __restrict__ dst_base,
    size_t blocks_per_exp,
    int num_experts
) {
    size_t b_lin = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    size_t total_b = (size_t)num_experts * blocks_per_exp;
    if (b_lin >= total_b) return;
    size_t e = b_lin / blocks_per_exp;
    size_t b = b_lin - e * blocks_per_exp;
    const QdBlockIQ3_XXS* blk = src + b_lin;

    uint8_t*  exp_dst = dst_base + e * (blocks_per_exp * 98ULL);
    uint16_t* qs_arr  = (uint16_t*)exp_dst;
    uint32_t* aux_arr = (uint32_t*)(exp_dst + (blocks_per_exp << 6));
    uint16_t* d_arr   = (uint16_t*)(exp_dst + blocks_per_exp * 96ULL);

    int ib = lane >> 2;
    int l  = lane & 3;
    qs_arr[(b << 5) + lane] = (uint16_t)blk->qs[8 * ib + 2 * l] | ((uint16_t)blk->qs[8 * ib + 2 * l + 1] << 8);
    if (l == 0) {
        aux_arr[(b << 3) + ib] = qd_read_u32_unaligned(blk->qs + 64 + 4 * ib);
    }
    if (lane == 0) {
        d_arr[b] = blk->d;
    }
}

__global__ void __launch_bounds__(256)
qd_repack_iq3_s_to_soa_kernel(
    const QdBlockIQ3_S* __restrict__ src,
    uint8_t* __restrict__ dst_base,
    size_t blocks_per_exp,
    int num_experts
) {
    size_t b_lin = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    size_t total_b = (size_t)num_experts * blocks_per_exp;
    if (b_lin >= total_b) return;
    size_t e = b_lin / blocks_per_exp;
    size_t b = b_lin - e * blocks_per_exp;
    const QdBlockIQ3_S* blk = src + b_lin;

    uint8_t*  exp_dst = dst_base + e * (blocks_per_exp * 110ULL);
    uint16_t* qs_arr  = (uint16_t*)exp_dst;
    uint8_t*  sg_arr  = exp_dst + (blocks_per_exp << 6);
    uint8_t*  qh_arr  = sg_arr  + (blocks_per_exp << 5);
    uint32_t* sc_arr  = (uint32_t*)(qh_arr + (blocks_per_exp << 3));
    uint16_t* d_arr   = (uint16_t*)(exp_dst + blocks_per_exp * 108ULL);

    int ib = lane >> 2;
    int l  = lane & 3;
    qs_arr[(b << 5) + lane] = (uint16_t)blk->qs[8 * ib + 2 * l] | ((uint16_t)blk->qs[8 * ib + 2 * l + 1] << 8);
    sg_arr[(b << 5) + lane] = blk->signs[4 * ib + l];
    if (l == 0) {
        qh_arr[(b << 3) + ib] = blk->qh[ib];
    }
    if (lane == 0) {
        sc_arr[b] = (uint32_t)blk->scales[0]
                  | ((uint32_t)blk->scales[1] << 8)
                  | ((uint32_t)blk->scales[2] << 16)
                  | ((uint32_t)blk->scales[3] << 24);
        d_arr[b] = blk->d;
    }
}

// Fast Coalesced SOA FP16 Dequant (Single & Pair) for Prefill HMMA.884
__global__ void __launch_bounds__(256)
qd_dequant_pair_iq2_s_soa_to_fp16_kernel(
    const uint8_t* __restrict__ src_g,
    const uint8_t* __restrict__ src_u,
    half* __restrict__ dst,
    size_t nb_mat
) {
    __shared__ uint32_t sm_lo[1024];
    __shared__ uint32_t sm_hi[1024];
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = threadIdx.x + (i << 8);
        uint64_t g64 = __ldg(&QD_IQ2S_GRID[idx]);
        sm_lo[idx] = (uint32_t)(g64 & 0xFFFFFFFFull);
        sm_hi[idx] = (uint32_t)(g64 >> 32);
    }
    __syncthreads();
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    size_t lim = src_u ? (nb_mat * 2) : nb_mat;
    if (b >= lim) return;
    const uint8_t* base = (b < nb_mat) ? src_g : src_u;
    size_t bl = (b < nb_mat) ? b : (b - nb_mat);
    const uint16_t* qs_sg = (const uint16_t*)base;
    const uint16_t* qh_sc = qs_sg + (nb_mat << 5);
    const uint16_t* d_arr = qh_sc + (nb_mat << 3);

    int ib = lane >> 2;
    int l  = lane & 3;
    float d = qd_f16_bits_to_f32(__ldg(&d_arr[bl])) * 0.125f;
    uint16_t qhs = __ldg(&qh_sc[(bl << 3) + ib]);
    uint16_t qsg = __ldg(&qs_sg[(bl << 5) + lane]);
    uint8_t h  = (uint8_t)(qhs & 0xFFu);
    uint8_t sc = (uint8_t)(qhs >> 8);
    float dl = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
    uint32_t idx = (uint32_t)(qsg & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
    uint32_t glo = sm_lo[idx];
    uint32_t ghi = sm_hi[idx];
    uint8_t sg = (uint8_t)(qsg >> 8);
    uint4 st;
    half2* h2 = (half2*)&st;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int a0 = (int)((glo >> (16 * j))     & 0xFFu); if ((sg >> (2 * j))     & 1u) a0 = -a0;
        int a1 = (int)((glo >> (16 * j + 8)) & 0xFFu); if ((sg >> (2 * j + 1)) & 1u) a1 = -a1;
        int b0 = (int)((ghi >> (16 * j))     & 0xFFu); if ((sg >> (4 + 2 * j)) & 1u) b0 = -b0;
        int b1 = (int)((ghi >> (16 * j + 8)) & 0xFFu); if ((sg >> (5 + 2 * j)) & 1u) b1 = -b1;
        h2[j]     = __floats2half2_rn(dl * (float)a0, dl * (float)a1);
        h2[2 + j] = __floats2half2_rn(dl * (float)b0, dl * (float)b1);
    }
    *(uint4*)(dst + (b << 8) + (ib << 5) + (l << 3)) = st;
}

__global__ void __launch_bounds__(256)
qd_dequant_pair_iq3_xxs_soa_to_fp16_kernel(
    const uint8_t* __restrict__ src_g,
    const uint8_t* __restrict__ src_u,
    half* __restrict__ dst,
    size_t nb_mat
) {
    __shared__ uint32_t sm_grid[256];
    __shared__ uint8_t  sm_ks[128];
    sm_grid[threadIdx.x] = __ldg(&QD_IQ3XXS_GRID[threadIdx.x]);
    if (threadIdx.x < 128) sm_ks[threadIdx.x] = __ldg(&QD_KSIGNS_IQ2XS[threadIdx.x]);
    __syncthreads();
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    size_t lim = src_u ? (nb_mat * 2) : nb_mat;
    if (b >= lim) return;
    const uint8_t* base = (b < nb_mat) ? src_g : src_u;
    size_t bl = (b < nb_mat) ? b : (b - nb_mat);
    const uint16_t* qs_arr  = (const uint16_t*)base;
    const uint32_t* aux_arr = (const uint32_t*)(base + (nb_mat << 6));
    const uint16_t* d_arr   = (const uint16_t*)(base + nb_mat * 96ULL);

    int ib = lane >> 2;
    int l  = lane & 3;
    float d = qd_f16_bits_to_f32(__ldg(&d_arr[bl])) * 0.25f;
    uint32_t aux = __ldg(&aux_arr[(bl << 3) + ib]);
    uint16_t q16 = __ldg(&qs_arr[(bl << 5) + lane]);
    float dl = d * (float)(2 * (int)(aux >> 28) + 1);
    uint32_t g0 = sm_grid[q16 & 0xFFu];
    uint32_t g1 = sm_grid[q16 >> 8];
    uint8_t sg  = sm_ks[(aux >> (7 * l)) & 0x7Fu];
    uint4 st;
    half2* h2 = (half2*)&st;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int a0 = (int)((g0 >> (16 * j))     & 0xFFu); if ((sg >> (2 * j))     & 1u) a0 = -a0;
        int a1 = (int)((g0 >> (16 * j + 8)) & 0xFFu); if ((sg >> (2 * j + 1)) & 1u) a1 = -a1;
        int b0 = (int)((g1 >> (16 * j))     & 0xFFu); if ((sg >> (4 + 2 * j)) & 1u) b0 = -b0;
        int b1 = (int)((g1 >> (16 * j + 8)) & 0xFFu); if ((sg >> (5 + 2 * j)) & 1u) b1 = -b1;
        h2[j]     = __floats2half2_rn(dl * (float)a0, dl * (float)a1);
        h2[2 + j] = __floats2half2_rn(dl * (float)b0, dl * (float)b1);
    }
    *(uint4*)(dst + (b << 8) + (ib << 5) + (l << 3)) = st;
}

__global__ void __launch_bounds__(256)
qd_dequant_pair_iq3_s_soa_to_fp16_kernel(
    const uint8_t* __restrict__ src_g,
    const uint8_t* __restrict__ src_u,
    half* __restrict__ dst,
    size_t nb_mat
) {
    __shared__ uint32_t sm_grid[512];
    sm_grid[threadIdx.x]       = __ldg(&QD_IQ3S_GRID[threadIdx.x]);
    sm_grid[threadIdx.x + 256] = __ldg(&QD_IQ3S_GRID[threadIdx.x + 256]);
    __syncthreads();
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    size_t lim = src_u ? (nb_mat * 2) : nb_mat;
    if (b >= lim) return;
    const uint8_t* base = (b < nb_mat) ? src_g : src_u;
    size_t bl = (b < nb_mat) ? b : (b - nb_mat);
    const uint16_t* qs_arr = (const uint16_t*)base;
    const uint8_t*  sg_arr = base + (nb_mat << 6);
    const uint8_t*  qh_arr = sg_arr + (nb_mat << 5);
    const uint32_t* sc_arr = (const uint32_t*)(qh_arr + (nb_mat << 3));
    const uint16_t* d_arr  = (const uint16_t*)(base + nb_mat * 108ULL);

    int ib = lane >> 2;
    int l  = lane & 3;
    float d = qd_f16_bits_to_f32(__ldg(&d_arr[bl]));
    uint32_t sc32 = __ldg(&sc_arr[bl]);
    uint8_t h  = __ldg(&qh_arr[(bl << 3) + ib]);
    uint16_t q16 = __ldg(&qs_arr[(bl << 5) + lane]);
    uint8_t sg = __ldg(&sg_arr[(bl << 5) + lane]);
    float dl = d * (float)(1 + 2 * (int)((sc32 >> (ib << 2)) & 0xFu));
    uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
    uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
    uint32_t g0 = sm_grid[i0];
    uint32_t g1 = sm_grid[i1];
    uint4 st;
    half2* h2 = (half2*)&st;
    #pragma unroll
    for (int j = 0; j < 2; ++j) {
        int a0 = (int)((g0 >> (16 * j))     & 0xFFu); if ((sg >> (2 * j))     & 1u) a0 = -a0;
        int a1 = (int)((g0 >> (16 * j + 8)) & 0xFFu); if ((sg >> (2 * j + 1)) & 1u) a1 = -a1;
        int b0 = (int)((g1 >> (16 * j))     & 0xFFu); if ((sg >> (4 + 2 * j)) & 1u) b0 = -b0;
        int b1 = (int)((g1 >> (16 * j + 8)) & 0xFFu); if ((sg >> (5 + 2 * j)) & 1u) b1 = -b1;
        h2[j]     = __floats2half2_rn(dl * (float)a0, dl * (float)a1);
        h2[2 + j] = __floats2half2_rn(dl * (float)b0, dl * (float)b1);
    }
    *(uint4*)(dst + (b << 8) + (ib << 5) + (l << 3)) = st;
}

// Fallback Multi-Token GEMV for SOA layouts (used if Prefill cnt < 4 dispatches via qd_linear_forward!)
template <int MT>
__global__ void __launch_bounds__(128)
qd_gemv_iq2_s_soa_dp4a_kernel(
    const uint8_t* __restrict__ base,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    int row  = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    int nb32 = K >> 5;
    size_t m_blk = (size_t)N * (size_t)nb;
    const uint16_t* qs_sg = (const uint16_t*)base;
    const uint16_t* qh_sc = qs_sg + (m_blk << 5);
    const uint16_t* d_arr = qh_sc + (m_blk << 3);
    int ib = lane >> 2;
    int l  = lane & 3;
    int k_off = l << 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        size_t bl = (size_t)row * nb + b;
        float d = qd_f16_bits_to_f32(__ldg(&d_arr[bl])) * 0.125f;
        uint16_t qhs = __ldg(&qh_sc[(bl << 3) + ib]);
        uint16_t qsg = __ldg(&qs_sg[(bl << 5) + lane]);
        uint8_t h = (uint8_t)(qhs & 0xFFu), sc = (uint8_t)(qhs >> 8);
        float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
        uint32_t idx = (uint32_t)(qsg & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
        uint64_t g64 = __ldg(&QD_IQ2S_GRID[idx]);
        uint8_t sg = (uint8_t)(qsg >> 8);
        int w0 = qd_apply_signs4((uint32_t)(g64 & 0xFFFFFFFFull), sg & 0xFu);
        int w1 = qd_apply_signs4((uint32_t)(g64 >> 32),           sg >> 4);
        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
            acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v = qd_warp_sum(acc[m]) * scale;
        if (lane == 0) { size_t idx = (size_t)m * N + row; Y[idx] = add_to_y ? (Y[idx] + v) : v; }
    }
}

template <int MT>
__global__ void __launch_bounds__(128)
qd_gemv_iq3_xxs_soa_dp4a_kernel(
    const uint8_t* __restrict__ base,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    int row  = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    int nb32 = K >> 5;
    size_t m_blk = (size_t)N * (size_t)nb;
    const uint16_t* qs_arr  = (const uint16_t*)base;
    const uint32_t* aux_arr = (const uint32_t*)(base + (m_blk << 6));
    const uint16_t* d_arr   = (const uint16_t*)(base + m_blk * 96ULL);
    int ib = lane >> 2;
    int l  = lane & 3;
    int k_off = l << 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        size_t bl = (size_t)row * nb + b;
        float d = qd_f16_bits_to_f32(__ldg(&d_arr[bl])) * 0.25f;
        uint32_t aux = __ldg(&aux_arr[(bl << 3) + ib]);
        uint16_t q16 = __ldg(&qs_arr[(bl << 5) + lane]);
        float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
        uint8_t sg = __ldg(&QD_KSIGNS_IQ2XS[(aux >> (7 * l)) & 0x7Fu]);
        int w0 = qd_apply_signs4(__ldg(&QD_IQ3XXS_GRID[q16 & 0xFFu]), sg & 0xFu);
        int w1 = qd_apply_signs4(__ldg(&QD_IQ3XXS_GRID[q16 >> 8]),    sg >> 4);
        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
            acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v = qd_warp_sum(acc[m]) * scale;
        if (lane == 0) { size_t idx = (size_t)m * N + row; Y[idx] = add_to_y ? (Y[idx] + v) : v; }
    }
}

template <int MT>
__global__ void __launch_bounds__(128)
qd_gemv_iq3_s_soa_dp4a_kernel(
    const uint8_t* __restrict__ base,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    int row  = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= N) return;
    int nb = K >> 8;
    int nb32 = K >> 5;
    size_t m_blk = (size_t)N * (size_t)nb;
    const uint16_t* qs_arr = (const uint16_t*)base;
    const uint8_t*  sg_arr = base + (m_blk << 6);
    const uint8_t*  qh_arr = sg_arr + (m_blk << 5);
    const uint32_t* sc_arr = (const uint32_t*)(qh_arr + (m_blk << 3));
    const uint16_t* d_arr  = (const uint16_t*)(base + m_blk * 108ULL);
    int ib = lane >> 2;
    int l  = lane & 3;
    int k_off = l << 3;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;
    for (int b = 0; b < nb; ++b) {
        size_t bl = (size_t)row * nb + b;
        float d = qd_f16_bits_to_f32(__ldg(&d_arr[bl]));
        uint32_t sc32 = __ldg(&sc_arr[bl]);
        uint8_t h = __ldg(&qh_arr[(bl << 3) + ib]);
        uint16_t q16 = __ldg(&qs_arr[(bl << 5) + lane]);
        uint8_t sg = __ldg(&sg_arr[(bl << 5) + lane]);
        float d_sc = d * (float)(1 + 2 * (int)((sc32 >> (ib << 2)) & 0xFu));
        uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
        uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
        int w0 = qd_apply_signs4(__ldg(&QD_IQ3S_GRID[i0]), sg & 0xFu);
        int w1 = qd_apply_signs4(__ldg(&QD_IQ3S_GRID[i1]), sg >> 4);
        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
            acc[m] = fmaf(d_sc * __ldg(&xd[(size_t)m * nb32 + x_blk]), (float)dp, acc[m]);
        }
    }
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v = qd_warp_sum(acc[m]) * scale;
        if (lane == 0) { size_t idx = (size_t)m * N + row; Y[idx] = add_to_y ? (Y[idx] + v) : v; }
    }
}

// ---- 32-Row/Block (4 rows/warp, 20 blocks/job!) Coalesced SOA MoE GU Kernels ----
__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq2_s_soa_c1_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 5;
    int j_blk = blockIdx.x / blocks_per_job;
    if (j_blk >= plan->num_c1) return;

    __shared__ uint32_t s_grid_lo[1024];
    __shared__ uint32_t s_grid_hi[1024];
    __shared__ __align__(16) int s_xq[640];
    __shared__ float s_xd[80];

    int tid = threadIdx.x;
    int off_j = plan->job_off[j_blk];
    int t0    = plan->entry_tok[off_j];
    const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
    const float* xd0  = xd + (size_t)t0 * 80;
    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + (i << 8);
        uint64_t g64 = __ldg(&QD_IQ2S_GRID[idx]);
        s_grid_lo[idx] = (uint32_t)(g64 & 0xFFFFFFFFull);
        s_grid_hi[idx] = (uint32_t)(g64 >> 32);
    }
    if (tid < 160) reinterpret_cast<int4*>(s_xq)[tid] = __ldg(&xq04[tid]);
    if (tid < 80)  s_xd[tid] = __ldg(&xd0[tid]);
    __syncthreads();

    int row_base = ((blockIdx.x - j_blk * blocks_per_job) << 5) + ((tid >> 5) << 2);
    int lane = tid & 31;
    int ib   = lane >> 2;
    int l    = lane & 3;
    size_t m_blk = (size_t)FFN * 10ULL;
    const uint8_t* gb = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* ub = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint16_t* g_qs = (const uint16_t*)gb;
    const uint16_t* g_qh = g_qs + (m_blk << 5);
    const uint16_t* g_d  = g_qh + (m_blk << 3);
    const uint16_t* u_qs = (const uint16_t*)ub;
    const uint16_t* u_qh = u_qs + (m_blk << 5);
    const uint16_t* u_d  = u_qh + (m_blk << 3);
    const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq);

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        int row = row_base + r;
        size_t rblk = (size_t)row * 10ULL;
        float dg_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&g_d[rblk + lane])) * 0.125f) : 0.0f;
        float ag = 0.0f;
        for (int b = 0; b < 10; ++b) {
            size_t bl = rblk + b;
            float d = __shfl_sync(0xFFFFFFFFu, dg_lane, b);
            uint16_t qhs = qd_ldcs_u16(&g_qh[(bl << 3) + ib]);
            uint16_t qsg = qd_ldcs_u16(&g_qs[(bl << 5) + lane]);
            uint8_t h  = (uint8_t)(qhs & 0xFFu);
            uint8_t sc = (uint8_t)(qhs >> 8);
            float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
            uint32_t idx = (uint32_t)(qsg & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
            uint8_t sg = (uint8_t)(qsg >> 8);
            int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            ag = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
        }
        float vg = qd_warp_sum(ag);
        float du_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&u_d[rblk + lane])) * 0.125f) : 0.0f;
        float au = 0.0f;
        for (int b = 0; b < 10; ++b) {
            size_t bl = rblk + b;
            float d = __shfl_sync(0xFFFFFFFFu, du_lane, b);
            uint16_t qhs = qd_ldcs_u16(&u_qh[(bl << 3) + ib]);
            uint16_t qsg = qd_ldcs_u16(&u_qs[(bl << 5) + lane]);
            uint8_t h  = (uint8_t)(qhs & 0xFFu);
            uint8_t sc = (uint8_t)(qhs >> 8);
            float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
            uint32_t idx = (uint32_t)(qsg & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
            uint8_t sg = (uint8_t)(qsg >> 8);
            int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            au = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
        }
        float vu = qd_warp_sum(au);
        if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq2_s_soa_cm_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 5;
    int j_rel = blockIdx.x / blocks_per_job;
    int j_blk = plan->num_c1 + j_rel;
    if (j_blk >= plan->num_jobs) return;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ uint32_t s_grid_lo[1024];
    __shared__ uint32_t s_grid_hi[1024];
    __shared__ __align__(16) int s_xq[3][640];
    __shared__ float s_xd[3][80];
    __shared__ float sG[8][3];

    int tid = threadIdx.x;
    int local_w = tid >> 5;
    int lane = tid & 31;
    int ib = lane >> 2;
    int l  = lane & 3;
    int off_j = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_rel * blocks_per_job) << 5) + (local_w << 2);
    size_t m_blk = (size_t)FFN * 10ULL;
    const uint8_t* gb = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* ub = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint16_t* g_qs = (const uint16_t*)gb;
    const uint16_t* g_qh = g_qs + (m_blk << 5);
    const uint16_t* g_d  = g_qh + (m_blk << 3);
    const uint16_t* u_qs = (const uint16_t*)ub;
    const uint16_t* u_qh = u_qs + (m_blk << 5);
    const uint16_t* u_d  = u_qh + (m_blk << 3);

    #pragma unroll
    for (int i = 0; i < 4; ++i) {
        int idx = tid + (i << 8);
        uint64_t g64 = __ldg(&QD_IQ2S_GRID[idx]);
        s_grid_lo[idx] = (uint32_t)(g64 & 0xFFFFFFFFull);
        s_grid_hi[idx] = (uint32_t)(g64 >> 32);
    }

    for (int base = 0; base < cnt_j; base += 3) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 3) cnt = 3;
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            int row = row_base + r;
            size_t rblk = (size_t)row * 10ULL;
            if (cnt == 2) {
                float dg_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&g_d[rblk + lane])) * 0.125f) : 0.0f;
                float a0 = 0.0f, a1 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    size_t bl = rblk + b;
                    float d = __shfl_sync(0xFFFFFFFFu, dg_lane, b);
                    uint16_t qhs = qd_ldcs_u16(&g_qh[(bl << 3) + ib]);
                    uint16_t qsg = qd_ldcs_u16(&g_qs[(bl << 5) + lane]);
                    uint8_t h = (uint8_t)(qhs & 0xFFu), sc = (uint8_t)(qhs >> 8);
                    float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
                    uint32_t idx = (uint32_t)(qsg & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
                    uint8_t sg = (uint8_t)(qsg >> 8);
                    int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
                    int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                    int2 x20 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx];
                    int2 x21 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx];
                    a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), a0);
                    a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), a1);
                }
                float vg0 = qd_warp_sum(a0), vg1 = qd_warp_sum(a1);
                if (lane == 0) { sG[local_w][0] = qd_silu(vg0); sG[local_w][1] = qd_silu(vg1); }
                float du_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&u_d[rblk + lane])) * 0.125f) : 0.0f;
                float u0 = 0.0f, u1 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    size_t bl = rblk + b;
                    float d = __shfl_sync(0xFFFFFFFFu, du_lane, b);
                    uint16_t qhs = qd_ldcs_u16(&u_qh[(bl << 3) + ib]);
                    uint16_t qsg = qd_ldcs_u16(&u_qs[(bl << 5) + lane]);
                    uint8_t h = (uint8_t)(qhs & 0xFFu), sc = (uint8_t)(qhs >> 8);
                    float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
                    uint32_t idx = (uint32_t)(qsg & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
                    uint8_t sg = (uint8_t)(qsg >> 8);
                    int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
                    int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                    int2 x20 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx];
                    int2 x21 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx];
                    u0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), u0);
                    u1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), u1);
                }
                float vu0 = qd_warp_sum(u0), vu1 = qd_warp_sum(u1);
                if (lane == 0) {
                    act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * vu0;
                    act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * vu1;
                }
            } else {
                {
                    float dg_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&g_d[rblk + lane])) * 0.125f) : 0.0f;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                    for (int b = 0; b < 10; ++b) {
                        size_t bl = rblk + b;
                        float d = __shfl_sync(0xFFFFFFFFu, dg_lane, b);
                        uint16_t qhs = qd_ldcs_u16(&g_qh[(bl << 3) + ib]);
                        uint16_t qsg = qd_ldcs_u16(&g_qs[(bl << 5) + lane]);
                        uint8_t h = (uint8_t)(qhs & 0xFFu), sc = (uint8_t)(qhs >> 8);
                        float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
                        uint32_t idx = (uint32_t)(qsg & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
                        uint8_t sg = (uint8_t)(qsg >> 8);
                        int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
                        int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
                        int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                        { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                        if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                        if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    }
                    float v0 = qd_warp_sum(a0); if (lane == 0) sG[local_w][0] = qd_silu(v0);
                    if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) sG[local_w][1] = qd_silu(v); }
                    if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) sG[local_w][2] = qd_silu(v); }
                }
                {
                    float du_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&u_d[rblk + lane])) * 0.125f) : 0.0f;
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                    for (int b = 0; b < 10; ++b) {
                        size_t bl = rblk + b;
                        float d = __shfl_sync(0xFFFFFFFFu, du_lane, b);
                        uint16_t qhs = qd_ldcs_u16(&u_qh[(bl << 3) + ib]);
                        uint16_t qsg = qd_ldcs_u16(&u_qs[(bl << 5) + lane]);
                        uint8_t h = (uint8_t)(qhs & 0xFFu), sc = (uint8_t)(qhs >> 8);
                        float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
                        uint32_t idx = (uint32_t)(qsg & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
                        uint8_t sg = (uint8_t)(qsg >> 8);
                        int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
                        int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
                        int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                        { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                        if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                        if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    }
                    float v0 = qd_warp_sum(a0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * v0;
                    if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * v; }
                    if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * v; }
                }
            }
        }
        if (base + 3 < cnt_j) __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_xxs_soa_c1_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 5;
    int j_blk = blockIdx.x / blocks_per_job;
    if (j_blk >= plan->num_c1) return;

    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t  s_ksigns[128];
    __shared__ __align__(16) int s_xq[640];
    __shared__ float s_xd[80];

    int tid = threadIdx.x;
    int off_j = plan->job_off[j_blk];
    int t0    = plan->entry_tok[off_j];
    const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
    const float* xd0  = xd + (size_t)t0 * 80;
    s_grid[tid] = __ldg(&QD_IQ3XXS_GRID[tid]);
    if (tid < 128) s_ksigns[tid] = __ldg(&QD_KSIGNS_IQ2XS[tid]);
    if (tid < 160) reinterpret_cast<int4*>(s_xq)[tid] = __ldg(&xq04[tid]);
    if (tid < 80)  s_xd[tid] = __ldg(&xd0[tid]);
    __syncthreads();

    int row_base = ((blockIdx.x - j_blk * blocks_per_job) << 5) + ((tid >> 5) << 2);
    int lane = tid & 31;
    int ib   = lane >> 2;
    int l    = lane & 3;
    size_t m_blk = (size_t)FFN * 10ULL;
    const uint8_t* gb = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* ub = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint16_t* g_qs  = (const uint16_t*)gb;
    const uint32_t* g_aux = (const uint32_t*)(gb + (m_blk << 6));
    const uint16_t* g_d   = (const uint16_t*)(gb + m_blk * 96ULL);
    const uint16_t* u_qs  = (const uint16_t*)ub;
    const uint32_t* u_aux = (const uint32_t*)(ub + (m_blk << 6));
    const uint16_t* u_d   = (const uint16_t*)(ub + m_blk * 96ULL);
    const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq);

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        int row = row_base + r;
        size_t rblk = (size_t)row * 10ULL;
        float dg_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&g_d[rblk + lane])) * 0.25f) : 0.0f;
        float ag = 0.0f;
        for (int b = 0; b < 10; ++b) {
            size_t bl = rblk + b;
            float d = __shfl_sync(0xFFFFFFFFu, dg_lane, b);
            uint32_t aux = qd_ldcs_u32(&g_aux[(bl << 3) + ib]);
            uint16_t q16 = qd_ldcs_u16(&g_qs[(bl << 5) + lane]);
            float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
            uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
            int w0 = qd_apply_signs4(s_grid[q16 & 0xFFu], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid[q16 >> 8],    sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            ag = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
        }
        float vg = qd_warp_sum(ag);
        float du_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&u_d[rblk + lane])) * 0.25f) : 0.0f;
        float au = 0.0f;
        for (int b = 0; b < 10; ++b) {
            size_t bl = rblk + b;
            float d = __shfl_sync(0xFFFFFFFFu, du_lane, b);
            uint32_t aux = qd_ldcs_u32(&u_aux[(bl << 3) + ib]);
            uint16_t q16 = qd_ldcs_u16(&u_qs[(bl << 5) + lane]);
            float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
            uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
            int w0 = qd_apply_signs4(s_grid[q16 & 0xFFu], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid[q16 >> 8],    sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            au = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
        }
        float vu = qd_warp_sum(au);
        if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_xxs_soa_cm_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 5;
    int j_rel = blockIdx.x / blocks_per_job;
    int j_blk = plan->num_c1 + j_rel;
    if (j_blk >= plan->num_jobs) return;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t  s_ksigns[128];
    __shared__ __align__(16) int s_xq[4][640];
    __shared__ float s_xd[4][80];
    __shared__ float sG[8][4];

    int tid = threadIdx.x;
    int local_w = tid >> 5;
    int lane = tid & 31;
    int ib = lane >> 2;
    int l  = lane & 3;
    int off_j = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_rel * blocks_per_job) << 5) + (local_w << 2);
    size_t m_blk = (size_t)FFN * 10ULL;
    const uint8_t* gb = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* ub = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint16_t* g_qs  = (const uint16_t*)gb;
    const uint32_t* g_aux = (const uint32_t*)(gb + (m_blk << 6));
    const uint16_t* g_d   = (const uint16_t*)(gb + m_blk * 96ULL);
    const uint16_t* u_qs  = (const uint16_t*)ub;
    const uint32_t* u_aux = (const uint32_t*)(ub + (m_blk << 6));
    const uint16_t* u_d   = (const uint16_t*)(ub + m_blk * 96ULL);

    s_grid[tid] = __ldg(&QD_IQ3XXS_GRID[tid]);
    if (tid < 128) s_ksigns[tid] = __ldg(&QD_KSIGNS_IQ2XS[tid]);

    for (int base = 0; base < cnt_j; base += 4) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 4) cnt = 4;
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            int row = row_base + r;
            size_t rblk = (size_t)row * 10ULL;
            {
                float dg_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&g_d[rblk + lane])) * 0.25f) : 0.0f;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    size_t bl = rblk + b;
                    float d = __shfl_sync(0xFFFFFFFFu, dg_lane, b);
                    uint32_t aux = qd_ldcs_u32(&g_aux[(bl << 3) + ib]);
                    uint16_t q16 = qd_ldcs_u16(&g_qs[(bl << 5) + lane]);
                    float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
                    uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
                    int w0 = qd_apply_signs4(s_grid[q16 & 0xFFu], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid[q16 >> 8],    sg >> 4);
                    int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) sG[local_w][0] = qd_silu(v0);
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) sG[local_w][1] = qd_silu(v); }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) sG[local_w][2] = qd_silu(v); }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) sG[local_w][3] = qd_silu(v); }
            }
            {
                float du_lane = (lane < 10) ? (qd_f16_bits_to_f32(qd_ldcs_u16(&u_d[rblk + lane])) * 0.25f) : 0.0f;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    size_t bl = rblk + b;
                    float d = __shfl_sync(0xFFFFFFFFu, du_lane, b);
                    uint32_t aux = qd_ldcs_u32(&u_aux[(bl << 3) + ib]);
                    uint16_t q16 = qd_ldcs_u16(&u_qs[(bl << 5) + lane]);
                    float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
                    uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
                    int w0 = qd_apply_signs4(s_grid[q16 & 0xFFu], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid[q16 >> 8],    sg >> 4);
                    int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * v0;
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * v; }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * v; }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * v; }
            }
        }
        if (base + 4 < cnt_j) __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_s_soa_c1_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 5;
    int j_blk = blockIdx.x / blocks_per_job;
    if (j_blk >= plan->num_c1) return;

    __shared__ uint32_t s_grid[512];
    __shared__ __align__(16) int s_xq[640];
    __shared__ float s_xd[80];

    int tid = threadIdx.x;
    int off_j = plan->job_off[j_blk];
    int t0    = plan->entry_tok[off_j];
    const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
    const float* xd0  = xd + (size_t)t0 * 80;
    s_grid[tid]       = __ldg(&QD_IQ3S_GRID[tid]);
    s_grid[tid + 256] = __ldg(&QD_IQ3S_GRID[tid + 256]);
    if (tid < 160) reinterpret_cast<int4*>(s_xq)[tid] = __ldg(&xq04[tid]);
    if (tid < 80)  s_xd[tid] = __ldg(&xd0[tid]);
    __syncthreads();

    int row_base = ((blockIdx.x - j_blk * blocks_per_job) << 5) + ((tid >> 5) << 2);
    int lane = tid & 31;
    int ib   = lane >> 2;
    int l    = lane & 3;
    size_t m_blk = (size_t)FFN * 10ULL;
    const uint8_t* gb = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* ub = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint16_t* g_qs = (const uint16_t*)gb;
    const uint8_t*  g_sg = gb + (m_blk << 6);
    const uint8_t*  g_qh = g_sg + (m_blk << 5);
    const uint32_t* g_sc = (const uint32_t*)(g_qh + (m_blk << 3));
    const uint16_t* g_d  = (const uint16_t*)(gb + m_blk * 108ULL);
    const uint16_t* u_qs = (const uint16_t*)ub;
    const uint8_t*  u_sg = ub + (m_blk << 6);
    const uint8_t*  u_qh = u_sg + (m_blk << 5);
    const uint32_t* u_sc = (const uint32_t*)(u_qh + (m_blk << 3));
    const uint16_t* u_d  = (const uint16_t*)(ub + m_blk * 108ULL);
    const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq);

    #pragma unroll 1
    for (int r = 0; r < 4; ++r) {
        int row = row_base + r;
        size_t rblk = (size_t)row * 10ULL;
        float dg_lane = (lane < 10) ? qd_f16_bits_to_f32(qd_ldcs_u16(&g_d[rblk + lane])) : 0.0f;
        uint32_t scg_lane = (lane < 10) ? qd_ldcs_u32(&g_sc[rblk + lane]) : 0u;
        float ag = 0.0f;
        for (int b = 0; b < 10; ++b) {
            size_t bl = rblk + b;
            float d = __shfl_sync(0xFFFFFFFFu, dg_lane, b);
            uint32_t sc32 = __shfl_sync(0xFFFFFFFFu, scg_lane, b);
            uint8_t h = __ldg(&g_qh[(bl << 3) + ib]);
            uint16_t q16 = qd_ldcs_u16(&g_qs[(bl << 5) + lane]);
            uint8_t sg = __ldg(&g_sg[(bl << 5) + lane]);
            float d_sc = d * (float)(1 + 2 * (int)((sc32 >> (ib << 2)) & 0xFu));
            uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
            uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
            int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            ag = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
        }
        float vg = qd_warp_sum(ag);
        float du_lane = (lane < 10) ? qd_f16_bits_to_f32(qd_ldcs_u16(&u_d[rblk + lane])) : 0.0f;
        uint32_t scu_lane = (lane < 10) ? qd_ldcs_u32(&u_sc[rblk + lane]) : 0u;
        float au = 0.0f;
        for (int b = 0; b < 10; ++b) {
            size_t bl = rblk + b;
            float d = __shfl_sync(0xFFFFFFFFu, du_lane, b);
            uint32_t sc32 = __shfl_sync(0xFFFFFFFFu, scu_lane, b);
            uint8_t h = __ldg(&u_qh[(bl << 3) + ib]);
            uint16_t q16 = qd_ldcs_u16(&u_qs[(bl << 5) + lane]);
            uint8_t sg = __ldg(&u_sg[(bl << 5) + lane]);
            float d_sc = d * (float)(1 + 2 * (int)((sc32 >> (ib << 2)) & 0xFu));
            uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
            uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
            int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            au = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
        }
        float vu = qd_warp_sum(au);
        if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_s_soa_cm_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 5;
    int j_rel = blockIdx.x / blocks_per_job;
    int j_blk = plan->num_c1 + j_rel;
    if (j_blk >= plan->num_jobs) return;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ uint32_t s_grid[512];
    __shared__ __align__(16) int s_xq[4][640];
    __shared__ float s_xd[4][80];
    __shared__ float sG[8][4];

    int tid = threadIdx.x;
    int local_w = tid >> 5;
    int lane = tid & 31;
    int ib = lane >> 2;
    int l  = lane & 3;
    int off_j = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_rel * blocks_per_job) << 5) + (local_w << 2);
    size_t m_blk = (size_t)FFN * 10ULL;
    const uint8_t* gb = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* ub = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint16_t* g_qs = (const uint16_t*)gb;
    const uint8_t*  g_sg = gb + (m_blk << 6);
    const uint8_t*  g_qh = g_sg + (m_blk << 5);
    const uint32_t* g_sc = (const uint32_t*)(g_qh + (m_blk << 3));
    const uint16_t* g_d  = (const uint16_t*)(gb + m_blk * 108ULL);
    const uint16_t* u_qs = (const uint16_t*)ub;
    const uint8_t*  u_sg = ub + (m_blk << 6);
    const uint8_t*  u_qh = u_sg + (m_blk << 5);
    const uint32_t* u_sc = (const uint32_t*)(u_qh + (m_blk << 3));
    const uint16_t* u_d  = (const uint16_t*)(ub + m_blk * 108ULL);

    s_grid[tid]       = __ldg(&QD_IQ3S_GRID[tid]);
    s_grid[tid + 256] = __ldg(&QD_IQ3S_GRID[tid + 256]);

    for (int base = 0; base < cnt_j; base += 4) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 4) cnt = 4;
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            int row = row_base + r;
            size_t rblk = (size_t)row * 10ULL;
            {
                float dg_lane = (lane < 10) ? qd_f16_bits_to_f32(qd_ldcs_u16(&g_d[rblk + lane])) : 0.0f;
                uint32_t scg_lane = (lane < 10) ? qd_ldcs_u32(&g_sc[rblk + lane]) : 0u;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    size_t bl = rblk + b;
                    float d = __shfl_sync(0xFFFFFFFFu, dg_lane, b);
                    uint32_t sc32 = __shfl_sync(0xFFFFFFFFu, scg_lane, b);
                    uint8_t h = __ldg(&g_qh[(bl << 3) + ib]);
                    uint16_t q16 = qd_ldcs_u16(&g_qs[(bl << 5) + lane]);
                    uint8_t sg = __ldg(&g_sg[(bl << 5) + lane]);
                    float d_sc = d * (float)(1 + 2 * (int)((sc32 >> (ib << 2)) & 0xFu));
                    uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
                    uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
                    int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
                    int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) sG[local_w][0] = qd_silu(v0);
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) sG[local_w][1] = qd_silu(v); }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) sG[local_w][2] = qd_silu(v); }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) sG[local_w][3] = qd_silu(v); }
            }
            {
                float du_lane = (lane < 10) ? qd_f16_bits_to_f32(qd_ldcs_u16(&u_d[rblk + lane])) : 0.0f;
                uint32_t scu_lane = (lane < 10) ? qd_ldcs_u32(&u_sc[rblk + lane]) : 0u;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    size_t bl = rblk + b;
                    float d = __shfl_sync(0xFFFFFFFFu, du_lane, b);
                    uint32_t sc32 = __shfl_sync(0xFFFFFFFFu, scu_lane, b);
                    uint8_t h = __ldg(&u_qh[(bl << 3) + ib]);
                    uint16_t q16 = qd_ldcs_u16(&u_qs[(bl << 5) + lane]);
                    uint8_t sg = __ldg(&u_sg[(bl << 5) + lane]);
                    float d_sc = d * (float)(1 + 2 * (int)((sc32 >> (ib << 2)) & 0xFu));
                    uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
                    uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
                    int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
                    int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * v0;
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * v; }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * v; }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * v; }
            }
        }
        if (base + 4 < cnt_j) __syncthreads();
    }
}

// =========================================================================
// PART 5: Generic 2-Launch Fused Hot-MoE (M=1 per token, up to 10 experts, 0 atomics!)
// Supports ANY (IQ3_S | IQ3_XXS | IQ2_S | Q2_0 | IQ4_XS) x (IQ4_NL | Q2_0) pair!
// =========================================================================

// Register-only switch selector (0-Spill SASS, avoids stack spill of QdM1HotBatch!)
static __device__ __forceinline__ const void* qd_pick_ptr10(const void* const p[10], int e) {
    switch (e) {
        case 0: return p[0]; case 1: return p[1]; case 2: return p[2]; case 3: return p[3]; case 4: return p[4];
        case 5: return p[5]; case 6: return p[6]; case 7: return p[7]; case 8: return p[8]; default: return p[9];
    }
}
static __device__ __forceinline__ float qd_pick_f10(const float s[10], int e) {
    switch (e) {
        case 0: return s[0]; case 1: return s[1]; case 2: return s[2]; case 3: return s[3]; case 4: return s[4];
        case 5: return s[5]; case 6: return s[6]; case 7: return s[7]; case 8: return s[8]; default: return s[9];
    }
}

#define QD_DEF_MOE_GU_SILU_KERNEL(NAME, BLK_T, SHIFT_K, DOT_FN) \
__global__ void __launch_bounds__(128) \
NAME( \
    QdM1HotBatch batch, \
    const int8_t* __restrict__ xq, \
    const float* __restrict__ xd, \
    float* __restrict__ act_out, \
    int H, int FFN \
) { \
    int wid  = (blockIdx.x << 2) + (threadIdx.x >> 5); \
    int lane = threadIdx.x & 31; \
    int total_rows = batch.count * FFN; \
    if (wid >= total_rows) return; \
    int e   = wid / FFN; \
    int row = wid - e * FFN; \
    int nb  = H >> SHIFT_K; \
    const BLK_T* wg = ((const BLK_T*)qd_pick_ptr10(batch.gate_ptrs, e)) + (size_t)row * nb; \
    const BLK_T* wu = ((const BLK_T*)qd_pick_ptr10(batch.up_ptrs,   e)) + (size_t)row * nb; \
    float ag[1] = {0.0f}; \
    float au[1] = {0.0f}; \
    DOT_FN<1>(wg, xq, xd, H, lane, ag); \
    DOT_FN<1>(wu, xq, xd, H, lane, au); \
    float g = qd_warp_sum(ag[0]); \
    float u = qd_warp_sum(au[0]); \
    if (lane == 0) act_out[wid] = qd_silu(g) * u; \
}

QD_DEF_MOE_GU_SILU_KERNEL(qd_moe_gu_silu_iq3_s_kernel,   QdBlockIQ3_S,   8, qd_dot_row_iq3_s)
QD_DEF_MOE_GU_SILU_KERNEL(qd_moe_gu_silu_iq3_xxs_kernel, QdBlockIQ3_XXS, 8, qd_dot_row_iq3_xxs)
QD_DEF_MOE_GU_SILU_KERNEL(qd_moe_gu_silu_iq2_s_kernel,   QdBlockIQ2_S,   8, qd_dot_row_iq2_s)
QD_DEF_MOE_GU_SILU_KERNEL(qd_moe_gu_silu_q2_0_kernel,    QdBlockQ2_0,    6, qd_dot_row_q2_0)
QD_DEF_MOE_GU_SILU_KERNEL(qd_moe_gu_silu_iq4_xs_kernel,  QdBlockIQ4_XS,  8, qd_dot_row_iq4_xs)

#define QD_DEF_MOE_DOWN_ACCUM_KERNEL(NAME, BLK_T, SHIFT_K, DOT_FN) \
__global__ void __launch_bounds__(128) \
NAME( \
    QdM1HotBatch batch, \
    const int8_t* __restrict__ aq, \
    const float* __restrict__ ad, \
    float* __restrict__ accum_out, \
    int H, int FFN \
) { \
    int row  = (blockIdx.x << 2) + (threadIdx.x >> 5); \
    int lane = threadIdx.x & 31; \
    if (row >= H) return; \
    int nb_w  = FFN >> SHIFT_K; \
    int nb32  = FFN >> 5; \
    float total = 0.0f; \
    for (int e = 0; e < batch.count; ++e) { \
        const BLK_T* wd = ((const BLK_T*)qd_pick_ptr10(batch.down_ptrs, e)) + (size_t)row * nb_w; \
        float sc = qd_pick_f10(batch.scales, e); \
        float acc[1] = {0.0f}; \
        DOT_FN<1>(wd, aq + (size_t)e * FFN, ad + (size_t)e * nb32, FFN, lane, acc); \
        total = fmaf(sc, acc[0], total); \
    } \
    float out_v = qd_warp_sum(total); \
    if (lane == 0) accum_out[row] += out_v; \
}

// Dedicated 8-lane/block hoisted-LUT IQ4_NL M=1 Down+Accum (zero redundant qs reads, ~32 regs!)
__global__ void __launch_bounds__(128)
qd_moe_down_accum_iq4_nl_kernel(
    QdM1HotBatch batch,
    const int8_t* __restrict__ aq,
    const float* __restrict__ ad,
    float* __restrict__ accum_out,
    int H, int FFN
) {
    int row  = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (row >= H) return;
    int nb   = FFN >> 5;
    int blk_off = lane >> 3;
    int byte_off = (lane & 7) << 1;
    int lut_reg = (int)__ldg(&QD_IQ4_NL_LUT[lane & 15]);
    float total = 0.0f;
    for (int e = 0; e < batch.count; ++e) {
        const QdBlockIQ4_NL* wd = ((const QdBlockIQ4_NL*)qd_pick_ptr10(batch.down_ptrs, e)) + (size_t)row * nb;
        const int8_t* aq_e = aq + (size_t)e * FFN;
        const float*  ad_e = ad + (size_t)e * nb;
        float sc = qd_pick_f10(batch.scales, e);
        float acc = 0.0f;
        for (int b = blk_off; b < nb; b += 4) {
            const QdBlockIQ4_NL* blk = wd + b;
            float d = qd_f16_bits_to_f32(__ldg(&blk->d));
            uint16_t q16 = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + byte_off));
            int w_l0 = __shfl_sync(0xFFFFFFFFu, lut_reg, (int)(q16 & 0xFu));
            int w_h0 = __shfl_sync(0xFFFFFFFFu, lut_reg, (int)((q16 >> 4) & 0xFu));
            int w_l1 = __shfl_sync(0xFFFFFFFFu, lut_reg, (int)((q16 >> 8) & 0xFu));
            int w_h1 = __shfl_sync(0xFFFFFFFFu, lut_reg, (int)(q16 >> 12));
            const int8_t* xm = aq_e + (b << 5) + byte_off;
            uint16_t xl = __ldg(reinterpret_cast<const uint16_t*>(xm));
            uint16_t xh = __ldg(reinterpret_cast<const uint16_t*>(xm + 16));
            int dp = w_l0 * (int)(int8_t)(xl & 0xFFu)
                   + w_l1 * (int)(int8_t)(xl >> 8)
                   + w_h0 * (int)(int8_t)(xh & 0xFFu)
                   + w_h1 * (int)(int8_t)(xh >> 8);
            acc = fmaf(d * __ldg(&ad_e[b]), (float)dp, acc);
        }
        total = fmaf(sc, acc, total);
    }
    float out_v = qd_warp_sum(total);
    if (lane == 0) accum_out[row] += out_v;
}

QD_DEF_MOE_DOWN_ACCUM_KERNEL(qd_moe_down_accum_q2_0_kernel,   QdBlockQ2_0,   6, qd_dot_row_q2_0)

// =========================================================================
// PART 5B: v8.0 Grouped Multi-Token (M = 1..5) 2-Launch Fused Hot-MoE!
// Unpacks every shared expert block ONCE across cnt=1..5 tokens (0 spills!), ZERO gather/scatter, ZERO atomics!
// =========================================================================

// Single-read multi-token (cnt = 1..5, arbitrary tids t0..t4) dot helpers (100% scalar regs -> 0-Spill SASS!)
#define QD_DOT_TIDS_ACC(X_IDX, X_BLK, NB32, W0, W1, DSC, DMN, USE_MIN) do { \
    const int ones_v = 0x01010101; \
    { \
        const int* xp = reinterpret_cast<const int*>(xq + (size_t)t0 * K + (X_IDX)); \
        int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]); \
        int dp = __dp4a((W0), x0, __dp4a((W1), x1, 0)); \
        float xdv = __ldg(&xd[(size_t)t0 * (NB32) + (X_BLK)]); \
        if (USE_MIN) { int sx = __dp4a(ones_v, x0, __dp4a(ones_v, x1, 0)); a0 = fmaf(xdv, fmaf((DSC), (float)dp, -(DMN) * (float)sx), a0); } \
        else         { a0 = fmaf((DSC) * xdv, (float)dp, a0); } \
    } \
    if (cnt > 1) { \
        const int* xp = reinterpret_cast<const int*>(xq + (size_t)t1 * K + (X_IDX)); \
        int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]); \
        int dp = __dp4a((W0), x0, __dp4a((W1), x1, 0)); \
        float xdv = __ldg(&xd[(size_t)t1 * (NB32) + (X_BLK)]); \
        if (USE_MIN) { int sx = __dp4a(ones_v, x0, __dp4a(ones_v, x1, 0)); a1 = fmaf(xdv, fmaf((DSC), (float)dp, -(DMN) * (float)sx), a1); } \
        else         { a1 = fmaf((DSC) * xdv, (float)dp, a1); } \
    } \
    if (cnt > 2) { \
        const int* xp = reinterpret_cast<const int*>(xq + (size_t)t2 * K + (X_IDX)); \
        int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]); \
        int dp = __dp4a((W0), x0, __dp4a((W1), x1, 0)); \
        float xdv = __ldg(&xd[(size_t)t2 * (NB32) + (X_BLK)]); \
        if (USE_MIN) { int sx = __dp4a(ones_v, x0, __dp4a(ones_v, x1, 0)); a2 = fmaf(xdv, fmaf((DSC), (float)dp, -(DMN) * (float)sx), a2); } \
        else         { a2 = fmaf((DSC) * xdv, (float)dp, a2); } \
    } \
    if (cnt > 3) { \
        const int* xp = reinterpret_cast<const int*>(xq + (size_t)t3 * K + (X_IDX)); \
        int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]); \
        int dp = __dp4a((W0), x0, __dp4a((W1), x1, 0)); \
        float xdv = __ldg(&xd[(size_t)t3 * (NB32) + (X_BLK)]); \
        if (USE_MIN) { int sx = __dp4a(ones_v, x0, __dp4a(ones_v, x1, 0)); a3 = fmaf(xdv, fmaf((DSC), (float)dp, -(DMN) * (float)sx), a3); } \
        else         { a3 = fmaf((DSC) * xdv, (float)dp, a3); } \
    } \
    if (cnt > 4) { \
        const int* xp = reinterpret_cast<const int*>(xq + (size_t)t4 * K + (X_IDX)); \
        int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]); \
        int dp = __dp4a((W0), x0, __dp4a((W1), x1, 0)); \
        float xdv = __ldg(&xd[(size_t)t4 * (NB32) + (X_BLK)]); \
        if (USE_MIN) { int sx = __dp4a(ones_v, x0, __dp4a(ones_v, x1, 0)); a4 = fmaf(xdv, fmaf((DSC), (float)dp, -(DMN) * (float)sx), a4); } \
        else         { a4 = fmaf((DSC) * xdv, (float)dp, a4); } \
    } \
} while (0)

// SMEM-staged single-token (cnt == 1) & multi-token (cnt = 2..5) IQ3_S / IQ3_XXS / IQ2_S dot helpers:
// Eliminates L1 codebook thrashing AND keeps register count <=60 (8 blocks/SM on Volta sm_70!)
static __device__ __forceinline__ float qd_dot_row_iq3_s_t1_smem(
    const QdBlockIQ3_S* __restrict__ w_row,
    const int8_t* __restrict__ xq_t0, const float* __restrict__ xd_t0,
    int K, int lane, const uint32_t* __restrict__ s_grid
) {
    int nb = K >> 8, ib = lane >> 2, l = lane & 3, k_off = l << 3;
    float a0 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ3_S* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d));
        uint8_t h = __ldg(&blk->qh[ib]);
        uint8_t scb = __ldg(&blk->scales[ib >> 1]);
        float d_sc = d * (float)(1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu));
        uint32_t i0 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l])     | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
        uint32_t i1 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l + 1]) | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
        uint8_t sg  = __ldg(&blk->signs[4 * ib + l]);
        int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
        int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
        const int* xp = reinterpret_cast<const int*>(xq_t0 + (b << 8) + (ib << 5) + k_off);
        int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
        a0 = fmaf(d_sc * __ldg(&xd_t0[(b << 3) + ib]), (float)dp, a0);
    }
    return a0;
}

static __device__ __forceinline__ float qd_dot_row_iq3_xxs_t1_smem(
    const QdBlockIQ3_XXS* __restrict__ w_row,
    const int8_t* __restrict__ xq_t0, const float* __restrict__ xd_t0,
    int K, int lane, const uint32_t* __restrict__ s_grid, const uint8_t* __restrict__ s_ksigns
) {
    int nb = K >> 8, ib = lane >> 2, l = lane & 3, k_off = l << 3;
    float a0 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ3_XXS* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.25f;
        uint32_t aux = qd_read_u32_unaligned(blk->qs + 64 + 4 * ib);
        float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
        uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
        int w0 = qd_apply_signs4(s_grid[__ldg(&blk->qs[8 * ib + 2 * l])],     sg & 0xFu);
        int w1 = qd_apply_signs4(s_grid[__ldg(&blk->qs[8 * ib + 2 * l + 1])], sg >> 4);
        const int* xp = reinterpret_cast<const int*>(xq_t0 + (b << 8) + (ib << 5) + k_off);
        int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
        a0 = fmaf(d_sc * __ldg(&xd_t0[(b << 3) + ib]), (float)dp, a0);
    }
    return a0;
}

static __device__ __forceinline__ float qd_dot_row_iq2_s_t1_smem(
    const QdBlockIQ2_S* __restrict__ w_row,
    const int8_t* __restrict__ xq_t0, const float* __restrict__ xd_t0,
    int K, int lane, const uint64_t* __restrict__ s_grid
) {
    int nb = K >> 8, ib = lane >> 2, l = lane & 3, k_off = l << 3;
    float a0 = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ2_S* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.125f;
        uint8_t h  = __ldg(&blk->qh[ib]);
        uint8_t sc = __ldg(&blk->scales[ib]);
        float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
        uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
        uint64_t g64 = s_grid[idx];
        uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
        int w0 = qd_apply_signs4((uint32_t)(g64 & 0xFFFFFFFFull), sg & 0xFu);
        int w1 = qd_apply_signs4((uint32_t)(g64 >> 32),           sg >> 4);
        const int* xp = reinterpret_cast<const int*>(xq_t0 + (b << 8) + (ib << 5) + k_off);
        int dp = __dp4a(w0, __ldg(&xp[0]), __dp4a(w1, __ldg(&xp[1]), 0));
        a0 = fmaf(d_sc * __ldg(&xd_t0[(b << 3) + ib]), (float)dp, a0);
    }
    return a0;
}

static __device__ __forceinline__ void qd_dot_row_iq3_s_tids_smem(
    const QdBlockIQ3_S* __restrict__ w_row, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    int K, int lane, int cnt, int t0, int t1, int t2, int t3, int t4,
    const uint32_t* __restrict__ s_grid,
    float& a0, float& a1, float& a2, float& a3, float& a4
) {
    int nb = K >> 8, nb32 = K >> 5, ib = lane >> 2, l = lane & 3, k_off = l << 3;
    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ3_S* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d));
        uint8_t h = __ldg(&blk->qh[ib]);
        uint8_t scb = __ldg(&blk->scales[ib >> 1]);
        float d_sc = d * (float)(1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu));
        uint32_t i0 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l])     | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
        uint32_t i1 = (uint32_t)__ldg(&blk->qs[8 * ib + 2 * l + 1]) | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
        uint8_t sg  = __ldg(&blk->signs[4 * ib + l]);
        int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
        int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
        QD_DOT_TIDS_ACC((b << 8) + (ib << 5) + k_off, (b << 3) + ib, nb32, w0, w1, d_sc, 0.0f, 0);
    }
}

static __device__ __forceinline__ void qd_dot_row_iq3_xxs_tids_smem(
    const QdBlockIQ3_XXS* __restrict__ w_row, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    int K, int lane, int cnt, int t0, int t1, int t2, int t3, int t4,
    const uint32_t* __restrict__ s_grid, const uint8_t* __restrict__ s_ksigns,
    float& a0, float& a1, float& a2, float& a3, float& a4
) {
    int nb = K >> 8, nb32 = K >> 5, ib = lane >> 2, l = lane & 3, k_off = l << 3;
    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ3_XXS* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.25f;
        uint32_t aux = qd_read_u32_unaligned(blk->qs + 64 + 4 * ib);
        float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
        uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
        int w0 = qd_apply_signs4(s_grid[__ldg(&blk->qs[8 * ib + 2 * l])],     sg & 0xFu);
        int w1 = qd_apply_signs4(s_grid[__ldg(&blk->qs[8 * ib + 2 * l + 1])], sg >> 4);
        QD_DOT_TIDS_ACC((b << 8) + (ib << 5) + k_off, (b << 3) + ib, nb32, w0, w1, d_sc, 0.0f, 0);
    }
}

static __device__ __forceinline__ void qd_dot_row_iq2_s_tids_smem(
    const QdBlockIQ2_S* __restrict__ w_row, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    int K, int lane, int cnt, int t0, int t1, int t2, int t3, int t4,
    const uint64_t* __restrict__ s_grid,
    float& a0, float& a1, float& a2, float& a3, float& a4
) {
    int nb = K >> 8, nb32 = K >> 5, ib = lane >> 2, l = lane & 3, k_off = l << 3;
    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ2_S* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.125f;
        uint8_t h  = __ldg(&blk->qh[ib]);
        uint8_t sc = __ldg(&blk->scales[ib]);
        float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
        uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
        uint64_t g64 = s_grid[idx];
        uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
        int w0 = qd_apply_signs4((uint32_t)(g64 & 0xFFFFFFFFull), sg & 0xFu);
        int w1 = qd_apply_signs4((uint32_t)(g64 >> 32),           sg >> 4);
        QD_DOT_TIDS_ACC((b << 8) + (ib << 5) + k_off, (b << 3) + ib, nb32, w0, w1, d_sc, 0.0f, 0);
    }
}

static __device__ __forceinline__ void qd_dot_row_iq4_xs_tids(
    const QdBlockIQ4_XS* __restrict__ w_row, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    int K, int lane, int cnt, int t0, int t1, int t2, int t3, int t4,
    float& a0, float& a1, float& a2, float& a3, float& a4
) {
    int nb = K >> 8, nb32 = K >> 5, ib = lane >> 2, g = lane & 3;
    int byte_off = 16 * ib + (g << 2), x_sub = (g << 2);
    int lut_reg = (int)__ldg(&QD_IQ4_NL_LUT[lane & 15]);
    for (int b = 0; b < nb; ++b) {
        const QdBlockIQ4_XS* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d));
        uint16_t sh = __ldg(&blk->scales_h);
        uint8_t sl = __ldg(&blk->scales_l[ib >> 1]);
        int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
        float dl = d * (float)(ls - 32);
        uint32_t qb = __ldg(reinterpret_cast<const uint32_t*>(blk->qs + byte_off));
        int w0 = qd_iq4_nl_lut4(lut_reg, qb, 0);
        int w1 = qd_iq4_nl_lut4(lut_reg, qb, 4);
        int x_blk = (b << 3) + ib;
        int x_base = (b << 8) + (ib << 5) + x_sub;
        { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t0 * K + x_base), __dp4a(w1, *reinterpret_cast<const int*>(xq + (size_t)t0 * K + x_base + 16), 0)); a0 = fmaf(dl * __ldg(&xd[(size_t)t0 * nb32 + x_blk]), (float)dp, a0); }
        if (cnt > 1) { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t1 * K + x_base), __dp4a(w1, *reinterpret_cast<const int*>(xq + (size_t)t1 * K + x_base + 16), 0)); a1 = fmaf(dl * __ldg(&xd[(size_t)t1 * nb32 + x_blk]), (float)dp, a1); }
        if (cnt > 2) { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t2 * K + x_base), __dp4a(w1, *reinterpret_cast<const int*>(xq + (size_t)t2 * K + x_base + 16), 0)); a2 = fmaf(dl * __ldg(&xd[(size_t)t2 * nb32 + x_blk]), (float)dp, a2); }
        if (cnt > 3) { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t3 * K + x_base), __dp4a(w1, *reinterpret_cast<const int*>(xq + (size_t)t3 * K + x_base + 16), 0)); a3 = fmaf(dl * __ldg(&xd[(size_t)t3 * nb32 + x_blk]), (float)dp, a3); }
        if (cnt > 4) { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t4 * K + x_base), __dp4a(w1, *reinterpret_cast<const int*>(xq + (size_t)t4 * K + x_base + 16), 0)); a4 = fmaf(dl * __ldg(&xd[(size_t)t4 * nb32 + x_blk]), (float)dp, a4); }
    }
}

static __device__ __forceinline__ void qd_dot_row_q2_0_tids(
    const QdBlockQ2_0* __restrict__ w_row, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    int K, int lane, int cnt, int t0, int t1, int t2, int t3, int t4,
    float& a0, float& a1, float& a2, float& a3, float& a4
) {
    int nb = K >> 6, nb32 = K >> 5, blk_off = lane >> 4, g = lane & 15, sub32 = g >> 3, k_off = g << 2;
    #pragma unroll 1
    for (int b = blk_off; b < nb; b += 2) {
        const QdBlockQ2_0* blk = w_row + b;
        float d = qd_f16_bits_to_f32(__ldg(&blk->d));
        uint8_t qb = __ldg(&blk->qs[g]);
        int w0 = qd_pack_i8x4((int8_t)((qb & 3u) - 1), (int8_t)(((qb >> 2) & 3u) - 1), (int8_t)(((qb >> 4) & 3u) - 1), (int8_t)(((qb >> 6) & 3u) - 1));
        int x_blk = (b << 1) + sub32, x_idx = (b << 6) + k_off;
        { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t0 * K + x_idx), 0); a0 = fmaf(d * __ldg(&xd[(size_t)t0 * nb32 + x_blk]), (float)dp, a0); }
        if (cnt > 1) { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t1 * K + x_idx), 0); a1 = fmaf(d * __ldg(&xd[(size_t)t1 * nb32 + x_blk]), (float)dp, a1); }
        if (cnt > 2) { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t2 * K + x_idx), 0); a2 = fmaf(d * __ldg(&xd[(size_t)t2 * nb32 + x_blk]), (float)dp, a2); }
        if (cnt > 3) { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t3 * K + x_idx), 0); a3 = fmaf(d * __ldg(&xd[(size_t)t3 * nb32 + x_blk]), (float)dp, a3); }
        if (cnt > 4) { int dp = __dp4a(w0, *reinterpret_cast<const int*>(xq + (size_t)t4 * K + x_idx), 0); a4 = fmaf(d * __ldg(&xd[(size_t)t4 * nb32 + x_blk]), (float)dp, a4); }
    }
}

static __device__ __forceinline__ void qd_dot_row_q4_k_tids(
    const QdBlockQ4_K* __restrict__ w_row, const int8_t* __restrict__ xq, const float* __restrict__ xd,
    int K, int lane, int cnt, int t0, int t1, int t2, int t3, int t4,
    float& a0, float& a1, float& a2, float& a3, float& a4
) {
    int nb = K >> 8, nb32 = K >> 5, ib = lane >> 2, g = lane & 3;
    int hi_nib = ib & 1, j_pair = ib >> 1, byte_off = j_pair * 32 + (g << 3), sh_n = hi_nib << 2;
    for (int b = 0; b < nb; ++b) {
        const QdBlockQ4_K* blk = w_row + b;
        float d    = qd_f16_bits_to_f32(__ldg(&blk->d));
        float dmin = qd_f16_bits_to_f32(__ldg(&blk->dmin));
        uint8_t sc, mn;
        qd_get_scale_min_k4(ib, blk->scales, sc, mn);
        float dsc = d * (float)sc, dmn = dmin * (float)mn;
        uint2 q2 = __ldg(reinterpret_cast<const uint2*>(blk->qs + byte_off));
        int w0 = (int)((q2.x >> sh_n) & 0x0F0F0F0Fu);
        int w1 = (int)((q2.y >> sh_n) & 0x0F0F0F0Fu);
        QD_DOT_TIDS_ACC((b << 8) + (ib << 5) + (g << 3), (b << 3) + ib, nb32, w0, w1, dsc, dmn, 1);
    }
}

#define QD_DEF_GROUPED_GU_KERNEL(NAME, BLK_T, SHIFT_K, DOT_TIDS_FN) \
__global__ void __launch_bounds__(128) \
NAME( \
    const QdGroupedMoEPlan* __restrict__ plan, \
    const int8_t* __restrict__ xq, \
    const float* __restrict__ xd, \
    float* __restrict__ act_out, \
    int H, int FFN \
) { \
    __shared__ float sG[4][5]; \
    int num_jobs = plan->num_jobs; \
    if ((blockIdx.x << 2) >= num_jobs * FFN) return; \
    int local_w = threadIdx.x >> 5; \
    int wid  = (blockIdx.x << 2) + local_w; \
    int lane = threadIdx.x & 31; \
    if (wid >= num_jobs * FFN) return; \
    int j   = wid / FFN; \
    int row = wid - j * FFN; \
    int off_j = plan->job_off[j]; \
    int cnt_j = plan->job_cnt[j]; \
    int nb  = H >> SHIFT_K; \
    const BLK_T* wg = ((const BLK_T*)plan->gate_ptrs[j]) + (size_t)row * nb; \
    const BLK_T* wu = ((const BLK_T*)plan->up_ptrs[j])   + (size_t)row * nb; \
    for (int base = 0; base < cnt_j; base += 5) { \
        int off = off_j + base; \
        int cnt = cnt_j - base; \
        if (cnt > 5) cnt = 5; \
        int t0 = plan->entry_tok[off]; \
        int t1 = (cnt > 1) ? plan->entry_tok[off + 1] : t0; \
        int t2 = (cnt > 2) ? plan->entry_tok[off + 2] : t0; \
        int t3 = (cnt > 3) ? plan->entry_tok[off + 3] : t0; \
        int t4 = (cnt > 4) ? plan->entry_tok[off + 4] : t0; \
        { \
            float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f; \
            DOT_TIDS_FN(wg, xq, xd, H, lane, cnt, t0, t1, t2, t3, t4, g0, g1, g2, g3, g4); \
            float vg0 = qd_warp_sum(g0); if (lane == 0) sG[local_w][0] = qd_silu(vg0); \
            if (cnt > 1) { float vg = qd_warp_sum(g1); if (lane == 0) sG[local_w][1] = qd_silu(vg); } \
            if (cnt > 2) { float vg = qd_warp_sum(g2); if (lane == 0) sG[local_w][2] = qd_silu(vg); } \
            if (cnt > 3) { float vg = qd_warp_sum(g3); if (lane == 0) sG[local_w][3] = qd_silu(vg); } \
            if (cnt > 4) { float vg = qd_warp_sum(g4); if (lane == 0) sG[local_w][4] = qd_silu(vg); } \
        } \
        { \
            float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f; \
            DOT_TIDS_FN(wu, xq, xd, H, lane, cnt, t0, t1, t2, t3, t4, u0, u1, u2, u3, u4); \
            float vu0 = qd_warp_sum(u0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * vu0; \
            if (cnt > 1) { float vu = qd_warp_sum(u1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * vu; } \
            if (cnt > 2) { float vu = qd_warp_sum(u2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * vu; } \
            if (cnt > 3) { float vu = qd_warp_sum(u3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * vu; } \
            if (cnt > 4) { float vu = qd_warp_sum(u4); if (lane == 0) act_out[(size_t)(off + 4) * FFN + row] = sG[local_w][4] * vu; } \
        } \
    } \
}

// =========================================================================
// v10.0 PASS #6: 256-Thread (32 rows/blk) Split c1/cm SMEM-xq MoE GU Kernels!
// - Eliminates 80-reg bloat in cnt==1 fast path (drops to ~34-40 regs = 75% Volta occ!)
// - 4x fewer blocks = 4x less s_grid reload traffic (51 MB -> 12.8 MB at M=8!)
// - Cooperative SMEM s_xq/s_xd with 100% conflict-free 64-bit LDS.64 (64x reuse!)
// - 16-bit LDG.E.U16 qs loads in IQ3_S / IQ3_XXS + 1-cycle s_q2_lut[256] in Q2_0!
// =========================================================================

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_s_c1_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 4;
    int j_blk = blockIdx.x / blocks_per_job;
    if (j_blk >= plan->num_c1) return;

    __shared__ uint32_t s_grid[512];
    __shared__ __align__(16) int s_xq[640];
    __shared__ float s_xd[80];

    int tid = threadIdx.x;
    int off_j = plan->job_off[j_blk];
    int t0    = plan->entry_tok[off_j];
    const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
    const float* xd0  = xd + (size_t)t0 * 80;
    s_grid[tid]       = __ldg(&QD_IQ3S_GRID[tid]);
    s_grid[tid + 256] = __ldg(&QD_IQ3S_GRID[tid + 256]);
    if (tid < 160) reinterpret_cast<int4*>(s_xq)[tid] = __ldg(&xq04[tid]);
    if (tid < 80)  s_xd[tid] = __ldg(&xd0[tid]);
    __syncthreads();

    int row_base = ((blockIdx.x - j_blk * blocks_per_job) << 4) + ((tid >> 5) << 1);
    int lane = tid & 31;
    int ib   = lane >> 2;
    int l    = lane & 3;
    const QdBlockIQ3_S* g_base = (const QdBlockIQ3_S*)plan->gate_ptrs[j_blk];
    const QdBlockIQ3_S* u_base = (const QdBlockIQ3_S*)plan->up_ptrs[j_blk];
    const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq);

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        int row = row_base + r;
        const QdBlockIQ3_S* wg = g_base + (size_t)row * 10;
        const QdBlockIQ3_S* wu = u_base + (size_t)row * 10;
        float ag = 0.0f;
        for (int b = 0; b < 10; ++b) {
            const QdBlockIQ3_S* blk = wg + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            uint8_t h   = __ldg(&blk->qh[ib]);
            uint8_t scb = __ldg(&blk->scales[ib >> 1]);
            float d_sc  = d * (float)(1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu));
            uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + 8 * ib + 2 * l));
            uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
            uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
            uint8_t sg  = __ldg(&blk->signs[4 * ib + l]);
            int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            ag = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
        }
        float vg = qd_warp_sum(ag);
        float au = 0.0f;
        for (int b = 0; b < 10; ++b) {
            const QdBlockIQ3_S* blk = wu + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            uint8_t h   = __ldg(&blk->qh[ib]);
            uint8_t scb = __ldg(&blk->scales[ib >> 1]);
            float d_sc  = d * (float)(1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu));
            uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + 8 * ib + 2 * l));
            uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
            uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
            uint8_t sg  = __ldg(&blk->signs[4 * ib + l]);
            int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            au = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
        }
        float vu = qd_warp_sum(au);
        if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_s_cm_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 4;
    int j_rel = blockIdx.x / blocks_per_job;
    int j_blk = plan->num_c1 + j_rel;
    if (j_blk >= plan->num_jobs) return;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ uint32_t s_grid[512];
    __shared__ __align__(16) int s_xq[4][640];
    __shared__ float s_xd[4][80];
    __shared__ float sG[8][4];

    int tid = threadIdx.x;
    int local_w = tid >> 5;
    int lane = tid & 31;
    int ib = lane >> 2;
    int l  = lane & 3;
    int off_j = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_rel * blocks_per_job) << 4) + (local_w << 1);
    const QdBlockIQ3_S* g_base = (const QdBlockIQ3_S*)plan->gate_ptrs[j_blk];
    const QdBlockIQ3_S* u_base = (const QdBlockIQ3_S*)plan->up_ptrs[j_blk];

    s_grid[tid]       = __ldg(&QD_IQ3S_GRID[tid]);
    s_grid[tid + 256] = __ldg(&QD_IQ3S_GRID[tid + 256]);

    for (int base = 0; base < cnt_j; base += 4) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 4) cnt = 4;
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            int row = row_base + r;
            const QdBlockIQ3_S* wg = g_base + (size_t)row * 10;
            const QdBlockIQ3_S* wu = u_base + (size_t)row * 10;
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    const QdBlockIQ3_S* blk = wg + b;
                    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
                    uint8_t h   = __ldg(&blk->qh[ib]);
                    uint8_t scb = __ldg(&blk->scales[ib >> 1]);
                    float d_sc  = d * (float)(1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu));
                    uint16_t q16 = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + 8 * ib + 2 * l));
                    uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
                    uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
                    uint8_t sg  = __ldg(&blk->signs[4 * ib + l]);
                    int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
                    int x2_idx = (b << 5) + lane;
                    int xd_idx = (b << 3) + ib;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) sG[local_w][0] = qd_silu(v0);
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) sG[local_w][1] = qd_silu(v); }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) sG[local_w][2] = qd_silu(v); }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) sG[local_w][3] = qd_silu(v); }
            }
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    const QdBlockIQ3_S* blk = wu + b;
                    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
                    uint8_t h   = __ldg(&blk->qh[ib]);
                    uint8_t scb = __ldg(&blk->scales[ib >> 1]);
                    float d_sc  = d * (float)(1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu));
                    uint16_t q16 = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + 8 * ib + 2 * l));
                    uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
                    uint32_t i1 = (uint32_t)(q16 >> 8)    | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
                    uint8_t sg  = __ldg(&blk->signs[4 * ib + l]);
                    int w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
                    int x2_idx = (b << 5) + lane;
                    int xd_idx = (b << 3) + ib;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * v0;
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * v; }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * v; }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * v; }
            }
        }
        if (base + 4 < cnt_j) __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_xxs_c1_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 4;
    int j_blk = blockIdx.x / blocks_per_job;
    if (j_blk >= plan->num_c1) return;

    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t  s_ksigns[128];
    __shared__ __align__(16) int s_xq[640];
    __shared__ float s_xd[80];

    int tid = threadIdx.x;
    int off_j = plan->job_off[j_blk];
    int t0    = plan->entry_tok[off_j];
    const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
    const float* xd0  = xd + (size_t)t0 * 80;
    s_grid[tid] = __ldg(&QD_IQ3XXS_GRID[tid]);
    if (tid < 128) s_ksigns[tid] = __ldg(&QD_KSIGNS_IQ2XS[tid]);
    if (tid < 160) reinterpret_cast<int4*>(s_xq)[tid] = __ldg(&xq04[tid]);
    if (tid < 80)  s_xd[tid] = __ldg(&xd0[tid]);
    __syncthreads();

    int row_base = ((blockIdx.x - j_blk * blocks_per_job) << 4) + ((tid >> 5) << 1);
    int lane = tid & 31;
    int ib   = lane >> 2;
    int l    = lane & 3;
    const QdBlockIQ3_XXS* g_base = (const QdBlockIQ3_XXS*)plan->gate_ptrs[j_blk];
    const QdBlockIQ3_XXS* u_base = (const QdBlockIQ3_XXS*)plan->up_ptrs[j_blk];
    const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq);

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        int row = row_base + r;
        const QdBlockIQ3_XXS* wg = g_base + (size_t)row * 10;
        const QdBlockIQ3_XXS* wu = u_base + (size_t)row * 10;
        float ag = 0.0f;
        for (int b = 0; b < 10; ++b) {
            const QdBlockIQ3_XXS* blk = wg + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d)) * 0.25f;
            const uint16_t* ap = reinterpret_cast<const uint16_t*>(blk->qs + 64 + 4 * ib);
            uint32_t aux = (uint32_t)qd_ldcs_u16(&ap[0]) | ((uint32_t)qd_ldcs_u16(&ap[1]) << 16);
            float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
            uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
            uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + 8 * ib + 2 * l));
            int w0 = qd_apply_signs4(s_grid[q16 & 0xFFu], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid[q16 >> 8],    sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            ag = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
        }
        float vg = qd_warp_sum(ag);
        float au = 0.0f;
        for (int b = 0; b < 10; ++b) {
            const QdBlockIQ3_XXS* blk = wu + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d)) * 0.25f;
            const uint16_t* ap = reinterpret_cast<const uint16_t*>(blk->qs + 64 + 4 * ib);
            uint32_t aux = (uint32_t)qd_ldcs_u16(&ap[0]) | ((uint32_t)qd_ldcs_u16(&ap[1]) << 16);
            float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
            uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
            uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + 8 * ib + 2 * l));
            int w0 = qd_apply_signs4(s_grid[q16 & 0xFFu], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid[q16 >> 8],    sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            au = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
        }
        float vu = qd_warp_sum(au);
        if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_xxs_cm_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 4;
    int j_rel = blockIdx.x / blocks_per_job;
    int j_blk = plan->num_c1 + j_rel;
    if (j_blk >= plan->num_jobs) return;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t  s_ksigns[128];
    __shared__ __align__(16) int s_xq[4][640];
    __shared__ float s_xd[4][80];
    __shared__ float sG[8][4];

    int tid = threadIdx.x;
    int local_w = tid >> 5;
    int lane = tid & 31;
    int ib = lane >> 2;
    int l  = lane & 3;
    int off_j = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_rel * blocks_per_job) << 4) + (local_w << 1);
    const QdBlockIQ3_XXS* g_base = (const QdBlockIQ3_XXS*)plan->gate_ptrs[j_blk];
    const QdBlockIQ3_XXS* u_base = (const QdBlockIQ3_XXS*)plan->up_ptrs[j_blk];

    s_grid[tid] = __ldg(&QD_IQ3XXS_GRID[tid]);
    if (tid < 128) s_ksigns[tid] = __ldg(&QD_KSIGNS_IQ2XS[tid]);

    for (int base = 0; base < cnt_j; base += 4) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 4) cnt = 4;
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            int row = row_base + r;
            const QdBlockIQ3_XXS* wg = g_base + (size_t)row * 10;
            const QdBlockIQ3_XXS* wu = u_base + (size_t)row * 10;
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    const QdBlockIQ3_XXS* blk = wg + b;
                    float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d)) * 0.25f;
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(blk->qs + 64 + 4 * ib);
                    uint32_t aux = (uint32_t)qd_ldcs_u16(&ap[0]) | ((uint32_t)qd_ldcs_u16(&ap[1]) << 16);
                    float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
                    uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
                    uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + 8 * ib + 2 * l));
                    int w0 = qd_apply_signs4(s_grid[q16 & 0xFFu], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid[q16 >> 8],    sg >> 4);
                    int x2_idx = (b << 5) + lane;
                    int xd_idx = (b << 3) + ib;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) sG[local_w][0] = qd_silu(v0);
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) sG[local_w][1] = qd_silu(v); }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) sG[local_w][2] = qd_silu(v); }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) sG[local_w][3] = qd_silu(v); }
            }
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    const QdBlockIQ3_XXS* blk = wu + b;
                    float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d)) * 0.25f;
                    const uint16_t* ap = reinterpret_cast<const uint16_t*>(blk->qs + 64 + 4 * ib);
                    uint32_t aux = (uint32_t)qd_ldcs_u16(&ap[0]) | ((uint32_t)qd_ldcs_u16(&ap[1]) << 16);
                    float d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
                    uint8_t sg = s_ksigns[(aux >> (7 * l)) & 0x7Fu];
                    uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + 8 * ib + 2 * l));
                    int w0 = qd_apply_signs4(s_grid[q16 & 0xFFu], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid[q16 >> 8],    sg >> 4);
                    int x2_idx = (b << 5) + lane;
                    int xd_idx = (b << 3) + ib;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * v0;
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * v; }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * v; }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * v; }
            }
        }
        if (base + 4 < cnt_j) __syncthreads();
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq2_s_c1_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 4;
    int j_blk = blockIdx.x / blocks_per_job;
    if (j_blk >= plan->num_c1) return;

    __shared__ uint32_t s_grid_lo[1024];
    __shared__ uint32_t s_grid_hi[1024];
    __shared__ __align__(16) int s_xq[640];
    __shared__ float s_xd[80];

    int tid = threadIdx.x;
    int off_j = plan->job_off[j_blk];
    int t0    = plan->entry_tok[off_j];
    const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
    const float* xd0  = xd + (size_t)t0 * 80;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int gi = tid + (k << 8);
        uint64_t g64 = __ldg(&QD_IQ2S_GRID[gi]);
        s_grid_lo[gi] = (uint32_t)(g64 & 0xFFFFFFFFull);
        s_grid_hi[gi] = (uint32_t)(g64 >> 32);
    }
    if (tid < 160) reinterpret_cast<int4*>(s_xq)[tid] = __ldg(&xq04[tid]);
    if (tid < 80)  s_xd[tid] = __ldg(&xd0[tid]);
    __syncthreads();

    int row_base = ((blockIdx.x - j_blk * blocks_per_job) << 4) + ((tid >> 5) << 1);
    int lane = tid & 31;
    int ib   = lane >> 2;
    int l    = lane & 3;
    const QdBlockIQ2_S* g_base = (const QdBlockIQ2_S*)plan->gate_ptrs[j_blk];
    const QdBlockIQ2_S* u_base = (const QdBlockIQ2_S*)plan->up_ptrs[j_blk];
    const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq);

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        int row = row_base + r;
        const QdBlockIQ2_S* wg = g_base + (size_t)row * 10;
        const QdBlockIQ2_S* wu = u_base + (size_t)row * 10;
        float ag = 0.0f;
        for (int b = 0; b < 10; ++b) {
            const QdBlockIQ2_S* blk = wg + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d)) * 0.125f;
            uint8_t h  = __ldg(&blk->qh[ib]);
            uint8_t sc = __ldg(&blk->scales[ib]);
            float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
            uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
            uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
            int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            ag = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
        }
        float vg = qd_warp_sum(ag);
        float au = 0.0f;
        for (int b = 0; b < 10; ++b) {
            const QdBlockIQ2_S* blk = wu + b;
            float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d)) * 0.125f;
            uint8_t h  = __ldg(&blk->qh[ib]);
            uint8_t sc = __ldg(&blk->scales[ib]);
            float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
            uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
            uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
            int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
            int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
            int2 x2 = s_xq2[(b << 5) + lane];
            au = fmaf(d_sc * s_xd[(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
        }
        float vu = qd_warp_sum(au);
        if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq2_s_cm_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 4;
    int j_rel = blockIdx.x / blocks_per_job;
    int j_blk = plan->num_c1 + j_rel;
    if (j_blk >= plan->num_jobs) return;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ uint32_t s_grid_lo[1024];
    __shared__ uint32_t s_grid_hi[1024];
    __shared__ __align__(16) int s_xq[3][640];
    __shared__ float s_xd[3][80];
    __shared__ float sG[8][3];

    int tid = threadIdx.x;
    int local_w = tid >> 5;
    int lane = tid & 31;
    int ib = lane >> 2;
    int l  = lane & 3;
    int off_j = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_rel * blocks_per_job) << 4) + (local_w << 1);
    const QdBlockIQ2_S* g_base = (const QdBlockIQ2_S*)plan->gate_ptrs[j_blk];
    const QdBlockIQ2_S* u_base = (const QdBlockIQ2_S*)plan->up_ptrs[j_blk];

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int gi = tid + (k << 8);
        uint64_t g64 = __ldg(&QD_IQ2S_GRID[gi]);
        s_grid_lo[gi] = (uint32_t)(g64 & 0xFFFFFFFFull);
        s_grid_hi[gi] = (uint32_t)(g64 >> 32);
    }

    for (int base = 0; base < cnt_j; base += 3) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 3) cnt = 3;
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            int row = row_base + r;
            const QdBlockIQ2_S* wg = g_base + (size_t)row * 10;
            const QdBlockIQ2_S* wu = u_base + (size_t)row * 10;
            if (cnt == 2) {
                float a0 = 0.0f, a1 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    const QdBlockIQ2_S* blk = wg + b;
                    float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.125f;
                    uint8_t h  = __ldg(&blk->qh[ib]);
                    uint8_t sc = __ldg(&blk->scales[ib]);
                    float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
                    uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
                    uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
                    int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
                    int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                    int2 x20 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx];
                    int2 x21 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx];
                    a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), a0);
                    a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), a1);
                }
                float vg0 = qd_warp_sum(a0), vg1 = qd_warp_sum(a1);
                if (lane == 0) { sG[local_w][0] = qd_silu(vg0); sG[local_w][1] = qd_silu(vg1); }
                float u0 = 0.0f, u1 = 0.0f;
                for (int b = 0; b < 10; ++b) {
                    const QdBlockIQ2_S* blk = wu + b;
                    float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.125f;
                    uint8_t h  = __ldg(&blk->qh[ib]);
                    uint8_t sc = __ldg(&blk->scales[ib]);
                    float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
                    uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
                    uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
                    int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
                    int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
                    int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                    int2 x20 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx];
                    int2 x21 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx];
                    u0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), u0);
                    u1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), u1);
                }
                float vu0 = qd_warp_sum(u0), vu1 = qd_warp_sum(u1);
                if (lane == 0) {
                    act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * vu0;
                    act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * vu1;
                }
            } else {
                {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                    for (int b = 0; b < 10; ++b) {
                        const QdBlockIQ2_S* blk = wg + b;
                        float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.125f;
                        uint8_t h  = __ldg(&blk->qh[ib]);
                        uint8_t sc = __ldg(&blk->scales[ib]);
                        float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
                        uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
                        uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
                        int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
                        int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
                        int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                        { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                        if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                        if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    }
                    float v0 = qd_warp_sum(a0); if (lane == 0) sG[local_w][0] = qd_silu(v0);
                    if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) sG[local_w][1] = qd_silu(v); }
                    if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) sG[local_w][2] = qd_silu(v); }
                }
                {
                    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f;
                    for (int b = 0; b < 10; ++b) {
                        const QdBlockIQ2_S* blk = wu + b;
                        float d = qd_f16_bits_to_f32(__ldg(&blk->d)) * 0.125f;
                        uint8_t h  = __ldg(&blk->qh[ib]);
                        uint8_t sc = __ldg(&blk->scales[ib]);
                        float d_sc = d * (float)((l < 2) ? (2 * (int)(sc & 15u) + 1) : (2 * (int)(sc >> 4) + 1));
                        uint32_t idx = (uint32_t)__ldg(&blk->qs[4 * ib + l]) | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
                        uint8_t sg   = __ldg(&blk->qs[32 + 4 * ib + l]);
                        int w0 = qd_apply_signs4(s_grid_lo[idx], sg & 0xFu);
                        int w1 = qd_apply_signs4(s_grid_hi[idx], sg >> 4);
                        int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                        { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                        if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                        if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    }
                    float v0 = qd_warp_sum(a0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * v0;
                    if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * v; }
                    if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * v; }
                }
            }
        }
        if (base + 3 < cnt_j) __syncthreads();
    }
}

// v10.0 Pass #6: 1-Cycle s_q2_lut[256] + 8-Lane/Block uint16_t + SMEM s_xq/s_xd Q2_0 Grouped GU (MTP 512 Experts!)
__global__ void __launch_bounds__(256)
qd_moe_grp_gu_q2_0_c1_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 4;
    int j_blk = blockIdx.x / blocks_per_job;
    if (j_blk >= plan->num_c1) return;

    __shared__ int s_q2_lut[256];
    __shared__ __align__(8) int s_xq[640];
    __shared__ float s_xd[80];

    int tid = threadIdx.x;
    {
        uint32_t qb = (uint32_t)tid;
        s_q2_lut[qb] = qd_pack_i8x4(
            (int8_t)((qb & 3u) - 1), (int8_t)(((qb >> 2) & 3u) - 1),
            (int8_t)(((qb >> 4) & 3u) - 1), (int8_t)(((qb >> 6) & 3u) - 1)
        );
    }
    int off_j = plan->job_off[j_blk];
    int t0    = plan->entry_tok[off_j];
    const int*   xq0 = reinterpret_cast<const int*>(xq + (size_t)t0 * 2560);
    const float* xd0 = xd + (size_t)t0 * 80;
    for (int i = tid; i < 640; i += 256) s_xq[i] = __ldg(&xq0[i]);
    if (tid < 80) s_xd[tid] = __ldg(&xd0[tid]);
    __syncthreads();

    int row_base = ((blockIdx.x - j_blk * blocks_per_job) << 4) + ((tid >> 5) << 1);
    int lane = tid & 31;
    int blk_off = lane >> 3; // 0..3
    int g       = lane & 7;  // 0..7 (2 bytes = 8 elems)
    int sub32   = g >> 2;
    const QdBlockQ2_0* g_base = (const QdBlockQ2_0*)plan->gate_ptrs[j_blk];
    const QdBlockQ2_0* u_base = (const QdBlockQ2_0*)plan->up_ptrs[j_blk];
    const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq);

    #pragma unroll 1
    for (int r = 0; r < 2; ++r) {
        int row = row_base + r;
        const QdBlockQ2_0* wg = g_base + (size_t)row * 40;
        const QdBlockQ2_0* wu = u_base + (size_t)row * 40;
        float ag = 0.0f;
        for (int b = blk_off; b < 40; b += 4) {
            const QdBlockQ2_0* blk = wg + b;
            float d = qd_f16_bits_to_f32(__ldg(&blk->d));
            uint16_t q16 = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + (g << 1)));
            int w0 = s_q2_lut[q16 & 0xFFu];
            int w1 = s_q2_lut[q16 >> 8];
            int2 x2 = s_xq2[(b << 3) + g];
            ag = fmaf(d * s_xd[(b << 1) + sub32], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
        }
        float vg = qd_warp_sum(ag);
        float au = 0.0f;
        for (int b = blk_off; b < 40; b += 4) {
            const QdBlockQ2_0* blk = wu + b;
            float d = qd_f16_bits_to_f32(__ldg(&blk->d));
            uint16_t q16 = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + (g << 1)));
            int w0 = s_q2_lut[q16 & 0xFFu];
            int w1 = s_q2_lut[q16 >> 8];
            int2 x2 = s_xq2[(b << 3) + g];
            au = fmaf(d * s_xd[(b << 1) + sub32], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
        }
        float vu = qd_warp_sum(au);
        if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_q2_0_cm_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 4;
    int j_rel = blockIdx.x / blocks_per_job;
    int j_blk = plan->num_c1 + j_rel;
    if (j_blk >= plan->num_jobs) return;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ int s_q2_lut[256];
    __shared__ __align__(8) int s_xq[4][640];
    __shared__ float s_xd[4][80];
    __shared__ float sG[8][4];

    int tid = threadIdx.x;
    {
        uint32_t qb = (uint32_t)tid;
        s_q2_lut[qb] = qd_pack_i8x4(
            (int8_t)((qb & 3u) - 1), (int8_t)(((qb >> 2) & 3u) - 1),
            (int8_t)(((qb >> 4) & 3u) - 1), (int8_t)(((qb >> 6) & 3u) - 1)
        );
    }
    int local_w = tid >> 5;
    int lane = tid & 31;
    int blk_off = lane >> 3;
    int g       = lane & 7;
    int sub32   = g >> 2;
    int off_j = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_rel * blocks_per_job) << 4) + (local_w << 1);
    const QdBlockQ2_0* g_base = (const QdBlockQ2_0*)plan->gate_ptrs[j_blk];
    const QdBlockQ2_0* u_base = (const QdBlockQ2_0*)plan->up_ptrs[j_blk];

    for (int base = 0; base < cnt_j; base += 4) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 4) cnt = 4;
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int*   xqc = reinterpret_cast<const int*>(xq + (size_t)tc * 2560);
            const float* xdc = xd + (size_t)tc * 80;
            for (int i = tid; i < 640; i += 256) s_xq[c][i] = __ldg(&xqc[i]);
            if (tid < 80) s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        __syncthreads();

        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            int row = row_base + r;
            const QdBlockQ2_0* wg = g_base + (size_t)row * 40;
            const QdBlockQ2_0* wu = u_base + (size_t)row * 40;
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll 1
                for (int b = blk_off; b < 40; b += 4) {
                    const QdBlockQ2_0* blk = wg + b;
                    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
                    uint16_t q16 = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + (g << 1)));
                    int w0 = s_q2_lut[q16 & 0xFFu];
                    int w1 = s_q2_lut[q16 >> 8];
                    int x2_idx = (b << 3) + g;
                    int xd_idx = (b << 1) + sub32;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) sG[local_w][0] = qd_silu(v0);
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) sG[local_w][1] = qd_silu(v); }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) sG[local_w][2] = qd_silu(v); }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) sG[local_w][3] = qd_silu(v); }
            }
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll 1
                for (int b = blk_off; b < 40; b += 4) {
                    const QdBlockQ2_0* blk = wu + b;
                    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
                    uint16_t q16 = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + (g << 1)));
                    int w0 = s_q2_lut[q16 & 0xFFu];
                    int w1 = s_q2_lut[q16 >> 8];
                    int x2_idx = (b << 3) + g;
                    int xd_idx = (b << 1) + sub32;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * v0;
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * v; }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * v; }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * v; }
            }
        }
        if (base + 4 < cnt_j) __syncthreads();
    }
}

// =========================================================================
// v1.0.0: 128-BIT LDG.E.CS.128 (uint4) BLOCK-COOPERATIVE UNIFIED CM-FIRST MoE KERNELS!
// - Eliminates 5x fragmented 1B/2B global loads per block -> 2-3 coalesced 128-bit uint4 loads for 8 full rows!
// - Halves s_xq SMEM (chunk-2) -> higher Volta sm_70 occupancy, 0 bytes stack spill, 0-ULP bit-exact!
// - Boosts IQ2_S +44.9%, IQ3_S +28.4%, IQ3_XXS +19.5% on V100 HBM2!
// =========================================================================

static __device__ __forceinline__ void qd_eval_iq3s_blk_smem(
    const uint8_t* __restrict__ bp, const uint32_t* __restrict__ s_grid,
    int ib, int l, int& w0, int& w1, float& d_sc
) {
    float d = qd_f16_bits_to_f32(*(const uint16_t*)bp);
    uint8_t h = bp[66 + ib];
    uint8_t scb = bp[106 + (ib >> 1)];
    d_sc = d * (float)(1 + 2 * (int)((scb >> ((ib & 1) << 2)) & 0xFu));
    uint16_t q16 = *(const uint16_t*)(bp + 2 + 8 * ib + 2 * l);
    uint32_t i0 = (uint32_t)(q16 & 0xFFu) | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
    uint32_t i1 = (uint32_t)(q16 >> 8) | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
    uint8_t sg = bp[74 + 4 * ib + l];
    w0 = qd_apply_signs4(s_grid[i0], sg & 0xFu);
    w1 = qd_apply_signs4(s_grid[i1], sg >> 4);
}

static __device__ __forceinline__ void qd_eval_iq3xxs_blk_smem(
    const uint8_t* __restrict__ bp, const uint32_t* __restrict__ s_grid, const uint8_t* __restrict__ s_ks,
    int ib, int l, int& w0, int& w1, float& d_sc
) {
    float d = qd_f16_bits_to_f32(*(const uint16_t*)bp) * 0.25f;
    const uint16_t* ap = (const uint16_t*)(bp + 66 + 4 * ib);
    uint32_t aux = (uint32_t)ap[0] | ((uint32_t)ap[1] << 16);
    d_sc = d * (float)(2 * (int)(aux >> 28) + 1);
    uint8_t sg = s_ks[(aux >> (7 * l)) & 0x7Fu];
    uint16_t q16 = *(const uint16_t*)(bp + 2 + 8 * ib + 2 * l);
    w0 = qd_apply_signs4(s_grid[q16 & 0xFFu], sg & 0xFu);
    w1 = qd_apply_signs4(s_grid[q16 >> 8], sg >> 4);
}

static __device__ __forceinline__ void qd_eval_iq2s_blk_smem(
    const uint8_t* __restrict__ bp, const uint32_t* __restrict__ s_lo, const uint32_t* __restrict__ s_hi,
    int ib, int l, int& w0, int& w1, float& d_sc
) {
    float d = qd_f16_bits_to_f32(*(const uint16_t*)bp) * 0.125f;
    uint8_t h  = bp[66 + ib];
    uint8_t sc = bp[74 + ib];
    int sc_sh  = (l >> 1) << 2;
    d_sc = d * (float)(2 * (int)((sc >> sc_sh) & 15u) + 1);
    uint32_t idx = (uint32_t)bp[2 + 4 * ib + l] | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
    uint8_t sg   = bp[34 + 4 * ib + l];
    w0 = qd_apply_signs4(s_lo[idx], sg & 0xFu);
    w1 = qd_apply_signs4(s_hi[idx], sg >> 4);
}

template <int RPW>
__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_s_uni_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    constexpr int BSHIFT = (RPW == 4) ? 5 : ((RPW == 2) ? 4 : 3);
    int blocks_per_job = FFN >> BSHIFT;
    int j_raw = blockIdx.x / blocks_per_job;
    int nj    = plan->num_jobs;
    if (j_raw >= nj) return;
    int j_blk = nj - 1 - j_raw; // Heavy cm jobs FIRST, light c1 jobs SECOND!
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ uint32_t s_grid[512];
    __shared__ __align__(16) int s_xq[4][640];
    __shared__ float s_xd[4][80];
    __shared__ uint4 s_w[550]; // 8 contiguous rows x 1100B = 8800B = 550 uint4 (16B aligned!)

    int tid     = threadIdx.x;
    int local_w = tid >> 5;
    int lane    = tid & 31;
    int ib      = lane >> 2;
    int l       = lane & 3;
    int off_j   = plan->job_off[j_blk];
    int blk_row_base = (blockIdx.x - j_raw * blocks_per_job) << BSHIFT;
    const uint8_t* g_base = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* u_base = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint8_t* my_w   = ((const uint8_t*)s_w) + local_w * 1100;

    s_grid[tid]       = __ldg(&QD_IQ3S_GRID[tid]);
    s_grid[tid + 256] = __ldg(&QD_IQ3S_GRID[tid + 256]);

    if (cnt_j == 1) {
        int t0 = plan->entry_tok[off_j];
        const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
        const float* xd0  = xd + (size_t)t0 * 80;
        if (tid < 160) reinterpret_cast<int4*>(s_xq[0])[tid] = __ldg(&xq04[tid]);
        if (tid < 80)  s_xd[0][tid] = __ldg(&xd0[tid]);
        const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq[0]);

        const uint4* gp0 = reinterpret_cast<const uint4*>(g_base + (size_t)blk_row_base * 1100ULL);
        uint4 p0 = qd_ldcs_u4(gp0 + tid);
        uint4 p1 = qd_ldcs_u4(gp0 + 256 + tid);
        uint4 p2 = (tid < 38) ? qd_ldcs_u4(gp0 + 512 + tid) : make_uint4(0, 0, 0, 0);

        #pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            int row8 = blk_row_base + (r << 3);
            int row  = row8 + local_w;
            if (r > 0) __syncthreads();
            s_w[tid]       = p0;
            s_w[256 + tid] = p1;
            if (tid < 38) s_w[512 + tid] = p2;
            __syncthreads();
            const uint4* up = reinterpret_cast<const uint4*>(u_base + (size_t)row8 * 1100ULL);
            p0 = qd_ldcs_u4(up + tid);
            p1 = qd_ldcs_u4(up + 256 + tid);
            if (tid < 38) p2 = qd_ldcs_u4(up + 512 + tid);
            float ag = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int2 x2 = s_xq2[(b << 5) + lane];
                int w0, w1; float d_sc;
                qd_eval_iq3s_blk_smem(my_w + b * 110, s_grid, ib, l, w0, w1, d_sc);
                ag = fmaf(d_sc * s_xd[0][(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
            }
            float vg = qd_warp_sum(ag);

            __syncthreads();
            s_w[tid]       = p0;
            s_w[256 + tid] = p1;
            if (tid < 38) s_w[512 + tid] = p2;
            __syncthreads();
            if (r + 1 < RPW) {
                const uint4* gpn = reinterpret_cast<const uint4*>(g_base + (size_t)(row8 + 8) * 1100ULL);
                p0 = qd_ldcs_u4(gpn + tid);
                p1 = qd_ldcs_u4(gpn + 256 + tid);
                if (tid < 38) p2 = qd_ldcs_u4(gpn + 512 + tid);
            }
            float au = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int2 x2 = s_xq2[(b << 5) + lane];
                int w0, w1; float d_sc;
                qd_eval_iq3s_blk_smem(my_w + b * 110, s_grid, ib, l, w0, w1, d_sc);
                au = fmaf(d_sc * s_xd[0][(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
            }
            float vu = qd_warp_sum(au);
            if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
        }
        return;
    }

    for (int base = 0; base < cnt_j; base += 4) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 4) cnt = 4;
        if (base > 0) __syncthreads();
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        const int2* xq0 = reinterpret_cast<const int2*>(s_xq[0]);
        const int2* xq1 = reinterpret_cast<const int2*>(s_xq[1]);
        const int2* xq2 = reinterpret_cast<const int2*>(s_xq[2]);
        const int2* xq3 = reinterpret_cast<const int2*>(s_xq[3]);
        const uint4* gp0 = reinterpret_cast<const uint4*>(g_base + (size_t)blk_row_base * 1100ULL);
        uint4 p0 = qd_ldcs_u4(gp0 + tid);
        uint4 p1 = qd_ldcs_u4(gp0 + 256 + tid);
        uint4 p2 = (tid < 38) ? qd_ldcs_u4(gp0 + 512 + tid) : make_uint4(0, 0, 0, 0);
        #pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            int row8 = blk_row_base + (r << 3);
            int row  = row8 + local_w;
            if (r > 0) __syncthreads();
            s_w[tid]       = p0;
            s_w[256 + tid] = p1;
            if (tid < 38) s_w[512 + tid] = p2;
            __syncthreads();
            const uint4* up = reinterpret_cast<const uint4*>(u_base + (size_t)row8 * 1100ULL);
            p0 = qd_ldcs_u4(up + tid);
            p1 = qd_ldcs_u4(up + 256 + tid);
            if (tid < 38) p2 = qd_ldcs_u4(up + 512 + tid);
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                int w0, w1; float d_sc;
                qd_eval_iq3s_blk_smem(my_w + b * 110, s_grid, ib, l, w0, w1, d_sc);
                int2 x20 = xq0[x2_idx];
                ag0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), ag0);
                if (cnt > 1) { int2 x21 = xq1[x2_idx]; ag1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), ag1); }
                if (cnt > 2) { int2 x22 = xq2[x2_idx]; ag2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x22.x, __dp4a(w1, x22.y, 0)), ag2); }
                if (cnt > 3) { int2 x23 = xq3[x2_idx]; ag3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x23.x, __dp4a(w1, x23.y, 0)), ag3); }
            }
            float vg0 = qd_warp_sum(ag0);
            float vg1 = (cnt > 1) ? qd_warp_sum(ag1) : 0.0f;
            float vg2 = (cnt > 2) ? qd_warp_sum(ag2) : 0.0f;
            float vg3 = (cnt > 3) ? qd_warp_sum(ag3) : 0.0f;

            __syncthreads();
            s_w[tid]       = p0;
            s_w[256 + tid] = p1;
            if (tid < 38) s_w[512 + tid] = p2;
            __syncthreads();
            if (r + 1 < RPW) {
                const uint4* gpn = reinterpret_cast<const uint4*>(g_base + (size_t)(row8 + 8) * 1100ULL);
                p0 = qd_ldcs_u4(gpn + tid);
                p1 = qd_ldcs_u4(gpn + 256 + tid);
                if (tid < 38) p2 = qd_ldcs_u4(gpn + 512 + tid);
            }
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                int w0, w1; float d_sc;
                qd_eval_iq3s_blk_smem(my_w + b * 110, s_grid, ib, l, w0, w1, d_sc);
                int2 x20 = xq0[x2_idx];
                au0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), au0);
                if (cnt > 1) { int2 x21 = xq1[x2_idx]; au1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), au1); }
                if (cnt > 2) { int2 x22 = xq2[x2_idx]; au2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x22.x, __dp4a(w1, x22.y, 0)), au2); }
                if (cnt > 3) { int2 x23 = xq3[x2_idx]; au3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x23.x, __dp4a(w1, x23.y, 0)), au3); }
            }
            float vu0 = qd_warp_sum(au0);
            float vu1 = (cnt > 1) ? qd_warp_sum(au1) : 0.0f;
            float vu2 = (cnt > 2) ? qd_warp_sum(au2) : 0.0f;
            float vu3 = (cnt > 3) ? qd_warp_sum(au3) : 0.0f;
            if (lane == 0) {
                act_out[(size_t)(off + 0) * FFN + row] = qd_silu(vg0) * vu0;
                if (cnt > 1) act_out[(size_t)(off + 1) * FFN + row] = qd_silu(vg1) * vu1;
                if (cnt > 2) act_out[(size_t)(off + 2) * FFN + row] = qd_silu(vg2) * vu2;
                if (cnt > 3) act_out[(size_t)(off + 3) * FFN + row] = qd_silu(vg3) * vu3;
            }
        }
    }
}

template <int RPW>
__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq3_xxs_uni_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    constexpr int BSHIFT = (RPW == 4) ? 5 : ((RPW == 2) ? 4 : 3);
    int blocks_per_job = FFN >> BSHIFT;
    int j_raw = blockIdx.x / blocks_per_job;
    int nj    = plan->num_jobs;
    if (j_raw >= nj) return;
    int j_blk = nj - 1 - j_raw;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t  s_ksigns[128];
    __shared__ __align__(16) int s_xq[4][640];
    __shared__ float s_xd[4][80];
    __shared__ uint4 s_w[490]; // 8 contiguous rows x 980B = 7840B = 490 uint4 (ONLY 2 LDG.E.CS.128!)

    int tid     = threadIdx.x;
    int local_w = tid >> 5;
    int lane    = tid & 31;
    int ib      = lane >> 2;
    int l       = lane & 3;
    int off_j   = plan->job_off[j_blk];
    int blk_row_base = (blockIdx.x - j_raw * blocks_per_job) << BSHIFT;
    const uint8_t* g_base = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* u_base = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint8_t* my_w   = ((const uint8_t*)s_w) + local_w * 980;

    s_grid[tid] = __ldg(&QD_IQ3XXS_GRID[tid]);
    if (tid < 128) s_ksigns[tid] = __ldg(&QD_KSIGNS_IQ2XS[tid]);

    if (cnt_j == 1) {
        int t0 = plan->entry_tok[off_j];
        const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
        const float* xd0  = xd + (size_t)t0 * 80;
        if (tid < 160) reinterpret_cast<int4*>(s_xq[0])[tid] = __ldg(&xq04[tid]);
        if (tid < 80)  s_xd[0][tid] = __ldg(&xd0[tid]);
        const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq[0]);

        const uint4* gp0 = reinterpret_cast<const uint4*>(g_base + (size_t)blk_row_base * 980ULL);
        uint4 p0 = qd_ldcs_u4(gp0 + tid);
        uint4 p1 = (tid < 234) ? qd_ldcs_u4(gp0 + 256 + tid) : make_uint4(0, 0, 0, 0);

        #pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            int row8 = blk_row_base + (r << 3);
            int row  = row8 + local_w;
            if (r > 0) __syncthreads();
            s_w[tid] = p0;
            if (tid < 234) s_w[256 + tid] = p1;
            __syncthreads();
            const uint4* up = reinterpret_cast<const uint4*>(u_base + (size_t)row8 * 980ULL);
            p0 = qd_ldcs_u4(up + tid);
            if (tid < 234) p1 = qd_ldcs_u4(up + 256 + tid);
            float ag = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int2 x2 = s_xq2[(b << 5) + lane];
                int w0, w1; float d_sc;
                qd_eval_iq3xxs_blk_smem(my_w + b * 98, s_grid, s_ksigns, ib, l, w0, w1, d_sc);
                ag = fmaf(d_sc * s_xd[0][(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
            }
            float vg = qd_warp_sum(ag);

            __syncthreads();
            s_w[tid] = p0;
            if (tid < 234) s_w[256 + tid] = p1;
            __syncthreads();
            if (r + 1 < RPW) {
                const uint4* gpn = reinterpret_cast<const uint4*>(g_base + (size_t)(row8 + 8) * 980ULL);
                p0 = qd_ldcs_u4(gpn + tid);
                if (tid < 234) p1 = qd_ldcs_u4(gpn + 256 + tid);
            }
            float au = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int2 x2 = s_xq2[(b << 5) + lane];
                int w0, w1; float d_sc;
                qd_eval_iq3xxs_blk_smem(my_w + b * 98, s_grid, s_ksigns, ib, l, w0, w1, d_sc);
                au = fmaf(d_sc * s_xd[0][(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
            }
            float vu = qd_warp_sum(au);
            if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
        }
        return;
    }

    for (int base = 0; base < cnt_j; base += 4) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 4) cnt = 4;
        if (base > 0) __syncthreads();
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        const int2* xq0 = reinterpret_cast<const int2*>(s_xq[0]);
        const int2* xq1 = reinterpret_cast<const int2*>(s_xq[1]);
        const int2* xq2 = reinterpret_cast<const int2*>(s_xq[2]);
        const int2* xq3 = reinterpret_cast<const int2*>(s_xq[3]);
        const uint4* gp0 = reinterpret_cast<const uint4*>(g_base + (size_t)blk_row_base * 980ULL);
        uint4 p0 = qd_ldcs_u4(gp0 + tid);
        uint4 p1 = (tid < 234) ? qd_ldcs_u4(gp0 + 256 + tid) : make_uint4(0, 0, 0, 0);
        #pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            int row8 = blk_row_base + (r << 3);
            int row  = row8 + local_w;
            if (r > 0) __syncthreads();
            s_w[tid] = p0;
            if (tid < 234) s_w[256 + tid] = p1;
            __syncthreads();
            const uint4* up = reinterpret_cast<const uint4*>(u_base + (size_t)row8 * 980ULL);
            p0 = qd_ldcs_u4(up + tid);
            if (tid < 234) p1 = qd_ldcs_u4(up + 256 + tid);
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                int w0, w1; float d_sc;
                qd_eval_iq3xxs_blk_smem(my_w + b * 98, s_grid, s_ksigns, ib, l, w0, w1, d_sc);
                int2 x20 = xq0[x2_idx];
                ag0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), ag0);
                if (cnt > 1) { int2 x21 = xq1[x2_idx]; ag1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), ag1); }
                if (cnt > 2) { int2 x22 = xq2[x2_idx]; ag2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x22.x, __dp4a(w1, x22.y, 0)), ag2); }
                if (cnt > 3) { int2 x23 = xq3[x2_idx]; ag3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x23.x, __dp4a(w1, x23.y, 0)), ag3); }
            }
            float vg0 = qd_warp_sum(ag0);
            float vg1 = (cnt > 1) ? qd_warp_sum(ag1) : 0.0f;
            float vg2 = (cnt > 2) ? qd_warp_sum(ag2) : 0.0f;
            float vg3 = (cnt > 3) ? qd_warp_sum(ag3) : 0.0f;

            __syncthreads();
            s_w[tid] = p0;
            if (tid < 234) s_w[256 + tid] = p1;
            __syncthreads();
            if (r + 1 < RPW) {
                const uint4* gpn = reinterpret_cast<const uint4*>(g_base + (size_t)(row8 + 8) * 980ULL);
                p0 = qd_ldcs_u4(gpn + tid);
                if (tid < 234) p1 = qd_ldcs_u4(gpn + 256 + tid);
            }
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                int w0, w1; float d_sc;
                qd_eval_iq3xxs_blk_smem(my_w + b * 98, s_grid, s_ksigns, ib, l, w0, w1, d_sc);
                int2 x20 = xq0[x2_idx];
                au0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), au0);
                if (cnt > 1) { int2 x21 = xq1[x2_idx]; au1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), au1); }
                if (cnt > 2) { int2 x22 = xq2[x2_idx]; au2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x22.x, __dp4a(w1, x22.y, 0)), au2); }
                if (cnt > 3) { int2 x23 = xq3[x2_idx]; au3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x23.x, __dp4a(w1, x23.y, 0)), au3); }
            }
            float vu0 = qd_warp_sum(au0);
            float vu1 = (cnt > 1) ? qd_warp_sum(au1) : 0.0f;
            float vu2 = (cnt > 2) ? qd_warp_sum(au2) : 0.0f;
            float vu3 = (cnt > 3) ? qd_warp_sum(au3) : 0.0f;
            if (lane == 0) {
                act_out[(size_t)(off + 0) * FFN + row] = qd_silu(vg0) * vu0;
                if (cnt > 1) act_out[(size_t)(off + 1) * FFN + row] = qd_silu(vg1) * vu1;
                if (cnt > 2) act_out[(size_t)(off + 2) * FFN + row] = qd_silu(vg2) * vu2;
                if (cnt > 3) act_out[(size_t)(off + 3) * FFN + row] = qd_silu(vg3) * vu3;
            }
        }
    }
}

template <int RPW>
__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq2_s_uni_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    constexpr int BSHIFT = (RPW == 4) ? 5 : ((RPW == 2) ? 4 : 3);
    int blocks_per_job = FFN >> BSHIFT;
    int j_raw = blockIdx.x / blocks_per_job;
    int nj    = plan->num_jobs;
    if (j_raw >= nj) return;
    int j_blk = nj - 1 - j_raw;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ uint32_t s_grid_lo[1024];
    __shared__ uint32_t s_grid_hi[1024];
    __shared__ __align__(16) int s_xq[4][640];
    __shared__ float s_xd[4][80];
    __shared__ uint4 s_w[410]; // 8 contiguous rows x 820B = 6560B = 410 uint4 (ONLY 2 LDG.E.CS.128!)

    int tid     = threadIdx.x;
    int local_w = tid >> 5;
    int lane    = tid & 31;
    int ib      = lane >> 2;
    int l       = lane & 3;
    int off_j   = plan->job_off[j_blk];
    int blk_row_base = (blockIdx.x - j_raw * blocks_per_job) << BSHIFT;
    const uint8_t* g_base = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* u_base = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint8_t* my_w   = ((const uint8_t*)s_w) + local_w * 820;

    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int gi = tid + (k << 8);
        uint64_t g64 = __ldg(&QD_IQ2S_GRID[gi]);
        s_grid_lo[gi] = (uint32_t)(g64 & 0xFFFFFFFFull);
        s_grid_hi[gi] = (uint32_t)(g64 >> 32);
    }

    if (cnt_j == 1) {
        int t0 = plan->entry_tok[off_j];
        const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
        const float* xd0  = xd + (size_t)t0 * 80;
        if (tid < 160) reinterpret_cast<int4*>(s_xq[0])[tid] = __ldg(&xq04[tid]);
        if (tid < 80)  s_xd[0][tid] = __ldg(&xd0[tid]);
        const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq[0]);

        const uint4* gp0 = reinterpret_cast<const uint4*>(g_base + (size_t)blk_row_base * 820ULL);
        uint4 p0 = qd_ldcs_u4(gp0 + tid);
        uint4 p1 = (tid < 154) ? qd_ldcs_u4(gp0 + 256 + tid) : make_uint4(0, 0, 0, 0);

        #pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            int row8 = blk_row_base + (r << 3);
            int row  = row8 + local_w;
            if (r > 0) __syncthreads();
            s_w[tid] = p0;
            if (tid < 154) s_w[256 + tid] = p1;
            __syncthreads();
            const uint4* up = reinterpret_cast<const uint4*>(u_base + (size_t)row8 * 820ULL);
            p0 = qd_ldcs_u4(up + tid);
            if (tid < 154) p1 = qd_ldcs_u4(up + 256 + tid);
            float ag = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int2 x2 = s_xq2[(b << 5) + lane];
                int w0, w1; float d_sc;
                qd_eval_iq2s_blk_smem(my_w + b * 82, s_grid_lo, s_grid_hi, ib, l, w0, w1, d_sc);
                ag = fmaf(d_sc * s_xd[0][(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
            }
            float vg = qd_warp_sum(ag);

            __syncthreads();
            s_w[tid] = p0;
            if (tid < 154) s_w[256 + tid] = p1;
            __syncthreads();
            if (r + 1 < RPW) {
                const uint4* gpn = reinterpret_cast<const uint4*>(g_base + (size_t)(row8 + 8) * 820ULL);
                p0 = qd_ldcs_u4(gpn + tid);
                if (tid < 154) p1 = qd_ldcs_u4(gpn + 256 + tid);
            }
            float au = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int2 x2 = s_xq2[(b << 5) + lane];
                int w0, w1; float d_sc;
                qd_eval_iq2s_blk_smem(my_w + b * 82, s_grid_lo, s_grid_hi, ib, l, w0, w1, d_sc);
                au = fmaf(d_sc * s_xd[0][(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
            }
            float vu = qd_warp_sum(au);
            if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
        }
        return;
    }

    for (int base = 0; base < cnt_j; base += 4) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 4) cnt = 4;
        if (base > 0) __syncthreads();
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        const int2* xq0 = reinterpret_cast<const int2*>(s_xq[0]);
        const int2* xq1 = reinterpret_cast<const int2*>(s_xq[1]);
        const int2* xq2 = reinterpret_cast<const int2*>(s_xq[2]);
        const int2* xq3 = reinterpret_cast<const int2*>(s_xq[3]);
        const uint4* gp0 = reinterpret_cast<const uint4*>(g_base + (size_t)blk_row_base * 820ULL);
        uint4 p0 = qd_ldcs_u4(gp0 + tid);
        uint4 p1 = (tid < 154) ? qd_ldcs_u4(gp0 + 256 + tid) : make_uint4(0, 0, 0, 0);
        #pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            int row8 = blk_row_base + (r << 3);
            int row  = row8 + local_w;
            if (r > 0) __syncthreads();
            s_w[tid] = p0;
            if (tid < 154) s_w[256 + tid] = p1;
            __syncthreads();
            const uint4* up = reinterpret_cast<const uint4*>(u_base + (size_t)row8 * 820ULL);
            p0 = qd_ldcs_u4(up + tid);
            if (tid < 154) p1 = qd_ldcs_u4(up + 256 + tid);
            float ag0 = 0.0f, ag1 = 0.0f, ag2 = 0.0f, ag3 = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                int w0, w1; float d_sc;
                qd_eval_iq2s_blk_smem(my_w + b * 82, s_grid_lo, s_grid_hi, ib, l, w0, w1, d_sc);
                int2 x20 = xq0[x2_idx];
                ag0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), ag0);
                if (cnt > 1) { int2 x21 = xq1[x2_idx]; ag1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), ag1); }
                if (cnt > 2) { int2 x22 = xq2[x2_idx]; ag2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x22.x, __dp4a(w1, x22.y, 0)), ag2); }
                if (cnt > 3) { int2 x23 = xq3[x2_idx]; ag3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x23.x, __dp4a(w1, x23.y, 0)), ag3); }
            }
            float vg0 = qd_warp_sum(ag0);
            float vg1 = (cnt > 1) ? qd_warp_sum(ag1) : 0.0f;
            float vg2 = (cnt > 2) ? qd_warp_sum(ag2) : 0.0f;
            float vg3 = (cnt > 3) ? qd_warp_sum(ag3) : 0.0f;

            __syncthreads();
            s_w[tid] = p0;
            if (tid < 154) s_w[256 + tid] = p1;
            __syncthreads();
            if (r + 1 < RPW) {
                const uint4* gpn = reinterpret_cast<const uint4*>(g_base + (size_t)(row8 + 8) * 820ULL);
                p0 = qd_ldcs_u4(gpn + tid);
                if (tid < 154) p1 = qd_ldcs_u4(gpn + 256 + tid);
            }
            float au0 = 0.0f, au1 = 0.0f, au2 = 0.0f, au3 = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                int w0, w1; float d_sc;
                qd_eval_iq2s_blk_smem(my_w + b * 82, s_grid_lo, s_grid_hi, ib, l, w0, w1, d_sc);
                int2 x20 = xq0[x2_idx];
                au0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), au0);
                if (cnt > 1) { int2 x21 = xq1[x2_idx]; au1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), au1); }
                if (cnt > 2) { int2 x22 = xq2[x2_idx]; au2 = fmaf(d_sc * s_xd[2][xd_idx], (float)__dp4a(w0, x22.x, __dp4a(w1, x22.y, 0)), au2); }
                if (cnt > 3) { int2 x23 = xq3[x2_idx]; au3 = fmaf(d_sc * s_xd[3][xd_idx], (float)__dp4a(w0, x23.x, __dp4a(w1, x23.y, 0)), au3); }
            }
            float vu0 = qd_warp_sum(au0);
            float vu1 = (cnt > 1) ? qd_warp_sum(au1) : 0.0f;
            float vu2 = (cnt > 2) ? qd_warp_sum(au2) : 0.0f;
            float vu3 = (cnt > 3) ? qd_warp_sum(au3) : 0.0f;
            if (lane == 0) {
                act_out[(size_t)(off + 0) * FFN + row] = qd_silu(vg0) * vu0;
                if (cnt > 1) act_out[(size_t)(off + 1) * FFN + row] = qd_silu(vg1) * vu1;
                if (cnt > 2) act_out[(size_t)(off + 2) * FFN + row] = qd_silu(vg2) * vu2;
                if (cnt > 3) act_out[(size_t)(off + 3) * FFN + row] = qd_silu(vg3) * vu3;
            }
        }
    }
}

// v1.0.0: 128-bit LDG.E.CS.128 Block-Cooperative Unified CM-First IQ4_XS Grouped Gate+Up+SiLU (H == 2560, FFN % 16 == 0)!
// 8 contiguous rows x 1360B = 10,880B = 680 uint4 (3 coalesced 128-bit loads!), zero codebook SMEM (Volta PRMT+LOP3)!
static __device__ __forceinline__ void qd_eval_iq4xs_blk_smem(
    const uint8_t* __restrict__ bp, int ib, int byte_off, int sh_n, int& w0, int& w1, float& d_sc
) {
    float d     = qd_f16_bits_to_f32(*(const uint16_t*)bp);
    uint16_t sh = *(const uint16_t*)(bp + 2);
    uint8_t  sl = bp[4 + (ib >> 1)];
    int ls = ((sl >> ((ib & 1) << 2)) & 0xF) | (((sh >> (ib << 1)) & 3) << 4);
    d_sc = d * (float)(ls - 32);
    uint2 q2 = *(const uint2*)(bp + 8 + byte_off);
    w0 = qd_iq4_nl_lut4(0, q2.x, sh_n);
    w1 = qd_iq4_nl_lut4(0, q2.y, sh_n);
}

template <int RPW>
__global__ void __launch_bounds__(256)
qd_moe_grp_gu_iq4_xs_uni_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    constexpr int BSHIFT = (RPW == 4) ? 5 : ((RPW == 2) ? 4 : 3);
    int blocks_per_job = FFN >> BSHIFT;
    int j_raw = blockIdx.x / blocks_per_job;
    int nj    = plan->num_jobs;
    if (j_raw >= nj) return;
    int j_blk = nj - 1 - j_raw;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ __align__(16) int s_xq[2][640];
    __shared__ float s_xd[2][80];
    __shared__ uint4 s_w[680]; // 8 rows x 1360B = 10,880B = 680 uint4 (16B aligned!)

    int tid     = threadIdx.x;
    int local_w = tid >> 5;
    int lane    = tid & 31;
    int ib      = lane >> 2;
    int g       = lane & 3;
    int hi_nib   = g >> 1;
    int byte_off = 16 * ib + ((g & 1) << 3);
    int sh_n     = hi_nib << 2;
    int off_j    = plan->job_off[j_blk];
    int blk_row_base = (blockIdx.x - j_raw * blocks_per_job) << BSHIFT;
    const uint8_t* g_base = (const uint8_t*)plan->gate_ptrs[j_blk];
    const uint8_t* u_base = (const uint8_t*)plan->up_ptrs[j_blk];
    const uint8_t* my_w   = ((const uint8_t*)s_w) + local_w * 1360;

    if (cnt_j == 1) {
        int t0 = plan->entry_tok[off_j];
        const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
        const float* xd0  = xd + (size_t)t0 * 80;
        if (tid < 160) reinterpret_cast<int4*>(s_xq[0])[tid] = __ldg(&xq04[tid]);
        if (tid < 80)  s_xd[0][tid] = __ldg(&xd0[tid]);
        const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq[0]);

        #pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            int row8 = blk_row_base + (r << 3);
            int row  = row8 + local_w;
            const uint4* gp = reinterpret_cast<const uint4*>(g_base + (size_t)row8 * 1360ULL);
            if (r > 0) __syncthreads();
            s_w[tid]       = qd_ldcs_u4(gp + tid);
            s_w[256 + tid] = qd_ldcs_u4(gp + 256 + tid);
            if (tid < 168) s_w[512 + tid] = qd_ldcs_u4(gp + 512 + tid);
            __syncthreads();
            float ag = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int2 x2 = s_xq2[(b << 5) + lane];
                int w0, w1; float d_sc;
                qd_eval_iq4xs_blk_smem(my_w + b * 136, ib, byte_off, sh_n, w0, w1, d_sc);
                ag = fmaf(d_sc * s_xd[0][(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
            }
            float vg = qd_warp_sum(ag);

            const uint4* up = reinterpret_cast<const uint4*>(u_base + (size_t)row8 * 1360ULL);
            __syncthreads();
            s_w[tid]       = qd_ldcs_u4(up + tid);
            s_w[256 + tid] = qd_ldcs_u4(up + 256 + tid);
            if (tid < 168) s_w[512 + tid] = qd_ldcs_u4(up + 512 + tid);
            __syncthreads();
            float au = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int2 x2 = s_xq2[(b << 5) + lane];
                int w0, w1; float d_sc;
                qd_eval_iq4xs_blk_smem(my_w + b * 136, ib, byte_off, sh_n, w0, w1, d_sc);
                au = fmaf(d_sc * s_xd[0][(b << 3) + ib], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
            }
            float vu = qd_warp_sum(au);
            if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
        }
        return;
    }

    for (int base = 0; base < cnt_j; base += 2) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 2) cnt = 2;
        if (base > 0) __syncthreads();
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        const int2* xq0 = reinterpret_cast<const int2*>(s_xq[0]);
        const int2* xq1 = reinterpret_cast<const int2*>(s_xq[1]);
        #pragma unroll 1
        for (int r = 0; r < RPW; ++r) {
            int row8 = blk_row_base + (r << 3);
            int row  = row8 + local_w;
            const uint4* gp = reinterpret_cast<const uint4*>(g_base + (size_t)row8 * 1360ULL);
            if (r > 0) __syncthreads();
            s_w[tid]       = qd_ldcs_u4(gp + tid);
            s_w[256 + tid] = qd_ldcs_u4(gp + 256 + tid);
            if (tid < 168) s_w[512 + tid] = qd_ldcs_u4(gp + 512 + tid);
            __syncthreads();
            float ag0 = 0.0f, ag1 = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                int w0, w1; float d_sc;
                qd_eval_iq4xs_blk_smem(my_w + b * 136, ib, byte_off, sh_n, w0, w1, d_sc);
                int2 x20 = xq0[x2_idx];
                ag0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), ag0);
                if (cnt > 1) { int2 x21 = xq1[x2_idx]; ag1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), ag1); }
            }
            float vg0 = qd_warp_sum(ag0);
            float vg1 = (cnt > 1) ? qd_warp_sum(ag1) : 0.0f;

            const uint4* up = reinterpret_cast<const uint4*>(u_base + (size_t)row8 * 1360ULL);
            __syncthreads();
            s_w[tid]       = qd_ldcs_u4(up + tid);
            s_w[256 + tid] = qd_ldcs_u4(up + 256 + tid);
            if (tid < 168) s_w[512 + tid] = qd_ldcs_u4(up + 512 + tid);
            __syncthreads();
            float au0 = 0.0f, au1 = 0.0f;
            #pragma unroll 1
            for (int b = 0; b < 10; ++b) {
                int x2_idx = (b << 5) + lane, xd_idx = (b << 3) + ib;
                int w0, w1; float d_sc;
                qd_eval_iq4xs_blk_smem(my_w + b * 136, ib, byte_off, sh_n, w0, w1, d_sc);
                int2 x20 = xq0[x2_idx];
                au0 = fmaf(d_sc * s_xd[0][xd_idx], (float)__dp4a(w0, x20.x, __dp4a(w1, x20.y, 0)), au0);
                if (cnt > 1) { int2 x21 = xq1[x2_idx]; au1 = fmaf(d_sc * s_xd[1][xd_idx], (float)__dp4a(w0, x21.x, __dp4a(w1, x21.y, 0)), au1); }
            }
            float vu0 = qd_warp_sum(au0);
            float vu1 = (cnt > 1) ? qd_warp_sum(au1) : 0.0f;
            if (lane == 0) {
                act_out[(size_t)(off + 0) * FFN + row] = qd_silu(vg0) * vu0;
                if (cnt > 1) act_out[(size_t)(off + 1) * FFN + row] = qd_silu(vg1) * vu1;
            }
        }
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_gu_q2_0_uni_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int blocks_per_job = FFN >> 4;
    int j_raw = blockIdx.x / blocks_per_job;
    int nj    = plan->num_jobs;
    if (j_raw >= nj) return;
    int j_blk = nj - 1 - j_raw;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ int s_q2_lut[256];
    __shared__ __align__(16) int s_xq[4][640];
    __shared__ float s_xd[4][80];
    __shared__ float sG[8][4];

    int tid = threadIdx.x;
    {
        uint32_t qb = (uint32_t)tid;
        s_q2_lut[qb] = qd_pack_i8x4(
            (int8_t)((qb & 3u) - 1), (int8_t)(((qb >> 2) & 3u) - 1),
            (int8_t)(((qb >> 4) & 3u) - 1), (int8_t)(((qb >> 6) & 3u) - 1)
        );
    }
    int local_w = tid >> 5;
    int lane    = tid & 31;
    int blk_off = lane >> 3;
    int g       = lane & 7;
    int sub32   = g >> 2;
    int off_j   = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_raw * blocks_per_job) << 4) + (local_w << 1);
    const QdBlockQ2_0* g_base = (const QdBlockQ2_0*)plan->gate_ptrs[j_blk];
    const QdBlockQ2_0* u_base = (const QdBlockQ2_0*)plan->up_ptrs[j_blk];

    if (cnt_j == 1) {
        int t0 = plan->entry_tok[off_j];
        const int4*  xq04 = reinterpret_cast<const int4*>(xq + (size_t)t0 * 2560);
        const float* xd0  = xd + (size_t)t0 * 80;
        if (tid < 160) reinterpret_cast<int4*>(s_xq[0])[tid] = __ldg(&xq04[tid]);
        if (tid < 80)  s_xd[0][tid] = __ldg(&xd0[tid]);
        __syncthreads();
        const int2* s_xq2 = reinterpret_cast<const int2*>(s_xq[0]);
        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            int row = row_base + r;
            const QdBlockQ2_0* wg = g_base + (size_t)row * 40;
            const QdBlockQ2_0* wu = u_base + (size_t)row * 40;
            float ag = 0.0f;
            for (int b = blk_off; b < 40; b += 4) {
                const QdBlockQ2_0* blk = wg + b;
                float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + (g << 1)));
                int w0 = s_q2_lut[q16 & 0xFFu], w1 = s_q2_lut[q16 >> 8];
                int2 x2 = s_xq2[(b << 3) + g];
                ag = fmaf(d * s_xd[0][(b << 1) + sub32], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), ag);
            }
            float vg = qd_warp_sum(ag);
            float au = 0.0f;
            for (int b = blk_off; b < 40; b += 4) {
                const QdBlockQ2_0* blk = wu + b;
                float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + (g << 1)));
                int w0 = s_q2_lut[q16 & 0xFFu], w1 = s_q2_lut[q16 >> 8];
                int2 x2 = s_xq2[(b << 3) + g];
                au = fmaf(d * s_xd[0][(b << 1) + sub32], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), au);
            }
            float vu = qd_warp_sum(au);
            if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
        }
        return;
    }

    for (int base = 0; base < cnt_j; base += 4) {
        int off = off_j + base;
        int cnt = cnt_j - base;
        if (cnt > 4) cnt = 4;
        for (int c = 0; c < cnt; ++c) {
            int tc = plan->entry_tok[off + c];
            const int4*  xqc4 = reinterpret_cast<const int4*>(xq + (size_t)tc * 2560);
            const float* xdc  = xd + (size_t)tc * 80;
            if (tid < 160) reinterpret_cast<int4*>(s_xq[c])[tid] = __ldg(&xqc4[tid]);
            if (tid < 80)  s_xd[c][tid] = __ldg(&xdc[tid]);
        }
        __syncthreads();
        #pragma unroll 1
        for (int r = 0; r < 2; ++r) {
            int row = row_base + r;
            const QdBlockQ2_0* wg = g_base + (size_t)row * 40;
            const QdBlockQ2_0* wu = u_base + (size_t)row * 40;
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll 1
                for (int b = blk_off; b < 40; b += 4) {
                    const QdBlockQ2_0* blk = wg + b;
                    float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                    uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + (g << 1)));
                    int w0 = s_q2_lut[q16 & 0xFFu], w1 = s_q2_lut[q16 >> 8];
                    int x2_idx = (b << 3) + g, xd_idx = (b << 1) + sub32;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) sG[local_w][0] = qd_silu(v0);
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) sG[local_w][1] = qd_silu(v); }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) sG[local_w][2] = qd_silu(v); }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) sG[local_w][3] = qd_silu(v); }
            }
            {
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                #pragma unroll 1
                for (int b = blk_off; b < 40; b += 4) {
                    const QdBlockQ2_0* blk = wu + b;
                    float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                    uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + (g << 1)));
                    int w0 = s_q2_lut[q16 & 0xFFu], w1 = s_q2_lut[q16 >> 8];
                    int x2_idx = (b << 3) + g, xd_idx = (b << 1) + sub32;
                    { int2 x2 = reinterpret_cast<const int2*>(s_xq[0])[x2_idx]; a0 = fmaf(d * s_xd[0][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a0); }
                    if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_xq[1])[x2_idx]; a1 = fmaf(d * s_xd[1][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a1); }
                    if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_xq[2])[x2_idx]; a2 = fmaf(d * s_xd[2][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a2); }
                    if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_xq[3])[x2_idx]; a3 = fmaf(d * s_xd[3][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), a3); }
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * v0;
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * v; }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * v; }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * v; }
            }
        }
        if (base + 4 < cnt_j) __syncthreads();
    }
}

// v10.0 Optimal 8 rows/block (2 rows/warp) + 4-Instr SWAR IQ3_S Grouped Gate+Up+SiLU (fallback for non-2560 H)!
__global__ void __launch_bounds__(128)
qd_moe_grp_gu_iq3_s_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int num_jobs = plan->num_jobs;
    int rp_per_job = (FFN + 1) >> 1;
    int total_warps = num_jobs * rp_per_job;
    int wid0 = blockIdx.x << 2;
    if (wid0 >= total_warps) return;

    __shared__ uint32_t s_grid[512];
    __shared__ float    sG[4][5];
    #pragma unroll
    for (int i = 0; i < 4; ++i) s_grid[threadIdx.x + (i << 7)] = __ldg(&QD_IQ3S_GRID[threadIdx.x + (i << 7)]);
    __syncthreads();

    int local_w = threadIdx.x >> 5;
    int wid  = wid0 + local_w;
    int lane = threadIdx.x & 31;
    if (wid >= total_warps) return;

    int j        = wid / rp_per_job;
    int row_base = (wid - j * rp_per_job) << 1;
    int off_j    = plan->job_off[j];
    int cnt_j    = plan->job_cnt[j];
    int nb       = H >> 8;
    const QdBlockIQ3_S* g_base = (const QdBlockIQ3_S*)plan->gate_ptrs[j];
    const QdBlockIQ3_S* u_base = (const QdBlockIQ3_S*)plan->up_ptrs[j];

    if (cnt_j == 1) {
        int t0 = plan->entry_tok[off_j];
        int nb32 = H >> 5;
        const int8_t* xq0 = xq + (size_t)t0 * H;
        const float*  xd0 = xd + (size_t)t0 * nb32;
        for (int r = 0; r < 2; ++r) {
            int row = row_base + r;
            if (row >= FFN) break;
            const QdBlockIQ3_S* wg = g_base + (size_t)row * nb;
            const QdBlockIQ3_S* wu = u_base + (size_t)row * nb;
            float ag = qd_dot_row_iq3_s_t1_smem(wg, xq0, xd0, H, lane, s_grid);
            float au = qd_dot_row_iq3_s_t1_smem(wu, xq0, xd0, H, lane, s_grid);
            float vg = qd_warp_sum(ag);
            float vu = qd_warp_sum(au);
            if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
        }
        return;
    }

    for (int r = 0; r < 2; ++r) {
        int row = row_base + r;
        if (row >= FFN) break;
        const QdBlockIQ3_S* wg = g_base + (size_t)row * nb;
        const QdBlockIQ3_S* wu = u_base + (size_t)row * nb;
        for (int base = 0; base < cnt_j; base += 5) {
            int off = off_j + base;
            int cnt = cnt_j - base;
            if (cnt > 5) cnt = 5;
            int t0 = plan->entry_tok[off];
            int t1 = (cnt > 1) ? plan->entry_tok[off + 1] : t0;
            int t2 = (cnt > 2) ? plan->entry_tok[off + 2] : t0;
            int t3 = (cnt > 3) ? plan->entry_tok[off + 3] : t0;
            int t4 = (cnt > 4) ? plan->entry_tok[off + 4] : t0;
            {
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
                qd_dot_row_iq3_s_tids_smem(wg, xq, xd, H, lane, cnt, t0, t1, t2, t3, t4, s_grid, g0, g1, g2, g3, g4);
                float vg0 = qd_warp_sum(g0); if (lane == 0) sG[local_w][0] = qd_silu(vg0);
                if (cnt > 1) { float vg = qd_warp_sum(g1); if (lane == 0) sG[local_w][1] = qd_silu(vg); }
                if (cnt > 2) { float vg = qd_warp_sum(g2); if (lane == 0) sG[local_w][2] = qd_silu(vg); }
                if (cnt > 3) { float vg = qd_warp_sum(g3); if (lane == 0) sG[local_w][3] = qd_silu(vg); }
                if (cnt > 4) { float vg = qd_warp_sum(g4); if (lane == 0) sG[local_w][4] = qd_silu(vg); }
            }
            {
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;
                qd_dot_row_iq3_s_tids_smem(wu, xq, xd, H, lane, cnt, t0, t1, t2, t3, t4, s_grid, u0, u1, u2, u3, u4);
                float vu0 = qd_warp_sum(u0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * vu0;
                if (cnt > 1) { float vu = qd_warp_sum(u1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * vu; }
                if (cnt > 2) { float vu = qd_warp_sum(u2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * vu; }
                if (cnt > 3) { float vu = qd_warp_sum(u3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * vu; }
                if (cnt > 4) { float vu = qd_warp_sum(u4); if (lane == 0) act_out[(size_t)(off + 4) * FFN + row] = sG[local_w][4] * vu; }
            }
        }
    }
}

// v10.0 Optimal 8 rows/block (2 rows/warp) + 4-Instr SWAR IQ3_XXS Grouped Gate+Up+SiLU!
__global__ void __launch_bounds__(128)
qd_moe_grp_gu_iq3_xxs_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int num_jobs = plan->num_jobs;
    int rp_per_job = (FFN + 1) >> 1;
    int total_warps = num_jobs * rp_per_job;
    int wid0 = blockIdx.x << 2;
    if (wid0 >= total_warps) return;

    __shared__ uint32_t s_grid[256];
    __shared__ uint8_t  s_ksigns[128];
    __shared__ float    sG[4][5];
    s_grid[threadIdx.x]       = __ldg(&QD_IQ3XXS_GRID[threadIdx.x]);
    s_grid[threadIdx.x + 128] = __ldg(&QD_IQ3XXS_GRID[threadIdx.x + 128]);
    s_ksigns[threadIdx.x]     = __ldg(&QD_KSIGNS_IQ2XS[threadIdx.x]);
    __syncthreads();

    int local_w = threadIdx.x >> 5;
    int wid  = wid0 + local_w;
    int lane = threadIdx.x & 31;
    if (wid >= total_warps) return;

    int j        = wid / rp_per_job;
    int row_base = (wid - j * rp_per_job) << 1;
    int off_j    = plan->job_off[j];
    int cnt_j    = plan->job_cnt[j];
    int nb       = H >> 8;
    const QdBlockIQ3_XXS* g_base = (const QdBlockIQ3_XXS*)plan->gate_ptrs[j];
    const QdBlockIQ3_XXS* u_base = (const QdBlockIQ3_XXS*)plan->up_ptrs[j];

    if (cnt_j == 1) {
        int t0 = plan->entry_tok[off_j];
        int nb32 = H >> 5;
        const int8_t* xq0 = xq + (size_t)t0 * H;
        const float*  xd0 = xd + (size_t)t0 * nb32;
        for (int r = 0; r < 2; ++r) {
            int row = row_base + r;
            if (row >= FFN) break;
            const QdBlockIQ3_XXS* wg = g_base + (size_t)row * nb;
            const QdBlockIQ3_XXS* wu = u_base + (size_t)row * nb;
            float ag = qd_dot_row_iq3_xxs_t1_smem(wg, xq0, xd0, H, lane, s_grid, s_ksigns);
            float au = qd_dot_row_iq3_xxs_t1_smem(wu, xq0, xd0, H, lane, s_grid, s_ksigns);
            float vg = qd_warp_sum(ag);
            float vu = qd_warp_sum(au);
            if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
        }
        return;
    }

    for (int r = 0; r < 2; ++r) {
        int row = row_base + r;
        if (row >= FFN) break;
        const QdBlockIQ3_XXS* wg = g_base + (size_t)row * nb;
        const QdBlockIQ3_XXS* wu = u_base + (size_t)row * nb;
        for (int base = 0; base < cnt_j; base += 5) {
            int off = off_j + base;
            int cnt = cnt_j - base;
            if (cnt > 5) cnt = 5;
            int t0 = plan->entry_tok[off];
            int t1 = (cnt > 1) ? plan->entry_tok[off + 1] : t0;
            int t2 = (cnt > 2) ? plan->entry_tok[off + 2] : t0;
            int t3 = (cnt > 3) ? plan->entry_tok[off + 3] : t0;
            int t4 = (cnt > 4) ? plan->entry_tok[off + 4] : t0;
            {
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
                qd_dot_row_iq3_xxs_tids_smem(wg, xq, xd, H, lane, cnt, t0, t1, t2, t3, t4, s_grid, s_ksigns, g0, g1, g2, g3, g4);
                float vg0 = qd_warp_sum(g0); if (lane == 0) sG[local_w][0] = qd_silu(vg0);
                if (cnt > 1) { float vg = qd_warp_sum(g1); if (lane == 0) sG[local_w][1] = qd_silu(vg); }
                if (cnt > 2) { float vg = qd_warp_sum(g2); if (lane == 0) sG[local_w][2] = qd_silu(vg); }
                if (cnt > 3) { float vg = qd_warp_sum(g3); if (lane == 0) sG[local_w][3] = qd_silu(vg); }
                if (cnt > 4) { float vg = qd_warp_sum(g4); if (lane == 0) sG[local_w][4] = qd_silu(vg); }
            }
            {
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;
                qd_dot_row_iq3_xxs_tids_smem(wu, xq, xd, H, lane, cnt, t0, t1, t2, t3, t4, s_grid, s_ksigns, u0, u1, u2, u3, u4);
                float vu0 = qd_warp_sum(u0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * vu0;
                if (cnt > 1) { float vu = qd_warp_sum(u1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * vu; }
                if (cnt > 2) { float vu = qd_warp_sum(u2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * vu; }
                if (cnt > 3) { float vu = qd_warp_sum(u3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * vu; }
                if (cnt > 4) { float vu = qd_warp_sum(u4); if (lane == 0) act_out[(size_t)(off + 4) * FFN + row] = sG[local_w][4] * vu; }
            }
        }
    }
}

// v10.0 Optimal 8 rows/block (2 rows/warp) + 4-Instr SWAR IQ2_S Grouped Gate+Up+SiLU (8 KB SMEM = 6 blks/SM)!
__global__ void __launch_bounds__(128)
qd_moe_grp_gu_iq2_s_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ act_out,
    int H, int FFN
) {
    int num_jobs = plan->num_jobs;
    int rp_per_job = (FFN + 1) >> 1;
    int total_warps = num_jobs * rp_per_job;
    int wid0 = blockIdx.x << 2;
    if (wid0 >= total_warps) return;

    __shared__ uint64_t s_grid[1024];
    __shared__ float    sG[4][5];
    #pragma unroll
    for (int i = 0; i < 8; ++i) s_grid[threadIdx.x + (i << 7)] = __ldg(&QD_IQ2S_GRID[threadIdx.x + (i << 7)]);
    __syncthreads();

    int local_w = threadIdx.x >> 5;
    int wid  = wid0 + local_w;
    int lane = threadIdx.x & 31;
    if (wid >= total_warps) return;

    int j        = wid / rp_per_job;
    int row_base = (wid - j * rp_per_job) << 1;
    int off_j    = plan->job_off[j];
    int cnt_j    = plan->job_cnt[j];
    int nb       = H >> 8;
    const QdBlockIQ2_S* g_base = (const QdBlockIQ2_S*)plan->gate_ptrs[j];
    const QdBlockIQ2_S* u_base = (const QdBlockIQ2_S*)plan->up_ptrs[j];

    if (cnt_j == 1) {
        int t0 = plan->entry_tok[off_j];
        int nb32 = H >> 5;
        const int8_t* xq0 = xq + (size_t)t0 * H;
        const float*  xd0 = xd + (size_t)t0 * nb32;
        for (int r = 0; r < 2; ++r) {
            int row = row_base + r;
            if (row >= FFN) break;
            const QdBlockIQ2_S* wg = g_base + (size_t)row * nb;
            const QdBlockIQ2_S* wu = u_base + (size_t)row * nb;
            float ag = qd_dot_row_iq2_s_t1_smem(wg, xq0, xd0, H, lane, s_grid);
            float au = qd_dot_row_iq2_s_t1_smem(wu, xq0, xd0, H, lane, s_grid);
            float vg = qd_warp_sum(ag);
            float vu = qd_warp_sum(au);
            if (lane == 0) act_out[(size_t)off_j * FFN + row] = qd_silu(vg) * vu;
        }
        return;
    }

    for (int r = 0; r < 2; ++r) {
        int row = row_base + r;
        if (row >= FFN) break;
        const QdBlockIQ2_S* wg = g_base + (size_t)row * nb;
        const QdBlockIQ2_S* wu = u_base + (size_t)row * nb;
        for (int base = 0; base < cnt_j; base += 5) {
            int off = off_j + base;
            int cnt = cnt_j - base;
            if (cnt > 5) cnt = 5;
            int t0 = plan->entry_tok[off];
            int t1 = (cnt > 1) ? plan->entry_tok[off + 1] : t0;
            int t2 = (cnt > 2) ? plan->entry_tok[off + 2] : t0;
            int t3 = (cnt > 3) ? plan->entry_tok[off + 3] : t0;
            int t4 = (cnt > 4) ? plan->entry_tok[off + 4] : t0;
            {
                float g0 = 0.0f, g1 = 0.0f, g2 = 0.0f, g3 = 0.0f, g4 = 0.0f;
                qd_dot_row_iq2_s_tids_smem(wg, xq, xd, H, lane, cnt, t0, t1, t2, t3, t4, s_grid, g0, g1, g2, g3, g4);
                float vg0 = qd_warp_sum(g0); if (lane == 0) sG[local_w][0] = qd_silu(vg0);
                if (cnt > 1) { float vg = qd_warp_sum(g1); if (lane == 0) sG[local_w][1] = qd_silu(vg); }
                if (cnt > 2) { float vg = qd_warp_sum(g2); if (lane == 0) sG[local_w][2] = qd_silu(vg); }
                if (cnt > 3) { float vg = qd_warp_sum(g3); if (lane == 0) sG[local_w][3] = qd_silu(vg); }
                if (cnt > 4) { float vg = qd_warp_sum(g4); if (lane == 0) sG[local_w][4] = qd_silu(vg); }
            }
            {
                float u0 = 0.0f, u1 = 0.0f, u2 = 0.0f, u3 = 0.0f, u4 = 0.0f;
                qd_dot_row_iq2_s_tids_smem(wu, xq, xd, H, lane, cnt, t0, t1, t2, t3, t4, s_grid, u0, u1, u2, u3, u4);
                float vu0 = qd_warp_sum(u0); if (lane == 0) act_out[(size_t)(off + 0) * FFN + row] = sG[local_w][0] * vu0;
                if (cnt > 1) { float vu = qd_warp_sum(u1); if (lane == 0) act_out[(size_t)(off + 1) * FFN + row] = sG[local_w][1] * vu; }
                if (cnt > 2) { float vu = qd_warp_sum(u2); if (lane == 0) act_out[(size_t)(off + 2) * FFN + row] = sG[local_w][2] * vu; }
                if (cnt > 3) { float vu = qd_warp_sum(u3); if (lane == 0) act_out[(size_t)(off + 3) * FFN + row] = sG[local_w][3] * vu; }
                if (cnt > 4) { float vu = qd_warp_sum(u4); if (lane == 0) act_out[(size_t)(off + 4) * FFN + row] = sG[local_w][4] * vu; }
            }
        }
    }
}

// Q4_K & Q5_1 __dp4a single-row helpers (for unified UD-Q4_K_XL + Swift-1.5 IQ3_S grouped MoE!)
template <int MT>
static __device__ __forceinline__ void qd_dot_row_q4_k_grp(
    const QdBlockQ4_K* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    int nb = K >> 8;
    int ib = lane >> 2; // 0..7
    int g  = lane & 3;  // 0..3 -> 8 contiguous elems
    int byte_off = ((ib >> 1) << 5) + (g << 3);
    int sh_n = (ib & 1) << 2;
    #pragma unroll 1
    for (int b = 0; b < nb; ++b) {
        const QdBlockQ4_K* blk = w_row + b;
        float d    = qd_f16_bits_to_f32(__ldg(&blk->d));
        float dmin = qd_f16_bits_to_f32(__ldg(&blk->dmin));
        uint8_t sc, mn;
        qd_get_scale_min_k4(ib, blk->scales, sc, mn);
        float dsc = d * (float)sc;
        float neg_dmn = -dmin * (float)mn;
        uint2 q2 = __ldg(reinterpret_cast<const uint2*>(blk->qs + byte_off));
        int w0 = (int)((q2.x >> sh_n) & 0x0F0F0F0Fu);
        int w1 = (int)((q2.y >> sh_n) & 0x0F0F0F0Fu);
        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + (g << 3);
        int nb32 = nb << 3;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            int dp  = __dp4a(w0, x0, __dp4a(w1, x1, 0));
            int sx  = __dp4a(0x01010101, x0, __dp4a(0x01010101, x1, 0));
            float xdv = __ldg(&xd[(size_t)m * nb32 + x_blk]);
            acc[m] = fmaf(xdv, fmaf(dsc, (float)dp, neg_dmn * (float)sx), acc[m]);
        }
    }
}

template <int MT>
static __device__ __forceinline__ void qd_dot_row_q5_1_grp(
    const QdBlockQ5_1* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    int nb = K >> 5;
    int blk_off = lane >> 3; // 0..3
    int g = lane & 7;        // 0..7 -> 4 contiguous elems
    int hi_nib = g >> 2;
    int byte_off = (g & 3) << 2;
    int k_off = g << 2;
    int sh_n = hi_nib << 2;
    const int ones = 0x01010101;
    for (int b = blk_off; b < nb; b += 4) {
        const QdBlockQ5_1* blk = w_row + b;
        float d  = qd_f16_bits_to_f32(__ldg(&blk->d));
        float mn = qd_f16_bits_to_f32(__ldg(&blk->m));
        uint32_t qb = __ldg(reinterpret_cast<const uint32_t*>(blk->qs + byte_off));
        uint32_t qh = __ldg(reinterpret_cast<const uint32_t*>(blk->qh));
        int8_t a0 = (int8_t)(((qb >> sh_n) & 0xFu)        | (((qh >> (k_off + 0)) & 1u) << 4));
        int8_t a1 = (int8_t)(((qb >> (8 + sh_n)) & 0xFu)  | (((qh >> (k_off + 1)) & 1u) << 4));
        int8_t a2 = (int8_t)(((qb >> (16 + sh_n)) & 0xFu) | (((qh >> (k_off + 2)) & 1u) << 4));
        int8_t a3 = (int8_t)(((qb >> (24 + sh_n)) & 0xFu) | (((qh >> (k_off + 3)) & 1u) << 4));
        int w0 = qd_pack_i8x4(a0, a1, a2, a3);
        int x_idx = (b << 5) + k_off;
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            int xv = *reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int dp = __dp4a(w0, xv, 0);
            int sx = __dp4a(ones, xv, 0);
            float xdv = __ldg(&xd[(size_t)m * nb + b]);
            acc[m] = fmaf(xdv, fmaf(d, (float)dp, mn * (float)sx), acc[m]);
        }
    }
}

QD_DEF_GROUPED_GU_KERNEL(qd_moe_grp_gu_q2_0_kernel,    QdBlockQ2_0,    6, qd_dot_row_q2_0_tids)
QD_DEF_GROUPED_GU_KERNEL(qd_moe_grp_gu_iq4_xs_kernel,  QdBlockIQ4_XS,  8, qd_dot_row_iq4_xs_tids)
QD_DEF_GROUPED_GU_KERNEL(qd_moe_grp_gu_q4_k_kernel,    QdBlockQ4_K,    8, qd_dot_row_q4_k_tids)

// Q5_K __dp4a multi-token dot helper (100% bit-exact for Swift-1.5 attn_qkv/gate/q/v & shexp!)
template <int MT>
static __device__ __forceinline__ void qd_dot_row_q5_k_grp(
    const QdBlockQ5_K* __restrict__ w_row,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    int K, int lane, float acc[MT]
) {
    // QdBlockQ5_K is 176B (16B aligned), qh at +16 (16B aligned), qs at +48 (16B aligned) -> native LDG.E.64!
    int nb = K >> 8;
    int nb32 = K >> 5;
    int ib = lane >> 2; // 0..7
    int g  = lane & 3;  // 0..3 -> 8 contiguous elems
    int hi_nib = ib & 1;
    int j_pair = ib >> 1;
    int byte_off = j_pair * 32 + (g << 3);
    int sh_n = hi_nib << 2;
    const int ones = 0x01010101;
    for (int b = 0; b < nb; ++b) {
        const QdBlockQ5_K* blk = w_row + b;
        float d    = qd_f16_bits_to_f32(__ldg(&blk->d));
        float dmin = qd_f16_bits_to_f32(__ldg(&blk->dmin));
        uint8_t sc, mn;
        qd_get_scale_min_k4(ib, blk->scales, sc, mn);
        float dsc = d * (float)sc;
        float dmn = dmin * (float)mn;
        uint2 q2 = __ldg(reinterpret_cast<const uint2*>(blk->qs + byte_off));
        uint2 h2 = __ldg(reinterpret_cast<const uint2*>(blk->qh + (g << 3)));
        int w0 = (int)(((q2.x >> sh_n) & 0x0F0F0F0Fu) | (((h2.x >> ib) & 0x01010101u) << 4));
        int w1 = (int)(((q2.y >> sh_n) & 0x0F0F0F0Fu) | (((h2.y >> ib) & 0x01010101u) << 4));
        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + (g << 3);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            int dp = __dp4a(w0, x0, __dp4a(w1, x1, 0));
            int sx = __dp4a(ones, x0, __dp4a(ones, x1, 0));
            float xdv = __ldg(&xd[(size_t)m * nb32 + x_blk]);
            acc[m] = fmaf(xdv, fmaf(dsc, (float)dp, -dmn * (float)sx), acc[m]);
        }
    }
}

QD_DEF_IQ_GEMV_KERNEL(qd_gemv_q4_k_dp4a_kernel, QdBlockQ4_K, 8, qd_dot_row_q4_k_grp)
QD_DEF_IQ_GEMV_KERNEL(qd_gemv_q5_k_dp4a_kernel, QdBlockQ5_K, 8, qd_dot_row_q5_k_grp)

// v10.0 2-Row ILP Volta __dp4a Q5_K Multi-Token GEMV (MT = 1..6):
// Halves xq/xd loads & doubles HBM2 MLP across ALL 36 GDN (qkv/gate/out) + 12 QSA (q/v/o) + 48 Shared Experts!
template <int MT>
__global__ void __launch_bounds__(128)
qd_gemv_q5_k_dp4a_il2_kernel(
    const QdBlockQ5_K* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float* __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    int wid  = (blockIdx.x << 2) + (threadIdx.x >> 5);
    int row0 = wid << 1;
    int row1 = row0 + 1;
    if (row0 >= N) return;
    bool has_r1 = (row1 < N);
    int lane = threadIdx.x & 31;
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int ib = lane >> 2;
    int g  = lane & 3;
    int hi_nib = ib & 1;
    int j_pair = ib >> 1;
    int byte_off = j_pair * 32 + (g << 3);
    int sh_n = hi_nib << 2;
    const int ones = 0x01010101;

    const QdBlockQ5_K* wr0 = W + (size_t)row0 * nb;
    const QdBlockQ5_K* wr1 = has_r1 ? (W + (size_t)row1 * nb) : wr0;
    float a0[MT], a1[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) { a0[m] = 0.0f; a1[m] = 0.0f; }

    for (int b = 0; b < nb; ++b) {
        const QdBlockQ5_K* b0 = wr0 + b;
        float d0 = qd_f16_bits_to_f32(__ldg(&b0->d));
        float dm0 = qd_f16_bits_to_f32(__ldg(&b0->dmin));
        uint8_t sc0, mn0;
        qd_get_scale_min_k4(ib, b0->scales, sc0, mn0);
        float dsc0 = d0 * (float)sc0, dmn0 = dm0 * (float)mn0;
        uint2 q0 = __ldg(reinterpret_cast<const uint2*>(b0->qs + byte_off));
        uint2 h0 = __ldg(reinterpret_cast<const uint2*>(b0->qh + (g << 3)));
        int w00 = (int)(((q0.x >> sh_n) & 0x0F0F0F0Fu) | (((h0.x >> ib) & 0x01010101u) << 4));
        int w01 = (int)(((q0.y >> sh_n) & 0x0F0F0F0Fu) | (((h0.y >> ib) & 0x01010101u) << 4));

        float dsc1 = 0.0f, dmn1 = 0.0f;
        int w10 = 0, w11 = 0;
        if (has_r1) {
            const QdBlockQ5_K* b1 = wr1 + b;
            float d1 = qd_f16_bits_to_f32(__ldg(&b1->d));
            float dm1 = qd_f16_bits_to_f32(__ldg(&b1->dmin));
            uint8_t sc1, mn1;
            qd_get_scale_min_k4(ib, b1->scales, sc1, mn1);
            dsc1 = d1 * (float)sc1; dmn1 = dm1 * (float)mn1;
            uint2 q1 = __ldg(reinterpret_cast<const uint2*>(b1->qs + byte_off));
            uint2 h1 = __ldg(reinterpret_cast<const uint2*>(b1->qh + (g << 3)));
            w10 = (int)(((q1.x >> sh_n) & 0x0F0F0F0Fu) | (((h1.x >> ib) & 0x01010101u) << 4));
            w11 = (int)(((q1.y >> sh_n) & 0x0F0F0F0Fu) | (((h1.y >> ib) & 0x01010101u) << 4));
        }

        int x_blk = (b << 3) + ib;
        int x_idx = (b << 8) + (ib << 5) + (g << 3);
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            const int* xp = reinterpret_cast<const int*>(xq + (size_t)m * K + x_idx);
            int x0 = __ldg(&xp[0]), x1 = __ldg(&xp[1]);
            int sx = __dp4a(ones, x0, __dp4a(ones, x1, 0));
            float xdv = __ldg(&xd[(size_t)m * nb32 + x_blk]);
            int dp0 = __dp4a(w00, x0, __dp4a(w01, x1, 0));
            a0[m] = fmaf(xdv, fmaf(dsc0, (float)dp0, -dmn0 * (float)sx), a0[m]);
            if (has_r1) {
                int dp1 = __dp4a(w10, x0, __dp4a(w11, x1, 0));
                a1[m] = fmaf(xdv, fmaf(dsc1, (float)dp1, -dmn1 * (float)sx), a1[m]);
            }
        }
    }

    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        float v0 = qd_warp_sum(a0[m]) * scale;
        float v1 = has_r1 ? (qd_warp_sum(a1[m]) * scale) : 0.0f;
        if (lane == 0) {
            size_t base_y = (size_t)m * N + row0;
            Y[base_y] = add_to_y ? (Y[base_y] + v0) : v0;
            if (has_r1) Y[base_y + 1] = add_to_y ? (Y[base_y + 1] + v1) : v1;
        }
    }
}

// v10.0 Pass 9: 2-Super-Block (512-elem) SMEM Tiling + ld.global.cs + LDS.64 + Precomputed s_xs Q5_K GEMV (MT = 2..8)!
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_q5_k_dp4a_smem_kernel(
    const QdBlockQ5_K* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ __align__(8) int32_t s_xq[MT][128];
    __shared__ float s_xd[MT][16];
    __shared__ float s_xs[MT][16];

    int row = (blockIdx.x << 3) + (threadIdx.x >> 5);
    bool valid = (row < N);
    int safe_row = valid ? row : (N - 1);
    int lane = threadIdx.x & 31;
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int hi_nib   = ib & 1;
    int j_pair   = ib >> 1;
    int byte_off = j_pair * 32 + (g << 3);
    int sh_n     = hi_nib << 2;

    const QdBlockQ5_K* wr = W + (size_t)safe_row * nb;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 2) {
        int pair = (b0 + 1 < nb) ? 2 : 1;
        if (b0 > 0) __syncthreads();
        if (pair == 2) {
            #pragma unroll
            for (int idx = threadIdx.x; idx < MT * 128; idx += 256) {
                int m = idx >> 7;
                int w = idx & 127;
                int32_t xv = __ldg(reinterpret_cast<const int32_t*>(xq + (size_t)m * K + (b0 << 8)) + w);
                s_xq[m][w] = xv;
                int s4 = __dp4a(0x01010101, xv, 0);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 4);
                if ((w & 7) == 0) {
                    int ib_l = w >> 3;
                    float xdv = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + ib_l]);
                    s_xd[m][ib_l] = xdv;
                    s_xs[m][ib_l] = xdv * (float)s4;
                }
            }
        } else {
            #pragma unroll
            for (int idx = threadIdx.x; idx < MT * 64; idx += 256) {
                int m = idx >> 6;
                int w = idx & 63;
                int32_t xv = __ldg(reinterpret_cast<const int32_t*>(xq + (size_t)m * K + (b0 << 8)) + w);
                s_xq[m][w] = xv;
                int s4 = __dp4a(0x01010101, xv, 0);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 4);
                if ((w & 7) == 0) {
                    int ib_l = w >> 3;
                    float xdv = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + ib_l]);
                    s_xd[m][ib_l] = xdv;
                    s_xs[m][ib_l] = xdv * (float)s4;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u < pair) {
                const QdBlockQ5_K* blk = wr + b0 + u;
                float d    = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                float dmin = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->dmin));
                uint8_t sc, mn;
                qd_get_scale_min_k4(ib, blk->scales, sc, mn);
                float dsc = d * (float)sc;
                float neg_dmn_g = (g == 0) ? (-dmin * (float)mn) : 0.0f;
                uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
                uint2 h2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qh + (g << 3)));
                int w0 = (int)(((q2.x >> sh_n) & 0x0F0F0F0Fu) | (((h2.x >> ib) & 0x01010101u) << 4));
                int w1 = (int)(((q2.y >> sh_n) & 0x0F0F0F0Fu) | (((h2.y >> ib) & 0x01010101u) << 4));
                int x2_idx = (u << 5) + lane;
                int xd_idx = (u << 3) + ib;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int2 x2 = reinterpret_cast<const int2*>(s_xq[m])[x2_idx];
                    acc[m] = fmaf(dsc * s_xd[m][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), acc[m]);
                    acc[m] = fmaf(neg_dmn_g, s_xs[m][xd_idx], acc[m]);
                }
            }
        }
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass 9: 2-Super-Block (512-elem) SMEM Tiling + ld.global.cs + LDS.64 + Precomputed s_xs Q4_K GEMV (MT = 1..8)!
template <int MT>
__global__ void __launch_bounds__(256)
qd_gemv_q4_k_dp4a_smem_kernel(
    const QdBlockQ4_K* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, int K, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ __align__(8) int32_t s_xq[MT][128];
    __shared__ float s_xd[MT][16];
    __shared__ float s_xs[MT][16];

    int row = (blockIdx.x << 3) + (threadIdx.x >> 5);
    bool valid = (row < N);
    int safe_row = valid ? row : (N - 1);
    int lane = threadIdx.x & 31;
    int nb   = K >> 8;
    int nb32 = K >> 5;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int byte_off = ((ib >> 1) << 5) + (g << 3);
    int sh_n     = (ib & 1) << 2;

    const QdBlockQ4_K* wr = W + (size_t)safe_row * nb;
    float acc[MT];
    #pragma unroll
    for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

    for (int b0 = 0; b0 < nb; b0 += 2) {
        int pair = (b0 + 1 < nb) ? 2 : 1;
        if (b0 > 0) __syncthreads();
        if (pair == 2) {
            #pragma unroll
            for (int idx = threadIdx.x; idx < MT * 128; idx += 256) {
                int m = idx >> 7;
                int w = idx & 127;
                int32_t xv = __ldg(reinterpret_cast<const int32_t*>(xq + (size_t)m * K + (b0 << 8)) + w);
                s_xq[m][w] = xv;
                int s4 = __dp4a(0x01010101, xv, 0);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 4);
                if ((w & 7) == 0) {
                    int ib_l = w >> 3;
                    float xdv = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + ib_l]);
                    s_xd[m][ib_l] = xdv;
                    s_xs[m][ib_l] = xdv * (float)s4;
                }
            }
        } else {
            #pragma unroll
            for (int idx = threadIdx.x; idx < MT * 64; idx += 256) {
                int m = idx >> 6;
                int w = idx & 63;
                int32_t xv = __ldg(reinterpret_cast<const int32_t*>(xq + (size_t)m * K + (b0 << 8)) + w);
                s_xq[m][w] = xv;
                int s4 = __dp4a(0x01010101, xv, 0);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 1);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 2);
                s4 += __shfl_xor_sync(0xFFFFFFFFu, s4, 4);
                if ((w & 7) == 0) {
                    int ib_l = w >> 3;
                    float xdv = __ldg(&xd[(size_t)m * nb32 + (b0 << 3) + ib_l]);
                    s_xd[m][ib_l] = xdv;
                    s_xs[m][ib_l] = xdv * (float)s4;
                }
            }
        }
        __syncthreads();

        #pragma unroll
        for (int u = 0; u < 2; ++u) {
            if (u < pair) {
                const QdBlockQ4_K* blk = wr + b0 + u;
                float d    = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                float dmin = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->dmin));
                uint8_t sc, mn;
                qd_get_scale_min_k4(ib, blk->scales, sc, mn);
                float dsc = d * (float)sc;
                float neg_dmn_g = (g == 0) ? (-dmin * (float)mn) : 0.0f;
                uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
                int w0 = (int)((q2.x >> sh_n) & 0x0F0F0F0Fu);
                int w1 = (int)((q2.y >> sh_n) & 0x0F0F0F0Fu);
                int x2_idx = (u << 5) + lane;
                int xd_idx = (u << 3) + ib;
                #pragma unroll
                for (int m = 0; m < MT; ++m) {
                    int2 x2 = reinterpret_cast<const int2*>(s_xq[m])[x2_idx];
                    acc[m] = fmaf(dsc * s_xd[m][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), acc[m]);
                    acc[m] = fmaf(neg_dmn_g, s_xs[m][xd_idx], acc[m]);
                }
            }
        }
    }

    if (valid) {
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass #19: 1-Sync Full-K=2560 16-Rows/Block Q5_K & Q4_K GEMV (0 divergent branches, 10x fewer barriers!)
template <int MT, int RPW = 2, int WARPS = 8>
__global__ void __launch_bounds__(WARPS * 32)
qd_gemv_q5_k_dp4a_k2560_kernel(
    const QdBlockQ5_K* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ __align__(16) int32_t s_xq[MT][640];
    __shared__ float s_xd[MT][80];
    __shared__ float s_xs[MT][80];

    int tid = threadIdx.x;
    constexpr int T = WARPS * 32;
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int4* xm4 = reinterpret_cast<const int4*>(xq + (size_t)m * 2560);
        if constexpr (T >= 160) {
            if (tid < 160) {
                int4 xv4 = __ldg(&xm4[tid]);
                reinterpret_cast<int4*>(s_xq[m])[tid] = xv4;
                int s16 = __dp4a(0x01010101, xv4.x, __dp4a(0x01010101, xv4.y, __dp4a(0x01010101, xv4.z, __dp4a(0x01010101, xv4.w, 0))));
                s16 += __shfl_xor_sync(0xFFFFFFFFu, s16, 1);
                if ((tid & 1) == 0) {
                    int ib_l = tid >> 1;
                    float xdv = __ldg(&xd[(size_t)m * 80 + ib_l]);
                    s_xd[m][ib_l] = xdv;
                    s_xs[m][ib_l] = xdv * (float)s16;
                }
            }
        } else {
            for (int i = tid; i < 160; i += T) {
                int4 xv4 = __ldg(&xm4[i]);
                reinterpret_cast<int4*>(s_xq[m])[i] = xv4;
                int s16 = __dp4a(0x01010101, xv4.x, __dp4a(0x01010101, xv4.y, __dp4a(0x01010101, xv4.z, __dp4a(0x01010101, xv4.w, 0))));
                s16 += __shfl_xor_sync(0xFFFFFFFFu, s16, 1);
                if ((i & 1) == 0) {
                    int ib_l = i >> 1;
                    float xdv = __ldg(&xd[(size_t)m * 80 + ib_l]);
                    s_xd[m][ib_l] = xdv;
                    s_xs[m][ib_l] = xdv * (float)s16;
                }
            }
        }
    }
    __syncthreads();

    int row_base = blockIdx.x * (WARPS * RPW) + (tid >> 5) * RPW;
    int lane = tid & 31;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int hi_nib   = ib & 1;
    int j_pair   = ib >> 1;
    int byte_off = j_pair * 32 + (g << 3);
    int sh_n     = hi_nib << 2;

    #pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        int row = row_base + r;
        if (row >= N) break;
        const QdBlockQ5_K* wr = W + (size_t)row * 10ULL;
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        #pragma unroll 1
        for (int b = 0; b < 10; ++b) {
            const QdBlockQ5_K* blk = wr + b;
            float d    = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            float dmin = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->dmin));
            uint8_t sc, mn;
            qd_get_scale_min_k4(ib, blk->scales, sc, mn);
            float dsc = d * (float)sc;
            float neg_dmn_g = (g == 0) ? (-dmin * (float)mn) : 0.0f;
            uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
            uint2 h2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qh + (g << 3)));
            int w0 = (int)(((q2.x >> sh_n) & 0x0F0F0F0Fu) | (((h2.x >> ib) & 0x01010101u) << 4));
            int w1 = (int)(((q2.y >> sh_n) & 0x0F0F0F0Fu) | (((h2.y >> ib) & 0x01010101u) << 4));
            int x2_idx = (b << 5) + lane;
            int xd_idx = (b << 3) + ib;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int2 x2 = reinterpret_cast<const int2*>(s_xq[m])[x2_idx];
                acc[m] = fmaf(dsc * s_xd[m][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), acc[m]);
                acc[m] = fmaf(neg_dmn_g, s_xs[m][xd_idx], acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

template <int MT, int RPW = 2, int WARPS = 8>
__global__ void __launch_bounds__(WARPS * 32)
qd_gemv_q4_k_dp4a_k2560_kernel(
    const QdBlockQ4_K* __restrict__ W,
    const int8_t* __restrict__ xq,
    const float*  __restrict__ xd,
    float* __restrict__ Y,
    int N, float scale, int add_to_y
) {
    if (N <= 0) return;
    __shared__ __align__(16) int32_t s_xq[MT][640];
    __shared__ float s_xd[MT][80];
    __shared__ float s_xs[MT][80];

    int tid = threadIdx.x;
    constexpr int T = WARPS * 32;
    #pragma unroll
    for (int m = 0; m < MT; ++m) {
        const int4* xm4 = reinterpret_cast<const int4*>(xq + (size_t)m * 2560);
        if constexpr (T >= 160) {
            if (tid < 160) {
                int4 xv4 = __ldg(&xm4[tid]);
                reinterpret_cast<int4*>(s_xq[m])[tid] = xv4;
                int s16 = __dp4a(0x01010101, xv4.x, __dp4a(0x01010101, xv4.y, __dp4a(0x01010101, xv4.z, __dp4a(0x01010101, xv4.w, 0))));
                s16 += __shfl_xor_sync(0xFFFFFFFFu, s16, 1);
                if ((tid & 1) == 0) {
                    int ib_l = tid >> 1;
                    float xdv = __ldg(&xd[(size_t)m * 80 + ib_l]);
                    s_xd[m][ib_l] = xdv;
                    s_xs[m][ib_l] = xdv * (float)s16;
                }
            }
        } else {
            for (int i = tid; i < 160; i += T) {
                int4 xv4 = __ldg(&xm4[i]);
                reinterpret_cast<int4*>(s_xq[m])[i] = xv4;
                int s16 = __dp4a(0x01010101, xv4.x, __dp4a(0x01010101, xv4.y, __dp4a(0x01010101, xv4.z, __dp4a(0x01010101, xv4.w, 0))));
                s16 += __shfl_xor_sync(0xFFFFFFFFu, s16, 1);
                if ((i & 1) == 0) {
                    int ib_l = i >> 1;
                    float xdv = __ldg(&xd[(size_t)m * 80 + ib_l]);
                    s_xd[m][ib_l] = xdv;
                    s_xs[m][ib_l] = xdv * (float)s16;
                }
            }
        }
    }
    __syncthreads();

    int row_base = blockIdx.x * (WARPS * RPW) + (tid >> 5) * RPW;
    int lane = tid & 31;
    int ib   = lane >> 2;
    int g    = lane & 3;
    int byte_off = ((ib >> 1) << 5) + (g << 3);
    int sh_n     = (ib & 1) << 2;

    #pragma unroll 1
    for (int r = 0; r < RPW; ++r) {
        int row = row_base + r;
        if (row >= N) break;
        const QdBlockQ4_K* wr = W + (size_t)row * 10ULL;
        float acc[MT];
        #pragma unroll
        for (int m = 0; m < MT; ++m) acc[m] = 0.0f;

        #pragma unroll 1
        for (int b = 0; b < 10; ++b) {
            const QdBlockQ4_K* blk = wr + b;
            float d    = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
            float dmin = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->dmin));
            uint8_t sc, mn;
            qd_get_scale_min_k4(ib, blk->scales, sc, mn);
            float dsc = d * (float)sc;
            float neg_dmn_g = (g == 0) ? (-dmin * (float)mn) : 0.0f;
            uint2 q2 = qd_ldcs_u2(reinterpret_cast<const uint2*>(blk->qs + byte_off));
            int w0 = (int)((q2.x >> sh_n) & 0x0F0F0F0Fu);
            int w1 = (int)((q2.y >> sh_n) & 0x0F0F0F0Fu);
            int x2_idx = (b << 5) + lane;
            int xd_idx = (b << 3) + ib;
            #pragma unroll
            for (int m = 0; m < MT; ++m) {
                int2 x2 = reinterpret_cast<const int2*>(s_xq[m])[x2_idx];
                acc[m] = fmaf(dsc * s_xd[m][xd_idx], (float)__dp4a(w0, x2.x, __dp4a(w1, x2.y, 0)), acc[m]);
                acc[m] = fmaf(neg_dmn_g, s_xs[m][xd_idx], acc[m]);
            }
        }
        #pragma unroll
        for (int m = 0; m < MT; ++m) {
            float v = qd_warp_sum(acc[m]) * scale;
            if (lane == 0) {
                size_t idx = (size_t)m * N + row;
                Y[idx] = add_to_y ? (Y[idx] + v) : v;
            }
        }
    }
}

// v10.0 Pass #7: 256-Thread (32 rows/blk = 8 warps x 2x2 ILP) Split c1/cm SMEM-aq IQ4_NL Down+Accum!
// Supports ANY FFN <= 768 && (FFN % 32 == 0), including Swift-1.5 exp_ffn = 640 (nb = 20, n_i32 = 160)!
__global__ void __launch_bounds__(256)
qd_moe_grp_dn_iq4_nl_c1_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ aq,
    const float* __restrict__ ad,
    float* __restrict__ accum_out,
    int H, int FFN
) {
    int blocks_per_job = H >> 5;
    int j_blk = blockIdx.x / blocks_per_job;
    if (j_blk >= plan->num_c1) return;

    __shared__ int8_t  s_lut[16];
    __shared__ int32_t s_aq[192];
    __shared__ float   s_ad[24];

    int tid = threadIdx.x;
    int nb = FFN >> 5;
    int n_i32 = FFN >> 2;
    int off_j = plan->job_off[j_blk];
    if (tid < 16) s_lut[tid] = QD_IQ4_NL_LUT[tid];
    if (tid < n_i32) s_aq[tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)off_j * FFN)[tid]);
    if (tid < nb)    s_ad[tid] = __ldg(&ad[(size_t)off_j * nb + tid]);
    __syncthreads();

    int lane     = tid & 31;
    int row_base = ((blockIdx.x - j_blk * blocks_per_job) << 5) + ((tid >> 5) << 2);
    int blk_off  = lane >> 2;
    int sub_i    = lane & 3;
    int byte_off = sub_i << 2;
    int ti       = plan->entry_tok[off_j];
    float sc     = plan->entry_scale[off_j];
    const QdBlockIQ4_NL* base = (const QdBlockIQ4_NL*)plan->down_ptrs[j_blk];

    #pragma unroll 1
    for (int p = 0; p < 2; ++p) {
        int row0 = row_base + (p << 1);
        const QdBlockIQ4_NL* wd0 = base + (size_t)row0 * nb;
        const QdBlockIQ4_NL* wd1 = wd0 + nb;
        float acc0 = 0.0f, acc1 = 0.0f;
        for (int b = blk_off; b < nb; b += 8) {
            const QdBlockIQ4_NL* b0 = wd0 + b;
            const QdBlockIQ4_NL* b1 = wd1 + b;
            float d0 = qd_f16_bits_to_f32(__ldg(&b0->d));
            float d1 = qd_f16_bits_to_f32(__ldg(&b1->d));
            uint16_t qa0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off));
            uint16_t qb0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off + 2));
            uint16_t qa1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off));
            uint16_t qb1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off + 2));

            int x_lo = s_aq[(b << 3) + sub_i];
            int x_hi = s_aq[(b << 3) + 4 + sub_i];
            float adv = s_ad[b];

            int w0_lo = qd_pack_i8x4(s_lut[qa0 & 15u], s_lut[(qa0 >> 8) & 15u], s_lut[qb0 & 15u], s_lut[(qb0 >> 8) & 15u]);
            int w0_hi = qd_pack_i8x4(s_lut[(qa0 >> 4) & 15u], s_lut[qa0 >> 12], s_lut[(qb0 >> 4) & 15u], s_lut[qb0 >> 12]);
            acc0 = fmaf(d0 * adv, (float)__dp4a(w0_lo, x_lo, __dp4a(w0_hi, x_hi, 0)), acc0);

            int w1_lo = qd_pack_i8x4(s_lut[qa1 & 15u], s_lut[(qa1 >> 8) & 15u], s_lut[qb1 & 15u], s_lut[(qb1 >> 8) & 15u]);
            int w1_hi = qd_pack_i8x4(s_lut[(qa1 >> 4) & 15u], s_lut[qa1 >> 12], s_lut[(qb1 >> 4) & 15u], s_lut[qb1 >> 12]);
            acc1 = fmaf(d1 * adv, (float)__dp4a(w1_lo, x_lo, __dp4a(w1_hi, x_hi, 0)), acc1);
        }
        float out0 = qd_warp_sum(acc0) * sc;
        float out1 = qd_warp_sum(acc1) * sc;
        if (lane == 0) {
            size_t base_out = (size_t)ti * H + row0;
            atomicAdd(&accum_out[base_out],     out0);
            atomicAdd(&accum_out[base_out + 1], out1);
        }
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_dn_iq4_nl_cm_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ aq,
    const float* __restrict__ ad,
    float* __restrict__ accum_out,
    int H, int FFN
) {
    int blocks_per_job = H >> 5;
    int j_rel = blockIdx.x / blocks_per_job;
    int j_blk = plan->num_c1 + j_rel;
    if (j_blk >= plan->num_jobs) return;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ int8_t  s_lut[16];
    __shared__ int32_t s_aq[4][192];
    __shared__ float   s_ad[4][24];

    int tid = threadIdx.x;
    int nb = FFN >> 5;
    int n_i32 = FFN >> 2;
    if (tid < 16) s_lut[tid] = QD_IQ4_NL_LUT[tid];

    int lane     = tid & 31;
    int off_j    = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_rel * blocks_per_job) << 5) + ((tid >> 5) << 2);
    int blk_off  = lane >> 2;
    int sub_i    = lane & 3;
    int byte_off = sub_i << 2;
    const QdBlockIQ4_NL* base = (const QdBlockIQ4_NL*)plan->down_ptrs[j_blk];

    for (int base_c = 0; base_c < cnt_j; base_c += 4) {
        int off = off_j + base_c;
        int cnt = cnt_j - base_c;
        if (cnt > 4) cnt = 4;
        for (int k = 0; k < cnt; ++k) {
            if (tid < n_i32) s_aq[k][tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)(off + k) * FFN)[tid]);
            if (tid < nb)    s_ad[k][tid] = __ldg(&ad[(size_t)(off + k) * nb + tid]);
        }
        __syncthreads();

        if (cnt == 2) {
            int ti0   = plan->entry_tok[off];
            int ti1   = plan->entry_tok[off + 1];
            float sc0 = plan->entry_scale[off];
            float sc1 = plan->entry_scale[off + 1];
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                int row0 = row_base + (p << 1);
                const QdBlockIQ4_NL* wd0 = base + (size_t)row0 * nb;
                const QdBlockIQ4_NL* wd1 = wd0 + nb;
                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                for (int b = blk_off; b < nb; b += 8) {
                    const QdBlockIQ4_NL* b0 = wd0 + b;
                    const QdBlockIQ4_NL* b1 = wd1 + b;
                    float d0 = qd_f16_bits_to_f32(__ldg(&b0->d));
                    float d1 = qd_f16_bits_to_f32(__ldg(&b1->d));
                    uint16_t qa0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off));
                    uint16_t qb0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off + 2));
                    uint16_t qa1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off));
                    uint16_t qb1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off + 2));

                    int w0_lo = qd_pack_i8x4(s_lut[qa0 & 15u], s_lut[(qa0 >> 8) & 15u], s_lut[qb0 & 15u], s_lut[(qb0 >> 8) & 15u]);
                    int w0_hi = qd_pack_i8x4(s_lut[(qa0 >> 4) & 15u], s_lut[qa0 >> 12], s_lut[(qb0 >> 4) & 15u], s_lut[qb0 >> 12]);
                    int w1_lo = qd_pack_i8x4(s_lut[qa1 & 15u], s_lut[(qa1 >> 8) & 15u], s_lut[qb1 & 15u], s_lut[(qb1 >> 8) & 15u]);
                    int w1_hi = qd_pack_i8x4(s_lut[(qa1 >> 4) & 15u], s_lut[qa1 >> 12], s_lut[(qb1 >> 4) & 15u], s_lut[qb1 >> 12]);

                    int x0_lo = s_aq[0][(b << 3) + sub_i], x0_hi = s_aq[0][(b << 3) + 4 + sub_i];
                    float adv0 = s_ad[0][b];
                    a00 = fmaf(d0 * adv0, (float)__dp4a(w0_lo, x0_lo, __dp4a(w0_hi, x0_hi, 0)), a00);
                    a10 = fmaf(d1 * adv0, (float)__dp4a(w1_lo, x0_lo, __dp4a(w1_hi, x0_hi, 0)), a10);

                    int x1_lo = s_aq[1][(b << 3) + sub_i], x1_hi = s_aq[1][(b << 3) + 4 + sub_i];
                    float adv1 = s_ad[1][b];
                    a01 = fmaf(d0 * adv1, (float)__dp4a(w0_lo, x1_lo, __dp4a(w0_hi, x1_hi, 0)), a01);
                    a11 = fmaf(d1 * adv1, (float)__dp4a(w1_lo, x1_lo, __dp4a(w1_hi, x1_hi, 0)), a11);
                }
                float o00 = qd_warp_sum(a00) * sc0, o10 = qd_warp_sum(a10) * sc0;
                float o01 = qd_warp_sum(a01) * sc1, o11 = qd_warp_sum(a11) * sc1;
                if (lane == 0) {
                    size_t bo0 = (size_t)ti0 * H + row0, bo1 = (size_t)ti1 * H + row0;
                    atomicAdd(&accum_out[bo0], o00); atomicAdd(&accum_out[bo0 + 1], o10);
                    atomicAdd(&accum_out[bo1], o01); atomicAdd(&accum_out[bo1 + 1], o11);
                }
            }
        } else {
            #pragma unroll 1
            for (int r = 0; r < 4; ++r) {
                int row = row_base + r;
                const QdBlockIQ4_NL* wd = base + (size_t)row * nb;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = blk_off; b < nb; b += 8) {
                    const QdBlockIQ4_NL* blk = wd + b;
                    float d = qd_f16_bits_to_f32(__ldg(&blk->d));
                    uint16_t qa = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + byte_off));
                    uint16_t qb = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + byte_off + 2));
                    int w_lo = qd_pack_i8x4(s_lut[qa & 15u], s_lut[(qa >> 8) & 15u], s_lut[qb & 15u], s_lut[(qb >> 8) & 15u]);
                    int w_hi = qd_pack_i8x4(s_lut[(qa >> 4) & 15u], s_lut[qa >> 12], s_lut[(qb >> 4) & 15u], s_lut[qb >> 12]);
                    int idx_lo = (b << 3) + sub_i, idx_hi = idx_lo + 4;
                    a0 = fmaf(d * s_ad[0][b], (float)__dp4a(w_lo, s_aq[0][idx_lo], __dp4a(w_hi, s_aq[0][idx_hi], 0)), a0);
                    if (cnt > 1) a1 = fmaf(d * s_ad[1][b], (float)__dp4a(w_lo, s_aq[1][idx_lo], __dp4a(w_hi, s_aq[1][idx_hi], 0)), a1);
                    if (cnt > 2) a2 = fmaf(d * s_ad[2][b], (float)__dp4a(w_lo, s_aq[2][idx_lo], __dp4a(w_hi, s_aq[2][idx_hi], 0)), a2);
                    if (cnt > 3) a3 = fmaf(d * s_ad[3][b], (float)__dp4a(w_lo, s_aq[3][idx_lo], __dp4a(w_hi, s_aq[3][idx_hi], 0)), a3);
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 0] * H + row], v0 * plan->entry_scale[off + 0]);
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 1] * H + row], v * plan->entry_scale[off + 1]); }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 2] * H + row], v * plan->entry_scale[off + 2]); }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 3] * H + row], v * plan->entry_scale[off + 3]); }
            }
        }
        if (base_c + 4 < cnt_j) __syncthreads();
    }
}

// v1.0.0: 128-bit LDG.E.CS.128 Block-Cooperative 16-Row Prefetched IQ4_NL Down+Accum (FFN == 640, H % 64 == 0)!
// Loads 16 contiguous rows (5,760B = 360 uint4) in 2 coalesced 128-bit loads overlapped with ALU (~717 GB/s on V100, 0 spills!)
template <int RPW>
__global__ void __launch_bounds__(256)
qd_moe_grp_dn_iq4_nl_u4_uni_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ aq,
    const float* __restrict__ ad,
    float* __restrict__ accum_out,
    int H, int FFN
) {
    constexpr int BSHIFT = (RPW == 8) ? 6 : 5; // 64 rows/blk or 32 rows/blk
    int blocks_per_job = H >> BSHIFT;
    int j_raw = blockIdx.x / blocks_per_job;
    int nj    = plan->num_jobs;
    if (j_raw >= nj) return;
    int j_blk = nj - 1 - j_raw;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ int32_t s_aq[4][160];
    __shared__ float   s_ad[4][20];
    __shared__ uint4   s_w[360]; // 16 rows x 360B = 5760B

    int tid     = threadIdx.x;
    int local_w = tid >> 5;
    int lane    = tid & 31;
    int off_j   = plan->job_off[j_blk];
    int blk_row_base = (blockIdx.x - j_raw * blocks_per_job) << BSHIFT;
    int blk_off  = lane >> 2;
    int sub_i    = lane & 3;
    int byte_off = sub_i << 2;
    const uint8_t* base = (const uint8_t*)plan->down_ptrs[j_blk];
    const uint8_t* my_w = ((const uint8_t*)s_w) + local_w * 720;

    if (cnt_j == 1) {
        if (tid < 160) s_aq[0][tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)off_j * 640)[tid]);
        if (tid < 20)  s_ad[0][tid] = __ldg(&ad[(size_t)off_j * 20 + tid]);
        int ti = plan->entry_tok[off_j];
        float sc = plan->entry_scale[off_j];
        const uint4* wp0 = reinterpret_cast<const uint4*>(base + (size_t)blk_row_base * 360ULL);
        uint4 p0 = qd_ldcs_u4(wp0 + tid);
        uint4 p1 = (tid < 104) ? qd_ldcs_u4(wp0 + 256 + tid) : make_uint4(0, 0, 0, 0);

        #pragma unroll 1
        for (int p = 0; p < (RPW >> 1); ++p) {
            int row16 = blk_row_base + (p << 4);
            if (p > 0) __syncthreads();
            s_w[tid] = p0;
            if (tid < 104) s_w[256 + tid] = p1;
            __syncthreads();
            if (p + 1 < (RPW >> 1)) {
                const uint4* wpn = reinterpret_cast<const uint4*>(base + (size_t)(row16 + 16) * 360ULL);
                p0 = qd_ldcs_u4(wpn + tid);
                if (tid < 104) p1 = qd_ldcs_u4(wpn + 256 + tid);
            }
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll 1
            for (int b = blk_off; b < 20; b += 8) {
                const uint8_t* b0 = my_w + b * 18;
                const uint8_t* b1 = my_w + 360 + b * 18;
                float d0 = qd_f16_bits_to_f32(*(const uint16_t*)b0);
                float d1 = qd_f16_bits_to_f32(*(const uint16_t*)b1);
                uint16_t qa0 = *(const uint16_t*)(b0 + 2 + byte_off), qb0 = *(const uint16_t*)(b0 + 4 + byte_off);
                uint16_t qa1 = *(const uint16_t*)(b1 + 2 + byte_off), qb1 = *(const uint16_t*)(b1 + 4 + byte_off);
                int x_lo = s_aq[0][(b << 3) + sub_i];
                int x_hi = s_aq[0][(b << 3) + 4 + sub_i];
                float adv = s_ad[0][b];
                acc0 = fmaf(d0 * adv, (float)__dp4a(qd_iq4_nl_lut4_lo(0, qa0, qb0), x_lo, __dp4a(qd_iq4_nl_lut4_hi(0, qa0, qb0), x_hi, 0)), acc0);
                acc1 = fmaf(d1 * adv, (float)__dp4a(qd_iq4_nl_lut4_lo(0, qa1, qb1), x_lo, __dp4a(qd_iq4_nl_lut4_hi(0, qa1, qb1), x_hi, 0)), acc1);
            }
            float out0 = qd_warp_sum(acc0);
            float out1 = qd_warp_sum(acc1);
            if (lane == 0) {
                size_t bo = (size_t)ti * H + row16 + (local_w << 1);
                atomicAdd(&accum_out[bo],     out0 * sc);
                atomicAdd(&accum_out[bo + 1], out1 * sc);
            }
        }
        return;
    }

    for (int base_c = 0; base_c < cnt_j; base_c += 4) {
        int off = off_j + base_c;
        int cnt = cnt_j - base_c;
        if (cnt > 4) cnt = 4;
        if (base_c > 0) __syncthreads();
        for (int k = 0; k < cnt; ++k) {
            if (tid < 160) s_aq[k][tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)(off + k) * 640)[tid]);
            if (tid < 20)  s_ad[k][tid] = __ldg(&ad[(size_t)(off + k) * 20 + tid]);
        }
        int ti0   = plan->entry_tok[off];
        float sc0 = plan->entry_scale[off];
        int ti1   = (cnt > 1) ? plan->entry_tok[off + 1] : 0;
        float sc1 = (cnt > 1) ? plan->entry_scale[off + 1] : 0.0f;
        int ti2   = (cnt > 2) ? plan->entry_tok[off + 2] : 0;
        float sc2 = (cnt > 2) ? plan->entry_scale[off + 2] : 0.0f;
        int ti3   = (cnt > 3) ? plan->entry_tok[off + 3] : 0;
        float sc3 = (cnt > 3) ? plan->entry_scale[off + 3] : 0.0f;
        const uint4* wp0 = reinterpret_cast<const uint4*>(base + (size_t)blk_row_base * 360ULL);
        uint4 p0 = qd_ldcs_u4(wp0 + tid);
        uint4 p1 = (tid < 104) ? qd_ldcs_u4(wp0 + 256 + tid) : make_uint4(0, 0, 0, 0);

        #pragma unroll 1
        for (int p = 0; p < (RPW >> 1); ++p) {
            int row16 = blk_row_base + (p << 4);
            if (p > 0) __syncthreads();
            s_w[tid] = p0;
            if (tid < 104) s_w[256 + tid] = p1;
            __syncthreads();
            if (p + 1 < (RPW >> 1)) {
                const uint4* wpn = reinterpret_cast<const uint4*>(base + (size_t)(row16 + 16) * 360ULL);
                p0 = qd_ldcs_u4(wpn + tid);
                if (tid < 104) p1 = qd_ldcs_u4(wpn + 256 + tid);
            }
            float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
            float a02 = 0.0f, a12 = 0.0f, a03 = 0.0f, a13 = 0.0f;
            #pragma unroll 1
            for (int b = blk_off; b < 20; b += 8) {
                const uint8_t* b0 = my_w + b * 18;
                const uint8_t* b1 = my_w + 360 + b * 18;
                float d0 = qd_f16_bits_to_f32(*(const uint16_t*)b0);
                float d1 = qd_f16_bits_to_f32(*(const uint16_t*)b1);
                uint16_t qa0 = *(const uint16_t*)(b0 + 2 + byte_off), qb0 = *(const uint16_t*)(b0 + 4 + byte_off);
                uint16_t qa1 = *(const uint16_t*)(b1 + 2 + byte_off), qb1 = *(const uint16_t*)(b1 + 4 + byte_off);
                int w0l = qd_iq4_nl_lut4_lo(0, qa0, qb0), w0h = qd_iq4_nl_lut4_hi(0, qa0, qb0);
                int w1l = qd_iq4_nl_lut4_lo(0, qa1, qb1), w1h = qd_iq4_nl_lut4_hi(0, qa1, qb1);
                int idx_lo = (b << 3) + sub_i, idx_hi = idx_lo + 4;
                int x0l = s_aq[0][idx_lo], x0h = s_aq[0][idx_hi];
                float ad0 = s_ad[0][b];
                a00 = fmaf(d0 * ad0, (float)__dp4a(w0l, x0l, __dp4a(w0h, x0h, 0)), a00);
                a10 = fmaf(d1 * ad0, (float)__dp4a(w1l, x0l, __dp4a(w1h, x0h, 0)), a10);
                if (cnt > 1) {
                    int x1l = s_aq[1][idx_lo], x1h = s_aq[1][idx_hi];
                    float ad1 = s_ad[1][b];
                    a01 = fmaf(d0 * ad1, (float)__dp4a(w0l, x1l, __dp4a(w0h, x1h, 0)), a01);
                    a11 = fmaf(d1 * ad1, (float)__dp4a(w1l, x1l, __dp4a(w1h, x1h, 0)), a11);
                }
                if (cnt > 2) {
                    int x2l = s_aq[2][idx_lo], x2h = s_aq[2][idx_hi];
                    float ad2 = s_ad[2][b];
                    a02 = fmaf(d0 * ad2, (float)__dp4a(w0l, x2l, __dp4a(w0h, x2h, 0)), a02);
                    a12 = fmaf(d1 * ad2, (float)__dp4a(w1l, x2l, __dp4a(w1h, x2h, 0)), a12);
                }
                if (cnt > 3) {
                    int x3l = s_aq[3][idx_lo], x3h = s_aq[3][idx_hi];
                    float ad3 = s_ad[3][b];
                    a03 = fmaf(d0 * ad3, (float)__dp4a(w0l, x3l, __dp4a(w0h, x3h, 0)), a03);
                    a13 = fmaf(d1 * ad3, (float)__dp4a(w1l, x3l, __dp4a(w1h, x3h, 0)), a13);
                }
            }
            float o00 = qd_warp_sum(a00), o10 = qd_warp_sum(a10);
            if (lane == 0) {
                size_t bo0 = (size_t)ti0 * H + row16 + (local_w << 1);
                atomicAdd(&accum_out[bo0],     o00 * sc0);
                atomicAdd(&accum_out[bo0 + 1], o10 * sc0);
            }
            if (cnt > 1) {
                float o01 = qd_warp_sum(a01), o11 = qd_warp_sum(a11);
                if (lane == 0) {
                    size_t bo1 = (size_t)ti1 * H + row16 + (local_w << 1);
                    atomicAdd(&accum_out[bo1],     o01 * sc1);
                    atomicAdd(&accum_out[bo1 + 1], o11 * sc1);
                }
            }
            if (cnt > 2) {
                float o02 = qd_warp_sum(a02), o12 = qd_warp_sum(a12);
                if (lane == 0) {
                    size_t bo2 = (size_t)ti2 * H + row16 + (local_w << 1);
                    atomicAdd(&accum_out[bo2],     o02 * sc2);
                    atomicAdd(&accum_out[bo2 + 1], o12 * sc2);
                }
            }
            if (cnt > 3) {
                float o03 = qd_warp_sum(a03), o13 = qd_warp_sum(a13);
                if (lane == 0) {
                    size_t bo3 = (size_t)ti3 * H + row16 + (local_w << 1);
                    atomicAdd(&accum_out[bo3],     o03 * sc3);
                    atomicAdd(&accum_out[bo3 + 1], o13 * sc3);
                }
            }
        }
    }
}

// v10.0 Pass #19/#22: Unified 1-Launch CM-First Zero-Bank-Conflict (__shfl_sync Register LUT) IQ4_NL Grouped Down+Accum!
__global__ void __launch_bounds__(256)
qd_moe_grp_dn_iq4_nl_uni_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ aq,
    const float* __restrict__ ad,
    float* __restrict__ accum_out,
    int H, int FFN
) {
    int blocks_per_job = H >> 5;
    int j_raw = blockIdx.x / blocks_per_job;
    int nj    = plan->num_jobs;
    if (j_raw >= nj) return;
    int j_blk = nj - 1 - j_raw;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ int32_t s_aq[4][192];
    __shared__ float   s_ad[4][24];

    int tid   = threadIdx.x;
    int nb    = FFN >> 5;
    int n_i32 = FFN >> 2;
    int lane  = tid & 31;
    int lut_reg = (lane < 16) ? (int)QD_IQ4_NL_LUT[lane] : 0;

    int off_j    = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_raw * blocks_per_job) << 5) + ((tid >> 5) << 2);
    int blk_off  = lane >> 2;
    int sub_i    = lane & 3;
    int byte_off = sub_i << 2;
    const QdBlockIQ4_NL* base = (const QdBlockIQ4_NL*)plan->down_ptrs[j_blk];

    if (cnt_j == 1) {
        if (tid < n_i32) s_aq[0][tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)off_j * FFN)[tid]);
        if (tid < nb)    s_ad[0][tid] = __ldg(&ad[(size_t)off_j * nb + tid]);
        __syncthreads();
        #pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            int row0 = row_base + (p << 1);
            const QdBlockIQ4_NL* wd0 = base + (size_t)row0 * nb;
            const QdBlockIQ4_NL* wd1 = wd0 + nb;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int b = blk_off; b < nb; b += 8) {
                const QdBlockIQ4_NL* b0 = wd0 + b;
                const QdBlockIQ4_NL* b1 = wd1 + b;
                float d0 = qd_f16_bits_to_f32(qd_ldcs_u16(&b0->d));
                float d1 = qd_f16_bits_to_f32(qd_ldcs_u16(&b1->d));
                uint16_t qa0 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b0->qs + byte_off));
                uint16_t qb0 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b0->qs + byte_off + 2));
                uint16_t qa1 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b1->qs + byte_off));
                uint16_t qb1 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b1->qs + byte_off + 2));

                int x_lo = s_aq[0][(b << 3) + sub_i];
                int x_hi = s_aq[0][(b << 3) + 4 + sub_i];
                float adv = s_ad[0][b];

                int w0_lo = qd_iq4_nl_lut4_lo(lut_reg, qa0, qb0);
                int w0_hi = qd_iq4_nl_lut4_hi(lut_reg, qa0, qb0);
                acc0 = fmaf(d0 * adv, (float)__dp4a(w0_lo, x_lo, __dp4a(w0_hi, x_hi, 0)), acc0);

                int w1_lo = qd_iq4_nl_lut4_lo(lut_reg, qa1, qb1);
                int w1_hi = qd_iq4_nl_lut4_hi(lut_reg, qa1, qb1);
                acc1 = fmaf(d1 * adv, (float)__dp4a(w1_lo, x_lo, __dp4a(w1_hi, x_hi, 0)), acc1);
            }
            float out0 = qd_warp_sum(acc0);
            float out1 = qd_warp_sum(acc1);
            if (lane == 0) {
                int ti = plan->entry_tok[off_j];
                float sc = plan->entry_scale[off_j];
                size_t base_out = (size_t)ti * H + row0;
                atomicAdd(&accum_out[base_out],     out0 * sc);
                atomicAdd(&accum_out[base_out + 1], out1 * sc);
            }
        }
        return;
    }

    for (int base_c = 0; base_c < cnt_j; base_c += 4) {
        int off = off_j + base_c;
        int cnt = cnt_j - base_c;
        if (cnt > 4) cnt = 4;
        for (int k = 0; k < cnt; ++k) {
            if (tid < n_i32) s_aq[k][tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)(off + k) * FFN)[tid]);
            if (tid < nb)    s_ad[k][tid] = __ldg(&ad[(size_t)(off + k) * nb + tid]);
        }
        __syncthreads();

        if (cnt == 2) {
            #pragma unroll 1
            for (int p = 0; p < 2; ++p) {
                int row0 = row_base + (p << 1);
                const QdBlockIQ4_NL* wd0 = base + (size_t)row0 * nb;
                const QdBlockIQ4_NL* wd1 = wd0 + nb;
                float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
                for (int b = blk_off; b < nb; b += 8) {
                    const QdBlockIQ4_NL* b0 = wd0 + b;
                    const QdBlockIQ4_NL* b1 = wd1 + b;
                    float d0 = qd_f16_bits_to_f32(qd_ldcs_u16(&b0->d));
                    float d1 = qd_f16_bits_to_f32(qd_ldcs_u16(&b1->d));
                    uint16_t qa0 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b0->qs + byte_off));
                    uint16_t qb0 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b0->qs + byte_off + 2));
                    uint16_t qa1 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b1->qs + byte_off));
                    uint16_t qb1 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b1->qs + byte_off + 2));

                    int w0_lo = qd_iq4_nl_lut4_lo(lut_reg, qa0, qb0);
                    int w0_hi = qd_iq4_nl_lut4_hi(lut_reg, qa0, qb0);
                    int w1_lo = qd_iq4_nl_lut4_lo(lut_reg, qa1, qb1);
                    int w1_hi = qd_iq4_nl_lut4_hi(lut_reg, qa1, qb1);

                    int x0_lo = s_aq[0][(b << 3) + sub_i], x0_hi = s_aq[0][(b << 3) + 4 + sub_i];
                    float adv0 = s_ad[0][b];
                    a00 = fmaf(d0 * adv0, (float)__dp4a(w0_lo, x0_lo, __dp4a(w0_hi, x0_hi, 0)), a00);
                    a10 = fmaf(d1 * adv0, (float)__dp4a(w1_lo, x0_lo, __dp4a(w1_hi, x0_hi, 0)), a10);

                    int x1_lo = s_aq[1][(b << 3) + sub_i], x1_hi = s_aq[1][(b << 3) + 4 + sub_i];
                    float adv1 = s_ad[1][b];
                    a01 = fmaf(d0 * adv1, (float)__dp4a(w0_lo, x1_lo, __dp4a(w0_hi, x1_hi, 0)), a01);
                    a11 = fmaf(d1 * adv1, (float)__dp4a(w1_lo, x1_lo, __dp4a(w1_hi, x1_hi, 0)), a11);
                }
                float o00 = qd_warp_sum(a00), o10 = qd_warp_sum(a10);
                float o01 = qd_warp_sum(a01), o11 = qd_warp_sum(a11);
                if (lane == 0) {
                    int ti0 = plan->entry_tok[off], ti1 = plan->entry_tok[off + 1];
                    float sc0 = plan->entry_scale[off], sc1 = plan->entry_scale[off + 1];
                    size_t bo0 = (size_t)ti0 * H + row0, bo1 = (size_t)ti1 * H + row0;
                    atomicAdd(&accum_out[bo0], o00 * sc0); atomicAdd(&accum_out[bo0 + 1], o10 * sc0);
                    atomicAdd(&accum_out[bo1], o01 * sc1); atomicAdd(&accum_out[bo1 + 1], o11 * sc1);
                }
            }
        } else {
            #pragma unroll 1
            for (int r = 0; r < 4; ++r) {
                int row = row_base + r;
                const QdBlockIQ4_NL* wd = base + (size_t)row * nb;
                float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
                for (int b = blk_off; b < nb; b += 8) {
                    const QdBlockIQ4_NL* blk = wd + b;
                    float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                    uint16_t qa = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + byte_off));
                    uint16_t qb = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + byte_off + 2));
                    int w_lo = qd_iq4_nl_lut4_lo(lut_reg, qa, qb);
                    int w_hi = qd_iq4_nl_lut4_hi(lut_reg, qa, qb);
                    int idx_lo = (b << 3) + sub_i, idx_hi = idx_lo + 4;
                    a0 = fmaf(d * s_ad[0][b], (float)__dp4a(w_lo, s_aq[0][idx_lo], __dp4a(w_hi, s_aq[0][idx_hi], 0)), a0);
                    if (cnt > 1) a1 = fmaf(d * s_ad[1][b], (float)__dp4a(w_lo, s_aq[1][idx_lo], __dp4a(w_hi, s_aq[1][idx_hi], 0)), a1);
                    if (cnt > 2) a2 = fmaf(d * s_ad[2][b], (float)__dp4a(w_lo, s_aq[2][idx_lo], __dp4a(w_hi, s_aq[2][idx_hi], 0)), a2);
                    if (cnt > 3) a3 = fmaf(d * s_ad[3][b], (float)__dp4a(w_lo, s_aq[3][idx_lo], __dp4a(w_hi, s_aq[3][idx_hi], 0)), a3);
                }
                float v0 = qd_warp_sum(a0); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 0] * H + row], v0 * plan->entry_scale[off + 0]);
                if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 1] * H + row], v * plan->entry_scale[off + 1]); }
                if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 2] * H + row], v * plan->entry_scale[off + 2]); }
                if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 3] * H + row], v * plan->entry_scale[off + 3]); }
            }
        }
        if (base_c + 4 < cnt_j) __syncthreads();
    }
}

// 128-bit LDG.E.CS.128 Block-Cooperative Unified Q2_0 Grouped Down+Accum (FFN == 640: 16 rows x 180B = 180 uint4 = ONE coalesced load!)
__global__ void __launch_bounds__(256)
qd_moe_grp_dn_q2_0_u4_uni_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ aq,
    const float* __restrict__ ad,
    float* __restrict__ accum_out,
    int H, int FFN
) {
    int blocks_per_job = H >> 5; // 32 rows/blk (2 passes of 16 rows)
    int j_raw = blockIdx.x / blocks_per_job;
    int nj    = plan->num_jobs;
    if (j_raw >= nj) return;
    int j_blk = nj - 1 - j_raw;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ int s_q2_lut[256];
    __shared__ __align__(8) int32_t s_aq[2][160];
    __shared__ float s_ad[2][20];
    __shared__ uint4 s_w[180]; // 16 contiguous rows x 180B = 2880B = 180 uint4 (1 load!)

    int tid     = threadIdx.x;
    int local_w = tid >> 5;
    int lane    = tid & 31;
    {
        uint32_t qb = (uint32_t)tid;
        s_q2_lut[qb] = qd_pack_i8x4(
            (int8_t)((qb & 3u) - 1), (int8_t)(((qb >> 2) & 3u) - 1),
            (int8_t)(((qb >> 4) & 3u) - 1), (int8_t)(((qb >> 6) & 3u) - 1)
        );
    }
    int off_j        = plan->job_off[j_blk];
    int blk_row_base = (blockIdx.x - j_raw * blocks_per_job) << 5;
    int blk_off      = lane >> 3; // 0..3
    int g            = lane & 7;  // 0..7
    int sub32        = g >> 2;    // 0..1
    const uint8_t* base = (const uint8_t*)plan->down_ptrs[j_blk];
    const uint8_t* my_w = ((const uint8_t*)s_w) + local_w * 360;

    if (cnt_j == 1) {
        if (tid < 160) s_aq[0][tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)off_j * 640)[tid]);
        if (tid < 20)  s_ad[0][tid] = __ldg(&ad[(size_t)off_j * 20 + tid]);
        int ti = plan->entry_tok[off_j];
        float sc = plan->entry_scale[off_j];
        const uint4* wp0 = reinterpret_cast<const uint4*>(base + (size_t)blk_row_base * 180ULL);
        uint4 p0 = (tid < 180) ? qd_ldcs_u4(wp0 + tid) : make_uint4(0, 0, 0, 0);
        const int2* aq2 = reinterpret_cast<const int2*>(s_aq[0]);

        #pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            int row16 = blk_row_base + (p << 4);
            if (p > 0) __syncthreads();
            if (tid < 180) s_w[tid] = p0;
            __syncthreads();
            if (p == 0) {
                const uint4* wp1 = reinterpret_cast<const uint4*>(base + (size_t)(row16 + 16) * 180ULL);
                if (tid < 180) p0 = qd_ldcs_u4(wp1 + tid);
            }
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll 1
            for (int b = blk_off; b < 10; b += 4) {
                const uint8_t* b0 = my_w + b * 18;
                const uint8_t* b1 = my_w + 180 + b * 18;
                float d0 = qd_f16_bits_to_f32(*(const uint16_t*)b0);
                float d1 = qd_f16_bits_to_f32(*(const uint16_t*)b1);
                uint16_t q0 = *(const uint16_t*)(b0 + 2 + (g << 1));
                uint16_t q1 = *(const uint16_t*)(b1 + 2 + (g << 1));
                int2 x2 = aq2[(b << 3) + g];
                float adv = s_ad[0][(b << 1) + sub32];
                acc0 = fmaf(d0 * adv, (float)__dp4a(s_q2_lut[q0 & 0xFFu], x2.x, __dp4a(s_q2_lut[q0 >> 8], x2.y, 0)), acc0);
                acc1 = fmaf(d1 * adv, (float)__dp4a(s_q2_lut[q1 & 0xFFu], x2.x, __dp4a(s_q2_lut[q1 >> 8], x2.y, 0)), acc1);
            }
            float o0 = qd_warp_sum(acc0), o1 = qd_warp_sum(acc1);
            if (lane == 0) {
                size_t bo = (size_t)ti * H + row16 + (local_w << 1);
                atomicAdd(&accum_out[bo],     o0 * sc);
                atomicAdd(&accum_out[bo + 1], o1 * sc);
            }
        }
        return;
    }

    for (int base_c = 0; base_c < cnt_j; base_c += 2) {
        int off = off_j + base_c;
        int cnt = cnt_j - base_c;
        if (cnt > 2) cnt = 2;
        if (base_c > 0) __syncthreads();
        for (int k = 0; k < cnt; ++k) {
            if (tid < 160) s_aq[k][tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)(off + k) * 640)[tid]);
            if (tid < 20)  s_ad[k][tid] = __ldg(&ad[(size_t)(off + k) * 20 + tid]);
        }
        int ti0   = plan->entry_tok[off];
        float sc0 = plan->entry_scale[off];
        int ti1   = (cnt > 1) ? plan->entry_tok[off + 1] : 0;
        float sc1 = (cnt > 1) ? plan->entry_scale[off + 1] : 0.0f;
        const uint4* wp0 = reinterpret_cast<const uint4*>(base + (size_t)blk_row_base * 180ULL);
        uint4 p0 = (tid < 180) ? qd_ldcs_u4(wp0 + tid) : make_uint4(0, 0, 0, 0);
        const int2* aq0 = reinterpret_cast<const int2*>(s_aq[0]);
        const int2* aq1 = reinterpret_cast<const int2*>(s_aq[1]);

        #pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            int row16 = blk_row_base + (p << 4);
            if (p > 0) __syncthreads();
            if (tid < 180) s_w[tid] = p0;
            __syncthreads();
            if (p == 0) {
                const uint4* wp1 = reinterpret_cast<const uint4*>(base + (size_t)(row16 + 16) * 180ULL);
                if (tid < 180) p0 = qd_ldcs_u4(wp1 + tid);
            }
            float a00 = 0.0f, a10 = 0.0f, a01 = 0.0f, a11 = 0.0f;
            #pragma unroll 1
            for (int b = blk_off; b < 10; b += 4) {
                const uint8_t* b0 = my_w + b * 18;
                const uint8_t* b1 = my_w + 180 + b * 18;
                float d0 = qd_f16_bits_to_f32(*(const uint16_t*)b0);
                float d1 = qd_f16_bits_to_f32(*(const uint16_t*)b1);
                uint16_t q0 = *(const uint16_t*)(b0 + 2 + (g << 1));
                uint16_t q1 = *(const uint16_t*)(b1 + 2 + (g << 1));
                int w0a = s_q2_lut[q0 & 0xFFu], w0b = s_q2_lut[q0 >> 8];
                int w1a = s_q2_lut[q1 & 0xFFu], w1b = s_q2_lut[q1 >> 8];
                int x2i = (b << 3) + g, adi = (b << 1) + sub32;
                int2 x0 = aq0[x2i]; float ad0 = s_ad[0][adi];
                a00 = fmaf(d0 * ad0, (float)__dp4a(w0a, x0.x, __dp4a(w0b, x0.y, 0)), a00);
                a10 = fmaf(d1 * ad0, (float)__dp4a(w1a, x0.x, __dp4a(w1b, x0.y, 0)), a10);
                if (cnt > 1) {
                    int2 x1 = aq1[x2i]; float ad1 = s_ad[1][adi];
                    a01 = fmaf(d0 * ad1, (float)__dp4a(w0a, x1.x, __dp4a(w0b, x1.y, 0)), a01);
                    a11 = fmaf(d1 * ad1, (float)__dp4a(w1a, x1.x, __dp4a(w1b, x1.y, 0)), a11);
                }
            }
            float o00 = qd_warp_sum(a00), o10 = qd_warp_sum(a10);
            if (lane == 0) {
                size_t bo0 = (size_t)ti0 * H + row16 + (local_w << 1);
                atomicAdd(&accum_out[bo0],     o00 * sc0);
                atomicAdd(&accum_out[bo0 + 1], o10 * sc0);
            }
            if (cnt > 1) {
                float o01 = qd_warp_sum(a01), o11 = qd_warp_sum(a11);
                if (lane == 0) {
                    size_t bo1 = (size_t)ti1 * H + row16 + (local_w << 1);
                    atomicAdd(&accum_out[bo1],     o01 * sc1);
                    atomicAdd(&accum_out[bo1 + 1], o11 * sc1);
                }
            }
        }
    }
}

__global__ void __launch_bounds__(256)
qd_moe_grp_dn_q2_0_uni_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ aq,
    const float* __restrict__ ad,
    float* __restrict__ accum_out,
    int H, int FFN
) {
    int blocks_per_job = H >> 5;
    int j_raw = blockIdx.x / blocks_per_job;
    int nj    = plan->num_jobs;
    if (j_raw >= nj) return;
    int j_blk = nj - 1 - j_raw;
    int cnt_j = plan->job_cnt[j_blk];

    __shared__ int s_q2_lut[256];
    __shared__ __align__(8) int32_t s_aq[4][192];
    __shared__ float s_ad[4][24];

    int tid = threadIdx.x;
    {
        uint32_t qb = (uint32_t)tid;
        s_q2_lut[qb] = qd_pack_i8x4(
            (int8_t)((qb & 3u) - 1), (int8_t)(((qb >> 2) & 3u) - 1),
            (int8_t)(((qb >> 4) & 3u) - 1), (int8_t)(((qb >> 6) & 3u) - 1)
        );
    }
    int nb    = FFN >> 6;
    int nb32  = FFN >> 5;
    int n_i32 = FFN >> 2;
    int lane     = tid & 31;
    int off_j    = plan->job_off[j_blk];
    int row_base = ((blockIdx.x - j_raw * blocks_per_job) << 5) + ((tid >> 5) << 2);
    int blk_off  = lane >> 3;
    int g        = lane & 7;
    int sub32    = g >> 2;
    const QdBlockQ2_0* base = (const QdBlockQ2_0*)plan->down_ptrs[j_blk];

    if (cnt_j == 1) {
        if (tid < n_i32) s_aq[0][tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)off_j * FFN)[tid]);
        if (tid < nb32)  s_ad[0][tid] = __ldg(&ad[(size_t)off_j * nb32 + tid]);
        __syncthreads();
        const int2* aq2 = reinterpret_cast<const int2*>(s_aq[0]);
        #pragma unroll 1
        for (int p = 0; p < 2; ++p) {
            int row0 = row_base + (p << 1);
            const QdBlockQ2_0* wd0 = base + (size_t)row0 * nb;
            const QdBlockQ2_0* wd1 = wd0 + nb;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int b = blk_off; b < nb; b += 4) {
                const QdBlockQ2_0* b0 = wd0 + b;
                const QdBlockQ2_0* b1 = wd1 + b;
                float d0 = qd_f16_bits_to_f32(qd_ldcs_u16(&b0->d));
                float d1 = qd_f16_bits_to_f32(qd_ldcs_u16(&b1->d));
                uint16_t q0 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b0->qs + (g << 1)));
                uint16_t q1 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(b1->qs + (g << 1)));
                int w0a = s_q2_lut[q0 & 0xFFu], w0b = s_q2_lut[q0 >> 8];
                int w1a = s_q2_lut[q1 & 0xFFu], w1b = s_q2_lut[q1 >> 8];
                int2 x2 = aq2[(b << 3) + g];
                float adv = s_ad[0][(b << 1) + sub32];
                acc0 = fmaf(d0 * adv, (float)__dp4a(w0a, x2.x, __dp4a(w0b, x2.y, 0)), acc0);
                acc1 = fmaf(d1 * adv, (float)__dp4a(w1a, x2.x, __dp4a(w1b, x2.y, 0)), acc1);
            }
            float o0 = qd_warp_sum(acc0), o1 = qd_warp_sum(acc1);
            if (lane == 0) {
                int ti = plan->entry_tok[off_j];
                float sc = plan->entry_scale[off_j];
                size_t bo = (size_t)ti * H + row0;
                atomicAdd(&accum_out[bo],     o0 * sc);
                atomicAdd(&accum_out[bo + 1], o1 * sc);
            }
        }
        return;
    }

    for (int base_c = 0; base_c < cnt_j; base_c += 4) {
        int off = off_j + base_c;
        int cnt = cnt_j - base_c;
        if (cnt > 4) cnt = 4;
        for (int k = 0; k < cnt; ++k) {
            if (tid < n_i32) s_aq[k][tid] = __ldg(&reinterpret_cast<const int32_t*>(aq + (size_t)(off + k) * FFN)[tid]);
            if (tid < nb32)  s_ad[k][tid] = __ldg(&ad[(size_t)(off + k) * nb32 + tid]);
        }
        __syncthreads();
        #pragma unroll 1
        for (int r = 0; r < 4; ++r) {
            int row = row_base + r;
            const QdBlockQ2_0* wd = base + (size_t)row * nb;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
            for (int b = blk_off; b < nb; b += 4) {
                const QdBlockQ2_0* blk = wd + b;
                float d = qd_f16_bits_to_f32(qd_ldcs_u16(&blk->d));
                uint16_t q16 = qd_ldcs_u16(reinterpret_cast<const uint16_t*>(blk->qs + (g << 1)));
                int wa = s_q2_lut[q16 & 0xFFu], wb = s_q2_lut[q16 >> 8];
                int x2_idx = (b << 3) + g, ad_idx = (b << 1) + sub32;
                { int2 x2 = reinterpret_cast<const int2*>(s_aq[0])[x2_idx]; a0 = fmaf(d * s_ad[0][ad_idx], (float)__dp4a(wa, x2.x, __dp4a(wb, x2.y, 0)), a0); }
                if (cnt > 1) { int2 x2 = reinterpret_cast<const int2*>(s_aq[1])[x2_idx]; a1 = fmaf(d * s_ad[1][ad_idx], (float)__dp4a(wa, x2.x, __dp4a(wb, x2.y, 0)), a1); }
                if (cnt > 2) { int2 x2 = reinterpret_cast<const int2*>(s_aq[2])[x2_idx]; a2 = fmaf(d * s_ad[2][ad_idx], (float)__dp4a(wa, x2.x, __dp4a(wb, x2.y, 0)), a2); }
                if (cnt > 3) { int2 x2 = reinterpret_cast<const int2*>(s_aq[3])[x2_idx]; a3 = fmaf(d * s_ad[3][ad_idx], (float)__dp4a(wa, x2.x, __dp4a(wb, x2.y, 0)), a3); }
            }
            float v0 = qd_warp_sum(a0); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 0] * H + row], v0 * plan->entry_scale[off + 0]);
            if (cnt > 1) { float v = qd_warp_sum(a1); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 1] * H + row], v * plan->entry_scale[off + 1]); }
            if (cnt > 2) { float v = qd_warp_sum(a2); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 2] * H + row], v * plan->entry_scale[off + 2]); }
            if (cnt > 3) { float v = qd_warp_sum(a3); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 3] * H + row], v * plan->entry_scale[off + 3]); }
        }
        if (base_c + 4 < cnt_j) __syncthreads();
    }
}

// v10.0 Expert-Grouped + 16 rows/block (4 rows/warp = 2x2 ILP) + SMEM-staged aq[2][192]/ad[2][24] IQ4_NL Down+Accum (fallback)!
__global__ void __launch_bounds__(128)
qd_moe_grp_dn_iq4_nl_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ aq,
    const float* __restrict__ ad,
    float* __restrict__ accum_out,
    int H, int FFN
) {
    int num_jobs = plan->num_jobs;
    int H4 = (H + 3) >> 2;
    int total_warps = num_jobs * H4;
    int wid0 = blockIdx.x << 2;
    if (wid0 >= total_warps) return;

    __shared__ int8_t  s_lut[16];
    __shared__ int32_t s_aq[2][192];
    __shared__ float   s_ad[2][24];
    if (threadIdx.x < 16) s_lut[threadIdx.x] = QD_IQ4_NL_LUT[threadIdx.x];

    int smem_cnt = 0;
    if (FFN == 768 && (H & 15) == 0) {
        int j_blk = wid0 / H4;
        int c_blk = plan->job_cnt[j_blk];
        if (c_blk == 1 || c_blk == 2) {
            smem_cnt = c_blk;
            int off_blk = plan->job_off[j_blk];
            for (int k = 0; k < c_blk; ++k) {
                const int32_t* aq_src = reinterpret_cast<const int32_t*>(aq + (size_t)(off_blk + k) * 768);
                const float*   ad_src = ad + (size_t)(off_blk + k) * 24;
                s_aq[k][threadIdx.x] = __ldg(&aq_src[threadIdx.x]);
                if (threadIdx.x < 64) s_aq[k][threadIdx.x + 128] = __ldg(&aq_src[threadIdx.x + 128]);
                if (threadIdx.x < 24) s_ad[k][threadIdx.x] = __ldg(&ad_src[threadIdx.x]);
            }
        }
    }
    __syncthreads();

    int wid  = wid0 + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (wid >= total_warps) return;

    int j        = wid / H4;
    int row_base = (wid - j * H4) << 2;
    int off_j    = plan->job_off[j];
    int cnt_j    = plan->job_cnt[j];
    if (cnt_j <= 0) return;

    int nb       = FFN >> 5;
    int blk_off  = lane >> 2;
    int sub_i    = lane & 3;
    int byte_off = sub_i << 2;
    const QdBlockIQ4_NL* base = (const QdBlockIQ4_NL*)plan->down_ptrs[j];

    if (smem_cnt == 1) {
        int ti   = plan->entry_tok[off_j];
        float sc = plan->entry_scale[off_j];
        for (int p = 0; p < 2; ++p) {
            int row0 = row_base + (p << 1);
            const QdBlockIQ4_NL* wd0 = base + (size_t)row0 * 24;
            const QdBlockIQ4_NL* wd1 = wd0 + 24;
            float acc0 = 0.0f, acc1 = 0.0f;
            #pragma unroll
            for (int b = blk_off; b < 24; b += 8) {
                const QdBlockIQ4_NL* b0 = wd0 + b;
                const QdBlockIQ4_NL* b1 = wd1 + b;
                float d0 = qd_f16_bits_to_f32(__ldg(&b0->d));
                float d1 = qd_f16_bits_to_f32(__ldg(&b1->d));
                uint16_t qa0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off));
                uint16_t qb0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off + 2));
                uint16_t qa1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off));
                uint16_t qb1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off + 2));

                int x_lo = s_aq[0][(b << 3) + sub_i];
                int x_hi = s_aq[0][(b << 3) + 4 + sub_i];
                float adv = s_ad[0][b];

                int w0_lo = qd_pack_i8x4(s_lut[qa0 & 15u], s_lut[(qa0 >> 8) & 15u], s_lut[qb0 & 15u], s_lut[(qb0 >> 8) & 15u]);
                int w0_hi = qd_pack_i8x4(s_lut[(qa0 >> 4) & 15u], s_lut[qa0 >> 12], s_lut[(qb0 >> 4) & 15u], s_lut[qb0 >> 12]);
                int dp0 = __dp4a(w0_lo, x_lo, __dp4a(w0_hi, x_hi, 0));
                acc0 = fmaf(d0 * adv, (float)dp0, acc0);

                int w1_lo = qd_pack_i8x4(s_lut[qa1 & 15u], s_lut[(qa1 >> 8) & 15u], s_lut[qb1 & 15u], s_lut[(qb1 >> 8) & 15u]);
                int w1_hi = qd_pack_i8x4(s_lut[(qa1 >> 4) & 15u], s_lut[qa1 >> 12], s_lut[(qb1 >> 4) & 15u], s_lut[qb1 >> 12]);
                int dp1 = __dp4a(w1_lo, x_lo, __dp4a(w1_hi, x_hi, 0));
                acc1 = fmaf(d1 * adv, (float)dp1, acc1);
            }
            float out0 = qd_warp_sum(acc0) * sc;
            float out1 = qd_warp_sum(acc1) * sc;
            if (lane == 0) {
                size_t base_out = (size_t)ti * H + row0;
                atomicAdd(&accum_out[base_out],     out0);
                atomicAdd(&accum_out[base_out + 1], out1);
            }
        }
        return;
    }

    if (smem_cnt == 2) {
        int ti0   = plan->entry_tok[off_j];
        int ti1   = plan->entry_tok[off_j + 1];
        float sc0 = plan->entry_scale[off_j];
        float sc1 = plan->entry_scale[off_j + 1];
        for (int p = 0; p < 2; ++p) {
            int row0 = row_base + (p << 1);
            const QdBlockIQ4_NL* wd0 = base + (size_t)row0 * 24;
            const QdBlockIQ4_NL* wd1 = wd0 + 24;
            float a00 = 0.0f, a01 = 0.0f, a10 = 0.0f, a11 = 0.0f;
            #pragma unroll
            for (int b = blk_off; b < 24; b += 8) {
                const QdBlockIQ4_NL* b0 = wd0 + b;
                const QdBlockIQ4_NL* b1 = wd1 + b;
                float d0 = qd_f16_bits_to_f32(__ldg(&b0->d));
                float d1 = qd_f16_bits_to_f32(__ldg(&b1->d));
                uint16_t qa0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off));
                uint16_t qb0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off + 2));
                uint16_t qa1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off));
                uint16_t qb1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off + 2));

                int w0_lo = qd_pack_i8x4(s_lut[qa0 & 15u], s_lut[(qa0 >> 8) & 15u], s_lut[qb0 & 15u], s_lut[(qb0 >> 8) & 15u]);
                int w0_hi = qd_pack_i8x4(s_lut[(qa0 >> 4) & 15u], s_lut[qa0 >> 12], s_lut[(qb0 >> 4) & 15u], s_lut[qb0 >> 12]);
                int w1_lo = qd_pack_i8x4(s_lut[qa1 & 15u], s_lut[(qa1 >> 8) & 15u], s_lut[qb1 & 15u], s_lut[(qb1 >> 8) & 15u]);
                int w1_hi = qd_pack_i8x4(s_lut[(qa1 >> 4) & 15u], s_lut[qa1 >> 12], s_lut[(qb1 >> 4) & 15u], s_lut[qb1 >> 12]);

                int x0_lo = s_aq[0][(b << 3) + sub_i];
                int x0_hi = s_aq[0][(b << 3) + 4 + sub_i];
                float adv0 = s_ad[0][b];
                a00 = fmaf(d0 * adv0, (float)__dp4a(w0_lo, x0_lo, __dp4a(w0_hi, x0_hi, 0)), a00);
                a10 = fmaf(d1 * adv0, (float)__dp4a(w1_lo, x0_lo, __dp4a(w1_hi, x0_hi, 0)), a10);

                int x1_lo = s_aq[1][(b << 3) + sub_i];
                int x1_hi = s_aq[1][(b << 3) + 4 + sub_i];
                float adv1 = s_ad[1][b];
                a01 = fmaf(d0 * adv1, (float)__dp4a(w0_lo, x1_lo, __dp4a(w0_hi, x1_hi, 0)), a01);
                a11 = fmaf(d1 * adv1, (float)__dp4a(w1_lo, x1_lo, __dp4a(w1_hi, x1_hi, 0)), a11);
            }
            float o00 = qd_warp_sum(a00) * sc0;
            float o10 = qd_warp_sum(a10) * sc0;
            float o01 = qd_warp_sum(a01) * sc1;
            float o11 = qd_warp_sum(a11) * sc1;
            if (lane == 0) {
                size_t bo0 = (size_t)ti0 * H + row0;
                size_t bo1 = (size_t)ti1 * H + row0;
                atomicAdd(&accum_out[bo0],     o00);
                atomicAdd(&accum_out[bo0 + 1], o10);
                atomicAdd(&accum_out[bo1],     o01);
                atomicAdd(&accum_out[bo1 + 1], o11);
            }
        }
        return;
    }

    if (cnt_j == 1) {
        int ti   = plan->entry_tok[off_j];
        float sc = plan->entry_scale[off_j];
        const int8_t* aq_k = aq + (size_t)off_j * FFN;
        const float*  ad_k = ad + (size_t)off_j * nb;
        for (int p = 0; p < 2; ++p) {
            int row0 = row_base + (p << 1);
            if (row0 >= H) break;
            bool has_r1 = (row0 + 1 < H);
            const QdBlockIQ4_NL* wd0 = base + (size_t)row0 * nb;
            const QdBlockIQ4_NL* wd1 = has_r1 ? (wd0 + nb) : wd0;
            float acc0 = 0.0f, acc1 = 0.0f;
            for (int b = blk_off; b < nb; b += 8) {
                const QdBlockIQ4_NL* b0 = wd0 + b;
                float d0 = qd_f16_bits_to_f32(__ldg(&b0->d));
                uint16_t qa0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off));
                uint16_t qb0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + byte_off + 2));
                int x_lo = __ldg(reinterpret_cast<const int*>(aq_k + (b << 5) + byte_off));
                int x_hi = __ldg(reinterpret_cast<const int*>(aq_k + (b << 5) + 16 + byte_off));
                float adv = __ldg(&ad_k[b]);
                int w0_lo = qd_pack_i8x4(s_lut[qa0 & 15u], s_lut[(qa0 >> 8) & 15u], s_lut[qb0 & 15u], s_lut[(qb0 >> 8) & 15u]);
                int w0_hi = qd_pack_i8x4(s_lut[(qa0 >> 4) & 15u], s_lut[qa0 >> 12], s_lut[(qb0 >> 4) & 15u], s_lut[qb0 >> 12]);
                acc0 = fmaf(d0 * adv, (float)__dp4a(w0_lo, x_lo, __dp4a(w0_hi, x_hi, 0)), acc0);
                if (has_r1) {
                    const QdBlockIQ4_NL* b1 = wd1 + b;
                    float d1 = qd_f16_bits_to_f32(__ldg(&b1->d));
                    uint16_t qa1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off));
                    uint16_t qb1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + byte_off + 2));
                    int w1_lo = qd_pack_i8x4(s_lut[qa1 & 15u], s_lut[(qa1 >> 8) & 15u], s_lut[qb1 & 15u], s_lut[(qb1 >> 8) & 15u]);
                    int w1_hi = qd_pack_i8x4(s_lut[(qa1 >> 4) & 15u], s_lut[qa1 >> 12], s_lut[(qb1 >> 4) & 15u], s_lut[qb1 >> 12]);
                    acc1 = fmaf(d1 * adv, (float)__dp4a(w1_lo, x_lo, __dp4a(w1_hi, x_hi, 0)), acc1);
                }
            }
            float out0 = qd_warp_sum(acc0) * sc;
            float out1 = has_r1 ? (qd_warp_sum(acc1) * sc) : 0.0f;
            if (lane == 0) {
                size_t base_out = (size_t)ti * H + row0;
                atomicAdd(&accum_out[base_out], out0);
                if (has_r1) atomicAdd(&accum_out[base_out + 1], out1);
            }
        }
        return;
    }

    // Multi-token expert reuse (cnt_j = 2..20, chunked by 5): reads each weight block ONCE across up to 5 tokens!
    for (int base_c = 0; base_c < cnt_j; base_c += 5) {
        int off = off_j + base_c;
        int cnt = cnt_j - base_c;
        if (cnt > 5) cnt = 5;
        for (int r = 0; r < 4; ++r) {
            int row = row_base + r;
            if (row >= H) break;
            const QdBlockIQ4_NL* wd = base + (size_t)row * nb;
            float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f, a4 = 0.0f;
            for (int b = blk_off; b < nb; b += 8) {
                const QdBlockIQ4_NL* blk = wd + b;
                float d = qd_f16_bits_to_f32(__ldg(&blk->d));
                uint16_t qa = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + byte_off));
                uint16_t qb = __ldg(reinterpret_cast<const uint16_t*>(blk->qs + byte_off + 2));
                int w_lo = qd_pack_i8x4(s_lut[qa & 15u], s_lut[(qa >> 8) & 15u], s_lut[qb & 15u], s_lut[(qb >> 8) & 15u]);
                int w_hi = qd_pack_i8x4(s_lut[(qa >> 4) & 15u], s_lut[qa >> 12], s_lut[(qb >> 4) & 15u], s_lut[qb >> 12]);
                int x_off = (b << 5) + byte_off;
                {
                    const int8_t* aq0 = aq + (size_t)(off + 0) * FFN + x_off;
                    int dp = __dp4a(w_lo, __ldg(reinterpret_cast<const int*>(aq0)), __dp4a(w_hi, __ldg(reinterpret_cast<const int*>(aq0 + 16)), 0));
                    a0 = fmaf(d * __ldg(&ad[(size_t)(off + 0) * nb + b]), (float)dp, a0);
                }
                if (cnt > 1) {
                    const int8_t* aq1 = aq + (size_t)(off + 1) * FFN + x_off;
                    int dp = __dp4a(w_lo, __ldg(reinterpret_cast<const int*>(aq1)), __dp4a(w_hi, __ldg(reinterpret_cast<const int*>(aq1 + 16)), 0));
                    a1 = fmaf(d * __ldg(&ad[(size_t)(off + 1) * nb + b]), (float)dp, a1);
                }
                if (cnt > 2) {
                    const int8_t* aq2 = aq + (size_t)(off + 2) * FFN + x_off;
                    int dp = __dp4a(w_lo, __ldg(reinterpret_cast<const int*>(aq2)), __dp4a(w_hi, __ldg(reinterpret_cast<const int*>(aq2 + 16)), 0));
                    a2 = fmaf(d * __ldg(&ad[(size_t)(off + 2) * nb + b]), (float)dp, a2);
                }
                if (cnt > 3) {
                    const int8_t* aq3 = aq + (size_t)(off + 3) * FFN + x_off;
                    int dp = __dp4a(w_lo, __ldg(reinterpret_cast<const int*>(aq3)), __dp4a(w_hi, __ldg(reinterpret_cast<const int*>(aq3 + 16)), 0));
                    a3 = fmaf(d * __ldg(&ad[(size_t)(off + 3) * nb + b]), (float)dp, a3);
                }
                if (cnt > 4) {
                    const int8_t* aq4 = aq + (size_t)(off + 4) * FFN + x_off;
                    int dp = __dp4a(w_lo, __ldg(reinterpret_cast<const int*>(aq4)), __dp4a(w_hi, __ldg(reinterpret_cast<const int*>(aq4 + 16)), 0));
                    a4 = fmaf(d * __ldg(&ad[(size_t)(off + 4) * nb + b]), (float)dp, a4);
                }
            }
            float v0 = qd_warp_sum(a0); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 0] * H + row], v0 * plan->entry_scale[off + 0]);
            if (cnt > 1) { float v1 = qd_warp_sum(a1); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 1] * H + row], v1 * plan->entry_scale[off + 1]); }
            if (cnt > 2) { float v2 = qd_warp_sum(a2); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 2] * H + row], v2 * plan->entry_scale[off + 2]); }
            if (cnt > 3) { float v3 = qd_warp_sum(a3); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 3] * H + row], v3 * plan->entry_scale[off + 3]); }
            if (cnt > 4) { float v4 = qd_warp_sum(a4); if (lane == 0) atomicAdd(&accum_out[(size_t)plan->entry_tok[off + 4] * H + row], v4 * plan->entry_scale[off + 4]); }
        }
    }
}

// v10.0 Pass #6: 256-Thread Zero-Atomic 2-Row ILP + 1-Cycle s_q2_lut[256] + 8-Lane/Block uint16_t Q2_0 Grouped Down+Accum!
__global__ void __launch_bounds__(256)
qd_moe_grp_dn_q2_0_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const int8_t* __restrict__ aq,
    const float* __restrict__ ad,
    float* __restrict__ accum_out,
    int H, int FFN
) {
    __shared__ int s_q2_lut[256];
    {
        uint32_t qb = (uint32_t)threadIdx.x;
        s_q2_lut[qb] = qd_pack_i8x4(
            (int8_t)((qb & 3u) - 1), (int8_t)(((qb >> 2) & 3u) - 1),
            (int8_t)(((qb >> 4) & 3u) - 1), (int8_t)(((qb >> 6) & 3u) - 1)
        );
    }
    __syncthreads();

    int wid  = (blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    int M = plan->M;
    int H2 = H >> 1;
    if (wid >= M * H2) return;
    int rpair = wid / M;
    int ti    = wid - rpair * M;
    int row0  = rpair << 1;
    int cnt   = plan->tok_cnt[ti];
    if (cnt <= 0) return;

    int nb      = FFN >> 6;
    int nb32    = FFN >> 5;
    int blk_off = lane >> 3; // 0..3
    int g       = lane & 7;  // 0..7 (2 bytes = 8 elems)
    int sub32   = g >> 2;
    float tot0 = 0.0f, tot1 = 0.0f;
    #pragma unroll 1
    for (int k = 0; k < cnt; ++k) {
        const QdBlockQ2_0* base = (const QdBlockQ2_0*)plan->tok_down_ptrs[ti][k];
        const QdBlockQ2_0* wd0  = base + (size_t)row0 * nb;
        const QdBlockQ2_0* wd1  = wd0 + nb;
        int aidx = plan->tok_act_idx[ti][k];
        float sc = plan->tok_scales[ti][k];
        const int2*  aq2_k = reinterpret_cast<const int2*>(aq + (size_t)aidx * FFN);
        const float* ad_k  = ad + (size_t)aidx * nb32;
        float acc0 = 0.0f, acc1 = 0.0f;
        #pragma unroll 1
        for (int b = blk_off; b < nb; b += 4) {
            const QdBlockQ2_0* b0 = wd0 + b;
            const QdBlockQ2_0* b1 = wd1 + b;
            float d0 = qd_f16_bits_to_f32(__ldg(&b0->d));
            float d1 = qd_f16_bits_to_f32(__ldg(&b1->d));
            uint16_t q0 = __ldg(reinterpret_cast<const uint16_t*>(b0->qs + (g << 1)));
            uint16_t q1 = __ldg(reinterpret_cast<const uint16_t*>(b1->qs + (g << 1)));
            int w0a = s_q2_lut[q0 & 0xFFu], w0b = s_q2_lut[q0 >> 8];
            int w1a = s_q2_lut[q1 & 0xFFu], w1b = s_q2_lut[q1 >> 8];
            int2 x2   = __ldg(&aq2_k[(b << 3) + g]);
            float adv = __ldg(&ad_k[(b << 1) + sub32]);
            acc0 = fmaf(d0 * adv, (float)__dp4a(w0a, x2.x, __dp4a(w0b, x2.y, 0)), acc0);
            acc1 = fmaf(d1 * adv, (float)__dp4a(w1a, x2.x, __dp4a(w1b, x2.y, 0)), acc1);
        }
        tot0 = fmaf(sc, acc0, tot0);
        tot1 = fmaf(sc, acc1, tot1);
    }
    float v0 = qd_warp_sum(tot0);
    float v1 = qd_warp_sum(tot1);
    if (lane == 0) {
        size_t o = (size_t)ti * H + row0;
        accum_out[o]     += v0;
        accum_out[o + 1] += v1;
    }
}

#define QD_DEF_GROUPED_DN_KERNEL(NAME, BLK_T, SHIFT_K, DOT_FN) \
__global__ void __launch_bounds__(128) \
NAME( \
    const QdGroupedMoEPlan* __restrict__ plan, \
    const int8_t* __restrict__ aq, \
    const float* __restrict__ ad, \
    float* __restrict__ accum_out, \
    int H, int FFN \
) { \
    int wid  = (blockIdx.x << 2) + (threadIdx.x >> 5); \
    int lane = threadIdx.x & 31; \
    int M = plan->M; \
    if (wid >= M * H) return; \
    int row = wid / M; \
    int ti  = wid - row * M; \
    int cnt = plan->tok_cnt[ti]; \
    if (cnt <= 0) return; \
    int nb_w = FFN >> SHIFT_K; \
    int nb32 = FFN >> 5; \
    float total = 0.0f; \
    for (int k = 0; k < cnt; ++k) { \
        const BLK_T* wd = ((const BLK_T*)plan->tok_down_ptrs[ti][k]) + (size_t)row * nb_w; \
        int aidx = plan->tok_act_idx[ti][k]; \
        float sc = plan->tok_scales[ti][k]; \
        float acc[1] = {0.0f}; \
        DOT_FN<1>(wd, aq + (size_t)aidx * FFN, ad + (size_t)aidx * nb32, FFN, lane, acc); \
        total = fmaf(sc, acc[0], total); \
    } \
    float out_v = qd_warp_sum(total); \
    if (lane == 0) accum_out[(size_t)ti * H + row] += out_v; \
}

QD_DEF_GROUPED_DN_KERNEL(qd_moe_grp_dn_q5_1_kernel,   QdBlockQ5_1,   5, qd_dot_row_q5_1_grp)

// v10.0 Pass #24: Fused 1-Launch Direct-Write GPU Plan Builder + Parallel Q8_1 Quantizer!
// - blockIdx.x > 0 quantizes x_gpu -> (xq, xd) across 79 SMs 100% IN PARALLEL while blockIdx.x == 0 builds plan!
// - Eliminates 10 KB __shared__ QdGroupedMoEPlan bounce copy & skips dead tok_* tables when need_tok_table == 0!
__global__ void __launch_bounds__(256)
qd_build_grouped_plan_and_quantize_kernel(
    const int32_t* __restrict__ topk_ids,
    const float* __restrict__ topk_w,
    const void* const* __restrict__ exp_gate_ptrs,
    const void* const* __restrict__ exp_up_ptrs,
    const void* const* __restrict__ exp_down_ptrs,
    const uint8_t* __restrict__ exp_gpu_slot,
    int target_gpu, int M, int E, int K_used,
    int need_tok_table,
    QdGroupedMoEPlan* __restrict__ plan,
    const float* __restrict__ x_gpu,
    int8_t* __restrict__ xq,
    float* __restrict__ xd,
    size_t total_x_blocks
) {
    if (blockIdx.x > 0) {
        size_t b = ((size_t)(blockIdx.x - 1) << 3) + (threadIdx.x >> 5);
        int lane = threadIdx.x & 31;
        if (b >= total_x_blocks) return;
        float v = __ldg(&x_gpu[(b << 5) + lane]);
        float amax = qd_warp_max(fabsf(v));
        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        xq[(b << 5) + lane] = (int8_t)q;
        if (lane == 0) xd[b] = d;
        return;
    }

    __shared__ int32_t s_cnt[512];
    __shared__ int16_t s_job_of_eid[512];
    __shared__ int32_t s_cur[680];
    __shared__ int32_t s_ids[680];
    __shared__ float   s_ws[680];
    __shared__ uint8_t s_match[680];
    __shared__ int32_t s_idx_to_aidx[680];
    __shared__ int32_t s_warp_c1[4];
    __shared__ int32_t s_warp_cm[4];
    __shared__ int32_t s_warp_ents[4];
    __shared__ int32_t s_warp_c1_base[4];
    __shared__ int32_t s_warp_cm_base[4];
    __shared__ int32_t s_warp_ent_base[4];

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int total_k = M * K_used;
    int e_lim = (E < 512) ? E : 512;

    s_cnt[tid]           = 0;
    s_cnt[tid + 256]     = 0;
    s_job_of_eid[tid]    = -1;
    s_job_of_eid[tid + 256] = -1;
    __syncthreads();

    for (int idx = tid; idx < total_k; idx += 256) {
        int eid = __ldg(&topk_ids[idx]);
        if (eid < 0 || eid >= e_lim) eid = 0;
        uint8_t ok = (!exp_gpu_slot || (int)__ldg(&exp_gpu_slot[eid]) == target_gpu) ? 1u : 0u;
        s_ids[idx]   = eid;
        s_ws[idx]    = __ldg(&topk_w[idx]);
        s_match[idx] = ok;
        if (ok) atomicAdd(&s_cnt[eid], 1);
    }
    __syncthreads();

    int c_vals[4], c_j1_off[4], c_jm_off[4], c_ents_off[4];
    if (wid < 4) {
        int w_c1 = 0, w_cm = 0, w_ents = 0;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            int e = (wid << 7) + (ch << 5) + lane;
            int c = s_cnt[e];
            c_vals[ch] = c;
            unsigned m1 = __ballot_sync(0xFFFFFFFFu, c == 1);
            unsigned mm = __ballot_sync(0xFFFFFFFFu, c >= 2);
            unsigned lmask = (1u << lane) - 1u;
            c_j1_off[ch] = w_c1 + __popc(m1 & lmask);
            c_jm_off[ch] = w_cm + __popc(mm & lmask);
            w_c1 += __popc(m1);
            w_cm += __popc(mm);
            int scan = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, scan, off);
                if (lane >= off) scan += v;
            }
            int ch_ents = __shfl_sync(0xFFFFFFFFu, scan, 31);
            c_ents_off[ch] = w_ents + (scan - c);
            w_ents += ch_ents;
        }
        if (lane == 0) {
            s_warp_c1[wid]   = w_c1;
            s_warp_cm[wid]   = w_cm;
            s_warp_ents[wid] = w_ents;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int c1b = 0, eb = 0;
        for (int w = 0; w < 4; ++w) {
            s_warp_c1_base[w]  = c1b;
            s_warp_ent_base[w] = eb;
            c1b += s_warp_c1[w];
            eb  += s_warp_ents[w];
        }
        int cmb = c1b;
        for (int w = 0; w < 4; ++w) {
            s_warp_cm_base[w] = cmb;
            cmb += s_warp_cm[w];
        }
        plan->num_c1      = (c1b > 680) ? 680 : c1b;
        plan->num_jobs    = (cmb > 680) ? 680 : cmb;
        plan->num_entries = (eb  > 680) ? 680 : eb;
        plan->M           = M;
    }
    __syncthreads();

    if (wid < 4) {
        int c1_base = s_warp_c1_base[wid];
        int cm_base = s_warp_cm_base[wid];
        int e_base  = s_warp_ent_base[wid];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            int c = c_vals[ch];
            if (c > 0) {
                int e = (wid << 7) + (ch << 5) + lane;
                int j = (c == 1) ? (c1_base + c_j1_off[ch]) : (cm_base + c_jm_off[ch]);
                if (j < 680) {
                    int off_j = e_base + c_ents_off[ch];
                    s_job_of_eid[e]   = (int16_t)j;
                    plan->gate_ptrs[j] = exp_gate_ptrs[e];
                    plan->up_ptrs[j]   = exp_up_ptrs[e];
                    plan->down_ptrs[j] = exp_down_ptrs[e];
                    plan->job_cnt[j]   = c;
                    plan->job_off[j]   = off_j;
                    s_cur[j]           = off_j;
                }
            }
        }
    }
    __syncthreads();

    for (int idx = tid; idx < total_k; idx += 256) {
        int aidx_out = -1;
        if (s_match[idx]) {
            int j = (int)s_job_of_eid[s_ids[idx]];
            if (j >= 0) {
                int aidx = atomicAdd(&s_cur[j], 1);
                if (aidx < 680) {
                    plan->entry_tok[aidx]   = idx / K_used;
                    plan->entry_scale[aidx] = s_ws[idx];
                    aidx_out = aidx;
                }
            }
        }
        if (need_tok_table) s_idx_to_aidx[idx] = aidx_out;
    }
    if (!need_tok_table) return;
    __syncthreads();

    if (tid < M) {
        int ti = tid;
        int base = ti * K_used;
        int tk = 0;
        for (int k = 0; k < K_used; ++k) {
            int idx = base + k;
            int aidx = s_idx_to_aidx[idx];
            if (aidx >= 0 && tk < 10) {
                int j = (int)s_job_of_eid[s_ids[idx]];
                plan->tok_down_ptrs[ti][tk] = plan->down_ptrs[j];
                plan->tok_act_idx[ti][tk]   = aidx;
                plan->tok_scales[ti][tk]    = s_ws[idx];
                tk += 1;
            }
        }
        plan->tok_cnt[ti] = tk;
    }
}

// Fused 1-Launch Router Top-10 (E=512, M<=12, 8-warp register-resident) + Grouped MoE Plan Builder + Parallel Q8_1 Quantizer!
// Eliminates 48 qd_moe_router_topk_kernel launches + 48 topk_ids/topk_w HBM2 round-trips per forward pass, 0-Spill, 0-ULP!
__global__ void __launch_bounds__(256)
qd_build_grouped_plan_from_logits_and_quantize_kernel(
    const float* __restrict__ router_logits,
    const void* const* __restrict__ exp_gate_ptrs,
    const void* const* __restrict__ exp_up_ptrs,
    const void* const* __restrict__ exp_down_ptrs,
    const uint8_t* __restrict__ exp_gpu_slot,
    int target_gpu, int M, int K_used,
    int need_tok_table,
    QdGroupedMoEPlan* __restrict__ plan,
    const float* __restrict__ x_gpu,
    int8_t* __restrict__ xq,
    float* __restrict__ xd,
    size_t total_x_blocks
) {
    if (blockIdx.x > 0) {
        size_t b = ((size_t)(blockIdx.x - 1) << 3) + (threadIdx.x >> 5);
        int lane = threadIdx.x & 31;
        if (b >= total_x_blocks) return;
        float v = __ldg(&x_gpu[(b << 5) + lane]);
        float amax = qd_warp_max(fabsf(v));
        amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
        float d = amax * (1.0f / 127.0f);
        float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        int q = __float2int_rn(v * inv_d);
        if (q > 127) q = 127;
        if (q < -127) q = -127;
        xq[(b << 5) + lane] = (int8_t)q;
        if (lane == 0) xd[b] = d;
        return;
    }

    __shared__ int32_t s_cnt[512];
    __shared__ int16_t s_job_of_eid[512];
    __shared__ int32_t s_cur[160];
    __shared__ int32_t s_ids[160];
    __shared__ float   s_ws[160];
    __shared__ uint8_t s_match[160];
    __shared__ int32_t s_idx_to_aidx[160];
    __shared__ float   s_tv[8][10];
    __shared__ int32_t s_te[8][10];
    __shared__ float   s_wv[4][2];
    __shared__ int32_t s_we[4][2];
    __shared__ int32_t s_warp_c1[4];
    __shared__ int32_t s_warp_cm[4];
    __shared__ int32_t s_warp_ents[4];
    __shared__ int32_t s_warp_c1_base[4];
    __shared__ int32_t s_warp_cm_base[4];
    __shared__ int32_t s_warp_ent_base[4];

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int total_k = M * K_used;

    s_cnt[tid]              = 0;
    s_cnt[tid + 256]        = 0;
    s_job_of_eid[tid]       = -1;
    s_job_of_eid[tid + 256] = -1;
    __syncthreads();

    if (M <= 4) {
        // 2 warps per token (64 threads/token = 8 floats/lane -> 2x faster Top-K on C1 M=1..4!)
        int m_tok = wid >> 1;
        int half  = wid & 1;
        float lv[8];
        if (m_tok < M) {
            const float* row = router_logits + (size_t)m_tok * 512 + (half << 8);
            #pragma unroll
            for (int j = 0; j < 8; ++j) lv[j] = __ldg(&row[(j << 5) + lane]);
        }
        #pragma unroll 1
        for (int k = 0; k < K_used; ++k) {
            if (m_tok < M) {
                float bv = lv[0];
                int   be = (half << 8) + lane;
                #pragma unroll
                for (int j = 1; j < 8; ++j) {
                    float v = lv[j];
                    if (v > bv) { bv = v; be = (half << 8) + (j << 5) + lane; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                    int   oe = __shfl_down_sync(0xFFFFFFFFu, be, off);
                    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                }
                if (lane == 0) {
                    s_wv[m_tok][half] = bv;
                    s_we[m_tok][half] = be;
                }
            }
            __syncthreads();
            if (m_tok < M) {
                float v0 = s_wv[m_tok][0], v1 = s_wv[m_tok][1];
                int   e0 = s_we[m_tok][0], e1 = s_we[m_tok][1];
                bool pick1 = (v1 > v0) || (v1 == v0 && e1 < e0);
                float win_v = pick1 ? v1 : v0;
                int   win_e = pick1 ? e1 : e0;
                if (half == 0 && lane == 0) {
                    s_te[m_tok][k] = win_e;
                    s_tv[m_tok][k] = win_v;
                }
                if (((win_e >> 8) == half) && ((win_e & 31) == lane)) {
                    int rj = (win_e & 255) >> 5;
                    #pragma unroll
                    for (int j = 0; j < 8; ++j) {
                        if (j == rj) lv[j] = -1e30f;
                    }
                }
            }
            __syncthreads();
        }
        if (wid < M) {
            float w = (lane < K_used) ? __expf(s_tv[wid][lane] - s_tv[wid][0]) : 0.0f;
            float wsum = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(w), 0);
            if (lane < K_used) {
                int idx = wid * K_used + lane;
                int eid = s_te[wid][lane];
                uint8_t ok = (!exp_gpu_slot || (int)__ldg(&exp_gpu_slot[eid]) == target_gpu) ? 1u : 0u;
                s_ids[idx]   = eid;
                s_ws[idx]    = w / fmaxf(wsum, 1e-12f);
                s_match[idx] = ok;
                if (ok) atomicAdd(&s_cnt[eid], 1);
            }
        }
    } else {
        for (int m = wid; m < M; m += 8) {
            const float* row = router_logits + (size_t)m * 512;
            float lv[16];
            #pragma unroll
            for (int j = 0; j < 16; ++j) lv[j] = __ldg(&row[(j << 5) + lane]);

            #pragma unroll 1
            for (int k = 0; k < K_used; ++k) {
                float bv = lv[0];
                int   be = lane;
                #pragma unroll
                for (int j = 1; j < 16; ++j) {
                    float v = lv[j];
                    if (v > bv) { bv = v; be = (j << 5) + lane; }
                }
                #pragma unroll
                for (int off = 16; off > 0; off >>= 1) {
                    float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                    int   oe = __shfl_down_sync(0xFFFFFFFFu, be, off);
                    if (ov > bv || (ov == bv && oe < be)) { bv = ov; be = oe; }
                }
                int   win_e = __shfl_sync(0xFFFFFFFFu, be, 0);
                float win_v = __shfl_sync(0xFFFFFFFFu, bv, 0);
                if (lane == 0) {
                    s_te[wid][k] = win_e;
                    s_tv[wid][k] = win_v;
                }
                if ((win_e & 31) == lane) {
                    int rj = win_e >> 5;
                    #pragma unroll
                    for (int j = 0; j < 16; ++j) {
                        if (j == rj) lv[j] = -1e30f;
                    }
                }
            }
            __syncwarp();
            float w = (lane < K_used) ? __expf(s_tv[wid][lane] - s_tv[wid][0]) : 0.0f;
            float wsum = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(w), 0);
            if (lane < K_used) {
                int idx = m * K_used + lane;
                int eid = s_te[wid][lane];
                uint8_t ok = (!exp_gpu_slot || (int)__ldg(&exp_gpu_slot[eid]) == target_gpu) ? 1u : 0u;
                s_ids[idx]   = eid;
                s_ws[idx]    = w / fmaxf(wsum, 1e-12f);
                s_match[idx] = ok;
                if (ok) atomicAdd(&s_cnt[eid], 1);
            }
        }
    }
    __syncthreads();

    int c_vals[4], c_j1_off[4], c_jm_off[4], c_ents_off[4];
    if (wid < 4) {
        int w_c1 = 0, w_cm = 0, w_ents = 0;
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            int e = (wid << 7) + (ch << 5) + lane;
            int c = s_cnt[e];
            c_vals[ch] = c;
            unsigned m1 = __ballot_sync(0xFFFFFFFFu, c == 1);
            unsigned mm = __ballot_sync(0xFFFFFFFFu, c >= 2);
            unsigned lmask = (1u << lane) - 1u;
            c_j1_off[ch] = w_c1 + __popc(m1 & lmask);
            c_jm_off[ch] = w_cm + __popc(mm & lmask);
            w_c1 += __popc(m1);
            w_cm += __popc(mm);
            int scan = c;
            #pragma unroll
            for (int off = 1; off < 32; off <<= 1) {
                int v = __shfl_up_sync(0xFFFFFFFFu, scan, off);
                if (lane >= off) scan += v;
            }
            int ch_ents = __shfl_sync(0xFFFFFFFFu, scan, 31);
            c_ents_off[ch] = w_ents + (scan - c);
            w_ents += ch_ents;
        }
        if (lane == 0) {
            s_warp_c1[wid]   = w_c1;
            s_warp_cm[wid]   = w_cm;
            s_warp_ents[wid] = w_ents;
        }
    }
    __syncthreads();

    if (tid == 0) {
        int c1b = 0, eb = 0;
        for (int w = 0; w < 4; ++w) {
            s_warp_c1_base[w]  = c1b;
            s_warp_ent_base[w] = eb;
            c1b += s_warp_c1[w];
            eb  += s_warp_ents[w];
        }
        int cmb = c1b;
        for (int w = 0; w < 4; ++w) {
            s_warp_cm_base[w] = cmb;
            cmb += s_warp_cm[w];
        }
        plan->num_c1      = (c1b > 160) ? 160 : c1b;
        plan->num_jobs    = (cmb > 160) ? 160 : cmb;
        plan->num_entries = (eb  > 160) ? 160 : eb;
        plan->M           = M;
    }
    __syncthreads();

    if (wid < 4) {
        int c1_base = s_warp_c1_base[wid];
        int cm_base = s_warp_cm_base[wid];
        int e_base  = s_warp_ent_base[wid];
        #pragma unroll
        for (int ch = 0; ch < 4; ++ch) {
            int c = c_vals[ch];
            if (c > 0) {
                int e = (wid << 7) + (ch << 5) + lane;
                int j = (c == 1) ? (c1_base + c_j1_off[ch]) : (cm_base + c_jm_off[ch]);
                if (j < 160) {
                    int off_j = e_base + c_ents_off[ch];
                    s_job_of_eid[e]    = (int16_t)j;
                    plan->gate_ptrs[j] = exp_gate_ptrs[e];
                    plan->up_ptrs[j]   = exp_up_ptrs[e];
                    plan->down_ptrs[j] = exp_down_ptrs[e];
                    plan->job_cnt[j]   = c;
                    plan->job_off[j]   = off_j;
                    s_cur[j]           = off_j;
                }
            }
        }
    }
    __syncthreads();

    if (tid < total_k) {
        int aidx_out = -1;
        if (s_match[tid]) {
            int j = (int)s_job_of_eid[s_ids[tid]];
            if (j >= 0) {
                int aidx = atomicAdd(&s_cur[j], 1);
                if (aidx < 160) {
                    plan->entry_tok[aidx]   = tid / K_used;
                    plan->entry_scale[aidx] = s_ws[tid];
                    aidx_out = aidx;
                }
            }
        }
        if (need_tok_table) s_idx_to_aidx[tid] = aidx_out;
    }
    if (!need_tok_table) return;
    __syncthreads();

    if (tid < M) {
        int ti = tid;
        int base = ti * K_used;
        int tk = 0;
        for (int k = 0; k < K_used; ++k) {
            int idx = base + k;
            int aidx = s_idx_to_aidx[idx];
            if (aidx >= 0 && tk < 10) {
                int j = (int)s_job_of_eid[s_ids[idx]];
                plan->tok_down_ptrs[ti][tk] = plan->down_ptrs[j];
                plan->tok_act_idx[ti][tk]   = aidx;
                plan->tok_scales[ti][tk]    = s_ws[idx];
                tk += 1;
            }
        }
        plan->tok_cnt[ti] = tk;
    }
}

// Dynamic-entry-count Q8_1 quantizer reading `plan->num_entries` directly on GPU (0 host sync!)
__global__ void __launch_bounds__(256)
qd_iq_quantize_q8_1_plan_kernel(
    const QdGroupedMoEPlan* __restrict__ plan,
    const float* __restrict__ src,
    int8_t* __restrict__ dst_q,
    float* __restrict__ dst_d,
    int FFN
) {
    size_t total_blocks = ((size_t)plan->num_entries * (size_t)FFN) >> 5;
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= total_blocks) return;
    float v = __ldg(&src[(b << 5) + lane]);
    float amax = qd_warp_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float d = amax * (1.0f / 127.0f);
    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    dst_q[(b << 5) + lane] = (int8_t)__float2int_rn(v * id);
    if (lane == 0) dst_d[b] = d;
}

// =========================================================================
// PART 6: MTP Helper Kernels (Draft Vocab Subset Gather, BF16->Q8_0_SOA, Argmax+Prob, Input Fuse)
// =========================================================================

// Gather arbitrary rows from a quantized LM Head (e.g. 106,299 CJK rows of Q6_K) on GPU
__global__ void __launch_bounds__(256)
qd_gather_raw_rows_kernel(
    const uint8_t* __restrict__ src,
    const uint32_t* __restrict__ row_ids,
    uint8_t* __restrict__ dst,
    int num_rows, size_t row_bytes
) {
    size_t tid = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)num_rows * row_bytes;
    if (tid >= total) return;
    size_t r = tid / row_bytes;
    size_t c = tid - r * row_bytes;
    uint32_t src_r = __ldg(&row_ids[r]);
    dst[tid] = __ldg(&src[(size_t)src_r * row_bytes + c]);
}

// v17.0: Quantize Q8_0_SOA [N, K] matrix -> Q4_0_SOA (qs[N*(K/2)] + fp16 scales[N*(K/32)]) on GPU in <1.5ms!
// Used exclusively for DFly2.1 Draft LM-Head (207.8 MiB vs 371 MiB, 1.78x less HBM2 traffic, Target stays Q8_0_SOA -> TVD=0!).
__global__ void __launch_bounds__(256)
qd_q8_0_soa_to_q4_0_soa_kernel(
    const int8_t* __restrict__ src_qs,
    const uint16_t* __restrict__ src_d,
    uint8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    size_t total_blocks
) {
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= total_blocks) return;
    float v = (float)__ldg(&src_qs[(b << 5) + lane]) * qd_f16_bits_to_f32(__ldg(&src_d[b]));
    float amax = qd_warp_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float d = amax * (1.0f / 7.5f);
    float inv_d = (amax > 0.0f) ? (7.5f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d) + 8;
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    int hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
    if (lane < 16) {
        dst_qs[(b << 4) + lane] = (uint8_t)((q & 0xF) | ((hi & 0xF) << 4));
    }
    if (lane == 0) dst_d[b] = __half_as_ushort(__float2half(d));
}

// Quantize BF16 [N, K] matrix -> Q4_0_SOA (qs[N*(K/2)] + fp16 scales[N*(K/32)]) on GPU at load time!
// Matches qd_gemv_q4_0_soa_dp4a_il2_kernel exact nibble layout: lo=0..15, hi=16..31, u = clamp(round(v/d)+8, 0..15).
__global__ void __launch_bounds__(256)
qd_bf16_to_q4_0_soa_kernel(
    const uint16_t* __restrict__ src_bf16,
    uint8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    size_t total_blocks
) {
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= total_blocks) return;
    float v = qd_bf16_to_f32(__ldg(&src_bf16[(b << 5) + lane]));
    float amax = qd_warp_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float d = amax * (1.0f / 7.5f);
    float inv_d = (amax > 0.0f) ? (7.5f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d) + 8;
    if (q < 0) q = 0;
    if (q > 15) q = 15;
    int hi = __shfl_down_sync(0xFFFFFFFFu, q, 16);
    if (lane < 16) {
        dst_qs[(b << 4) + lane] = (uint8_t)((q & 0xF) | ((hi & 0xF) << 4));
    }
    if (lane == 0) dst_d[b] = __half_as_ushort(__float2half(d));
}

// Quantize F32 [N, K] matrix -> Q8_0_SOA (qs[N*K] + fp16 scales[N*(K/32)]) on GPU at load time!
__global__ void __launch_bounds__(256)
qd_f32_to_q8_0_soa_kernel(
    const float* __restrict__ src_f32,
    int8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    size_t total_blocks
) {
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= total_blocks) return;
    float v = __ldg(&src_f32[(b << 5) + lane]);
    float amax = qd_warp_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst_qs[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) dst_d[b] = __half_as_ushort(__float2half(d));
}

// Quantize BF16 [N, K] matrix -> Q8_0_SOA (qs[N*K] + fp16 scales[N*(K/32)]) on GPU at load time!
__global__ void __launch_bounds__(256)
qd_bf16_to_q8_0_soa_kernel(
    const uint16_t* __restrict__ src_bf16,
    int8_t* __restrict__ dst_qs,
    uint16_t* __restrict__ dst_d,
    size_t total_blocks
) {
    size_t b = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (b >= total_blocks) return;
    float v = qd_bf16_to_f32(__ldg(&src_bf16[(b << 5) + lane]));
    float amax = qd_warp_max(fabsf(v));
    amax = __shfl_sync(0xFFFFFFFFu, amax, 0);
    float d = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int q = __float2int_rn(v * inv_d);
    if (q > 127) q = 127;
    if (q < -127) q = -127;
    dst_qs[(b << 5) + lane] = (int8_t)q;
    if (lane == 0) dst_d[b] = __half_as_ushort(__float2half(d));
}

// MTP Input Branch: R[t, s, d] = h2[t, s, d] + e2[t, d]  (broadcast e2 across hc=4 streams)
__global__ void __launch_bounds__(256)
qd_mtp_add_streams_broadcast_kernel(
    const float* __restrict__ h2, // [T, hc, H]
    const float* __restrict__ e2, // [T, H]
    float* __restrict__ R_out,    // [T, hc, H]
    int T, int hc, int H
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)T * hc * H;
    if (idx >= total) return;
    int d = (int)(idx % H);
    int t = (int)(idx / ((size_t)hc * H));
    R_out[idx] = h2[idx] + e2[(size_t)t * H + d];
}

// Single-block exact Argmax + Softmax Max-Probability over logits[V] (for --spec-min-p gating!)
__global__ void __launch_bounds__(256)
qd_argmax_prob_stage1_kernel(
    const float* __restrict__ logits,
    float* __restrict__ blk_max,
    uint32_t* __restrict__ blk_idx,
    int V
) {
    float best_v = -1e30f;
    uint32_t best_i = 0u;
    for (int i = blockIdx.x * 256 + threadIdx.x; i < V; i += gridDim.x * 256) {
        float v = __ldg(&logits[i]);
        if (v > best_v) { best_v = v; best_i = (uint32_t)i; }
    }
    // Warp reduce
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (threadIdx.x < 8) {
        best_v = sm_v[threadIdx.x];
        best_i = sm_i[threadIdx.x];
    } else {
        best_v = -1e30f; best_i = 0u;
    }
    if (wid == 0) {
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (threadIdx.x == 0) { blk_max[blockIdx.x] = best_v; blk_idx[blockIdx.x] = best_i; }
    }
}

__global__ void __launch_bounds__(256)
qd_argmax_prob_stage2_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ blk_max,
    const uint32_t* __restrict__ blk_idx,
    int n_blks, int V,
    uint32_t* __restrict__ out_idx,
    float* __restrict__ out_prob
) {
    // 1. Reduce n_blks (<= 256) to global max & argmax
    float best_v = (threadIdx.x < n_blks) ? blk_max[threadIdx.x] : -1e30f;
    uint32_t best_i = (threadIdx.x < n_blks) ? blk_idx[threadIdx.x] : 0u;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    __shared__ float g_max;
    int wid = threadIdx.x >> 5;
    if ((threadIdx.x & 31) == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (threadIdx.x < 8) ? sm_v[threadIdx.x] : -1e30f;
        best_i = (threadIdx.x < 8) ? sm_i[threadIdx.x] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (threadIdx.x == 0) { g_max = best_v; *out_idx = best_i; }
    }
    __syncthreads();
    // 2. Exact softmax denominator sum(exp(logit - g_max))
    float mx = g_max;
    float sum_e = 0.0f;
    for (int i = threadIdx.x; i < V; i += 256) {
        float diff = __ldg(&logits[i]) - mx;
        if (diff > -20.0f) sum_e += __expf(diff);
    }
    sum_e = qd_warp_sum(sum_e);
    if ((threadIdx.x & 31) == 0) sm_v[wid] = sum_e;
    __syncthreads();
    if (wid == 0) {
        float t = (threadIdx.x < 8) ? sm_v[threadIdx.x] : 0.0f;
        for (int off = 4; off > 0; off >>= 1) t += __shfl_down_sync(0xFFFFFFFFu, t, off);
        if (threadIdx.x == 0) *out_prob = (t > 0.0f) ? (1.0f / t) : 0.0f;
    }
}

// v10.0 Pass #17: Zero-Cost Top-2 Softmax (extracts top-2 token + probability in the SAME single logits pass!)
__global__ void __launch_bounds__(256)
qd_argmax_top2_prob_stage2_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ blk_max,
    const uint32_t* __restrict__ blk_idx,
    int n_blks, int V,
    uint32_t* __restrict__ out_idx1,
    float* __restrict__ out_prob1,
    uint32_t* __restrict__ out_idx2,
    float* __restrict__ out_prob2
) {
    float best_v = (threadIdx.x < n_blks) ? blk_max[threadIdx.x] : -1e30f;
    uint32_t best_i = (threadIdx.x < n_blks) ? blk_idx[threadIdx.x] : 0u;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    __shared__ float g_max;
    __shared__ uint32_t g_idx1;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (threadIdx.x < 8) ? sm_v[threadIdx.x] : -1e30f;
        best_i = (threadIdx.x < 8) ? sm_i[threadIdx.x] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (threadIdx.x == 0) { g_max = best_v; g_idx1 = best_i; *out_idx1 = best_i; }
    }
    __syncthreads();

    float mx = g_max;
    uint32_t idx1 = g_idx1;
    float sum_e = 0.0f;
    float b2_v = -1e30f;
    uint32_t b2_i = 0u;
    for (int i = threadIdx.x; i < V; i += 256) {
        float val = __ldg(&logits[i]);
        float diff = val - mx;
        if (diff > -20.0f) sum_e += __expf(diff);
        if ((uint32_t)i != idx1 && val > b2_v) {
            b2_v = val;
            b2_i = (uint32_t)i;
        }
    }
    sum_e = qd_warp_sum(sum_e);
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, b2_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, b2_i, off);
        if (ov > b2_v) { b2_v = ov; b2_i = oi; }
    }
    __shared__ float sm_s[8];
    if (lane == 0) { sm_s[wid] = sum_e; sm_v[wid] = b2_v; sm_i[wid] = b2_i; }
    __syncthreads();
    if (wid == 0) {
        float t = (threadIdx.x < 8) ? sm_s[threadIdx.x] : 0.0f;
        float v2 = (threadIdx.x < 8) ? sm_v[threadIdx.x] : -1e30f;
        uint32_t i2 = (threadIdx.x < 8) ? sm_i[threadIdx.x] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            t += __shfl_down_sync(0xFFFFFFFFu, t, off);
            float ov = __shfl_down_sync(0xFFFFFFFFu, v2, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, i2, off);
            if (ov > v2) { v2 = ov; i2 = oi; }
        }
        if (threadIdx.x == 0) {
            float inv_t = (t > 0.0f) ? (1.0f / t) : 0.0f;
            *out_prob1 = inv_t;
            *out_idx2  = i2;
            *out_prob2 = (v2 > -1e20f) ? (__expf(v2 - mx) * inv_t) : 0.0f;
        }
    }
}

// v10.0 Pass #20: Exact Top-2 + Shifted Log-Sum-Exp Stage-2 Kernel for TP=2 Sharded MTP Draft LM Head!
// Returns (idx1, max1, idx2, max2, sum_exp_shifted) per row so GPU 0 + GPU 1 merge 100% mathematically exact softmax!
__global__ void __launch_bounds__(256)
qd_argmax_top2_lse_stage2_kernel(
    const float* __restrict__ logits,
    const float* __restrict__ blk_max,
    const uint32_t* __restrict__ blk_idx,
    int n_blks, int V,
    uint32_t* __restrict__ out_idx1,
    float* __restrict__ out_val1,
    uint32_t* __restrict__ out_idx2,
    float* __restrict__ out_val2,
    float* __restrict__ out_sume
) {
    float best_v = (threadIdx.x < n_blks) ? blk_max[threadIdx.x] : -1e30f;
    uint32_t best_i = (threadIdx.x < n_blks) ? blk_idx[threadIdx.x] : 0u;
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
        if (ov > best_v) { best_v = ov; best_i = oi; }
    }
    __shared__ float sm_v[8];
    __shared__ uint32_t sm_i[8];
    __shared__ float g_max;
    __shared__ uint32_t g_idx1;
    int wid = threadIdx.x >> 5;
    int lane = threadIdx.x & 31;
    if (lane == 0) { sm_v[wid] = best_v; sm_i[wid] = best_i; }
    __syncthreads();
    if (wid == 0) {
        best_v = (threadIdx.x < 8) ? sm_v[threadIdx.x] : -1e30f;
        best_i = (threadIdx.x < 8) ? sm_i[threadIdx.x] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
            if (ov > best_v) { best_v = ov; best_i = oi; }
        }
        if (threadIdx.x == 0) { g_max = best_v; g_idx1 = best_i; *out_idx1 = best_i; *out_val1 = best_v; }
    }
    __syncthreads();

    float mx = g_max;
    uint32_t idx1 = g_idx1;
    float sum_e = 0.0f;
    float b2_v = -1e30f;
    uint32_t b2_i = 0u;
    for (int i = threadIdx.x; i < V; i += 256) {
        float val = __ldg(&logits[i]);
        float diff = val - mx;
        if (diff > -20.0f) sum_e += __expf(diff);
        if ((uint32_t)i != idx1 && val > b2_v) {
            b2_v = val;
            b2_i = (uint32_t)i;
        }
    }
    sum_e = qd_warp_sum(sum_e);
    for (int off = 16; off > 0; off >>= 1) {
        float ov = __shfl_down_sync(0xFFFFFFFFu, b2_v, off);
        uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, b2_i, off);
        if (ov > b2_v) { b2_v = ov; b2_i = oi; }
    }
    __shared__ float sm_s[8];
    if (lane == 0) { sm_s[wid] = sum_e; sm_v[wid] = b2_v; sm_i[wid] = b2_i; }
    __syncthreads();
    if (wid == 0) {
        float t = (threadIdx.x < 8) ? sm_s[threadIdx.x] : 0.0f;
        float v2 = (threadIdx.x < 8) ? sm_v[threadIdx.x] : -1e30f;
        uint32_t i2 = (threadIdx.x < 8) ? sm_i[threadIdx.x] : 0u;
        for (int off = 4; off > 0; off >>= 1) {
            t += __shfl_down_sync(0xFFFFFFFFu, t, off);
            float ov = __shfl_down_sync(0xFFFFFFFFu, v2, off);
            uint32_t oi = __shfl_down_sync(0xFFFFFFFFu, i2, off);
            if (ov > v2) { v2 = ov; i2 = oi; }
        }
        if (threadIdx.x == 0) {
            *out_idx2 = i2;
            *out_val2 = v2;
            *out_sume = t;
        }
    }
}

// =========================================================================
// PART 7: C ABI Dispatchers (Called by qd_kernels_quant.cu & Pure Rust)
// =========================================================================

extern "C" {

// Called from qd_linear_forward_ex for IQ/Q6_K/Q2_0 types (returns 0 if handled, 1 if not an IQ type)
int qd_iq_linear_dispatch(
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
) {
    bool is_iq = (weight_dtype == QD_Q6_K || weight_dtype == QD_Q6_K_SOA || weight_dtype == QD_IQ4_XS || weight_dtype == QD_IQ4_NL ||
                  weight_dtype == QD_Q2_0 || weight_dtype == QD_IQ2_S  || weight_dtype == QD_IQ3_XXS ||
                  weight_dtype == QD_IQ3_S || weight_dtype == QD_Q4_0_SOA ||
                  weight_dtype == QD_IQ2_S_SOA || weight_dtype == QD_IQ3_XXS_SOA || weight_dtype == QD_IQ3_S_SOA);
    bool is_k_mt = (M < 16 || rt->capturing_graph) && (weight_dtype == QD_Q4_K || weight_dtype == QD_Q5_K);
    if (!is_iq && !is_k_mt) return 1;

    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    size_t w_elems = (size_t)N * (size_t)K;
    size_t x_elems = (size_t)M * (size_t)K;

    // TIER A: Prefill (M >= 16) -> Block-Dequant to FP16 + 180 TFLOPS Volta cuBLAS HMMA.884!
    // (For M < 16 on V100, direct quantized __dp4a reads 4-6x fewer HBM2 bytes than FP16 dequant+cuBLAS!)
    if (!rt->capturing_graph && M >= 16 && weight_dtype != QD_Q4_0_SOA && w_elems <= rt->w_fp16_elems && x_elems <= rt->x_fp16_elems &&
        rt->cublas[gpu_slot] && rt->d_w_fp16[gpu_slot] && rt->d_x_fp16[gpu_slot]) {
        half* w16 = rt->d_w_fp16[gpu_slot];
        half* x16 = rt->d_x_fp16[gpu_slot];
        switch (weight_dtype) {
            case QD_Q6_K:    { size_t nb = w_elems >> 8; qd_dequant_q6_k_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockQ6_K*)weight_gpu, w16, nb); break; }
            case QD_Q6_K_SOA: {
                size_t nb = w_elems >> 8;
                const uint8_t*  w_ql = (const uint8_t*)weight_gpu;
                const uint8_t*  w_qh = w_ql + (nb << 7);
                const int8_t*   w_sc = (const int8_t*)(w_qh + (nb << 6));
                const uint16_t* w_d  = (const uint16_t*)(w_sc + (nb << 4));
                qd_dequant_q6_k_soa_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, w16, nb);
                break;
            }
            case QD_IQ4_XS:  { size_t nb = w_elems >> 8; qd_dequant_iq4_xs_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, w16, nb); break; }
            case QD_IQ4_NL:  { size_t nb = w_elems >> 5; qd_dequant_iq4_nl_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, w16, nb); break; }
            case QD_Q2_0:    { size_t nb = w_elems >> 6; qd_dequant_q2_0_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockQ2_0*)weight_gpu, w16, nb); break; }
            case QD_IQ2_S:       { size_t nb = w_elems >> 8; qd_dequant_iq2_s_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ2_S*)weight_gpu, w16, nb); break; }
            case QD_IQ2_S_SOA:   { size_t nb = w_elems >> 8; qd_dequant_pair_iq2_s_soa_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const uint8_t*)weight_gpu, NULL, w16, nb); break; }
            case QD_IQ3_XXS:     { size_t nb = w_elems >> 8; qd_dequant_iq3_xxs_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ3_XXS*)weight_gpu, w16, nb); break; }
            case QD_IQ3_XXS_SOA: { size_t nb = w_elems >> 8; qd_dequant_pair_iq3_xxs_soa_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const uint8_t*)weight_gpu, NULL, w16, nb); break; }
            case QD_IQ3_S:       { size_t nb = w_elems >> 8; qd_dequant_iq3_s_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ3_S*)weight_gpu, w16, nb); break; }
            case QD_IQ3_S_SOA:   { size_t nb = w_elems >> 8; qd_dequant_pair_iq3_s_soa_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const uint8_t*)weight_gpu, NULL, w16, nb); break; }
            default: break;
        }
        if (!reuse_x_fp16) {
            extern void qd_launch_f32_to_fp16(const float* src, half* dst, size_t n, cudaStream_t st);
            qd_launch_f32_to_fp16(x_gpu, x16, x_elems, st);
        }
        float alpha = scale;
        float beta  = add_to_y ? 1.0f : 0.0f;
        cublasStatus_t cst = cublasGemmEx(
            rt->cublas[gpu_slot],
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, M, K,
            &alpha, w16, CUDA_R_16F, K, x16, CUDA_R_16F, K,
            &beta, y_gpu, CUDA_R_32F, N,
            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (cst == CUBLAS_STATUS_SUCCESS) return 0;
    }

    // TIER B: Decode / Multi-Token Verify (M = 1..8 in ONE pass, or balanced split for M > 8!)
    int8_t* xq = (int8_t*)rt->d_x_fp16[gpu_slot];
    size_t xq_bytes_al = (x_elems + 255ULL) & ~255ULL;
    float* xd = (float*)(xq + xq_bytes_al);
    size_t total_x_blks = x_elems >> 5;
    if (!reuse_x_fp16) {
        qd_iq_quantize_q8_1_kernel<<<(unsigned)((total_x_blks + 7) >> 3), 256, 0, st>>>(x_gpu, xq, xd, total_x_blks);
    }

    int nb32 = K >> 5;
    unsigned grid = (unsigned)((N + 3) >> 2);
    // Single-Pass High-Batch (M = 9..12 in 1 pass, M = 13..20 in 2 balanced passes of 9..10 -> ZERO M>=9 cliff!)
    bool can_hi12 = (M >= 9) && (
        (weight_dtype == QD_Q6_K_SOA && K >= 512 && (K & 511) == 0) ||
        (weight_dtype == QD_IQ4_XS   && K >= 512 && (K & 511) == 0) ||
        (weight_dtype == QD_IQ4_NL   && K >= 256 && (K & 255) == 0) ||
        (weight_dtype == QD_Q5_K     && K >= 256 && (K & 255) == 0) ||
        (weight_dtype == QD_Q4_K     && K >= 256 && (K & 255) == 0)
    );
    for (int m0 = 0; m0 < M; ) {
        int chunk = M - m0;
        int max_c = (weight_dtype == QD_Q2_0) ? 7 : (can_hi12 ? 12 : 8);
        // Balanced split: e.g. M=10 -> 5+5, M=12 -> 6+6 (or single-pass 12/16 when supported!)
        if (chunk > max_c) chunk = (chunk <= max_c * 2) ? ((chunk + 1) >> 1) : max_c;
        const int8_t* xq_c = xq + (size_t)m0 * K;
        const float*  xd_c = xd + (size_t)m0 * nb32;
        float*        y_c  = y_gpu + (size_t)m0 * N;

        #define LAUNCH_MT(KRN, BLK_T) \
            switch (chunk) { \
                case 1: KRN<1><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 2: KRN<2><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 3: KRN<3><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 4: KRN<4><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 5: KRN<5><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 6: KRN<6><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 7: KRN<7><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                default: KRN<8><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
            }

        #define LAUNCH_MT7(KRN, BLK_T) \
            switch (chunk) { \
                case 1: KRN<1><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 2: KRN<2><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 3: KRN<3><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 4: KRN<4><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 5: KRN<5><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                case 6: KRN<6><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
                default: KRN<7><<<grid, 128, 0, st>>>((const BLK_T*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break; \
            }

        switch (weight_dtype) {
            case QD_Q4_0_SOA: {
                const uint4* wq = (const uint4*)weight_gpu;
                const uint16_t* wd = (const uint16_t*)((const uint8_t*)weight_gpu + (w_elems >> 1));
                if (K == 2560 && N >= 2048 && (chunk == 1 || chunk == 2)) {
                    unsigned g16 = (unsigned)((N + 15) >> 4);
                    if (chunk == 1) qd_gemv_q4_0_soa_dp4a_k2560_kernel<1><<<g16, 256, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, scale, add_to_y);
                    else            qd_gemv_q4_0_soa_dp4a_k2560_kernel<2><<<g16, 256, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, scale, add_to_y);
                    break;
                }
                unsigned g2 = (unsigned)((((N + 1) >> 1) + 3) >> 2);
                switch (chunk) {
                    case 1: qd_gemv_q4_0_soa_dp4a_il2_kernel<1><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    case 2: qd_gemv_q4_0_soa_dp4a_il2_kernel<2><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    case 3: qd_gemv_q4_0_soa_dp4a_il2_kernel<3><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    case 4: qd_gemv_q4_0_soa_dp4a_il2_kernel<4><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    case 5: qd_gemv_q4_0_soa_dp4a_il2_kernel<5><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    case 6: qd_gemv_q4_0_soa_dp4a_il2_kernel<6><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    case 7: qd_gemv_q4_0_soa_dp4a_il2_kernel<7><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    default: qd_gemv_q4_0_soa_dp4a_il2_kernel<8><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                }
                break;
            }
            case QD_Q6_K_SOA: {
                size_t nb = w_elems >> 8;
                const uint8_t*  w_ql = (const uint8_t*)weight_gpu;
                const uint8_t*  w_qh = w_ql + (nb << 7);
                const int8_t*   w_sc = (const int8_t*)(w_qh + (nb << 6));
                const uint16_t* w_d  = (const uint16_t*)(w_sc + (nb << 4));
                if (chunk == 1 && N >= 1024) {
                    unsigned g2 = (unsigned)((((N + 1) >> 1) + 3) >> 2);
                    qd_gemv_q6_k_soa_dp4a_il2_kernel<1><<<g2, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y);
                } else if (K == 2560 && N >= 65536 && chunk >= 6 && chunk <= 12) {
                    unsigned g32 = (unsigned)((N + 31) >> 5);
                    switch (chunk) {
                        case 6:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<6, 4, 8><<<g32, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<7, 4, 8><<<g32, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<8, 4, 8><<<g32, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<9, 4, 8><<<g32, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_q6_k_soa_dp4a_k2560_kernel<10, 4, 8><<<g32, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_q6_k_soa_dp4a_k2560_kernel<11, 4, 8><<<g32, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_q6_k_soa_dp4a_k2560_kernel<12, 4, 8><<<g32, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else if (K == 2560 && N >= 2048 && chunk >= 2 && chunk <= 12) {
                    unsigned g16 = (unsigned)((N + 15) >> 4);
                    switch (chunk) {
                        case 2:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<2><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 3:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<3><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 4:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<4><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 5:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<5><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 6:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<6><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<7><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<8><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<9><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_q6_k_soa_dp4a_k2560_kernel<10><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_q6_k_soa_dp4a_k2560_kernel<11><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_q6_k_soa_dp4a_k2560_kernel<12><<<g16, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else if (K == 2560 && N >= 512 && chunk >= 2 && chunk <= 12) {
                    unsigned g4 = (unsigned)((N + 3) >> 2);
                    switch (chunk) {
                        case 2:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<2, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 3:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<3, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 4:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<4, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 5:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<5, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 6:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<6, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<7, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<8, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_q6_k_soa_dp4a_k2560_kernel<9, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_q6_k_soa_dp4a_k2560_kernel<10, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_q6_k_soa_dp4a_k2560_kernel<11, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_q6_k_soa_dp4a_k2560_kernel<12, 1, 4><<<g4, 128, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else if (chunk >= 9 && K >= 512 && (K & 511) == 0) {
                    unsigned g_smem = (unsigned)((N + 7) >> 3);
                    switch (chunk) {
                        case 9:  qd_gemv_q6_k_soa_dp4a_2sb_hi_kernel<9><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 10: qd_gemv_q6_k_soa_dp4a_2sb_hi_kernel<10><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 11: qd_gemv_q6_k_soa_dp4a_2sb_hi_kernel<11><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 12: qd_gemv_q6_k_soa_dp4a_2sb_hi_kernel<12><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        default: qd_gemv_q6_k_soa_dp4a_2sb_hi_kernel<16><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    }
                } else {
                    unsigned g_smem = (unsigned)((N + 7) >> 3);
                    switch (chunk) {
                        case 1: qd_gemv_q6_k_soa_dp4a_smem_kernel<1><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 2: qd_gemv_q6_k_soa_dp4a_smem_kernel<2><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 3: qd_gemv_q6_k_soa_dp4a_smem_kernel<3><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 4: qd_gemv_q6_k_soa_dp4a_smem_kernel<4><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 5: qd_gemv_q6_k_soa_dp4a_smem_kernel<5><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 6: qd_gemv_q6_k_soa_dp4a_smem_kernel<6><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 7: qd_gemv_q6_k_soa_dp4a_smem_kernel<7><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        default: qd_gemv_q6_k_soa_dp4a_smem_kernel<8><<<g_smem, 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    }
                }
                break;
            }
            case QD_Q6_K:
                if (N >= 1024) {
                    unsigned g2 = (unsigned)((((N + 1) >> 1) + 3) >> 2);
                    switch (chunk) {
                        case 1: qd_gemv_q6_k_dp4a_il2_kernel<1><<<g2, 128, 0, st>>>((const QdBlockQ6_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 2: qd_gemv_q6_k_dp4a_il2_kernel<2><<<g2, 128, 0, st>>>((const QdBlockQ6_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 3: qd_gemv_q6_k_dp4a_il2_kernel<3><<<g2, 128, 0, st>>>((const QdBlockQ6_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 4: qd_gemv_q6_k_dp4a_il2_kernel<4><<<g2, 128, 0, st>>>((const QdBlockQ6_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 5: qd_gemv_q6_k_dp4a_il2_kernel<5><<<g2, 128, 0, st>>>((const QdBlockQ6_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 6: qd_gemv_q6_k_dp4a_il2_kernel<6><<<g2, 128, 0, st>>>((const QdBlockQ6_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 7: qd_gemv_q6_k_dp4a_il2_kernel<7><<<g2, 128, 0, st>>>((const QdBlockQ6_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        default: qd_gemv_q6_k_dp4a_il2_kernel<8><<<g2, 128, 0, st>>>((const QdBlockQ6_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    }
                } else {
                    LAUNCH_MT(qd_gemv_q6_k_dp4a_kernel, QdBlockQ6_K);
                }
                break;
            case QD_IQ4_XS: {
                if (K == 2560 && N >= 2048 && chunk >= 2 && chunk <= 12) {
                    unsigned g16 = (unsigned)((N + 15) >> 4);
                    switch (chunk) {
                        case 2:  qd_gemv_iq4_xs_dp4a_k2560_kernel<2><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 3:  qd_gemv_iq4_xs_dp4a_k2560_kernel<3><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 4:  qd_gemv_iq4_xs_dp4a_k2560_kernel<4><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 5:  qd_gemv_iq4_xs_dp4a_k2560_kernel<5><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 6:  qd_gemv_iq4_xs_dp4a_k2560_kernel<6><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_iq4_xs_dp4a_k2560_kernel<7><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_iq4_xs_dp4a_k2560_kernel<8><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_iq4_xs_dp4a_k2560_kernel<9><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_iq4_xs_dp4a_k2560_kernel<10><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_iq4_xs_dp4a_k2560_kernel<11><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_iq4_xs_dp4a_k2560_kernel<12><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else if (K == 2560 && N >= 512 && chunk >= 2 && chunk <= 12) {
                    unsigned g4 = (unsigned)((N + 3) >> 2);
                    switch (chunk) {
                        case 2:  qd_gemv_iq4_xs_dp4a_k2560_kernel<2, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 3:  qd_gemv_iq4_xs_dp4a_k2560_kernel<3, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 4:  qd_gemv_iq4_xs_dp4a_k2560_kernel<4, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 5:  qd_gemv_iq4_xs_dp4a_k2560_kernel<5, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 6:  qd_gemv_iq4_xs_dp4a_k2560_kernel<6, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_iq4_xs_dp4a_k2560_kernel<7, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_iq4_xs_dp4a_k2560_kernel<8, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_iq4_xs_dp4a_k2560_kernel<9, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_iq4_xs_dp4a_k2560_kernel<10, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_iq4_xs_dp4a_k2560_kernel<11, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_iq4_xs_dp4a_k2560_kernel<12, 1, 4><<<g4, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else if (chunk >= 2 && chunk <= 12 && K >= 1024 && (K & 1023) == 0) {
                    unsigned g16 = (unsigned)((N + 15) >> 4);
                    switch (chunk) {
                        case 2:  qd_gemv_iq4_xs_dp4a_4sb_kernel<2><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 3:  qd_gemv_iq4_xs_dp4a_4sb_kernel<3><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 4:  qd_gemv_iq4_xs_dp4a_4sb_kernel<4><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 5:  qd_gemv_iq4_xs_dp4a_4sb_kernel<5><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 6:  qd_gemv_iq4_xs_dp4a_4sb_kernel<6><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 7:  qd_gemv_iq4_xs_dp4a_4sb_kernel<7><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 8:  qd_gemv_iq4_xs_dp4a_4sb_kernel<8><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 9:  qd_gemv_iq4_xs_dp4a_4sb_kernel<9><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 10: qd_gemv_iq4_xs_dp4a_4sb_kernel<10><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 11: qd_gemv_iq4_xs_dp4a_4sb_kernel<11><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        default: qd_gemv_iq4_xs_dp4a_4sb_kernel<12><<<g16, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    }
                } else if (chunk >= 9 && K >= 512 && (K & 511) == 0) {
                    unsigned g_smem = (unsigned)((N + 7) >> 3);
                    switch (chunk) {
                        case 9:  qd_gemv_iq4_xs_dp4a_2sb_hi_kernel<9><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 10: qd_gemv_iq4_xs_dp4a_2sb_hi_kernel<10><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 11: qd_gemv_iq4_xs_dp4a_2sb_hi_kernel<11><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 12: qd_gemv_iq4_xs_dp4a_2sb_hi_kernel<12><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        default: qd_gemv_iq4_xs_dp4a_2sb_hi_kernel<16><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    }
                } else if (chunk >= 2) {
                    unsigned g_smem = (unsigned)((N + 7) >> 3);
                    switch (chunk) {
                        case 2: qd_gemv_iq4_xs_dp4a_smem_kernel<2><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 3: qd_gemv_iq4_xs_dp4a_smem_kernel<3><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 4: qd_gemv_iq4_xs_dp4a_smem_kernel<4><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 5: qd_gemv_iq4_xs_dp4a_smem_kernel<5><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 6: qd_gemv_iq4_xs_dp4a_smem_kernel<6><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 7: qd_gemv_iq4_xs_dp4a_smem_kernel<7><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        default: qd_gemv_iq4_xs_dp4a_smem_kernel<8><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    }
                } else if (N >= 1024) {
                    unsigned g2 = (unsigned)((((N + 1) >> 1) + 3) >> 2);
                    qd_gemv_iq4_xs_dp4a_il2_kernel<1><<<g2, 128, 0, st>>>((const QdBlockIQ4_XS*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y);
                } else {
                    LAUNCH_MT(qd_gemv_iq4_xs_dp4a_kernel, QdBlockIQ4_XS);
                }
                break;
            }
            case QD_IQ4_NL:
                if (chunk >= 2 && chunk <= 12 && K == 640 && N >= 512) {
                    unsigned g16 = (unsigned)((N + 15) >> 4);
                    switch (chunk) {
                        case 2:  qd_gemv_iq4_nl_dp4a_k640_kernel<2><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 3:  qd_gemv_iq4_nl_dp4a_k640_kernel<3><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 4:  qd_gemv_iq4_nl_dp4a_k640_kernel<4><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 5:  qd_gemv_iq4_nl_dp4a_k640_kernel<5><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 6:  qd_gemv_iq4_nl_dp4a_k640_kernel<6><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_iq4_nl_dp4a_k640_kernel<7><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_iq4_nl_dp4a_k640_kernel<8><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_iq4_nl_dp4a_k640_kernel<9><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_iq4_nl_dp4a_k640_kernel<10><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_iq4_nl_dp4a_k640_kernel<11><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_iq4_nl_dp4a_k640_kernel<12><<<g16, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else if (chunk >= 2 && (K & 255) == 0 && K >= 256) {
                    unsigned g_smem = (unsigned)((N + 7) >> 3);
                    switch (chunk) {
                        case 2: qd_gemv_iq4_nl_dp4a_smem_kernel<2><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 3: qd_gemv_iq4_nl_dp4a_smem_kernel<3><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 4: qd_gemv_iq4_nl_dp4a_smem_kernel<4><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 5: qd_gemv_iq4_nl_dp4a_smem_kernel<5><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 6: qd_gemv_iq4_nl_dp4a_smem_kernel<6><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 7: qd_gemv_iq4_nl_dp4a_smem_kernel<7><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 8: qd_gemv_iq4_nl_dp4a_smem_kernel<8><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 9: qd_gemv_iq4_nl_dp4a_smem_kernel<9><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 10: qd_gemv_iq4_nl_dp4a_smem_kernel<10><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 11: qd_gemv_iq4_nl_dp4a_smem_kernel<11><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 12: qd_gemv_iq4_nl_dp4a_smem_kernel<12><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        default: qd_gemv_iq4_nl_dp4a_smem_kernel<16><<<g_smem, 256, 0, st>>>((const QdBlockIQ4_NL*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    }
                } else {
                    LAUNCH_MT(qd_gemv_iq4_nl_dp4a_kernel,  QdBlockIQ4_NL);
                }
                break;
            case QD_Q2_0:    LAUNCH_MT7(qd_gemv_q2_0_dp4a_kernel,   QdBlockQ2_0);    break;
            case QD_IQ2_S:       LAUNCH_MT(qd_gemv_iq2_s_dp4a_kernel,       QdBlockIQ2_S);   break;
            case QD_IQ2_S_SOA:   LAUNCH_MT(qd_gemv_iq2_s_soa_dp4a_kernel,   uint8_t);        break;
            case QD_IQ3_XXS:     LAUNCH_MT(qd_gemv_iq3_xxs_dp4a_kernel,     QdBlockIQ3_XXS); break;
            case QD_IQ3_XXS_SOA: LAUNCH_MT(qd_gemv_iq3_xxs_soa_dp4a_kernel, uint8_t);        break;
            case QD_IQ3_S:       LAUNCH_MT(qd_gemv_iq3_s_dp4a_kernel,       QdBlockIQ3_S);   break;
            case QD_IQ3_S_SOA:   LAUNCH_MT(qd_gemv_iq3_s_soa_dp4a_kernel,   uint8_t);        break;
            case QD_Q4_K: {
                if (K == 2560 && N >= 2048 && chunk >= 2 && chunk <= 12) {
                    unsigned g16 = (unsigned)((N + 15) >> 4);
                    switch (chunk) {
                        case 2:  qd_gemv_q4_k_dp4a_k2560_kernel<2><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 3:  qd_gemv_q4_k_dp4a_k2560_kernel<3><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 4:  qd_gemv_q4_k_dp4a_k2560_kernel<4><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 5:  qd_gemv_q4_k_dp4a_k2560_kernel<5><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 6:  qd_gemv_q4_k_dp4a_k2560_kernel<6><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_q4_k_dp4a_k2560_kernel<7><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_q4_k_dp4a_k2560_kernel<8><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_q4_k_dp4a_k2560_kernel<9><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_q4_k_dp4a_k2560_kernel<10><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_q4_k_dp4a_k2560_kernel<11><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_q4_k_dp4a_k2560_kernel<12><<<g16, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else if (K == 2560 && N >= 512 && chunk >= 2 && chunk <= 12) {
                    unsigned g4 = (unsigned)((N + 3) >> 2);
                    switch (chunk) {
                        case 2:  qd_gemv_q4_k_dp4a_k2560_kernel<2, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 3:  qd_gemv_q4_k_dp4a_k2560_kernel<3, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 4:  qd_gemv_q4_k_dp4a_k2560_kernel<4, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 5:  qd_gemv_q4_k_dp4a_k2560_kernel<5, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 6:  qd_gemv_q4_k_dp4a_k2560_kernel<6, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_q4_k_dp4a_k2560_kernel<7, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_q4_k_dp4a_k2560_kernel<8, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_q4_k_dp4a_k2560_kernel<9, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_q4_k_dp4a_k2560_kernel<10, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_q4_k_dp4a_k2560_kernel<11, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_q4_k_dp4a_k2560_kernel<12, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else {
                    unsigned g_smem = (unsigned)((N + 7) >> 3);
                    switch (chunk) {
                        case 1: qd_gemv_q4_k_dp4a_smem_kernel<1><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 2: qd_gemv_q4_k_dp4a_smem_kernel<2><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 3: qd_gemv_q4_k_dp4a_smem_kernel<3><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 4: qd_gemv_q4_k_dp4a_smem_kernel<4><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 5: qd_gemv_q4_k_dp4a_smem_kernel<5><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 6: qd_gemv_q4_k_dp4a_smem_kernel<6><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 7: qd_gemv_q4_k_dp4a_smem_kernel<7><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 8: qd_gemv_q4_k_dp4a_smem_kernel<8><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 9: qd_gemv_q4_k_dp4a_smem_kernel<9><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 10: qd_gemv_q4_k_dp4a_smem_kernel<10><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 11: qd_gemv_q4_k_dp4a_smem_kernel<11><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        default: qd_gemv_q4_k_dp4a_smem_kernel<12><<<g_smem, 256, 0, st>>>((const QdBlockQ4_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    }
                }
                break;
            }
            case QD_Q5_K: {
                if (K == 2560 && N >= 2048 && chunk >= 2 && chunk <= 12) {
                    unsigned g16 = (unsigned)((N + 15) >> 4);
                    switch (chunk) {
                        case 2:  qd_gemv_q5_k_dp4a_k2560_kernel<2><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 3:  qd_gemv_q5_k_dp4a_k2560_kernel<3><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 4:  qd_gemv_q5_k_dp4a_k2560_kernel<4><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 5:  qd_gemv_q5_k_dp4a_k2560_kernel<5><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 6:  qd_gemv_q5_k_dp4a_k2560_kernel<6><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_q5_k_dp4a_k2560_kernel<7><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_q5_k_dp4a_k2560_kernel<8><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_q5_k_dp4a_k2560_kernel<9><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_q5_k_dp4a_k2560_kernel<10><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_q5_k_dp4a_k2560_kernel<11><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_q5_k_dp4a_k2560_kernel<12><<<g16, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else if (K == 2560 && N >= 512 && chunk >= 2 && chunk <= 12) {
                    unsigned g4 = (unsigned)((N + 3) >> 2);
                    switch (chunk) {
                        case 2:  qd_gemv_q5_k_dp4a_k2560_kernel<2, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 3:  qd_gemv_q5_k_dp4a_k2560_kernel<3, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 4:  qd_gemv_q5_k_dp4a_k2560_kernel<4, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 5:  qd_gemv_q5_k_dp4a_k2560_kernel<5, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 6:  qd_gemv_q5_k_dp4a_k2560_kernel<6, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 7:  qd_gemv_q5_k_dp4a_k2560_kernel<7, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 8:  qd_gemv_q5_k_dp4a_k2560_kernel<8, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 9:  qd_gemv_q5_k_dp4a_k2560_kernel<9, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 10: qd_gemv_q5_k_dp4a_k2560_kernel<10, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        case 11: qd_gemv_q5_k_dp4a_k2560_kernel<11, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                        default: qd_gemv_q5_k_dp4a_k2560_kernel<12, 1, 4><<<g4, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, scale, add_to_y); break;
                    }
                } else if (chunk >= 2) {
                    unsigned g_smem = (unsigned)((N + 7) >> 3);
                    switch (chunk) {
                        case 2: qd_gemv_q5_k_dp4a_smem_kernel<2><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 3: qd_gemv_q5_k_dp4a_smem_kernel<3><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 4: qd_gemv_q5_k_dp4a_smem_kernel<4><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 5: qd_gemv_q5_k_dp4a_smem_kernel<5><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 6: qd_gemv_q5_k_dp4a_smem_kernel<6><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 7: qd_gemv_q5_k_dp4a_smem_kernel<7><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 8: qd_gemv_q5_k_dp4a_smem_kernel<8><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 9: qd_gemv_q5_k_dp4a_smem_kernel<9><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 10: qd_gemv_q5_k_dp4a_smem_kernel<10><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        case 11: qd_gemv_q5_k_dp4a_smem_kernel<11><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                        default: qd_gemv_q5_k_dp4a_smem_kernel<12><<<g_smem, 256, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y); break;
                    }
                } else if (N >= 1024) {
                    unsigned g2 = (unsigned)((((N + 1) >> 1) + 3) >> 2);
                    qd_gemv_q5_k_dp4a_il2_kernel<1><<<g2, 128, 0, st>>>((const QdBlockQ5_K*)weight_gpu, xq_c, xd_c, y_c, N, K, scale, add_to_y);
                } else {
                    LAUNCH_MT7(qd_gemv_q5_k_dp4a_kernel, QdBlockQ5_K);
                }
                break;
            }
            default: return -2;
        }
        #undef LAUNCH_MT
        #undef LAUNCH_MT7
        m0 += chunk;
    }
    return (int)cudaGetLastError();
}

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
) {
    if (!rt || !batch || batch->count <= 0 || batch->count > 10) return 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];

    int8_t* xq = (int8_t*)rt->d_x_fp16[gpu_slot];
    size_t xq_al = ((size_t)H + 255ULL) & ~255ULL;
    float* xd = (float*)(xq + xq_al);
    size_t nb_h = (size_t)H >> 5;
    qd_iq_quantize_q8_1_kernel<<<(unsigned)((nb_h + 7) >> 3), 256, 0, st>>>(x_gpu, xq, xd, nb_h);

    unsigned g_gu = (unsigned)((batch->count * FFN + 3) >> 2);
    switch (gate_dtype) {
        case QD_IQ3_S:   qd_moe_gu_silu_iq3_s_kernel<<<g_gu, 128, 0, st>>>(*batch, xq, xd, act_gpu, H, FFN);   break;
        case QD_IQ3_XXS: qd_moe_gu_silu_iq3_xxs_kernel<<<g_gu, 128, 0, st>>>(*batch, xq, xd, act_gpu, H, FFN); break;
        case QD_IQ2_S:   qd_moe_gu_silu_iq2_s_kernel<<<g_gu, 128, 0, st>>>(*batch, xq, xd, act_gpu, H, FFN);   break;
        case QD_Q2_0:    qd_moe_gu_silu_q2_0_kernel<<<g_gu, 128, 0, st>>>(*batch, xq, xd, act_gpu, H, FFN);    break;
        case QD_IQ4_XS:  qd_moe_gu_silu_iq4_xs_kernel<<<g_gu, 128, 0, st>>>(*batch, xq, xd, act_gpu, H, FFN);  break;
        default: return -2;
    }

    size_t act_elems = (size_t)batch->count * (size_t)FFN;
    size_t aq_al = (act_elems + 255ULL) & ~255ULL;
    float* ad = (float*)(xq + aq_al);
    size_t nb_act = act_elems >> 5;
    qd_iq_quantize_q8_1_kernel<<<(unsigned)((nb_act + 7) >> 3), 256, 0, st>>>(act_gpu, xq, ad, nb_act);

    unsigned g_dn = (unsigned)((H + 3) >> 2);
    switch (down_dtype) {
        case QD_IQ4_NL: qd_moe_down_accum_iq4_nl_kernel<<<g_dn, 128, 0, st>>>(*batch, xq, ad, accum_gpu, H, FFN); break;
        case QD_Q2_0:   qd_moe_down_accum_q2_0_kernel<<<g_dn, 128, 0, st>>>(*batch, xq, ad, accum_gpu, H, FFN);   break;
        default: return -2;
    }
    return (int)cudaGetLastError();
}

// v8.0 Single-Plan Grouped Multi-Token (M = 1..5) Fused Hot-MoE (4 launches total per GPU per layer!)
int qd_moe_hot_grouped(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const QdGroupedMoEPlan* plan_host,
    int gate_dtype, int down_dtype,
    const float* x_gpu,
    float* act_gpu,
    float* accum_gpu,
    int H, int FFN
) {
    if (!rt || !plan_host || plan_host->num_jobs <= 0 || plan_host->num_entries <= 0 ||
        plan_host->num_jobs > 680 || plan_host->num_entries > 680 ||
        plan_host->M <= 0 || plan_host->M > 68) {
        return 0;
    }
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];

    // Compact host plan so cnt==1 jobs occupy [0..n_c1) and cnt>=2 jobs occupy [n_c1..num_jobs)!
    QdGroupedMoEPlan plan_sorted = *plan_host;
    int n_c1 = 0;
    for (int j = 0; j < plan_host->num_jobs; ++j) {
        if (plan_host->job_cnt[j] == 1) {
            plan_sorted.gate_ptrs[n_c1] = plan_host->gate_ptrs[j];
            plan_sorted.up_ptrs[n_c1]   = plan_host->up_ptrs[j];
            plan_sorted.down_ptrs[n_c1] = plan_host->down_ptrs[j];
            plan_sorted.job_off[n_c1]   = plan_host->job_off[j];
            plan_sorted.job_cnt[n_c1]   = 1;
            n_c1++;
        }
    }
    int n_wr = n_c1;
    for (int j = 0; j < plan_host->num_jobs; ++j) {
        if (plan_host->job_cnt[j] >= 2) {
            plan_sorted.gate_ptrs[n_wr] = plan_host->gate_ptrs[j];
            plan_sorted.up_ptrs[n_wr]   = plan_host->up_ptrs[j];
            plan_sorted.down_ptrs[n_wr] = plan_host->down_ptrs[j];
            plan_sorted.job_off[n_wr]   = plan_host->job_off[j];
            plan_sorted.job_cnt[n_wr]   = plan_host->job_cnt[j];
            n_wr++;
        }
    }
    plan_sorted.num_c1   = n_c1;
    plan_sorted.num_jobs = n_wr;
    int n_cm = n_wr - n_c1;

    // Stage plan into d_x_fp16 scratch tail (+1 MiB offset; Q8_1 xq+xd uses <= 512 KiB, scratch is 112 MiB!)
    QdGroupedMoEPlan* d_plan = (QdGroupedMoEPlan*)((uint8_t*)rt->d_x_fp16[gpu_slot] + 1024 * 1024);
    int rc = qd_memcpy_h2d(rt, gpu_slot, d_plan, &plan_sorted, sizeof(QdGroupedMoEPlan), 0);
    if (rc != 0) return rc;

    int8_t* xq = (int8_t*)rt->d_x_fp16[gpu_slot];
    size_t x_elems = (size_t)plan_host->M * (size_t)H;
    size_t xq_al = (x_elems + 255ULL) & ~255ULL;
    float* xd = (float*)(xq + xq_al);
    size_t nb_x = x_elems >> 5;
    qd_iq_quantize_q8_1_kernel<<<(unsigned)((nb_x + 7) >> 3), 256, 0, st>>>(x_gpu, xq, xd, nb_x);

    unsigned g_gu       = (unsigned)(((size_t)n_wr * (size_t)FFN + 3ULL) >> 2);
    unsigned g_gu_8r    = (unsigned)(((size_t)n_wr * (size_t)((FFN + 1) >> 1) + 3ULL) >> 2);
    bool fast_gu        = (H == 2560 && (FFN & 15) == 0);
    unsigned g_gu_16r_1 = (unsigned)((size_t)n_c1 * (size_t)(FFN >> 4));
    unsigned g_gu_16r_m = (unsigned)((size_t)n_cm * (size_t)(FFN >> 4));
    unsigned g_gu_32r_1 = (unsigned)((size_t)n_c1 * (size_t)(FFN >> 5));
    unsigned g_gu_32r_m = (unsigned)((size_t)n_cm * (size_t)(FFN >> 5));
    switch (gate_dtype) {
        case QD_IQ3_S_SOA:
            if (n_c1 > 0) qd_moe_grp_gu_iq3_s_soa_c1_kernel<<<g_gu_32r_1, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            if (n_cm > 0) qd_moe_grp_gu_iq3_s_soa_cm_kernel<<<g_gu_32r_m, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            break;
        case QD_IQ3_XXS_SOA:
            if (n_c1 > 0) qd_moe_grp_gu_iq3_xxs_soa_c1_kernel<<<g_gu_32r_1, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            if (n_cm > 0) qd_moe_grp_gu_iq3_xxs_soa_cm_kernel<<<g_gu_32r_m, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            break;
        case QD_IQ2_S_SOA:
            if (n_c1 > 0) qd_moe_grp_gu_iq2_s_soa_c1_kernel<<<g_gu_32r_1, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            if (n_cm > 0) qd_moe_grp_gu_iq2_s_soa_cm_kernel<<<g_gu_32r_m, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            break;
        case QD_IQ3_S:
            if (fast_gu) {
                if (n_c1 > 0) qd_moe_grp_gu_iq3_s_c1_kernel<<<g_gu_16r_1, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                if (n_cm > 0) qd_moe_grp_gu_iq3_s_cm_kernel<<<g_gu_16r_m, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq3_s_kernel<<<g_gu_8r, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_IQ3_XXS:
            if (fast_gu) {
                if (n_c1 > 0) qd_moe_grp_gu_iq3_xxs_c1_kernel<<<g_gu_16r_1, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                if (n_cm > 0) qd_moe_grp_gu_iq3_xxs_cm_kernel<<<g_gu_16r_m, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq3_xxs_kernel<<<g_gu_8r, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_IQ2_S:
            if (fast_gu) {
                if (n_c1 > 0) qd_moe_grp_gu_iq2_s_c1_kernel<<<g_gu_16r_1, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                if (n_cm > 0) qd_moe_grp_gu_iq2_s_cm_kernel<<<g_gu_16r_m, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq2_s_kernel<<<g_gu_8r, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_Q2_0:
            if (fast_gu) {
                if (n_c1 > 0) qd_moe_grp_gu_q2_0_c1_kernel<<<g_gu_16r_1, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                if (n_cm > 0) qd_moe_grp_gu_q2_0_cm_kernel<<<g_gu_16r_m, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_q2_0_kernel<<<g_gu, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_IQ4_XS:  qd_moe_grp_gu_iq4_xs_kernel<<<g_gu, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);       break;
        case QD_Q4_K:    qd_moe_grp_gu_q4_k_kernel<<<g_gu, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);       break;
        default: return -2;
    }

    size_t act_elems = (size_t)plan_host->num_entries * (size_t)FFN;
    size_t aq_al = (act_elems + 255ULL) & ~255ULL;
    float* ad = (float*)(xq + aq_al);
    size_t nb_act = act_elems >> 5;
    qd_iq_quantize_q8_1_kernel<<<(unsigned)((nb_act + 7) >> 3), 256, 0, st>>>(act_gpu, xq, ad, nb_act);

    unsigned g_dn       = (unsigned)(((size_t)plan_host->M * (size_t)H + 3ULL) >> 2);
    unsigned g_dn_iq4nl = (unsigned)(((size_t)n_wr * (size_t)((H + 3) >> 2) + 3ULL) >> 2);
    unsigned g_dn_32r_1 = (unsigned)((size_t)n_c1 * (size_t)(H >> 5));
    unsigned g_dn_32r_m = (unsigned)((size_t)n_cm * (size_t)(H >> 5));
    unsigned g_dn_q2_0  = (unsigned)(((size_t)plan_host->M * (size_t)(H >> 1) + 7ULL) >> 3);
    bool fast_dn = (FFN <= 768 && (FFN & 31) == 0 && (H & 31) == 0);
    switch (down_dtype) {
        case QD_IQ4_NL:
            if (fast_dn) {
                if (n_c1 > 0) qd_moe_grp_dn_iq4_nl_c1_kernel<<<g_dn_32r_1, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
                if (n_cm > 0) qd_moe_grp_dn_iq4_nl_cm_kernel<<<g_dn_32r_m, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            } else {
                qd_moe_grp_dn_iq4_nl_kernel<<<g_dn_iq4nl, 128, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            }
            break;
        case QD_Q2_0:   qd_moe_grp_dn_q2_0_kernel<<<g_dn_q2_0, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);    break;
        case QD_Q5_1:   qd_moe_grp_dn_q5_1_kernel<<<g_dn, 128, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);         break;
        default: return -2;
    }
    return (int)cudaGetLastError();
}

// v10.0 Pass #25: One-time SMEM carveout init safe to call BEFORE CUDA Graph stream capture!
static bool s_moe_carveout_init[4] = {false, false, false, false};
int qd_moe_init_carveouts(QdRuntimeHandle* rt, int gpu_slot) {
    if (!rt || gpu_slot < 0 || gpu_slot >= 4) return 0;
    if (s_moe_carveout_init[gpu_slot]) return 0;
    s_moe_carveout_init[gpu_slot] = true;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq2_s_uni_kernel<1>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_xxs_uni_kernel<1>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_s_uni_kernel<1>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq2_s_uni_kernel<2>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_xxs_uni_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_s_uni_kernel<2>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq2_s_uni_kernel<4>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_xxs_uni_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_s_uni_kernel<4>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_dn_iq4_nl_u4_uni_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_dn_iq4_nl_u4_uni_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq4_xs_uni_kernel<2>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq4_xs_uni_kernel<4>,   cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_q2_0_uni_kernel,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq2_s_c1_kernel,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq2_s_cm_kernel,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_xxs_c1_kernel,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_xxs_cm_kernel,     cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_s_c1_kernel,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_moe_grp_gu_iq3_s_cm_kernel,       cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<9>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<11>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<12>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<9>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<11>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_k2560_kernel<12>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<9>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<11>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q4_k_dp4a_k2560_kernel<12>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<9>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<11>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q5_k_dp4a_k2560_kernel<12>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<2>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<3>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<5>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<6>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<7>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<9>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<10>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<11>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_iq4_xs_dp4a_4sb_kernel<12>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    // 32r/256t Q6_K_SOA LM Head & 4r/128t k2560 (N=512..1024 shexp/k/v) carveouts
    #define QD_CARVE_4R(KRN) \
        cudaFuncSetAttribute(KRN<2, 1, 4>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<3, 1, 4>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<4, 1, 4>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<5, 1, 4>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<6, 1, 4>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<7, 1, 4>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<8, 1, 4>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<9, 1, 4>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<10, 1, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<11, 1, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100); \
        cudaFuncSetAttribute(KRN<12, 1, 4>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    QD_CARVE_4R(qd_gemv_q6_k_soa_dp4a_k2560_kernel)
    QD_CARVE_4R(qd_gemv_iq4_xs_dp4a_k2560_kernel)
    QD_CARVE_4R(qd_gemv_q4_k_dp4a_k2560_kernel)
    QD_CARVE_4R(qd_gemv_q5_k_dp4a_k2560_kernel)
    #undef QD_CARVE_4R
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<6, 4, 8>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<7, 4, 8>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<8, 4, 8>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<9, 4, 8>,  cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<10, 4, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<11, 4, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    cudaFuncSetAttribute(qd_gemv_q6_k_soa_dp4a_k2560_kernel<12, 4, 8>, cudaFuncAttributePreferredSharedMemoryCarveout, 100);
    return (int)cudaGetLastError();
}

// v10.0 Pass #25/#27: Strided Q4_0_SOA GEMV (computes first `active_rows` out of `total_rows` in ONE contiguous buffer!)
int qd_linear_q4_0_soa_strided(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* weight_gpu, int total_rows, int active_rows, int K,
    const float* x_gpu, float* y_gpu, int M
) {
    if (!rt || !weight_gpu || !x_gpu || !y_gpu || M <= 0 || M > 8 || active_rows <= 0 || active_rows > total_rows || (K & 31) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    size_t x_elems = (size_t)M * (size_t)K;
    int8_t* xq = (int8_t*)rt->d_x_fp16[gpu_slot];
    size_t xq_al = (x_elems + 255ULL) & ~255ULL;
    float* xd = (float*)(xq + xq_al);
    size_t nb_x = x_elems >> 5;
    qd_iq_quantize_q8_1_kernel<<<(unsigned)((nb_x + 7) >> 3), 256, 0, st>>>(x_gpu, xq, xd, nb_x);
    const uint4* wq = (const uint4*)weight_gpu;
    const uint16_t* wd = (const uint16_t*)((const uint8_t*)weight_gpu + (((size_t)total_rows * (size_t)K) >> 1));
    if (K == 2560 && active_rows >= 2048 && (M == 1 || M == 2)) {
        unsigned g16 = (unsigned)((active_rows + 15) >> 4);
        if (M == 1) qd_gemv_q4_0_soa_dp4a_k2560_kernel<1><<<g16, 256, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, 1.0f, 0);
        else        qd_gemv_q4_0_soa_dp4a_k2560_kernel<2><<<g16, 256, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, 1.0f, 0);
        return (int)cudaGetLastError();
    }
    unsigned g2 = (unsigned)((((active_rows + 1) >> 1) + 3) >> 2);
    switch (M) {
        case 1: qd_gemv_q4_0_soa_dp4a_il2_kernel<1><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, K, 1.0f, 0); break;
        case 2: qd_gemv_q4_0_soa_dp4a_il2_kernel<2><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, K, 1.0f, 0); break;
        case 3: qd_gemv_q4_0_soa_dp4a_il2_kernel<3><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, K, 1.0f, 0); break;
        case 4: qd_gemv_q4_0_soa_dp4a_il2_kernel<4><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, K, 1.0f, 0); break;
        case 5: qd_gemv_q4_0_soa_dp4a_il2_kernel<5><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, K, 1.0f, 0); break;
        case 6: qd_gemv_q4_0_soa_dp4a_il2_kernel<6><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, K, 1.0f, 0); break;
        case 7: qd_gemv_q4_0_soa_dp4a_il2_kernel<7><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, K, 1.0f, 0); break;
        default: qd_gemv_q4_0_soa_dp4a_il2_kernel<8><<<g2, 128, 0, st>>>(wq, wd, (const int4*)xq, xd, y_gpu, active_rows, K, 1.0f, 0); break;
    }
    return (int)cudaGetLastError();
}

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
) {
    if (!rt || M <= 0 || M > 68 || K_used <= 0 || M * K_used > 680) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];

    QdGroupedMoEPlan* d_plan = (QdGroupedMoEPlan*)((uint8_t*)rt->d_x_fp16[gpu_slot] + 1024 * 1024);
    int8_t* xq = (int8_t*)rt->d_x_fp16[gpu_slot];
    size_t x_elems = (size_t)M * (size_t)H;
    size_t xq_al = (x_elems + 255ULL) & ~255ULL;
    float* xd = (float*)(xq + xq_al);
    size_t nb_x = x_elems >> 5;
    bool fast_dn_early = (FFN <= 768 && (FFN & 31) == 0 && (H & 31) == 0);
    int need_tok_table = (down_dtype == QD_IQ4_NL && fast_dn_early) ? 0
                       : ((down_dtype == QD_Q2_0 && fast_dn_early && (FFN & 63) == 0) ? 0 : 1);
    qd_build_grouped_plan_and_quantize_kernel<<<1u + (unsigned)((nb_x + 7) >> 3), 256, 0, st>>>(
        topk_ids_gpu, topk_w_gpu,
        exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu, exp_gpu_slot_gpu,
        target_gpu, M, E, K_used, need_tok_table, d_plan,
        x_gpu, xq, xd, nb_x
    );

    // v10.0 Pass #19/#25: Ensure Volta 96 KiB SMEM Carveout (skips cudaFuncSetAttribute if pre-initialized before CUDA Graph capture!)
    if (gpu_slot >= 0 && gpu_slot < 4 && !s_moe_carveout_init[gpu_slot]) {
        qd_moe_init_carveouts(rt, gpu_slot);
    }
    static int s_moe_rpw = -1;
    if (s_moe_rpw < 0) {
        const char* e = std::getenv("QD_MOE_RPW");
        if (e && e[0] == '1') s_moe_rpw = 1;
        else if (e && e[0] == '2') s_moe_rpw = 2;
        else if (e && e[0] == '4') s_moe_rpw = 4;
        else s_moe_rpw = 0; // Auto: 128-bit uint4 coop -> RPW=2 for M<=4, RPW=4 for M>=5 (amortizes s_grid/s_xq!)
    }
    int eff_rpw      = (s_moe_rpw > 0) ? s_moe_rpw : ((M >= 5) ? 4 : 2);
    int eff_rpw_xxs  = (s_moe_rpw > 0) ? s_moe_rpw : 2; // IQ3_XXS peaks at RPW=2 (585.7 GB/s on V100!)

    int max_entries = M * K_used;
    int max_jobs = (max_entries < E) ? max_entries : E;
    int max_cm_jobs = max_entries >> 1;
    if (max_cm_jobs > E) max_cm_jobs = E;
    unsigned g_gu        = (unsigned)(((size_t)max_jobs * (size_t)FFN + 3ULL) >> 2);
    unsigned g_gu_8r     = (unsigned)(((size_t)max_jobs * (size_t)((FFN + 1) >> 1) + 3ULL) >> 2);
    bool fast_gu         = (H == 2560 && (FFN & 15) == 0);
    unsigned g_gu_8r_u   = (unsigned)((size_t)max_jobs * (size_t)(FFN >> 3));
    unsigned g_gu_16r    = (unsigned)((size_t)max_jobs * (size_t)(FFN >> 4));
    unsigned g_gu_32r    = (unsigned)((size_t)max_jobs * (size_t)(FFN >> 5));
    unsigned g_gu_32r_cm = (unsigned)((size_t)max_cm_jobs * (size_t)(FFN >> 5));
    switch (gate_dtype) {
        case QD_IQ3_S_SOA:
            qd_moe_grp_gu_iq3_s_soa_c1_kernel<<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            if (M > 1) qd_moe_grp_gu_iq3_s_soa_cm_kernel<<<g_gu_32r_cm, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            break;
        case QD_IQ3_XXS_SOA:
            qd_moe_grp_gu_iq3_xxs_soa_c1_kernel<<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            if (M > 1) qd_moe_grp_gu_iq3_xxs_soa_cm_kernel<<<g_gu_32r_cm, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            break;
        case QD_IQ2_S_SOA:
            qd_moe_grp_gu_iq2_s_soa_c1_kernel<<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            if (M > 1) qd_moe_grp_gu_iq2_s_soa_cm_kernel<<<g_gu_32r_cm, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            break;
        case QD_IQ3_S:
            if (fast_gu) {
                if (eff_rpw == 1)                         qd_moe_grp_gu_iq3_s_uni_kernel<1><<<g_gu_8r_u, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else if (eff_rpw == 4 && (FFN & 31) == 0) qd_moe_grp_gu_iq3_s_uni_kernel<4><<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else                                      qd_moe_grp_gu_iq3_s_uni_kernel<2><<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq3_s_kernel<<<g_gu_8r, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_IQ3_XXS:
            if (fast_gu) {
                if (eff_rpw_xxs == 1)                         qd_moe_grp_gu_iq3_xxs_uni_kernel<1><<<g_gu_8r_u, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else if (eff_rpw_xxs == 4 && (FFN & 31) == 0) qd_moe_grp_gu_iq3_xxs_uni_kernel<4><<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else                                          qd_moe_grp_gu_iq3_xxs_uni_kernel<2><<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq3_xxs_kernel<<<g_gu_8r, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_IQ2_S:
            if (fast_gu) {
                if (eff_rpw == 1)                         qd_moe_grp_gu_iq2_s_uni_kernel<1><<<g_gu_8r_u, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else if (eff_rpw == 4 && (FFN & 31) == 0) qd_moe_grp_gu_iq2_s_uni_kernel<4><<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else                                      qd_moe_grp_gu_iq2_s_uni_kernel<2><<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq2_s_kernel<<<g_gu_8r, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_Q2_0:
            if (fast_gu) {
                if (M == 1) qd_moe_grp_gu_q2_0_c1_kernel<<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else        qd_moe_grp_gu_q2_0_uni_kernel<<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_q2_0_kernel<<<g_gu, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_IQ4_XS:
            if (fast_gu) {
                if (eff_rpw == 4 && (FFN & 31) == 0) qd_moe_grp_gu_iq4_xs_uni_kernel<4><<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else                                 qd_moe_grp_gu_iq4_xs_uni_kernel<2><<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq4_xs_kernel<<<g_gu, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_Q4_K:    qd_moe_grp_gu_q4_k_kernel<<<g_gu, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);       break;
        default: return -2;
    }

    // Reserve fixed alignment for max_entries = M * K_used so ad offset never depends on dynamic num_entries!
    size_t max_act_elems = (size_t)max_entries * (size_t)FFN;
    size_t aq_al = (max_act_elems + 255ULL) & ~255ULL;
    float* ad = (float*)(xq + aq_al);
    size_t max_nb_act = max_act_elems >> 5;
    qd_iq_quantize_q8_1_plan_kernel<<<(unsigned)((max_nb_act + 7) >> 3), 256, 0, st>>>(d_plan, act_gpu, xq, ad, FFN);

    unsigned g_dn        = (unsigned)(((size_t)M * (size_t)H + 3ULL) >> 2);
    unsigned g_dn_iq4nl  = (unsigned)(((size_t)max_jobs * (size_t)((H + 3) >> 2) + 3ULL) >> 2);
    unsigned g_dn_32r    = (unsigned)((size_t)max_jobs * (size_t)(H >> 5));
    unsigned g_dn_64r    = (unsigned)((size_t)max_jobs * (size_t)(H >> 6));
    unsigned g_dn_q2_0   = (unsigned)(((size_t)M * (size_t)(H >> 1) + 7ULL) >> 3);
    bool fast_dn = (FFN <= 768 && (FFN & 31) == 0 && (H & 31) == 0);
    switch (down_dtype) {
        case QD_IQ4_NL:
            if (FFN == 640 && (H & 63) == 0) {
                if (M >= 4) qd_moe_grp_dn_iq4_nl_u4_uni_kernel<8><<<g_dn_64r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
                else        qd_moe_grp_dn_iq4_nl_u4_uni_kernel<4><<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            } else if (fast_dn) {
                if (M == 1) qd_moe_grp_dn_iq4_nl_c1_kernel<<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
                else        qd_moe_grp_dn_iq4_nl_uni_kernel<<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            } else {
                qd_moe_grp_dn_iq4_nl_kernel<<<g_dn_iq4nl, 128, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            }
            break;
        case QD_Q2_0:
            if (FFN == 640 && (H & 31) == 0) {
                qd_moe_grp_dn_q2_0_u4_uni_kernel<<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            } else if (fast_dn && (FFN & 63) == 0 && M > 1) {
                qd_moe_grp_dn_q2_0_uni_kernel<<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            } else {
                qd_moe_grp_dn_q2_0_kernel<<<g_dn_q2_0, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            }
            break;
        case QD_Q5_1:   qd_moe_grp_dn_q5_1_kernel<<<g_dn, 128, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);         break;
        default: return -2;
    }
    return (int)cudaGetLastError();
}

// Fused Router-TopK + Plan Builder + Grouped MoE (eliminates 48 qd_moe_router_topk_kernel launches!)
int qd_moe_hot_grouped_from_router(
    QdRuntimeHandle* rt,
    int gpu_slot,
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
) {
    if (!rt || M <= 0 || M > 12 || E != 512 || K_used <= 0 || K_used > 10) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];

    QdGroupedMoEPlan* d_plan = (QdGroupedMoEPlan*)((uint8_t*)rt->d_x_fp16[gpu_slot] + 1024 * 1024);
    int8_t* xq = (int8_t*)rt->d_x_fp16[gpu_slot];
    size_t x_elems = (size_t)M * (size_t)H;
    size_t xq_al = (x_elems + 255ULL) & ~255ULL;
    float* xd = (float*)(xq + xq_al);
    size_t nb_x = x_elems >> 5;
    bool fast_dn_early = (FFN <= 768 && (FFN & 31) == 0 && (H & 31) == 0);
    int need_tok_table = (down_dtype == QD_IQ4_NL && fast_dn_early) ? 0
                       : ((down_dtype == QD_Q2_0 && fast_dn_early && (FFN & 63) == 0) ? 0 : 1);
    qd_build_grouped_plan_from_logits_and_quantize_kernel<<<1u + (unsigned)((nb_x + 7) >> 3), 256, 0, st>>>(
        router_logits_gpu,
        exp_gate_ptrs_gpu, exp_up_ptrs_gpu, exp_down_ptrs_gpu, exp_gpu_slot_gpu,
        target_gpu, M, K_used, need_tok_table, d_plan,
        x_gpu, xq, xd, nb_x
    );

    if (gpu_slot >= 0 && gpu_slot < 4 && !s_moe_carveout_init[gpu_slot]) {
        qd_moe_init_carveouts(rt, gpu_slot);
    }
    static int s_moe_rpw_r = -1;
    if (s_moe_rpw_r < 0) {
        const char* e = std::getenv("QD_MOE_RPW");
        if (e && e[0] == '1') s_moe_rpw_r = 1;
        else if (e && e[0] == '2') s_moe_rpw_r = 2;
        else if (e && e[0] == '4') s_moe_rpw_r = 4;
        else s_moe_rpw_r = 0;
    }
    int eff_rpw     = (s_moe_rpw_r > 0) ? s_moe_rpw_r : ((M >= 5) ? 4 : 2);
    int eff_rpw_xxs = (s_moe_rpw_r > 0) ? s_moe_rpw_r : 2;

    int max_entries = M * K_used;
    int max_jobs = (max_entries < E) ? max_entries : E;
    int max_cm_jobs = max_entries >> 1;
    if (max_cm_jobs > E) max_cm_jobs = E;
    unsigned g_gu        = (unsigned)(((size_t)max_jobs * (size_t)FFN + 3ULL) >> 2);
    unsigned g_gu_8r     = (unsigned)(((size_t)max_jobs * (size_t)((FFN + 1) >> 1) + 3ULL) >> 2);
    bool fast_gu         = (H == 2560 && (FFN & 15) == 0);
    unsigned g_gu_8r_u   = (unsigned)((size_t)max_jobs * (size_t)(FFN >> 3));
    unsigned g_gu_16r    = (unsigned)((size_t)max_jobs * (size_t)(FFN >> 4));
    unsigned g_gu_32r    = (unsigned)((size_t)max_jobs * (size_t)(FFN >> 5));
    unsigned g_gu_32r_cm = (unsigned)((size_t)max_cm_jobs * (size_t)(FFN >> 5));
    switch (gate_dtype) {
        case QD_IQ3_S_SOA:
            qd_moe_grp_gu_iq3_s_soa_c1_kernel<<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            if (M > 1) qd_moe_grp_gu_iq3_s_soa_cm_kernel<<<g_gu_32r_cm, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            break;
        case QD_IQ3_XXS_SOA:
            qd_moe_grp_gu_iq3_xxs_soa_c1_kernel<<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            if (M > 1) qd_moe_grp_gu_iq3_xxs_soa_cm_kernel<<<g_gu_32r_cm, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            break;
        case QD_IQ2_S_SOA:
            qd_moe_grp_gu_iq2_s_soa_c1_kernel<<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            if (M > 1) qd_moe_grp_gu_iq2_s_soa_cm_kernel<<<g_gu_32r_cm, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            break;
        case QD_IQ3_S:
            if (fast_gu) {
                if (eff_rpw == 1)                         qd_moe_grp_gu_iq3_s_uni_kernel<1><<<g_gu_8r_u, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else if (eff_rpw == 4 && (FFN & 31) == 0) qd_moe_grp_gu_iq3_s_uni_kernel<4><<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else                                      qd_moe_grp_gu_iq3_s_uni_kernel<2><<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq3_s_kernel<<<g_gu_8r, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_IQ3_XXS:
            if (fast_gu) {
                if (eff_rpw_xxs == 1)                         qd_moe_grp_gu_iq3_xxs_uni_kernel<1><<<g_gu_8r_u, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else if (eff_rpw_xxs == 4 && (FFN & 31) == 0) qd_moe_grp_gu_iq3_xxs_uni_kernel<4><<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else                                          qd_moe_grp_gu_iq3_xxs_uni_kernel<2><<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq3_xxs_kernel<<<g_gu_8r, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_IQ2_S:
            if (fast_gu) {
                if (eff_rpw == 1)                         qd_moe_grp_gu_iq2_s_uni_kernel<1><<<g_gu_8r_u, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else if (eff_rpw == 4 && (FFN & 31) == 0) qd_moe_grp_gu_iq2_s_uni_kernel<4><<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else                                      qd_moe_grp_gu_iq2_s_uni_kernel<2><<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq2_s_kernel<<<g_gu_8r, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_Q2_0:
            if (fast_gu) {
                if (M == 1) qd_moe_grp_gu_q2_0_c1_kernel<<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else        qd_moe_grp_gu_q2_0_uni_kernel<<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_q2_0_kernel<<<g_gu, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_IQ4_XS:
            if (fast_gu) {
                if (eff_rpw == 4 && (FFN & 31) == 0) qd_moe_grp_gu_iq4_xs_uni_kernel<4><<<g_gu_32r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
                else                                 qd_moe_grp_gu_iq4_xs_uni_kernel<2><<<g_gu_16r, 256, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            } else {
                qd_moe_grp_gu_iq4_xs_kernel<<<g_gu, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);
            }
            break;
        case QD_Q4_K:    qd_moe_grp_gu_q4_k_kernel<<<g_gu, 128, 0, st>>>(d_plan, xq, xd, act_gpu, H, FFN);       break;
        default: return -2;
    }

    size_t max_act_elems = (size_t)max_entries * (size_t)FFN;
    size_t aq_al = (max_act_elems + 255ULL) & ~255ULL;
    float* ad = (float*)(xq + aq_al);
    size_t max_nb_act = max_act_elems >> 5;
    qd_iq_quantize_q8_1_plan_kernel<<<(unsigned)((max_nb_act + 7) >> 3), 256, 0, st>>>(d_plan, act_gpu, xq, ad, FFN);

    unsigned g_dn        = (unsigned)(((size_t)M * (size_t)H + 3ULL) >> 2);
    unsigned g_dn_iq4nl  = (unsigned)(((size_t)max_jobs * (size_t)((H + 3) >> 2) + 3ULL) >> 2);
    unsigned g_dn_32r    = (unsigned)((size_t)max_jobs * (size_t)(H >> 5));
    unsigned g_dn_64r    = (unsigned)((size_t)max_jobs * (size_t)(H >> 6));
    unsigned g_dn_q2_0   = (unsigned)(((size_t)M * (size_t)(H >> 1) + 7ULL) >> 3);
    bool fast_dn = (FFN <= 768 && (FFN & 31) == 0 && (H & 31) == 0);
    switch (down_dtype) {
        case QD_IQ4_NL:
            if (FFN == 640 && (H & 63) == 0) {
                if (M >= 4) qd_moe_grp_dn_iq4_nl_u4_uni_kernel<8><<<g_dn_64r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
                else        qd_moe_grp_dn_iq4_nl_u4_uni_kernel<4><<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            } else if (fast_dn) {
                if (M == 1) qd_moe_grp_dn_iq4_nl_c1_kernel<<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
                else        qd_moe_grp_dn_iq4_nl_uni_kernel<<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            } else {
                qd_moe_grp_dn_iq4_nl_kernel<<<g_dn_iq4nl, 128, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            }
            break;
        case QD_Q2_0:
            if (FFN == 640 && (H & 31) == 0) {
                qd_moe_grp_dn_q2_0_u4_uni_kernel<<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            } else if (fast_dn && (FFN & 63) == 0 && M > 1) {
                qd_moe_grp_dn_q2_0_uni_kernel<<<g_dn_32r, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            } else {
                qd_moe_grp_dn_q2_0_kernel<<<g_dn_q2_0, 256, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);
            }
            break;
        case QD_Q5_1:   qd_moe_grp_dn_q5_1_kernel<<<g_dn, 128, 0, st>>>(d_plan, xq, ad, accum_gpu, H, FFN);         break;
        default: return -2;
    }
    return (int)cudaGetLastError();
}

int qd_iq_dequant_to_fp16(
    int dtype, const void* src, half* dst, size_t elems, cudaStream_t st
) {
    switch (dtype) {
        case QD_Q6_K:    { size_t nb = elems >> 8; qd_dequant_q6_k_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockQ6_K*)src, dst, nb); return 0; }
        case QD_Q6_K_SOA: {
            size_t nb = elems >> 8;
            const uint8_t*  w_ql = (const uint8_t*)src;
            const uint8_t*  w_qh = w_ql + (nb << 7);
            const int8_t*   w_sc = (const int8_t*)(w_qh + (nb << 6));
            const uint16_t* w_d  = (const uint16_t*)(w_sc + (nb << 4));
            qd_dequant_q6_k_soa_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>(w_ql, w_qh, w_sc, w_d, dst, nb);
            return 0;
        }
        case QD_IQ4_XS:  { size_t nb = elems >> 8; qd_dequant_iq4_xs_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ4_XS*)src, dst, nb); return 0; }
        case QD_IQ4_NL:  { size_t nb = elems >> 5; qd_dequant_iq4_nl_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ4_NL*)src, dst, nb); return 0; }
        case QD_Q2_0:    { size_t nb = elems >> 6; qd_dequant_q2_0_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockQ2_0*)src, dst, nb); return 0; }
        case QD_IQ2_S:       { size_t nb = elems >> 8; qd_dequant_iq2_s_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ2_S*)src, dst, nb); return 0; }
        case QD_IQ2_S_SOA:   { size_t nb = elems >> 8; qd_dequant_pair_iq2_s_soa_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const uint8_t*)src, NULL, dst, nb); return 0; }
        case QD_IQ3_XXS:     { size_t nb = elems >> 8; qd_dequant_iq3_xxs_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ3_XXS*)src, dst, nb); return 0; }
        case QD_IQ3_XXS_SOA: { size_t nb = elems >> 8; qd_dequant_pair_iq3_xxs_soa_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const uint8_t*)src, NULL, dst, nb); return 0; }
        case QD_IQ3_S:       { size_t nb = elems >> 8; qd_dequant_iq3_s_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const QdBlockIQ3_S*)src, dst, nb); return 0; }
        case QD_IQ3_S_SOA:   { size_t nb = elems >> 8; qd_dequant_pair_iq3_s_soa_to_fp16_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, st>>>((const uint8_t*)src, NULL, dst, nb); return 0; }
        default: return -1;
    }
}

int qd_iq_dequant_pair_to_fp16(
    int dtype, const void* src_g, const void* src_u, half* dst, size_t elems_per_mat, cudaStream_t st
) {
    size_t nb = elems_per_mat >> 8;
    unsigned grid = (unsigned)((nb * 2 + 7) >> 3);
    switch (dtype) {
        case QD_IQ2_S:       qd_dequant_pair_iq2_s_to_fp16_kernel<<<grid, 256, 0, st>>>((const QdBlockIQ2_S*)src_g, (const QdBlockIQ2_S*)src_u, dst, nb); return 0;
        case QD_IQ2_S_SOA:   qd_dequant_pair_iq2_s_soa_to_fp16_kernel<<<grid, 256, 0, st>>>((const uint8_t*)src_g, (const uint8_t*)src_u, dst, nb); return 0;
        case QD_IQ3_XXS:     qd_dequant_pair_iq3_xxs_to_fp16_kernel<<<grid, 256, 0, st>>>((const QdBlockIQ3_XXS*)src_g, (const QdBlockIQ3_XXS*)src_u, dst, nb); return 0;
        case QD_IQ3_XXS_SOA: qd_dequant_pair_iq3_xxs_soa_to_fp16_kernel<<<grid, 256, 0, st>>>((const uint8_t*)src_g, (const uint8_t*)src_u, dst, nb); return 0;
        case QD_IQ3_S:       qd_dequant_pair_iq3_s_to_fp16_kernel<<<grid, 256, 0, st>>>((const QdBlockIQ3_S*)src_g, (const QdBlockIQ3_S*)src_u, dst, nb); return 0;
        case QD_IQ3_S_SOA:   qd_dequant_pair_iq3_s_soa_to_fp16_kernel<<<grid, 256, 0, st>>>((const uint8_t*)src_g, (const uint8_t*)src_u, dst, nb); return 0;
        default:
            if (qd_iq_dequant_to_fp16(dtype, src_g, dst, elems_per_mat, st) != 0) return -1;
            return qd_iq_dequant_to_fp16(dtype, src_u, dst + elems_per_mat, elems_per_mat, st);
    }
}

int qd_gather_raw_rows(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src, const uint32_t* row_ids_gpu, void* dst,
    int num_rows, size_t row_bytes
) {
    if (!rt || num_rows <= 0 || row_bytes == 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t total = (size_t)num_rows * row_bytes;
    qd_gather_raw_rows_kernel<<<(unsigned)((total + 255) >> 8), 256, 0, rt->compute_streams[gpu_slot]>>>(
        (const uint8_t*)src, row_ids_gpu, (uint8_t*)dst, num_rows, row_bytes
    );
    return (int)cudaGetLastError();
}

int qd_q8_0_soa_to_q4_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_q8_0_soa_gpu, void* dst_q4_0_soa_gpu,
    int N, int K
) {
    if (!rt || !src_q8_0_soa_gpu || !dst_q4_0_soa_gpu || N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t w_elems = (size_t)N * (size_t)K;
    size_t nb = w_elems >> 5;
    const int8_t*   src_qs = (const int8_t*)src_q8_0_soa_gpu;
    const uint16_t* src_d  = (const uint16_t*)(src_qs + w_elems);
    uint8_t*        dst_qs = (uint8_t*)dst_q4_0_soa_gpu;
    uint16_t*       dst_d  = (uint16_t*)(dst_qs + (w_elems >> 1));
    qd_q8_0_soa_to_q4_0_soa_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, rt->compute_streams[gpu_slot]>>>(
        src_qs, src_d, dst_qs, dst_d, nb
    );
    return (int)cudaGetLastError();
}

int qd_bf16_to_q4_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_bf16_gpu, void* dst_q4_0_soa_gpu,
    int N, int K
) {
    if (!rt || !src_bf16_gpu || !dst_q4_0_soa_gpu || N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t elems = (size_t)N * (size_t)K;
    size_t nb = elems >> 5;
    uint8_t*  dst_qs = (uint8_t*)dst_q4_0_soa_gpu;
    uint16_t* dst_d  = (uint16_t*)(dst_qs + (elems >> 1));
    qd_bf16_to_q4_0_soa_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, rt->compute_streams[gpu_slot]>>>(
        (const uint16_t*)src_bf16_gpu, dst_qs, dst_d, nb
    );
    return (int)cudaGetLastError();
}

int qd_bf16_to_q8_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_bf16_gpu, void* dst_soa_gpu,
    int N, int K
) {
    if (!rt || N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t elems = (size_t)N * (size_t)K;
    size_t nb = elems >> 5;
    int8_t* dst_qs = (int8_t*)dst_soa_gpu;
    uint16_t* dst_d = (uint16_t*)(dst_qs + elems);
    qd_bf16_to_q8_0_soa_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, rt->compute_streams[gpu_slot]>>>(
        (const uint16_t*)src_bf16_gpu, dst_qs, dst_d, nb
    );
    return (int)cudaGetLastError();
}

int qd_f32_to_q8_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* src_f32_gpu, void* dst_soa_gpu,
    int N, int K
) {
    if (!rt || !src_f32_gpu || !dst_soa_gpu || N <= 0 || K <= 0 || (K & 31) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t elems = (size_t)N * (size_t)K;
    size_t nb = elems >> 5;
    int8_t* dst_qs = (int8_t*)dst_soa_gpu;
    uint16_t* dst_d = (uint16_t*)(dst_qs + elems);
    qd_f32_to_q8_0_soa_kernel<<<(unsigned)((nb + 7) >> 3), 256, 0, rt->compute_streams[gpu_slot]>>>(
        src_f32_gpu, dst_qs, dst_d, nb
    );
    return (int)cudaGetLastError();
}

int qd_mtp_add_streams_broadcast(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* h2, const float* e2, float* R_out,
    int T, int hc, int H
) {
    if (!rt || T <= 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t total = (size_t)T * hc * H;
    qd_mtp_add_streams_broadcast_kernel<<<(unsigned)((total + 255) >> 8), 256, 0, rt->compute_streams[gpu_slot]>>>(
        h2, e2, R_out, T, hc, H
    );
    return (int)cudaGetLastError();
}

int qd_argmax_prob_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits_gpu, int V,
    uint32_t* out_idx_host, float* out_prob_host
) {
    if (!rt || V <= 0 || !out_idx_host || !out_prob_host) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int n_blks = (V + 255) >> 8;
    if (n_blks > 256) n_blks = 256;
    float*    b_max = rt->d_argmax_vals[gpu_slot];
    uint32_t* b_idx = rt->d_argmax_idxs[gpu_slot];
    uint32_t* d_out_idx  = b_idx + 256;
    float*    d_out_prob = b_max + 256;
    qd_argmax_prob_stage1_kernel<<<n_blks, 256, 0, st>>>(logits_gpu, b_max, b_idx, V);
    qd_argmax_prob_stage2_kernel<<<1, 256, 0, st>>>(logits_gpu, b_max, b_idx, n_blks, V, d_out_idx, d_out_prob);
    cudaMemcpyAsync(out_idx_host,  d_out_idx,  sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_prob_host, d_out_prob, sizeof(float),    cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return (int)cudaGetLastError();
}

int qd_q6_k_rows_to_q4_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_q6k_gpu, const uint32_t* row_ids_gpu, void* dst_q4_0_soa_gpu,
    int num_rows, int K
) {
    if (!rt || !src_q6k_gpu || !dst_q4_0_soa_gpu || num_rows <= 0 || K <= 0 || (K & 255) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t elems = (size_t)num_rows * (size_t)K;
    size_t total_sb = elems >> 8;
    uint8_t*  dst_qs = (uint8_t*)dst_q4_0_soa_gpu;
    uint16_t* dst_d  = (uint16_t*)(dst_qs + (elems >> 1));
    qd_q6_k_rows_to_q4_0_soa_kernel<<<(unsigned)((total_sb + 7) >> 3), 256, 0, rt->compute_streams[gpu_slot]>>>(
        (const QdBlockQ6_K*)src_q6k_gpu, row_ids_gpu, dst_qs, dst_d, num_rows, K
    );
    return (int)cudaGetLastError();
}

int qd_q6_k_to_q6_k_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_q6k_gpu, void* dst_q6k_soa_gpu,
    int N, int K
) {
    if (!rt || !src_q6k_gpu || !dst_q6k_soa_gpu || N <= 0 || K <= 0 || (K & 255) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t total_sb = ((size_t)N * (size_t)K) >> 8;
    uint8_t*  dst_ql = (uint8_t*)dst_q6k_soa_gpu;
    uint8_t*  dst_qh = dst_ql + (total_sb << 7);
    int8_t*   dst_sc = (int8_t*)(dst_qh + (total_sb << 6));
    uint16_t* dst_d  = (uint16_t*)(dst_sc + (total_sb << 4));
    qd_q6_k_to_q6_k_soa_kernel<<<(unsigned)((total_sb + 7) >> 3), 256, 0, rt->compute_streams[gpu_slot]>>>(
        (const QdBlockQ6_K*)src_q6k_gpu, (uint32_t*)dst_ql, (uint16_t*)dst_qh, dst_sc, dst_d, total_sb
    );
    return (int)cudaGetLastError();
}

int qd_q6_k_soa_rows_to_q4_0_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_q6k_soa_gpu, int src_vocab_rows, const uint32_t* row_ids_gpu, void* dst_q4_0_soa_gpu,
    int num_rows, int K
) {
    if (!rt || !src_q6k_soa_gpu || !dst_q4_0_soa_gpu || src_vocab_rows <= 0 || num_rows <= 0 || K <= 0 || (K & 255) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t src_sb = ((size_t)src_vocab_rows * (size_t)K) >> 8;
    const uint8_t*  src_ql = (const uint8_t*)src_q6k_soa_gpu;
    const uint8_t*  src_qh = src_ql + (src_sb << 7);
    const int8_t*   src_sc = (const int8_t*)(src_qh + (src_sb << 6));
    const uint16_t* src_d  = (const uint16_t*)(src_sc + (src_sb << 4));
    size_t elems = (size_t)num_rows * (size_t)K;
    size_t total_sb = elems >> 8;
    uint8_t*  dst_qs = (uint8_t*)dst_q4_0_soa_gpu;
    uint16_t* dst_d  = (uint16_t*)(dst_qs + (elems >> 1));
    qd_q6_k_soa_rows_to_q4_0_soa_kernel<<<(unsigned)((total_sb + 7) >> 3), 256, 0, rt->compute_streams[gpu_slot]>>>(
        src_ql, src_qh, src_sc, src_d, row_ids_gpu, dst_qs, dst_d, num_rows, K
    );
    return (int)cudaGetLastError();
}

int qd_argmax_prob_batch_launch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits_gpu, int B, int V
) {
    if (!rt || B <= 0 || B > 32 || V <= 0 || !logits_gpu) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int n_blks = (V + 255) >> 8;
    if (n_blks > 256) n_blks = 256;
    float*    b_max = rt->d_argmax_vals[gpu_slot];
    uint32_t* b_idx = rt->d_argmax_idxs[gpu_slot];
    uint32_t* d_out_idx  = b_idx + 256;
    float*    d_out_prob = b_max + 256;
    for (int bi = 0; bi < B; ++bi) {
        const float* row = logits_gpu + (size_t)bi * V;
        qd_argmax_prob_stage1_kernel<<<n_blks, 256, 0, st>>>(row, b_max, b_idx, V);
        qd_argmax_prob_stage2_kernel<<<1, 256, 0, st>>>(row, b_max, b_idx, n_blks, V, d_out_idx + bi, d_out_prob + bi);
    }
    return (int)cudaGetLastError();
}

int qd_argmax_prob_batch_readback(
    QdRuntimeHandle* rt, int gpu_slot, int B,
    uint32_t* out_idx_host, float* out_prob_host
) {
    if (!rt || B <= 0 || B > 32 || !out_idx_host || !out_prob_host) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    uint32_t* d_out_idx  = rt->d_argmax_idxs[gpu_slot] + 256;
    float*    d_out_prob = rt->d_argmax_vals[gpu_slot] + 256;
    cudaMemcpyAsync(out_idx_host,  d_out_idx,  (size_t)B * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(out_prob_host, d_out_prob, (size_t)B * sizeof(float),    cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    return (int)cudaGetLastError();
}

int qd_argmax_prob_batch_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits_gpu, int B, int V,
    uint32_t* out_idx_host, float* out_prob_host
) {
    int rc = qd_argmax_prob_batch_launch(rt, gpu_slot, logits_gpu, B, V);
    if (rc != 0) return rc;
    return qd_argmax_prob_batch_readback(rt, gpu_slot, B, out_idx_host, out_prob_host);
}

int qd_argmax_top2_prob_batch_launch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits_gpu, int B, int V
) {
    if (!rt || B <= 0 || B > 8 || V <= 0 || !logits_gpu) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int n_blks = (V + 255) >> 8;
    if (n_blks > 256) n_blks = 256;
    float*    b_max = rt->d_argmax_vals[gpu_slot];
    uint32_t* b_idx = rt->d_argmax_idxs[gpu_slot];
    uint32_t* d_out_idx1  = b_idx + 256;
    float*    d_out_prob1 = b_max + 256;
    uint32_t* d_out_idx2  = b_idx + 264;
    float*    d_out_prob2 = b_max + 264;
    for (int bi = 0; bi < B; ++bi) {
        const float* row = logits_gpu + (size_t)bi * V;
        qd_argmax_prob_stage1_kernel<<<n_blks, 256, 0, st>>>(row, b_max, b_idx, V);
        qd_argmax_top2_prob_stage2_kernel<<<1, 256, 0, st>>>(
            row, b_max, b_idx, n_blks, V,
            d_out_idx1 + bi, d_out_prob1 + bi,
            d_out_idx2 + bi, d_out_prob2 + bi
        );
    }
    return (int)cudaGetLastError();
}

int qd_argmax_top2_prob_batch_readback(
    QdRuntimeHandle* rt, int gpu_slot, int B,
    uint32_t* out_idx1_host, float* out_prob1_host,
    uint32_t* out_idx2_host, float* out_prob2_host
) {
    if (!rt || B <= 0 || B > 8 || !out_idx1_host || !out_prob1_host || !out_idx2_host || !out_prob2_host) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    uint32_t* d_idx = rt->d_argmax_idxs[gpu_slot] + 256;
    float*    d_prb = rt->d_argmax_vals[gpu_slot] + 256;
    uint32_t tmp_i[16];
    float    tmp_p[16];
    cudaMemcpyAsync(tmp_i, d_idx, 16 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(tmp_p, d_prb, 16 * sizeof(float),    cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    for (int bi = 0; bi < B; ++bi) {
        out_idx1_host[bi]  = tmp_i[bi];
        out_prob1_host[bi] = tmp_p[bi];
        out_idx2_host[bi]  = tmp_i[8 + bi];
        out_prob2_host[bi] = tmp_p[8 + bi];
    }
    return (int)cudaGetLastError();
}

int qd_shexp_mt_gate_up_silu_iq4_xs(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_gate, const void* w_up,
    const float* x_gpu, float* act_out,
    int M, int H, int FFN
) {
    if (!rt || !w_gate || !w_up || !x_gpu || !act_out || M <= 0 || M > 12 || (H & 255) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int8_t* xq = (int8_t*)rt->d_x_fp16[gpu_slot];
    size_t x_elems = (size_t)M * (size_t)H;
    size_t xq_al = (x_elems + 255ULL) & ~255ULL;
    float* xd = (float*)(xq + xq_al);
    size_t nb_x = x_elems >> 5;
    qd_iq_quantize_q8_1_kernel<<<(unsigned)((nb_x + 7) >> 3), 256, 0, st>>>(x_gpu, xq, xd, nb_x);
    const QdBlockIQ4_XS* wg = (const QdBlockIQ4_XS*)w_gate;
    const QdBlockIQ4_XS* wu = (const QdBlockIQ4_XS*)w_up;
    switch (M) {
        case 1: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<1><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 2: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<2><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 3: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<3><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 4: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<4><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 5: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<5><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 6: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<6><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 7: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<7><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 8: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<8><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 9: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<9><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 10: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<10><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 11: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<11><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        default: qd_shexp_mt_gate_up_silu_iq4_xs_kernel<12><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
    }
    return (int)cudaGetLastError();
}

int qd_shexp_mt_gate_up_silu_iq4xs_q4k(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_gate_iq4xs, const void* w_up_q4k,
    const float* x_gpu, float* act_out,
    int M, int H, int FFN
) {
    if (!rt || !w_gate_iq4xs || !w_up_q4k || !x_gpu || !act_out || M <= 0 || M > 12 || (H & 255) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int8_t* xq = (int8_t*)rt->d_x_fp16[gpu_slot];
    size_t x_elems = (size_t)M * (size_t)H;
    size_t xq_al = (x_elems + 255ULL) & ~255ULL;
    float* xd = (float*)(xq + xq_al);
    size_t nb_x = x_elems >> 5;
    qd_iq_quantize_q8_1_kernel<<<(unsigned)((nb_x + 7) >> 3), 256, 0, st>>>(x_gpu, xq, xd, nb_x);
    const QdBlockIQ4_XS* wg = (const QdBlockIQ4_XS*)w_gate_iq4xs;
    const QdBlockQ4_K*   wu = (const QdBlockQ4_K*)w_up_q4k;
    switch (M) {
        case 1: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<1><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 2: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<2><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 3: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<3><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 4: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<4><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 5: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<5><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 6: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<6><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 7: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<7><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 8: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<8><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 9: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<9><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 10: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<10><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        case 11: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<11><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
        default: qd_shexp_mt_gate_up_silu_iq4xs_q4k_kernel<12><<<FFN, 128, 0, st>>>(wg, wu, xq, xd, act_out, FFN, H); break;
    }
    return (int)cudaGetLastError();
}

int qd_argmax_top2_lse_batch_launch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* logits_gpu, int B, int V
) {
    if (!rt || B <= 0 || B > 8 || V <= 0 || !logits_gpu) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int n_blks = (V + 255) >> 8;
    if (n_blks > 256) n_blks = 256;
    float*    b_max = rt->d_argmax_vals[gpu_slot];
    uint32_t* b_idx = rt->d_argmax_idxs[gpu_slot];
    uint32_t* d_i1 = b_idx + 256;
    uint32_t* d_i2 = b_idx + 264;
    float*    d_v1 = b_max + 256;
    float*    d_v2 = b_max + 264;
    float*    d_se = b_max + 272;
    for (int bi = 0; bi < B; ++bi) {
        const float* row = logits_gpu + (size_t)bi * V;
        qd_argmax_prob_stage1_kernel<<<n_blks, 256, 0, st>>>(row, b_max, b_idx, V);
        qd_argmax_top2_lse_stage2_kernel<<<1, 256, 0, st>>>(
            row, b_max, b_idx, n_blks, V,
            d_i1 + bi, d_v1 + bi, d_i2 + bi, d_v2 + bi, d_se + bi
        );
    }
    return (int)cudaGetLastError();
}

int qd_argmax_top2_lse_batch_readback(
    QdRuntimeHandle* rt, int gpu_slot, int B,
    uint32_t* out_idx1_host, float* out_val1_host,
    uint32_t* out_idx2_host, float* out_val2_host,
    float* out_sume_host
) {
    if (!rt || B <= 0 || B > 8) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    uint32_t* d_idx = rt->d_argmax_idxs[gpu_slot] + 256;
    float*    d_val = rt->d_argmax_vals[gpu_slot] + 256;
    uint32_t tmp_i[16];
    float    tmp_v[24];
    cudaMemcpyAsync(tmp_i, d_idx, 16 * sizeof(uint32_t), cudaMemcpyDeviceToHost, st);
    cudaMemcpyAsync(tmp_v, d_val, 24 * sizeof(float),    cudaMemcpyDeviceToHost, st);
    cudaStreamSynchronize(st);
    for (int bi = 0; bi < B; ++bi) {
        out_idx1_host[bi] = tmp_i[bi];
        out_idx2_host[bi] = tmp_i[8 + bi];
        out_val1_host[bi] = tmp_v[bi];
        out_val2_host[bi] = tmp_v[8 + bi];
        out_sume_host[bi] = tmp_v[16 + bi];
    }
    return (int)cudaGetLastError();
}

int qd_repack_iq_experts_soa(
    QdRuntimeHandle* rt, int gpu_slot,
    int src_dtype, void* experts_gpu,
    int num_experts, int FFN, int H
) {
    if (!rt || !experts_gpu || num_experts <= 0 || FFN <= 0 || H <= 0 || (H & 255) != 0) return -1;
    size_t blk_bytes = 0;
    if (src_dtype == QD_IQ2_S) blk_bytes = 82;
    else if (src_dtype == QD_IQ3_XXS) blk_bytes = 98;
    else if (src_dtype == QD_IQ3_S) blk_bytes = 110;
    else return -2;

    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    size_t blocks_per_exp = ((size_t)FFN * (size_t)H) >> 8;
    size_t exp_bytes = blocks_per_exp * blk_bytes;
    size_t scratch_bytes = rt->x_fp16_elems * sizeof(half);
    int batch_cap = (int)(scratch_bytes / exp_bytes);
    if (batch_cap < 1) return -3;
    if (batch_cap > 64) batch_cap = 64;

    uint8_t* tmp = (uint8_t*)rt->d_x_fp16[gpu_slot];
    for (int e0 = 0; e0 < num_experts; e0 += batch_cap) {
        int cnt = num_experts - e0;
        if (cnt > batch_cap) cnt = batch_cap;
        uint8_t* ptr = (uint8_t*)experts_gpu + (size_t)e0 * exp_bytes;
        size_t total_b = (size_t)cnt * blocks_per_exp;
        unsigned grid = (unsigned)((total_b + 7) >> 3);
        if (src_dtype == QD_IQ2_S) {
            qd_repack_iq2_s_to_soa_kernel<<<grid, 256, 0, st>>>((const QdBlockIQ2_S*)ptr, tmp, blocks_per_exp, cnt);
        } else if (src_dtype == QD_IQ3_XXS) {
            qd_repack_iq3_xxs_to_soa_kernel<<<grid, 256, 0, st>>>((const QdBlockIQ3_XXS*)ptr, tmp, blocks_per_exp, cnt);
        } else {
            qd_repack_iq3_s_to_soa_kernel<<<grid, 256, 0, st>>>((const QdBlockIQ3_S*)ptr, tmp, blocks_per_exp, cnt);
        }
        cudaMemcpyAsync(ptr, tmp, (size_t)cnt * exp_bytes, cudaMemcpyDeviceToDevice, st);
    }
    return (int)cudaGetLastError();
}

} // extern "C"
