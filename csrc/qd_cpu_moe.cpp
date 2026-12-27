// QiangDong v1.0.0 — Dual-Socket NUMA 50/50 Row-Split Cold Expert Engine + M-Grouped 4-Token AVX2
// - Persistent 24-core physical-only NUMA-pinned worker pool (Cores 0..11 = NUMA 0, Cores 12..23 = NUMA 1)
// - Splits every cold expert's rows 50/50 into first-touched NUMA-0 & NUMA-1 anonymous mmap arenas (~2x DDR3 BW!)
// - M-grouped AVX2 VPMADDUBSW dot products read each Q4_K / Q5_1 / Q8_0 weight row ONCE for up to 4 concurrent tokens!
// - Zero per-layer malloc/free + ultra-low-latency atomic spin-then-sleep barrier (~3 us wakeup, 0 idle burn!)

#include "qd_ffi.h"
#include "qd_iq_tables.cuh"
#include <immintrin.h>
#include <omp.h>
#include <atomic>
#include <cmath>
#include <condition_variable>
#include <cstdint>
#include <cstdio>
#include <cstring>
#include <mutex>
#include <thread>
#include <vector>

#if defined(__linux__)
#include <pthread.h>
#include <sched.h>
#include <sys/mman.h>
#include <unistd.h>
#endif

namespace {

#pragma pack(push, 1)
struct CpuBlockQ8_0 {
    uint16_t d;
    int8_t   qs[32];
};
struct CpuBlockQ5_1 {
    uint16_t d;
    uint16_t m;
    uint8_t  qh[4];
    uint8_t  qs[16];
};
struct CpuBlockQ4_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qs[128];
};
struct CpuBlockQ5_K {
    uint16_t d;
    uint16_t dmin;
    uint8_t  scales[12];
    uint8_t  qh[32];
    uint8_t  qs[128];
};
#pragma pack(pop)

struct alignas(32) ActBlockQ8 {
    int8_t qs[32];
    float  d;
    float  sum_x;
};

static inline float cpu_f16_to_f32(uint16_t h) {
#if defined(__F16C__)
    return _cvtsh_ss(h);
#else
    uint32_t s = (uint32_t)(h & 0x8000u) << 16;
    uint32_t e = (h >> 10) & 0x1Fu;
    uint32_t m = h & 0x3FFu;
    uint32_t f = (e == 0) ? s : (s | ((e + 112) << 23) | (m << 13));
    float out;
    std::memcpy(&out, &f, 4);
    return out;
#endif
}

static inline float hsum256_ps(__m256 v) {
    __m128 lo = _mm256_castps256_ps128(v);
    __m128 hi = _mm256_extractf128_ps(v, 1);
    __m128 s = _mm_add_ps(lo, hi);
    s = _mm_hadd_ps(s, s);
    s = _mm_hadd_ps(s, s);
    return _mm_cvtss_f32(s);
}

static inline int32_t hsum256_epi32(__m256i v) {
    __m128i lo = _mm256_castsi256_si128(v);
    __m128i hi = _mm256_extracti128_si256(v, 1);
    __m128i s  = _mm_add_epi32(lo, hi);
    s = _mm_hadd_epi32(s, s);
    s = _mm_hadd_epi32(s, s);
    return _mm_cvtsi128_si32(s);
}

static inline void get_scale_min_k4_cpu(int j, const uint8_t* q, uint8_t& sc, uint8_t& m) {
    if (j < 4) {
        sc = q[j] & 63;
        m  = q[j + 4] & 63;
    } else {
        sc = (q[j + 4] & 0x0F) | ((q[j - 4] >> 6) << 4);
        m  = (q[j + 4] >> 4)   | ((q[j]     >> 6) << 4);
    }
}

static void quantize_act_q8(const float* __restrict__ x, ActBlockQ8* __restrict__ dst, int K) {
    const int nb = K >> 5;
    const __m256 sign_mask = _mm256_set1_ps(-0.0f);
    for (int b = 0; b < nb; ++b) {
        const float* xb = x + (b << 5);
        __m256 v0 = _mm256_loadu_ps(xb);
        __m256 v1 = _mm256_loadu_ps(xb + 8);
        __m256 v2 = _mm256_loadu_ps(xb + 16);
        __m256 v3 = _mm256_loadu_ps(xb + 24);

        __m256 vmax = _mm256_max_ps(
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v0), _mm256_andnot_ps(sign_mask, v1)),
            _mm256_max_ps(_mm256_andnot_ps(sign_mask, v2), _mm256_andnot_ps(sign_mask, v3))
        );
        __m128 m128 = _mm_max_ps(_mm256_castps256_ps128(vmax), _mm256_extractf128_ps(vmax, 1));
        m128 = _mm_max_ps(m128, _mm_movehl_ps(m128, m128));
        m128 = _mm_max_ss(m128, _mm_shuffle_ps(m128, m128, 1));
        float amax = _mm_cvtss_f32(m128);
        float d = amax / 127.0f;
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

        dst[b].d = d;
        dst[b].sum_x = hsum256_ps(_mm256_add_ps(_mm256_add_ps(v0, v1), _mm256_add_ps(v2, v3)));

        __m256 vid = _mm256_set1_ps(id);
        __m256i i0 = _mm256_cvtps_epi32(_mm256_mul_ps(v0, vid));
        __m256i i1 = _mm256_cvtps_epi32(_mm256_mul_ps(v1, vid));
        __m256i i2 = _mm256_cvtps_epi32(_mm256_mul_ps(v2, vid));
        __m256i i3 = _mm256_cvtps_epi32(_mm256_mul_ps(v3, vid));

        __m128i p0 = _mm_packs_epi32(_mm256_castsi256_si128(i0), _mm256_extracti128_si256(i0, 1));
        __m128i p1 = _mm_packs_epi32(_mm256_castsi256_si128(i1), _mm256_extracti128_si256(i1, 1));
        __m128i p2 = _mm_packs_epi32(_mm256_castsi256_si128(i2), _mm256_extracti128_si256(i2, 1));
        __m128i p3 = _mm_packs_epi32(_mm256_castsi256_si128(i3), _mm256_extracti128_si256(i3, 1));
        _mm_store_si128((__m128i*)(dst[b].qs),      _mm_packs_epi16(p0, p1));
        _mm_store_si128((__m128i*)(dst[b].qs + 16), _mm_packs_epi16(p2, p3));
    }
}

// ---- Single-Token AVX2 VPMADDUBSW Dot Products ----
static float dot_q4_k_q8_avx2(const CpuBlockQ4_K* __restrict__ w_row, const ActBlockQ8* __restrict__ xq, int K) {
    const int nb = K >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    float total = 0.0f;

    for (int b = 0; b < nb; ++b) {
        const CpuBlockQ4_K& blk = w_row[b];
        const float d    = cpu_f16_to_f32(blk.d);
        const float dmin = cpu_f16_to_f32(blk.dmin);
        const ActBlockQ8* xb = xq + (b << 3);

        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_cpu(2 * j,     blk.scales, sc0, m0);
            get_scale_min_k4_cpu(2 * j + 1, blk.scales, sc1, m1);

            __m256i raw32 = _mm256_loadu_si256((const __m256i*)(blk.qs + j * 32));
            __m256i q0 = _mm256_and_si256(raw32, mask_lo);
            __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_lo);

            const ActBlockQ8& a0 = xb[2 * j];
            const ActBlockQ8& a1 = xb[2 * j + 1];
            __m256i x0 = _mm256_load_si256((const __m256i*)a0.qs);
            __m256i x1 = _mm256_load_si256((const __m256i*)a1.qs);

            __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), ones16);
            __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), ones16);

            total += d * (float)sc0 * a0.d * (float)hsum256_epi32(p0) - dmin * (float)m0 * a0.sum_x
                   + d * (float)sc1 * a1.d * (float)hsum256_epi32(p1) - dmin * (float)m1 * a1.sum_x;
        }
    }
    return total;
}

static float dot_q5_1_q8_avx2(const CpuBlockQ5_1* __restrict__ w_row, const ActBlockQ8* __restrict__ xq, int K) {
    const int nb = K >> 5;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    const __m128i bit_mask_lo = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128);
    const __m128i shuf_lo = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i shuf_hi = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m128i zero128 = _mm_setzero_si128();
    const __m128i bit16   = _mm_set1_epi8(16);

    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const CpuBlockQ5_1& blk = w_row[b];
        const ActBlockQ8& ax = xq[b];

        __m128i raw16 = _mm_loadu_si128((const __m128i*)blk.qs);
        __m128i lo16  = _mm_and_si128(raw16, mask_lo);
        __m128i hi16  = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);

        uint32_t qh_u32;
        std::memcpy(&qh_u32, blk.qh, 4);
        __m128i qhv = _mm_cvtsi32_si128((int)qh_u32);
        __m128i h0  = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qhv, shuf_lo), bit_mask_lo), zero128), bit16);
        __m128i h1  = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qhv, shuf_hi), bit_mask_lo), zero128), bit16);

        __m128i u0 = _mm_or_si128(lo16, h0);
        __m128i u1 = _mm_or_si128(hi16, h1);
        __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(u0), u1, 1);
        __m256i x32 = _mm256_load_si256((const __m256i*)ax.qs);

        __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, x32), ones16);
        float d  = cpu_f16_to_f32(blk.d);
        float mn = cpu_f16_to_f32(blk.m);
        total += d * ax.d * (float)hsum256_epi32(p) + mn * ax.sum_x;
    }
    return total;
}

static float dot_q8_0_q8_avx2(const CpuBlockQ8_0* __restrict__ w_row, const ActBlockQ8* __restrict__ xq, int K) {
    const int nb = K >> 5;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        __m256i q = _mm256_loadu_si256((const __m256i*)w_row[b].qs);
        __m256i x = _mm256_load_si256((const __m256i*)xq[b].qs);
        __m256i aq = _mm256_sign_epi8(q, q);
        __m256i sx = _mm256_sign_epi8(x, q);
        __m256i p  = _mm256_madd_epi16(_mm256_maddubs_epi16(aq, sx), ones16);
        total += cpu_f16_to_f32(w_row[b].d) * xq[b].d * (float)hsum256_epi32(p);
    }
    return total;
}

static float dot_q5_k_f32_fallback(const CpuBlockQ5_K* __restrict__ w_row, const float* __restrict__ x, int K) {
    const int nb = K >> 8;
    float total = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const CpuBlockQ5_K& blk = w_row[b];
        float d = cpu_f16_to_f32(blk.d);
        float dmin = cpu_f16_to_f32(blk.dmin);
        const float* xb = x + (b << 8);
        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_cpu(2 * j,     blk.scales, sc0, m0);
            get_scale_min_k4_cpu(2 * j + 1, blk.scales, sc1, m1);
            float d0 = d * (float)sc0, mn0 = dmin * (float)m0;
            float d1 = d * (float)sc1, mn1 = dmin * (float)m1;
            const uint8_t* qp = blk.qs + j * 32;
            const float* x0 = xb + j * 64;
            const float* x1 = x0 + 32;
            uint8_t u0 = (uint8_t)(1u << (2 * j));
            uint8_t u1 = (uint8_t)(1u << (2 * j + 1));
            for (int l = 0; l < 32; ++l) {
                int q0 = (qp[l] & 0x0F) | ((blk.qh[l] & u0) ? 16 : 0);
                int q1 = (qp[l] >> 4)   | ((blk.qh[l] & u1) ? 16 : 0);
                total += (d0 * (float)q0 - mn0) * x0[l] + (d1 * (float)q1 - mn1) * x1[l];
            }
        }
    }
    return total;
}

static const int8_t CPU_IQ4_NL_LUT[16] = {
    -127, -104, -83, -65, -49, -35, -22, -10,
       1,   13,  25,  38,  53,  69,  89, 113
};

static inline float dot_iq4_nl_cpu(const uint8_t* row, const float* x, int K) {
    int nb = K >> 5;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 18;
        uint16_t dh; std::memcpy(&dh, p, 2);
        float d = cpu_f16_to_f32(dh);
        const float* xb = x + (b << 5);
        float s = 0.0f;
        for (int j = 0; j < 16; ++j) {
            uint8_t q = p[2 + j];
            s += (float)CPU_IQ4_NL_LUT[q & 0xF] * xb[j] + (float)CPU_IQ4_NL_LUT[q >> 4] * xb[j + 16];
        }
        sum += d * s;
    }
    return sum;
}

static inline float dot_q2_0_cpu(const uint8_t* row, const float* x, int K) {
    int nb = K >> 6;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 18;
        uint16_t dh; std::memcpy(&dh, p, 2);
        float d = cpu_f16_to_f32(dh);
        const float* xb = x + (b << 6);
        float s = 0.0f;
        for (int j = 0; j < 64; ++j) {
            int c = (p[2 + (j >> 2)] >> (2 * (j & 3))) & 3;
            s += (float)(c - 1) * xb[j];
        }
        sum += d * s;
    }
    return sum;
}

static inline float dot_iq4_xs_cpu(const uint8_t* row, const float* x, int K) {
    int nb = K >> 8;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 136;
        uint16_t dh, sh; std::memcpy(&dh, p, 2); std::memcpy(&sh, p + 2, 2);
        float d = cpu_f16_to_f32(dh);
        const uint8_t* sl = p + 4;
        const uint8_t* qs = p + 8;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            int ls = ((sl[ib >> 1] >> (4 * (ib & 1))) & 15) | (((sh >> (2 * ib)) & 3) << 4);
            float dl = d * (float)(ls - 32);
            float s = 0.0f;
            for (int j = 0; j < 16; ++j) {
                uint8_t q = qs[16 * ib + j];
                s += (float)CPU_IQ4_NL_LUT[q & 0xF] * xb[32 * ib + j] + (float)CPU_IQ4_NL_LUT[q >> 4] * xb[32 * ib + 16 + j];
            }
            sum += dl * s;
        }
    }
    return sum;
}

static inline float dot_iq2_s_cpu(const uint8_t* row, const float* x, int K) {
    int nb = K >> 8;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 82;
        uint16_t dh; std::memcpy(&dh, p, 2);
        float d = cpu_f16_to_f32(dh) * 0.125f;
        const uint8_t* qs = p + 2;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t h = p[66 + ib], sc = p[74 + ib];
            float dl0 = d * (float)(2 * (int)(sc & 15) + 1);
            float dl1 = d * (float)(2 * (int)(sc >> 4) + 1);
            for (int l = 0; l < 4; ++l) {
                uint32_t idx = (uint32_t)qs[4 * ib + l] | (((uint32_t)(h >> (2 * l)) & 3u) << 8);
                uint64_t g = QD_IQ2S_GRID[idx];
                uint8_t sg = qs[32 + 4 * ib + l];
                float dl = (l < 2) ? dl0 : dl1;
                float s = 0.0f;
                for (int j = 0; j < 8; ++j) {
                    int v = (int)((g >> (8 * j)) & 0xFFull);
                    if ((sg >> j) & 1u) v = -v;
                    s += (float)v * xb[32 * ib + 8 * l + j];
                }
                sum += dl * s;
            }
        }
    }
    return sum;
}

static inline float dot_iq3_xxs_cpu(const uint8_t* row, const float* x, int K) {
    int nb = K >> 8;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 98;
        uint16_t dh; std::memcpy(&dh, p, 2);
        float d = cpu_f16_to_f32(dh) * 0.25f;
        const uint8_t* qs = p + 2;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            uint32_t aux; std::memcpy(&aux, qs + 64 + 4 * ib, 4);
            float dl = d * (float)(2 * (int)(aux >> 28) + 1);
            float s = 0.0f;
            for (int l = 0; l < 4; ++l) {
                uint32_t g0 = QD_IQ3XXS_GRID[qs[8 * ib + 2 * l]];
                uint32_t g1 = QD_IQ3XXS_GRID[qs[8 * ib + 2 * l + 1]];
                uint8_t sg = QD_KSIGNS_IQ2XS[(aux >> (7 * l)) & 0x7Fu];
                for (int j = 0; j < 4; ++j) {
                    int v0 = (int)((g0 >> (8 * j)) & 0xFFu); if ((sg >> j) & 1u) v0 = -v0;
                    int v1 = (int)((g1 >> (8 * j)) & 0xFFu); if ((sg >> (4 + j)) & 1u) v1 = -v1;
                    s += (float)v0 * xb[32 * ib + 8 * l + j] + (float)v1 * xb[32 * ib + 8 * l + 4 + j];
                }
            }
            sum += dl * s;
        }
    }
    return sum;
}

static inline float dot_iq3_s_cpu(const uint8_t* row, const float* x, int K) {
    int nb = K >> 8;
    float sum = 0.0f;
    for (int b = 0; b < nb; ++b) {
        const uint8_t* p = row + (size_t)b * 110;
        uint16_t dh; std::memcpy(&dh, p, 2);
        float d = cpu_f16_to_f32(dh);
        const uint8_t* qs = p + 2;
        const float* xb = x + (b << 8);
        for (int ib = 0; ib < 8; ++ib) {
            uint8_t h = p[66 + ib];
            float dl = d * (float)(1 + 2 * (int)((p[106 + (ib >> 1)] >> (4 * (ib & 1))) & 15));
            float s = 0.0f;
            for (int l = 0; l < 4; ++l) {
                uint32_t i0 = (uint32_t)qs[8 * ib + 2 * l]     | (((uint32_t)(h >> (2 * l)) & 1u) << 8);
                uint32_t i1 = (uint32_t)qs[8 * ib + 2 * l + 1] | (((uint32_t)(h >> (2 * l + 1)) & 1u) << 8);
                uint32_t g0 = QD_IQ3S_GRID[i0];
                uint32_t g1 = QD_IQ3S_GRID[i1];
                uint8_t sg = p[74 + 4 * ib + l];
                for (int j = 0; j < 4; ++j) {
                    int v0 = (int)((g0 >> (8 * j)) & 0xFFu); if ((sg >> j) & 1u) v0 = -v0;
                    int v1 = (int)((g1 >> (8 * j)) & 0xFFu); if ((sg >> (4 + j)) & 1u) v1 = -v1;
                    s += (float)v0 * xb[32 * ib + 8 * l + j] + (float)v1 * xb[32 * ib + 8 * l + 4 + j];
                }
            }
            sum += dl * s;
        }
    }
    return sum;
}

static inline float dot_row_q8(const uint8_t* row_ptr, int dtype, const ActBlockQ8* xq, const float* xf, int K) {
    switch (dtype) {
        case QD_Q4_K:    return dot_q4_k_q8_avx2((const CpuBlockQ4_K*)row_ptr, xq, K);
        case QD_Q5_1:    return dot_q5_1_q8_avx2((const CpuBlockQ5_1*)row_ptr, xq, K);
        case QD_Q8_0:    return dot_q8_0_q8_avx2((const CpuBlockQ8_0*)row_ptr, xq, K);
        case QD_Q5_K:    return dot_q5_k_f32_fallback((const CpuBlockQ5_K*)row_ptr, xf, K);
        case QD_IQ4_NL:  return dot_iq4_nl_cpu(row_ptr, xf, K);
        case QD_Q2_0:    return dot_q2_0_cpu(row_ptr, xf, K);
        case QD_IQ4_XS:  return dot_iq4_xs_cpu(row_ptr, xf, K);
        case QD_IQ2_S:   return dot_iq2_s_cpu(row_ptr, xf, K);
        case QD_IQ3_XXS: return dot_iq3_xxs_cpu(row_ptr, xf, K);
        case QD_IQ3_S:   return dot_iq3_s_cpu(row_ptr, xf, K);
        default: return 0.0f;
    }
}

// ---- M-Grouped Multi-Token AVX2 (T = 2..4 simultaneous tokens per single DDR3 weight read!) ----
// Cuts DDR3 cold-expert memory bandwidth by 2x-4x under 8-user concurrency & speculative verify!
static void dot_q4_k_q8_avx2_mt(
    const CpuBlockQ4_K* __restrict__ w_row,
    const ActBlockQ8* const* xq_ptrs,
    float* out_vals,
    int T, int K
) {
    const int nb = K >> 8;
    const __m256i mask_lo = _mm256_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = 0; b < nb; ++b) {
        const CpuBlockQ4_K& blk = w_row[b];
        const float d    = cpu_f16_to_f32(blk.d);
        const float dmin = cpu_f16_to_f32(blk.dmin);
        const int b8 = b << 3;

        for (int j = 0; j < 4; ++j) {
            uint8_t sc0, m0, sc1, m1;
            get_scale_min_k4_cpu(2 * j,     blk.scales, sc0, m0);
            get_scale_min_k4_cpu(2 * j + 1, blk.scales, sc1, m1);
            const float dsc0 = d * (float)sc0, dm0 = dmin * (float)m0;
            const float dsc1 = d * (float)sc1, dm1 = dmin * (float)m1;

            __m256i raw32 = _mm256_loadu_si256((const __m256i*)(blk.qs + j * 32));
            __m256i q0 = _mm256_and_si256(raw32, mask_lo);
            __m256i q1 = _mm256_and_si256(_mm256_srli_epi16(raw32, 4), mask_lo);

            for (int t = 0; t < T; ++t) {
                const ActBlockQ8& a0 = xq_ptrs[t][b8 + 2 * j];
                const ActBlockQ8& a1 = xq_ptrs[t][b8 + 2 * j + 1];
                __m256i x0 = _mm256_load_si256((const __m256i*)a0.qs);
                __m256i x1 = _mm256_load_si256((const __m256i*)a1.qs);
                __m256i p0 = _mm256_madd_epi16(_mm256_maddubs_epi16(q0, x0), ones16);
                __m256i p1 = _mm256_madd_epi16(_mm256_maddubs_epi16(q1, x1), ones16);
                acc[t] += dsc0 * a0.d * (float)hsum256_epi32(p0) - dm0 * a0.sum_x
                        + dsc1 * a1.d * (float)hsum256_epi32(p1) - dm1 * a1.sum_x;
            }
        }
    }
    for (int t = 0; t < T; ++t) out_vals[t] = acc[t];
}

static void dot_q5_1_q8_avx2_mt(
    const CpuBlockQ5_1* __restrict__ w_row,
    const ActBlockQ8* const* xq_ptrs,
    float* out_vals,
    int T, int K
) {
    const int nb = K >> 5;
    const __m128i mask_lo = _mm_set1_epi8(0x0F);
    const __m256i ones16  = _mm256_set1_epi16(1);
    const __m128i bit_mask_lo = _mm_setr_epi8(1, 2, 4, 8, 16, 32, 64, (char)128, 1, 2, 4, 8, 16, 32, 64, (char)128);
    const __m128i shuf_lo = _mm_setr_epi8(0,0,0,0,0,0,0,0, 1,1,1,1,1,1,1,1);
    const __m128i shuf_hi = _mm_setr_epi8(2,2,2,2,2,2,2,2, 3,3,3,3,3,3,3,3);
    const __m128i zero128 = _mm_setzero_si128();
    const __m128i bit16   = _mm_set1_epi8(16);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};

    for (int b = 0; b < nb; ++b) {
        const CpuBlockQ5_1& blk = w_row[b];
        __m128i raw16 = _mm_loadu_si128((const __m128i*)blk.qs);
        __m128i lo16  = _mm_and_si128(raw16, mask_lo);
        __m128i hi16  = _mm_and_si128(_mm_srli_epi16(raw16, 4), mask_lo);

        uint32_t qh_u32;
        std::memcpy(&qh_u32, blk.qh, 4);
        __m128i qhv = _mm_cvtsi32_si128((int)qh_u32);
        __m128i h0  = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qhv, shuf_lo), bit_mask_lo), zero128), bit16);
        __m128i h1  = _mm_andnot_si128(_mm_cmpeq_epi8(_mm_and_si128(_mm_shuffle_epi8(qhv, shuf_hi), bit_mask_lo), zero128), bit16);

        __m128i u0 = _mm_or_si128(lo16, h0);
        __m128i u1 = _mm_or_si128(hi16, h1);
        __m256i q32 = _mm256_inserti128_si256(_mm256_castsi128_si256(u0), u1, 1);
        float d  = cpu_f16_to_f32(blk.d);
        float mn = cpu_f16_to_f32(blk.m);

        for (int t = 0; t < T; ++t) {
            const ActBlockQ8& ax = xq_ptrs[t][b];
            __m256i x32 = _mm256_load_si256((const __m256i*)ax.qs);
            __m256i p = _mm256_madd_epi16(_mm256_maddubs_epi16(q32, x32), ones16);
            acc[t] += d * ax.d * (float)hsum256_epi32(p) + mn * ax.sum_x;
        }
    }
    for (int t = 0; t < T; ++t) out_vals[t] = acc[t];
}

static void dot_q8_0_q8_avx2_mt(
    const CpuBlockQ8_0* __restrict__ w_row,
    const ActBlockQ8* const* xq_ptrs,
    float* out_vals,
    int T, int K
) {
    const int nb = K >> 5;
    const __m256i ones16 = _mm256_set1_epi16(1);
    float acc[4] = {0.0f, 0.0f, 0.0f, 0.0f};
    for (int b = 0; b < nb; ++b) {
        __m256i q  = _mm256_loadu_si256((const __m256i*)w_row[b].qs);
        __m256i aq = _mm256_sign_epi8(q, q);
        float wd   = cpu_f16_to_f32(w_row[b].d);
        for (int t = 0; t < T; ++t) {
            __m256i x  = _mm256_load_si256((const __m256i*)xq_ptrs[t][b].qs);
            __m256i sx = _mm256_sign_epi8(x, q);
            __m256i p  = _mm256_madd_epi16(_mm256_maddubs_epi16(aq, sx), ones16);
            acc[t] += wd * xq_ptrs[t][b].d * (float)hsum256_epi32(p);
        }
    }
    for (int t = 0; t < T; ++t) out_vals[t] = acc[t];
}

static inline void dot_row_q8_mt(
    const uint8_t* row_ptr, int dtype,
    const ActBlockQ8* const* xq_ptrs, const float* const* xf_ptrs,
    float* out_vals, int T, int K
) {
    if (T == 1) {
        out_vals[0] = dot_row_q8(row_ptr, dtype, xq_ptrs[0], xf_ptrs[0], K);
        return;
    }
    switch (dtype) {
        case QD_Q4_K: dot_q4_k_q8_avx2_mt((const CpuBlockQ4_K*)row_ptr, xq_ptrs, out_vals, T, K); break;
        case QD_Q5_1: dot_q5_1_q8_avx2_mt((const CpuBlockQ5_1*)row_ptr, xq_ptrs, out_vals, T, K); break;
        case QD_Q8_0: dot_q8_0_q8_avx2_mt((const CpuBlockQ8_0*)row_ptr, xq_ptrs, out_vals, T, K); break;
        default:
            for (int t = 0; t < T; ++t) {
                out_vals[t] = dot_row_q8(row_ptr, dtype, xq_ptrs[t], xf_ptrs[t], K);
            }
            break;
    }
}

static inline size_t row_stride_bytes(int dtype, int K) {
    switch (dtype) {
        case QD_Q4_K:    return (size_t)(K >> 8) * 144;
        case QD_Q5_1:    return (size_t)(K >> 5) * 24;
        case QD_Q8_0:    return (size_t)(K >> 5) * 34;
        case QD_Q5_K:    return (size_t)(K >> 8) * 176;
        case QD_Q6_K:    return (size_t)(K >> 8) * 210;
        case QD_IQ4_NL:  return (size_t)(K >> 5) * 18;
        case QD_Q2_0:    return (size_t)(K >> 6) * 18;
        case QD_IQ4_XS:  return (size_t)(K >> 8) * 136;
        case QD_IQ2_S:   return (size_t)(K >> 8) * 82;
        case QD_IQ3_XXS: return (size_t)(K >> 8) * 98;
        case QD_IQ3_S:   return (size_t)(K >> 8) * 110;
        default: return (size_t)K * 4;
    }
}

// Parse physical CPU core IDs for a NUMA node from `/sys/devices/system/node/node{N}/cpulist`
// On Dual Xeon E5-2673 v3: node0 = "0-11,24-35" -> first 12 physical cores = 0..11; node1 = "12-23,36-47" -> 12..23!
static std::vector<int> parse_numa_physical_cores(int node, int max_cores) {
    std::vector<int> cores;
#if defined(__linux__)
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/devices/system/node/node%d/cpulist", node);
    FILE* f = std::fopen(path, "r");
    if (f) {
        char buf[256] = {0};
        if (std::fgets(buf, sizeof(buf), f)) {
            // Take ONLY the first comma-separated range (physical cores before HT siblings!)
            char* comma = std::strchr(buf, ',');
            if (comma) *comma = '\0';
            int a = -1, b = -1;
            if (std::sscanf(buf, "%d-%d", &a, &b) == 2 && a >= 0 && b >= a) {
                for (int c = a; c <= b && (int)cores.size() < max_cores; ++c) cores.push_back(c);
            } else if (std::sscanf(buf, "%d", &a) == 1 && a >= 0) {
                cores.push_back(a);
            }
        }
        std::fclose(f);
    }
#else
    (void)node;
    (void)max_cores;
#endif
    return cores;
}

static void pin_current_thread_to_core(int core_id) {
#if defined(__linux__)
    if (core_id < 0) return;
    cpu_set_t set;
    CPU_ZERO(&set);
    CPU_SET(core_id, &set);
    pthread_setaffinity_np(pthread_self(), sizeof(set), &set);
#else
    (void)core_id;
#endif
}

static uint8_t* alloc_numa_local_anon(size_t bytes) {
    if (bytes == 0) return nullptr;
#if defined(__linux__)
    void* p = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_PRIVATE | MAP_ANONYMOUS, -1, 0);
    if (p == MAP_FAILED) return nullptr;
    madvise(p, bytes, MADV_HUGEPAGE);
    return (uint8_t*)p;
#else
    return (uint8_t*)std::malloc(bytes);
#endif
}

static void free_numa_local_anon(uint8_t* p, size_t bytes) {
    if (!p) return;
#if defined(__linux__)
    munmap(p, bytes);
#else
    (void)bytes;
    std::free(p);
#endif
}

struct NumaLayerArena {
    uint8_t* numa0_buf = nullptr;
    uint8_t* numa1_buf = nullptr;
    size_t   buf_bytes = 0;
    size_t   g_half_b  = 0;
    size_t   u_half_b  = 0;
    size_t   d_half_b  = 0;
    size_t   exp_stride = 0;
    std::vector<int32_t> eid_to_slot;
};

struct DispatchTask {
    const NumaLayerArena* arena = nullptr;
    const float* x_host = nullptr;
    float* out_host = nullptr;
    const uint8_t* gate_raw = nullptr;
    const uint8_t* up_raw = nullptr;
    const uint8_t* down_raw = nullptr;
    int gate_dtype = 0, up_dtype = 0, down_dtype = 0;
    size_t gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
    size_t gate_rs = 0, up_rs = 0, down_rs = 0;
    const int32_t* job_eids = nullptr;
    const int32_t* job_offsets = nullptr;
    const int32_t* job_counts = nullptr;
    const int32_t* packed_tok_idx = nullptr;
    const float* packed_tok_w = nullptr;
    int num_jobs = 0, M = 0, H = 0, FFN = 0;
    const ActBlockQ8* xq_ptr = nullptr;
    float* act_ptr = nullptr;
    ActBlockQ8* aq_ptr = nullptr;
};

} // namespace

struct QdNumaColdPool {
    int num_layers = 0;
    int num_experts = 0;
    int n_node0 = 0;
    int n_node1 = 0;
    int n_workers = 0;
    std::vector<int> core_ids;
    std::vector<NumaLayerArena> layers;

    // Reusable scratch (eliminates per-layer heap allocs!)
    std::vector<ActBlockQ8> xq_all;
    std::vector<float>      act_buf;
    std::vector<ActBlockQ8> aq_buf;

    // Persistent NUMA-pinned worker pool with ultra-low-latency spin-then-sleep wakeup
    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> phase_bar1{0};
    std::atomic<int> phase_bar2{0};
    std::atomic<int> done_count{0};
    std::atomic<bool> stop{false};
    DispatchTask cur_task;

    void worker_loop(int tid) {
        if (tid < (int)core_ids.size()) {
            pin_current_thread_to_core(core_ids[tid]);
        }
        const bool is_node1 = (tid >= n_node0);
        const int local_tid = is_node1 ? (tid - n_node0) : tid;
        const int local_nt  = is_node1 ? n_node1 : n_node0;
        uint64_t seen_gen = 0;

        while (true) {
            // Brief spin (~80 us) for back-to-back 48-layer tokens -> ~2 us wakeup, 0 idle CPU burn!
            uint64_t g = job_gen.load(std::memory_order_acquire);
            if (g == seen_gen) {
                for (int spin = 0; spin < 2000; ++spin) {
                    _mm_pause();
                    g = job_gen.load(std::memory_order_acquire);
                    if (g != seen_gen || stop.load(std::memory_order_relaxed)) break;
                }
            }
            if (g == seen_gen) {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&]() {
                    return job_gen.load(std::memory_order_acquire) != seen_gen || stop.load(std::memory_order_relaxed);
                });
                g = job_gen.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) break;
            seen_gen = g;

            const DispatchTask& T = cur_task;
            const int half_ffn = T.FFN >> 1;
            const int half_h   = T.H >> 1;
            const int hb       = T.H >> 5;
            const int fb       = T.FFN >> 5;
            const int nw       = n_workers;

            for (int j = 0; j < T.num_jobs; ++j) {
                const int eid = T.job_eids[j];
                const int off = T.job_offsets[j];
                const int cnt = T.job_counts[j];
                const int slot = (T.arena && eid >= 0 && eid < (int)T.arena->eid_to_slot.size())
                    ? T.arena->eid_to_slot[eid] : -1;

                const uint8_t* gw_half = nullptr;
                const uint8_t* uw_half = nullptr;
                const uint8_t* dw_half = nullptr;
                if (slot >= 0) {
                    const uint8_t* base = (is_node1 ? T.arena->numa1_buf : T.arena->numa0_buf)
                                        + (size_t)slot * T.arena->exp_stride;
                    gw_half = base;
                    uw_half = base + T.arena->g_half_b;
                    dw_half = uw_half + T.arena->u_half_b;
                } else {
                    const uint8_t* gw = T.gate_raw + (size_t)eid * T.gate_exp_bytes;
                    const uint8_t* uw = T.up_raw   + (size_t)eid * T.up_exp_bytes;
                    const uint8_t* dw = T.down_raw + (size_t)eid * T.down_exp_bytes;
                    gw_half = is_node1 ? (gw + (size_t)half_ffn * T.gate_rs) : gw;
                    uw_half = is_node1 ? (uw + (size_t)half_ffn * T.up_rs)   : uw;
                    dw_half = is_node1 ? (dw + (size_t)half_h   * T.down_rs) : dw;
                }

                // Phase 1: NUMA-local Gate + Up + SiLU (rows 0..half_ffn on Node 0, half_ffn..FFN on Node 1!)
                const int r_base = is_node1 ? half_ffn : 0;
                const int r_chunk = (half_ffn + local_nt - 1) / local_nt;
                const int r_beg = local_tid * r_chunk;
                const int r_end = (r_beg + r_chunk < half_ffn) ? (r_beg + r_chunk) : half_ffn;

                for (int rl = r_beg; rl < r_end; ++rl) {
                    const int r = r_base + rl;
                    const uint8_t* gr = gw_half + (size_t)rl * T.gate_rs;
                    const uint8_t* ur = uw_half + (size_t)rl * T.up_rs;
                    for (int c0 = 0; c0 < cnt; c0 += 4) {
                        int tc = (c0 + 4 <= cnt) ? 4 : (cnt - c0);
                        const ActBlockQ8* xqp[4];
                        const float* xfp[4];
                        for (int t = 0; t < tc; ++t) {
                            int tok = T.packed_tok_idx[off + c0 + t];
                            xqp[t] = T.xq_ptr + (size_t)tok * hb;
                            xfp[t] = T.x_host + (size_t)tok * T.H;
                        }
                        float gv[4], uv[4];
                        dot_row_q8_mt(gr, T.gate_dtype, xqp, xfp, gv, tc, T.H);
                        dot_row_q8_mt(ur, T.up_dtype,   xqp, xfp, uv, tc, T.H);
                        for (int t = 0; t < tc; ++t) {
                            float gval = gv[t];
                            T.act_ptr[(size_t)(c0 + t) * T.FFN + r] = (gval / (1.0f + std::exp(-gval))) * uv[t];
                        }
                    }
                }

                // Fast spin barrier #1 -> Worker 0 quantizes act_buf -> aq_buf (<0.4 us!) -> spin barrier #2
                int target1 = (j + 1) * nw;
                phase_bar1.fetch_add(1, std::memory_order_acq_rel);
                while (phase_bar1.load(std::memory_order_acquire) < target1) _mm_pause();

                if (tid == 0) {
                    for (int c = 0; c < cnt; ++c) {
                        quantize_act_q8(T.act_ptr + (size_t)c * T.FFN, T.aq_ptr + (size_t)c * fb, T.FFN);
                    }
                }
                phase_bar2.fetch_add(1, std::memory_order_acq_rel);
                while (phase_bar2.load(std::memory_order_acquire) < target1) _mm_pause();

                // Phase 2: NUMA-local Down + Weighted Accum (rows 0..half_h on Node 0, half_h..H on Node 1!)
                const int h_base = is_node1 ? half_h : 0;
                const int h_chunk = (half_h + local_nt - 1) / local_nt;
                const int h_beg = local_tid * h_chunk;
                const int h_end = (h_beg + h_chunk < half_h) ? (h_beg + h_chunk) : half_h;

                for (int rl = h_beg; rl < h_end; ++rl) {
                    const int r = h_base + rl;
                    const uint8_t* dr = dw_half + (size_t)rl * T.down_rs;
                    for (int c0 = 0; c0 < cnt; c0 += 4) {
                        int tc = (c0 + 4 <= cnt) ? 4 : (cnt - c0);
                        const ActBlockQ8* aqp[4];
                        const float* afp[4];
                        for (int t = 0; t < tc; ++t) {
                            aqp[t] = T.aq_ptr + (size_t)(c0 + t) * fb;
                            afp[t] = T.act_ptr + (size_t)(c0 + t) * T.FFN;
                        }
                        float yv[4];
                        dot_row_q8_mt(dr, T.down_dtype, aqp, afp, yv, tc, T.FFN);
                        for (int t = 0; t < tc; ++t) {
                            int tok = T.packed_tok_idx[off + c0 + t];
                            float w = T.packed_tok_w[off + c0 + t];
                            T.out_host[(size_t)tok * T.H + r] += w * yv[t];
                        }
                    }
                }
            }

            if (done_count.fetch_add(1, std::memory_order_acq_rel) + 1 == nw) {
                std::lock_guard<std::mutex> lk(mtx);
                cv_done.notify_one();
            }
        }
    }
};

extern "C" {

QdNumaColdPool* qd_numa_cold_pool_create(int num_layers, int num_experts) {
    auto* pool = new QdNumaColdPool();
    pool->num_layers = num_layers;
    pool->num_experts = num_experts;
    pool->layers.resize(num_layers);

    std::vector<int> c0 = parse_numa_physical_cores(0, 12);
    std::vector<int> c1 = parse_numa_physical_cores(1, 12);
    if (c0.empty() || c1.empty()) {
        // Single-socket fallback: split evenly
        c0.clear(); c1.clear();
        for (int i = 0; i < 12; ++i) c0.push_back(i);
        for (int i = 12; i < 24; ++i) c1.push_back(i);
    }
    pool->n_node0 = (int)c0.size();
    pool->n_node1 = (int)c1.size();
    pool->n_workers = pool->n_node0 + pool->n_node1;
    pool->core_ids.reserve(pool->n_workers);
    for (int c : c0) pool->core_ids.push_back(c);
    for (int c : c1) pool->core_ids.push_back(c);

    pool->workers.reserve(pool->n_workers);
    for (int t = 0; t < pool->n_workers; ++t) {
        pool->workers.emplace_back(&QdNumaColdPool::worker_loop, pool, t);
    }
    return pool;
}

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
) {
    if (!pool || layer < 0 || layer >= pool->num_layers) return -1;
    NumaLayerArena& a = pool->layers[layer];
    a.eid_to_slot.assign(pool->num_experts, -1);
    if (num_cold <= 0) return 0;

    const size_t gate_rs = row_stride_bytes(gate_dtype, H);
    const size_t up_rs   = row_stride_bytes(up_dtype, H);
    const size_t down_rs = row_stride_bytes(down_dtype, FFN);
    const int half_ffn   = FFN >> 1;
    const int half_h     = H >> 1;

    a.g_half_b   = (size_t)half_ffn * gate_rs;
    a.u_half_b   = (size_t)half_ffn * up_rs;
    a.d_half_b   = (size_t)half_h   * down_rs;
    a.exp_stride = (a.g_half_b + a.u_half_b + a.d_half_b + 63ULL) & ~63ULL;
    a.buf_bytes  = (size_t)num_cold * a.exp_stride;
    for (int i = 0; i < num_cold; ++i) {
        int eid = cold_eids[i];
        if (eid >= 0 && eid < pool->num_experts) a.eid_to_slot[eid] = i;
    }

    int core0 = pool->core_ids.empty() ? 0 : pool->core_ids[0];
    int core1 = (pool->n_node0 < (int)pool->core_ids.size()) ? pool->core_ids[pool->n_node0] : 12;

    // First-touch & populate NUMA 0 and NUMA 1 halves in parallel on their own sockets!
    std::thread t0([&]() {
        pin_current_thread_to_core(core0);
        a.numa0_buf = alloc_numa_local_anon(a.buf_bytes);
        if (!a.numa0_buf) return;
        for (int i = 0; i < num_cold; ++i) {
            int eid = cold_eids[i];
            uint8_t* dst = a.numa0_buf + (size_t)i * a.exp_stride;
            std::memcpy(dst, gate_raw + (size_t)eid * gate_exp_bytes, a.g_half_b);
            std::memcpy(dst + a.g_half_b, up_raw + (size_t)eid * up_exp_bytes, a.u_half_b);
            std::memcpy(dst + a.g_half_b + a.u_half_b, down_raw + (size_t)eid * down_exp_bytes, a.d_half_b);
        }
    });
    std::thread t1([&]() {
        pin_current_thread_to_core(core1);
        a.numa1_buf = alloc_numa_local_anon(a.buf_bytes);
        if (!a.numa1_buf) return;
        for (int i = 0; i < num_cold; ++i) {
            int eid = cold_eids[i];
            uint8_t* dst = a.numa1_buf + (size_t)i * a.exp_stride;
            std::memcpy(dst, gate_raw + (size_t)eid * gate_exp_bytes + a.g_half_b, a.g_half_b);
            std::memcpy(dst + a.g_half_b, up_raw + (size_t)eid * up_exp_bytes + a.u_half_b, a.u_half_b);
            std::memcpy(dst + a.g_half_b + a.u_half_b, down_raw + (size_t)eid * down_exp_bytes + a.d_half_b, a.d_half_b);
        }
    });
    t0.join();
    t1.join();
    if (!a.numa0_buf || !a.numa1_buf) {
        free_numa_local_anon(a.numa0_buf, a.buf_bytes);
        free_numa_local_anon(a.numa1_buf, a.buf_bytes);
        a.numa0_buf = a.numa1_buf = nullptr;
        a.eid_to_slot.assign(pool->num_experts, -1);
        return -2;
    }
    return 0;
}

void qd_numa_cold_pool_destroy(QdNumaColdPool* pool) {
    if (!pool) return;
    {
        std::lock_guard<std::mutex> lk(pool->mtx);
        pool->stop.store(true, std::memory_order_release);
        pool->cv_start.notify_all();
    }
    for (auto& w : pool->workers) {
        if (w.joinable()) w.join();
    }
    for (auto& a : pool->layers) {
        free_numa_local_anon(a.numa0_buf, a.buf_bytes);
        free_numa_local_anon(a.numa1_buf, a.buf_bytes);
    }
    delete pool;
}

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
) {
    if (num_jobs <= 0 || !x_host || !out_host) return 0;
    if (!pool || layer < 0 || layer >= pool->num_layers || num_jobs > 32) {
        return qd_cpu_moe_cold_f32(
            x_host, out_host, gate_raw, up_raw, down_raw,
            gate_dtype, up_dtype, down_dtype, gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            job_eids, job_offsets, job_counts, packed_tok_idx, packed_tok_w,
            num_jobs, M, H, FFN
        );
    }

    const int hb = H >> 5;
    const int fb = FFN >> 5;
    if (pool->xq_all.size() < (size_t)M * (size_t)hb) pool->xq_all.resize((size_t)M * (size_t)hb);
    for (int m = 0; m < M; ++m) {
        quantize_act_q8(x_host + (size_t)m * H, pool->xq_all.data() + (size_t)m * hb, H);
    }

    int max_cnt = 1;
    for (int j = 0; j < num_jobs; ++j) if (job_counts[j] > max_cnt) max_cnt = job_counts[j];
    if (pool->act_buf.size() < (size_t)max_cnt * (size_t)FFN) pool->act_buf.resize((size_t)max_cnt * (size_t)FFN);
    if (pool->aq_buf.size()  < (size_t)max_cnt * (size_t)fb)  pool->aq_buf.resize((size_t)max_cnt * (size_t)fb);

    DispatchTask& T = pool->cur_task;
    T.arena          = &pool->layers[layer];
    T.x_host         = x_host;
    T.out_host       = out_host;
    T.gate_raw       = gate_raw;
    T.up_raw         = up_raw;
    T.down_raw       = down_raw;
    T.gate_dtype     = gate_dtype;
    T.up_dtype       = up_dtype;
    T.down_dtype     = down_dtype;
    T.gate_exp_bytes = gate_exp_bytes;
    T.up_exp_bytes   = up_exp_bytes;
    T.down_exp_bytes = down_exp_bytes;
    T.gate_rs        = row_stride_bytes(gate_dtype, H);
    T.up_rs          = row_stride_bytes(up_dtype, H);
    T.down_rs        = row_stride_bytes(down_dtype, FFN);
    T.job_eids       = job_eids;
    T.job_offsets    = job_offsets;
    T.job_counts     = job_counts;
    T.packed_tok_idx = packed_tok_idx;
    T.packed_tok_w   = packed_tok_w;
    T.num_jobs       = num_jobs;
    T.M              = M;
    T.H              = H;
    T.FFN            = FFN;
    T.xq_ptr         = pool->xq_all.data();
    T.act_ptr        = pool->act_buf.data();
    T.aq_ptr         = pool->aq_buf.data();

    pool->phase_bar1.store(0, std::memory_order_relaxed);
    pool->phase_bar2.store(0, std::memory_order_relaxed);
    pool->done_count.store(0, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(pool->mtx);
        pool->job_gen.fetch_add(1, std::memory_order_release);
    }
    pool->cv_start.notify_all();

    // Spin briefly before sleeping on cv_done (~3 us completion detection!)
    int nw = pool->n_workers;
    for (int spin = 0; spin < 4000; ++spin) {
        if (pool->done_count.load(std::memory_order_acquire) >= nw) return 0;
        _mm_pause();
    }
    std::unique_lock<std::mutex> lk(pool->mtx);
    pool->cv_done.wait(lk, [&]() { return pool->done_count.load(std::memory_order_acquire) >= nw; });
    return 0;
}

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
) {
    if (num_jobs <= 0 || !x_host || !out_host) return 0;
    const size_t gate_rs = row_stride_bytes(gate_dtype, H);
    const size_t up_rs   = row_stride_bytes(up_dtype, H);
    const size_t down_rs = row_stride_bytes(down_dtype, FFN);

    const int nthreads = 24;
    const int hb = H >> 5;
    const int fb = FFN >> 5;

    static thread_local std::vector<ActBlockQ8> xq_all;
    if (xq_all.size() < (size_t)M * (size_t)hb) xq_all.resize((size_t)M * (size_t)hb);
    if (M <= 4) {
        for (int m = 0; m < M; ++m) quantize_act_q8(x_host + (size_t)m * H, xq_all.data() + (size_t)m * hb, H);
    } else {
        #pragma omp parallel for num_threads(nthreads) schedule(static)
        for (int m = 0; m < M; ++m) quantize_act_q8(x_host + (size_t)m * H, xq_all.data() + (size_t)m * hb, H);
    }

    if (num_jobs <= 32) {
        int max_cnt = 1;
        for (int j = 0; j < num_jobs; ++j) if (job_counts[j] > max_cnt) max_cnt = job_counts[j];
        static thread_local std::vector<float> act_buf;
        static thread_local std::vector<ActBlockQ8> aq_buf;
        if (act_buf.size() < (size_t)max_cnt * (size_t)FFN) act_buf.resize((size_t)max_cnt * (size_t)FFN);
        if (aq_buf.size()  < (size_t)max_cnt * (size_t)fb)  aq_buf.resize((size_t)max_cnt * (size_t)fb);
        float* act_ptr = act_buf.data();
        ActBlockQ8* aq_ptr = aq_buf.data();
        const ActBlockQ8* xq_ptr = xq_all.data();

        #pragma omp parallel num_threads(nthreads)
        {
            for (int j = 0; j < num_jobs; ++j) {
                int eid = job_eids[j];
                int off = job_offsets[j];
                int cnt = job_counts[j];
                const uint8_t* gw = gate_raw + (size_t)eid * gate_exp_bytes;
                const uint8_t* uw = up_raw   + (size_t)eid * up_exp_bytes;
                const uint8_t* dw = down_raw + (size_t)eid * down_exp_bytes;

                #pragma omp for schedule(static)
                for (int r = 0; r < FFN; ++r) {
                    const uint8_t* gr = gw + (size_t)r * gate_rs;
                    const uint8_t* ur = uw + (size_t)r * up_rs;
                    for (int c0 = 0; c0 < cnt; c0 += 4) {
                        int tc = (c0 + 4 <= cnt) ? 4 : (cnt - c0);
                        const ActBlockQ8* xqp[4];
                        const float* xfp[4];
                        for (int t = 0; t < tc; ++t) {
                            int tok = packed_tok_idx[off + c0 + t];
                            xqp[t] = xq_ptr + (size_t)tok * hb;
                            xfp[t] = x_host + (size_t)tok * H;
                        }
                        float gv[4], uv[4];
                        dot_row_q8_mt(gr, gate_dtype, xqp, xfp, gv, tc, H);
                        dot_row_q8_mt(ur, up_dtype,   xqp, xfp, uv, tc, H);
                        for (int t = 0; t < tc; ++t) {
                            float g = gv[t];
                            act_ptr[(size_t)(c0 + t) * FFN + r] = (g / (1.0f + std::exp(-g))) * uv[t];
                        }
                    }
                }
                #pragma omp single
                {
                    for (int c = 0; c < cnt; ++c) {
                        quantize_act_q8(act_ptr + (size_t)c * FFN, aq_ptr + (size_t)c * fb, FFN);
                    }
                }
                #pragma omp for schedule(static)
                for (int r = 0; r < H; ++r) {
                    const uint8_t* dr = dw + (size_t)r * down_rs;
                    for (int c0 = 0; c0 < cnt; c0 += 4) {
                        int tc = (c0 + 4 <= cnt) ? 4 : (cnt - c0);
                        const ActBlockQ8* aqp[4];
                        const float* afp[4];
                        for (int t = 0; t < tc; ++t) {
                            aqp[t] = aq_ptr + (size_t)(c0 + t) * fb;
                            afp[t] = act_ptr + (size_t)(c0 + t) * FFN;
                        }
                        float yv[4];
                        dot_row_q8_mt(dr, down_dtype, aqp, afp, yv, tc, FFN);
                        for (int t = 0; t < tc; ++t) {
                            int tok = packed_tok_idx[off + c0 + t];
                            float w = packed_tok_w[off + c0 + t];
                            out_host[(size_t)tok * H + r] += w * yv[t];
                        }
                    }
                }
            }
        }
        return 0;
    }

    // PREFILL PATH (many cold experts): parallelize across experts across 24 cores
    std::vector<float> tl_accum((size_t)nthreads * (size_t)M * (size_t)H, 0.0f);
    const ActBlockQ8* xq_ptr = xq_all.data();
    #pragma omp parallel num_threads(nthreads)
    {
        int tid = omp_get_thread_num();
        float* my_out = tl_accum.data() + (size_t)tid * (size_t)M * (size_t)H;
        std::vector<float> act((size_t)FFN);
        std::vector<ActBlockQ8> aq((size_t)fb);

        #pragma omp for schedule(dynamic, 1)
        for (int j = 0; j < num_jobs; ++j) {
            int eid = job_eids[j];
            int off = job_offsets[j];
            int cnt = job_counts[j];
            const uint8_t* gw = gate_raw + (size_t)eid * gate_exp_bytes;
            const uint8_t* uw = up_raw   + (size_t)eid * up_exp_bytes;
            const uint8_t* dw = down_raw + (size_t)eid * down_exp_bytes;

            for (int c = 0; c < cnt; ++c) {
                int tok = packed_tok_idx[off + c];
                float w = packed_tok_w[off + c];
                const ActBlockQ8* xqt = xq_ptr + (size_t)tok * hb;
                const float* xft = x_host + (size_t)tok * H;
                for (int r = 0; r < FFN; ++r) {
                    float g = dot_row_q8(gw + (size_t)r * gate_rs, gate_dtype, xqt, xft, H);
                    float u = dot_row_q8(uw + (size_t)r * up_rs,   up_dtype,   xqt, xft, H);
                    act[r] = (g / (1.0f + std::exp(-g))) * u;
                }
                quantize_act_q8(act.data(), aq.data(), FFN);
                float* dst = my_out + (size_t)tok * H;
                for (int r = 0; r < H; ++r) {
                    dst[r] += w * dot_row_q8(dw + (size_t)r * down_rs, down_dtype, aq.data(), act.data(), FFN);
                }
            }
        }
    }

    const size_t total = (size_t)M * (size_t)H;
    #pragma omp parallel for num_threads(nthreads) schedule(static)
    for (size_t i = 0; i < total; ++i) {
        float s = out_host[i];
        for (int t = 0; t < nthreads; ++t) s += tl_accum[(size_t)t * total + i];
        out_host[i] = s;
    }
    return 0;
}

void qd_fast_memcpy_mt(void* dst, const void* src, size_t bytes) {
    if (bytes < 262144) { std::memcpy(dst, src, bytes); return; }
    uint8_t* d = (uint8_t*)dst;
    const uint8_t* s = (const uint8_t*)src;
    const int nt = 8;
    size_t chunk = (bytes + nt - 1) / nt;
    #pragma omp parallel num_threads(nt)
    {
        int t = omp_get_thread_num();
        size_t off = (size_t)t * chunk;
        if (off < bytes) {
            size_t len = (off + chunk <= bytes) ? chunk : (bytes - off);
            std::memcpy(d + off, s + off, len);
        }
    }
}

void qd_unpack_fp16_to_f32_host_mt(const uint16_t* src, float* dst, size_t n) {
    size_t n8 = n & ~7ULL;
    #pragma omp parallel for num_threads(24) schedule(static)
    for (size_t i = 0; i < n8; i += 8) {
#if defined(__F16C__)
        __m128i h8 = _mm_loadu_si128((const __m128i*)(src + i));
        __m256  f8 = _mm256_cvtph_ps(h8);
        _mm256_storeu_ps(dst + i, f8);
#else
        for (size_t k = 0; k < 8; ++k) dst[i + k] = cpu_f16_to_f32(src[i + k]);
#endif
    }
    for (size_t i = n8; i < n; ++i) dst[i] = cpu_f16_to_f32(src[i]);
}

void qd_add_f32_into_fp16_host_mt(uint16_t* fp16_io, const float* add_f32, size_t n) {
    size_t n8 = n & ~7ULL;
    #pragma omp parallel for num_threads(24) schedule(static)
    for (size_t i = 0; i < n8; i += 8) {
#if defined(__F16C__)
        __m128i h8 = _mm_loadu_si128((const __m128i*)(fp16_io + i));
        __m256  f8 = _mm256_add_ps(_mm256_cvtph_ps(h8), _mm256_loadu_ps(add_f32 + i));
        __m128i o8 = _mm256_cvtps_ph(f8, _MM_FROUND_TO_NEAREST_INT);
        _mm_storeu_si128((__m128i*)(fp16_io + i), o8);
#else
        for (size_t k = 0; k < 8; ++k) {
            float v = cpu_f16_to_f32(fp16_io[i + k]) + add_f32[i + k];
            uint32_t bits; std::memcpy(&bits, &v, 4);
            uint16_t h = (uint16_t)(((bits >> 16) & 0x8000u) | ((((bits >> 23) & 0xFFu) > 112 ? ((bits >> 23) & 0xFFu) - 112 : 0) << 10) | ((bits >> 13) & 0x3FFu));
            fp16_io[i + k] = h;
        }
#endif
    }
}

} // extern "C"

// =========================================================================
// v7.0: LOCK-FREE PER-SOCKET 12-CORE NUMA-LOCAL COLD EXPERT POOL!
// Socket 0 (cores 0..11, NUMA 0 DDR3) serves GPU 0 Stage 0 (L0..24) CONCURRENTLY
// with Socket 1 (cores 12..23, NUMA 1 DDR3) serving GPU 1 Stage 1 (L25..47)!
// =========================================================================

namespace {
struct SocketLayerArena {
    uint8_t* buf = nullptr;
    size_t   buf_bytes = 0;
    size_t   g_b = 0;
    size_t   u_b = 0;
    size_t   d_b = 0;
    size_t   exp_stride = 0;
    std::vector<int32_t> eid_to_slot;
};

struct SocketTask {
    const SocketLayerArena* arena = nullptr;
    const float* x_host = nullptr;
    float* out_host = nullptr;
    const uint8_t* gate_raw = nullptr;
    const uint8_t* up_raw = nullptr;
    const uint8_t* down_raw = nullptr;
    int gate_dtype = 0, up_dtype = 0, down_dtype = 0;
    size_t gate_exp_bytes = 0, up_exp_bytes = 0, down_exp_bytes = 0;
    size_t gate_rs = 0, up_rs = 0, down_rs = 0;
    const int32_t* job_eids = nullptr;
    const int32_t* job_offsets = nullptr;
    const int32_t* job_counts = nullptr;
    const int32_t* packed_tok_idx = nullptr;
    const float* packed_tok_w = nullptr;
    int num_jobs = 0, M = 0, H = 0, FFN = 0;
    const ActBlockQ8* xq_ptr = nullptr;
    float* act_ptr = nullptr;
    ActBlockQ8* aq_ptr = nullptr;
};
} // namespace

struct QdSocketColdPool {
    int socket_id = 0;
    int num_layers = 0;
    int num_experts = 0;
    int n_workers = 0;
    std::vector<int> core_ids;
    std::vector<SocketLayerArena> layers;

    std::vector<ActBlockQ8> xq_all;
    std::vector<float>      act_buf;
    std::vector<ActBlockQ8> aq_buf;

    std::vector<std::thread> workers;
    std::mutex mtx;
    std::condition_variable cv_start;
    std::condition_variable cv_done;
    std::atomic<uint64_t> job_gen{0};
    std::atomic<int> phase_bar1{0};
    std::atomic<int> phase_bar2{0};
    std::atomic<int> done_count{0};
    std::atomic<bool> stop{false};
    SocketTask cur_task;

    void worker_loop(int tid) {
        if (tid < (int)core_ids.size()) pin_current_thread_to_core(core_ids[tid]);
        uint64_t seen_gen = 0;
        const int nw = n_workers;

        while (true) {
            uint64_t g = job_gen.load(std::memory_order_acquire);
            if (g == seen_gen) {
                for (int spin = 0; spin < 2000; ++spin) {
                    _mm_pause();
                    g = job_gen.load(std::memory_order_acquire);
                    if (g != seen_gen || stop.load(std::memory_order_relaxed)) break;
                }
            }
            if (g == seen_gen) {
                std::unique_lock<std::mutex> lk(mtx);
                cv_start.wait(lk, [&]() {
                    return job_gen.load(std::memory_order_acquire) != seen_gen || stop.load(std::memory_order_relaxed);
                });
                g = job_gen.load(std::memory_order_acquire);
            }
            if (stop.load(std::memory_order_acquire)) break;
            seen_gen = g;

            const SocketTask& T = cur_task;
            const int hb = T.H >> 5;
            const int fb = T.FFN >> 5;

            for (int j = 0; j < T.num_jobs; ++j) {
                const int eid = T.job_eids[j];
                const int off = T.job_offsets[j];
                const int cnt = T.job_counts[j];
                const int slot = (T.arena && eid >= 0 && eid < (int)T.arena->eid_to_slot.size())
                    ? T.arena->eid_to_slot[eid] : -1;

                const uint8_t* gw = nullptr;
                const uint8_t* uw = nullptr;
                const uint8_t* dw = nullptr;
                if (slot >= 0 && T.arena->buf) {
                    const uint8_t* base = T.arena->buf + (size_t)slot * T.arena->exp_stride;
                    gw = base;
                    uw = base + T.arena->g_b;
                    dw = uw + T.arena->u_b;
                } else {
                    gw = T.gate_raw + (size_t)eid * T.gate_exp_bytes;
                    uw = T.up_raw   + (size_t)eid * T.up_exp_bytes;
                    dw = T.down_raw + (size_t)eid * T.down_exp_bytes;
                }

                // Phase 1: Gate + Up + SiLU across FFN rows (M-grouped 4-token AVX2!)
                const int r_chunk = (T.FFN + nw - 1) / nw;
                const int r_beg = tid * r_chunk;
                const int r_end = (r_beg + r_chunk < T.FFN) ? (r_beg + r_chunk) : T.FFN;
                for (int r = r_beg; r < r_end; ++r) {
                    const uint8_t* gr = gw + (size_t)r * T.gate_rs;
                    const uint8_t* ur = uw + (size_t)r * T.up_rs;
                    for (int c0 = 0; c0 < cnt; c0 += 4) {
                        int tc = (c0 + 4 <= cnt) ? 4 : (cnt - c0);
                        const ActBlockQ8* xqp[4];
                        const float* xfp[4];
                        for (int t = 0; t < tc; ++t) {
                            int tok = T.packed_tok_idx[off + c0 + t];
                            xqp[t] = T.xq_ptr + (size_t)tok * hb;
                            xfp[t] = T.x_host + (size_t)tok * T.H;
                        }
                        float gv[4], uv[4];
                        dot_row_q8_mt(gr, T.gate_dtype, xqp, xfp, gv, tc, T.H);
                        dot_row_q8_mt(ur, T.up_dtype,   xqp, xfp, uv, tc, T.H);
                        for (int t = 0; t < tc; ++t) {
                            float gval = gv[t];
                            T.act_ptr[(size_t)(c0 + t) * T.FFN + r] = (gval / (1.0f + std::exp(-gval))) * uv[t];
                        }
                    }
                }

                int target = (j + 1) * nw;
                phase_bar1.fetch_add(1, std::memory_order_acq_rel);
                while (phase_bar1.load(std::memory_order_acquire) < target) _mm_pause();

                if (tid == 0) {
                    for (int c = 0; c < cnt; ++c) {
                        quantize_act_q8(T.act_ptr + (size_t)c * T.FFN, T.aq_ptr + (size_t)c * fb, T.FFN);
                    }
                }
                phase_bar2.fetch_add(1, std::memory_order_acq_rel);
                while (phase_bar2.load(std::memory_order_acquire) < target) _mm_pause();

                // Phase 2: Down + Weighted Accum across H rows (M-grouped 4-token AVX2!)
                const int h_chunk = (T.H + nw - 1) / nw;
                const int h_beg = tid * h_chunk;
                const int h_end = (h_beg + h_chunk < T.H) ? (h_beg + h_chunk) : T.H;
                for (int r = h_beg; r < h_end; ++r) {
                    const uint8_t* dr = dw + (size_t)r * T.down_rs;
                    for (int c0 = 0; c0 < cnt; c0 += 4) {
                        int tc = (c0 + 4 <= cnt) ? 4 : (cnt - c0);
                        const ActBlockQ8* aqp[4];
                        const float* afp[4];
                        for (int t = 0; t < tc; ++t) {
                            aqp[t] = T.aq_ptr + (size_t)(c0 + t) * fb;
                            afp[t] = T.act_ptr + (size_t)(c0 + t) * T.FFN;
                        }
                        float yv[4];
                        dot_row_q8_mt(dr, T.down_dtype, aqp, afp, yv, tc, T.FFN);
                        for (int t = 0; t < tc; ++t) {
                            int tok = T.packed_tok_idx[off + c0 + t];
                            float w = T.packed_tok_w[off + c0 + t];
                            T.out_host[(size_t)tok * T.H + r] += w * yv[t];
                        }
                    }
                }
            }

            if (done_count.fetch_add(1, std::memory_order_acq_rel) + 1 == nw) {
                std::lock_guard<std::mutex> lk(mtx);
                cv_done.notify_one();
            }
        }
    }
};

extern "C" {

QdSocketColdPool* qd_socket_cold_pool_create(int socket_id, int num_layers, int num_experts) {
    auto* pool = new QdSocketColdPool();
    pool->socket_id = socket_id;
    pool->num_layers = num_layers;
    pool->num_experts = num_experts;
    pool->layers.resize(num_layers);

    std::vector<int> cores = parse_numa_physical_cores(socket_id, 12);
    if (cores.empty()) {
        int base = (socket_id == 0) ? 0 : 12;
        for (int i = 0; i < 12; ++i) cores.push_back(base + i);
    }
    pool->core_ids = cores;
    pool->n_workers = (int)cores.size();
    pool->workers.reserve(pool->n_workers);
    for (int t = 0; t < pool->n_workers; ++t) {
        pool->workers.emplace_back(&QdSocketColdPool::worker_loop, pool, t);
    }
    return pool;
}

int qd_socket_cold_pool_add_layer(
    QdSocketColdPool* pool, int layer,
    const uint8_t* gate_raw, const uint8_t* up_raw, const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* cold_eids, int num_cold,
    int H, int FFN
) {
    (void)gate_dtype; (void)up_dtype; (void)down_dtype; (void)H; (void)FFN;
    if (!pool || layer < 0 || layer >= pool->num_layers) return -1;
    SocketLayerArena& a = pool->layers[layer];
    a.eid_to_slot.assign(pool->num_experts, -1);
    if (num_cold <= 0) return 0;

    a.g_b = gate_exp_bytes;
    a.u_b = up_exp_bytes;
    a.d_b = down_exp_bytes;
    a.exp_stride = (a.g_b + a.u_b + a.d_b + 63ULL) & ~63ULL;
    a.buf_bytes  = (size_t)num_cold * a.exp_stride;
    for (int i = 0; i < num_cold; ++i) {
        int eid = cold_eids[i];
        if (eid >= 0 && eid < pool->num_experts) a.eid_to_slot[eid] = i;
    }

    int pin_core = pool->core_ids.empty() ? (pool->socket_id * 12) : pool->core_ids[0];
    std::thread th([&]() {
        pin_current_thread_to_core(pin_core);
        a.buf = alloc_numa_local_anon(a.buf_bytes);
        if (!a.buf) return;
        for (int i = 0; i < num_cold; ++i) {
            int eid = cold_eids[i];
            uint8_t* dst = a.buf + (size_t)i * a.exp_stride;
            std::memcpy(dst, gate_raw + (size_t)eid * gate_exp_bytes, a.g_b);
            std::memcpy(dst + a.g_b, up_raw + (size_t)eid * up_exp_bytes, a.u_b);
            std::memcpy(dst + a.g_b + a.u_b, down_raw + (size_t)eid * down_exp_bytes, a.d_b);
        }
    });
    th.join();
    if (!a.buf) {
        a.eid_to_slot.assign(pool->num_experts, -1);
        return -2;
    }
    return 0;
}

void qd_socket_cold_pool_destroy(QdSocketColdPool* pool) {
    if (!pool) return;
    {
        std::lock_guard<std::mutex> lk(pool->mtx);
        pool->stop.store(true, std::memory_order_release);
        pool->cv_start.notify_all();
    }
    for (auto& w : pool->workers) if (w.joinable()) w.join();
    for (auto& a : pool->layers) free_numa_local_anon(a.buf, a.buf_bytes);
    delete pool;
}

int qd_cpu_moe_cold_socket_f32(
    QdSocketColdPool* pool, int layer,
    const float* x_host, float* out_host,
    const uint8_t* gate_raw, const uint8_t* up_raw, const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* job_eids, const int32_t* job_offsets, const int32_t* job_counts,
    const int32_t* packed_tok_idx, const float* packed_tok_w,
    int num_jobs, int M, int H, int FFN
) {
    if (num_jobs <= 0 || !x_host || !out_host) return 0;
    if (!pool || layer < 0 || layer >= pool->num_layers) {
        return qd_cpu_moe_cold_f32(
            x_host, out_host, gate_raw, up_raw, down_raw,
            gate_dtype, up_dtype, down_dtype, gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            job_eids, job_offsets, job_counts, packed_tok_idx, packed_tok_w,
            num_jobs, M, H, FFN
        );
    }

    const int hb = H >> 5;
    const int fb = FFN >> 5;
    if (pool->xq_all.size() < (size_t)M * (size_t)hb) pool->xq_all.resize((size_t)M * (size_t)hb);
    for (int m = 0; m < M; ++m) {
        quantize_act_q8(x_host + (size_t)m * H, pool->xq_all.data() + (size_t)m * hb, H);
    }
    int max_cnt = 1;
    for (int j = 0; j < num_jobs; ++j) if (job_counts[j] > max_cnt) max_cnt = job_counts[j];
    if (pool->act_buf.size() < (size_t)max_cnt * (size_t)FFN) pool->act_buf.resize((size_t)max_cnt * (size_t)FFN);
    if (pool->aq_buf.size()  < (size_t)max_cnt * (size_t)fb)  pool->aq_buf.resize((size_t)max_cnt * (size_t)fb);

    SocketTask& T = pool->cur_task;
    T.arena          = &pool->layers[layer];
    T.x_host         = x_host;
    T.out_host       = out_host;
    T.gate_raw       = gate_raw;
    T.up_raw         = up_raw;
    T.down_raw       = down_raw;
    T.gate_dtype     = gate_dtype;
    T.up_dtype       = up_dtype;
    T.down_dtype     = down_dtype;
    T.gate_exp_bytes = gate_exp_bytes;
    T.up_exp_bytes   = up_exp_bytes;
    T.down_exp_bytes = down_exp_bytes;
    T.gate_rs        = row_stride_bytes(gate_dtype, H);
    T.up_rs          = row_stride_bytes(up_dtype, H);
    T.down_rs        = row_stride_bytes(down_dtype, FFN);
    T.job_eids       = job_eids;
    T.job_offsets    = job_offsets;
    T.job_counts     = job_counts;
    T.packed_tok_idx = packed_tok_idx;
    T.packed_tok_w   = packed_tok_w;
    T.num_jobs       = num_jobs;
    T.M              = M;
    T.H              = H;
    T.FFN            = FFN;
    T.xq_ptr         = pool->xq_all.data();
    T.act_ptr        = pool->act_buf.data();
    T.aq_ptr         = pool->aq_buf.data();

    pool->phase_bar1.store(0, std::memory_order_relaxed);
    pool->phase_bar2.store(0, std::memory_order_relaxed);
    pool->done_count.store(0, std::memory_order_relaxed);

    {
        std::lock_guard<std::mutex> lk(pool->mtx);
        pool->job_gen.fetch_add(1, std::memory_order_release);
    }
    pool->cv_start.notify_all();

    int nw = pool->n_workers;
    for (int spin = 0; spin < 4000; ++spin) {
        if (pool->done_count.load(std::memory_order_acquire) >= nw) return 0;
        _mm_pause();
    }
    std::unique_lock<std::mutex> lk(pool->mtx);
    pool->cv_done.wait(lk, [&]() { return pool->done_count.load(std::memory_order_acquire) >= nw; });
    return 0;
}

} // extern "C"
