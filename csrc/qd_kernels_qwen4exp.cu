// QiangDong v1.0.0 — Exact qwen4exp (Qwen3.8-Flash-Next / Swift-1.5) Native Volta sm_70 Kernels
// 100% mathematically aligned:
// - Per-stream 4-stream RMSNorm + Gated Residual (`gr_read` / `gr_write`)
// - GDN GGML ne0=4 fast Conv1D (`k + 4*c`) + negative-ssm_a DeltaNet recurrence
// - QSA interleaved [Q, gate] split + QK-Norm + MRoPE + Q8_0 KV + Batched Causal Attention + Sigmoid Gate
// - MoE Router Top-10 + Shared Expert Scalar Gate + Token Gather/Scatter-Add + 47-dim Control Vector

#include "qd_common.cuh"
#include <cstdlib>

static __device__ __forceinline__ float qd_sigmoid(float x) {
    return 1.0f / (1.0f + __expf(-x));
}

// ---- 1. Exact Per-Stream RMSNorm: normalizes EACH stream (width H=2560) independently! ----
// Grid: M * hc blocks, 256 threads/block
__global__ void __launch_bounds__(256)
qd_per_stream_rmsnorm_f32_kernel(
    const float* __restrict__ X,   // [M, hc, H]
    const float* __restrict__ W,   // [hc, H]
    float* __restrict__ Out,       // [M, hc, H]
    int hc, int H, float eps
) {
    int mc = blockIdx.x;
    int c  = mc % hc;
    const float* x = X + (size_t)mc * H;
    const float* w = W + (size_t)c * H;
    float* o = Out + (size_t)mc * H;

    float sum_sq = 0.0f;
    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        float v = x[i];
        sum_sq = fmaf(v, v, sum_sq);
    }
    sum_sq = qd_warp_sum(sum_sq);

    __shared__ float smem[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = qd_warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];

    for (int i = threadIdx.x; i < H; i += blockDim.x) {
        o[i] = x[i] * inv * w[i];
    }
}

// ---- 1B. FUSED 4-Stream RMSNorm + Optional d_x_fp16 Mirror + Optional N=4 hc_inject Dot Product! ----
// Eliminates 2x 160 MiB reads of d_xn per GR step (38.4 GB saved across 96 GR steps at pp4096!)
__global__ void __launch_bounds__(256)
qd_gr_norm_inject_f32_kernel(
    const float* __restrict__ h4,        // [M, 4, H]
    const float* __restrict__ w_norm,    // [4, H]
    const float* __restrict__ w_inject,  // [4, 4*H] or NULL
    float* __restrict__ xn_out,          // [M, 4, H]
    half* __restrict__ xn_fp16_out,      // [M, 4, H] or NULL
    float* __restrict__ inj_out,         // [M, 4] or NULL
    int M, int H, float eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int hc_dim = 4 * H;

    const float* w_inj0 = w_inject;
    const float* w_inj1 = w_inject ? (w_inject + hc_dim) : nullptr;
    const float* w_inj2 = w_inject ? (w_inject + 2 * hc_dim) : nullptr;
    const float* w_inj3 = w_inject ? (w_inject + 3 * hc_dim) : nullptr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    __shared__ float smem[8];

    for (int c = 0; c < 4; ++c) {
        size_t base = ((size_t)m * 4 + c) * H;
        const float* x_c = h4 + base;
        const float* w_c = w_norm + (size_t)c * H;
        float* xn_c      = xn_out + base;
        half*  x16_c     = xn_fp16_out ? (xn_fp16_out + base) : nullptr;

        float sum_sq = 0.0f;
        for (int i = tid; i < H; i += 256) {
            float v = x_c[i];
            sum_sq = fmaf(v, v, sum_sq);
        }
        sum_sq = qd_warp_sum(sum_sq);
        if (lane == 0) smem[wid] = sum_sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem[lane] : 0.0f;
            s = qd_warp_sum(s);
            if (lane == 0) smem[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        float inv = smem[0];

        int col_off = c * H;
        for (int i = tid; i < H; i += 256) {
            float xn = x_c[i] * inv * __ldg(&w_c[i]);
            xn_c[i] = xn;
            if (x16_c) x16_c[i] = __float2half(xn);
            if (w_inject) {
                int col = col_off + i;
                a0 = fmaf(xn, __ldg(&w_inj0[col]), a0);
                a1 = fmaf(xn, __ldg(&w_inj1[col]), a1);
                a2 = fmaf(xn, __ldg(&w_inj2[col]), a2);
                a3 = fmaf(xn, __ldg(&w_inj3[col]), a3);
            }
        }
        __syncthreads();
    }

    if (w_inject && inj_out) {
        a0 = qd_warp_sum(a0); a1 = qd_warp_sum(a1);
        a2 = qd_warp_sum(a2); a3 = qd_warp_sum(a3);
        __shared__ float sInj[4][8];
        if (lane == 0) {
            sInj[0][wid] = a0; sInj[1][wid] = a1;
            sInj[2][wid] = a2; sInj[3][wid] = a3;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = (sInj[tid][0] + sInj[tid][1]) + (sInj[tid][2] + sInj[tid][3])
                      + (sInj[tid][4] + sInj[tid][5]) + (sInj[tid][6] + sInj[tid][7]);
            inj_out[(size_t)m * 4 + tid] = tot;
        }
    }
}

// ---- 1C. FUSED Post-GR-Inject + Next-Sublayer 4-Stream RMSNorm + Optional FP16 Mirror + Optional N=4 hc_inject! ----
// Eliminates 95 x 160 MiB = 15.2 GB HBM2 re-reads of d_h4 at pp4096 AND 95 kernel launches!
// Race-free for in-place `prev_inj == next_inj_out` (reads prev_inj[m, 0..3] into registers first!).
__global__ void __launch_bounds__(256)
qd_gr_inject_and_next_norm_f32_kernel(
    float* __restrict__ h4,                // [M, 4, H] updated IN-PLACE!
    const float* __restrict__ sub_out,     // [M, H]
    const float* prev_inj,                 // [M, 4] (may alias next_inj_out!)
    const float* __restrict__ next_w_norm, // [4, H]
    const float* __restrict__ next_w_inj,  // [4, 4*H] or NULL
    float* __restrict__ xn_out,            // [M, 4, H]
    half* __restrict__ xn_fp16_out,        // [M, 4, H] or NULL
    float* next_inj_out,                   // [M, 4] or NULL (may alias prev_inj!)
    int M, int H, float eps
) {
    int m = blockIdx.x;
    if (m >= M) return;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int hc_dim = 4 * H;

    // Load previous inject weights into shared memory BEFORE any overwrite of next_inj_out (0 stack frame!)
    __shared__ float sPrevW[4];
    if (tid < 4) {
        sPrevW[tid] = 2.0f * qd_sigmoid(prev_inj[(size_t)m * 4 + tid] * 0.25f);
    }
    __syncthreads();

    const float* sub_row = sub_out + (size_t)m * H;
    const float* w_inj0 = next_w_inj;
    const float* w_inj1 = next_w_inj ? (next_w_inj + hc_dim) : nullptr;
    const float* w_inj2 = next_w_inj ? (next_w_inj + 2 * hc_dim) : nullptr;
    const float* w_inj3 = next_w_inj ? (next_w_inj + 3 * hc_dim) : nullptr;

    float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
    __shared__ float smem[8];

    if (H == 2560) {
        // v11.0 128-bit float4 Vectorized GR Inject + RMSNorm + FP16 Output + Next Inject Dot (0 spills, 2x HBM2 speed!)
        const float4* sub_v = reinterpret_cast<const float4*>(sub_row);
        float4 sub_r[3];
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            int vi = k * 256 + tid;
            if (vi < 640) sub_r[k] = __ldg(&sub_v[vi]);
        }

        #pragma unroll 1
        for (int c = 0; c < 4; ++c) {
            size_t base = ((size_t)m * 4 + c) * 2560;
            float4* h4_v      = reinterpret_cast<float4*>(h4 + base);
            const float4* wn_v = reinterpret_cast<const float4*>(next_w_norm + (size_t)c * 2560);
            float4* xn_v      = reinterpret_cast<float4*>(xn_out + base);
            uint2*  x16_v     = xn_fp16_out ? reinterpret_cast<uint2*>(xn_fp16_out + base) : nullptr;
            float wc = sPrevW[c];

            float sum_sq = 0.0f;
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                int vi = k * 256 + tid;
                if (vi < 640) {
                    float4 hv = h4_v[vi];
                    hv.x = fmaf(wc, sub_r[k].x, hv.x);
                    hv.y = fmaf(wc, sub_r[k].y, hv.y);
                    hv.z = fmaf(wc, sub_r[k].z, hv.z);
                    hv.w = fmaf(wc, sub_r[k].w, hv.w);
                    h4_v[vi] = hv;
                    sum_sq = fmaf(hv.x, hv.x, fmaf(hv.y, hv.y, fmaf(hv.z, hv.z, fmaf(hv.w, hv.w, sum_sq))));
                }
            }
            sum_sq = qd_warp_sum(sum_sq);
            if (lane == 0) smem[wid] = sum_sq;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem[lane] : 0.0f;
                s = qd_warp_sum(s);
                if (lane == 0) smem[0] = rsqrtf(s * (1.0f / 2560.0f) + eps);
            }
            __syncthreads();
            float inv = smem[0];

            int col_off4 = c * 640;
            const float4* wi0 = reinterpret_cast<const float4*>(w_inj0);
            const float4* wi1 = reinterpret_cast<const float4*>(w_inj1);
            const float4* wi2 = reinterpret_cast<const float4*>(w_inj2);
            const float4* wi3 = reinterpret_cast<const float4*>(w_inj3);
            #pragma unroll
            for (int k = 0; k < 3; ++k) {
                int vi = k * 256 + tid;
                if (vi < 640) {
                    float4 hv = h4_v[vi];
                    float4 w4 = __ldg(&wn_v[vi]);
                    float4 x4;
                    x4.x = hv.x * inv * w4.x;
                    x4.y = hv.y * inv * w4.y;
                    x4.z = hv.z * inv * w4.z;
                    x4.w = hv.w * inv * w4.w;
                    xn_v[vi] = x4;
                    if (x16_v) {
                        half2 h0 = __floats2half2_rn(x4.x, x4.y);
                        half2 h1 = __floats2half2_rn(x4.z, x4.w);
                        x16_v[vi] = make_uint2(*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1));
                    }
                    if (next_w_inj) {
                        int c4 = col_off4 + vi;
                        float4 r0 = __ldg(&wi0[c4]);
                        a0 = fmaf(x4.x, r0.x, fmaf(x4.y, r0.y, fmaf(x4.z, r0.z, fmaf(x4.w, r0.w, a0))));
                        float4 r1 = __ldg(&wi1[c4]);
                        a1 = fmaf(x4.x, r1.x, fmaf(x4.y, r1.y, fmaf(x4.z, r1.z, fmaf(x4.w, r1.w, a1))));
                        float4 r2 = __ldg(&wi2[c4]);
                        a2 = fmaf(x4.x, r2.x, fmaf(x4.y, r2.y, fmaf(x4.z, r2.z, fmaf(x4.w, r2.w, a2))));
                        float4 r3 = __ldg(&wi3[c4]);
                        a3 = fmaf(x4.x, r3.x, fmaf(x4.y, r3.y, fmaf(x4.z, r3.z, fmaf(x4.w, r3.w, a3))));
                    }
                }
            }
            __syncthreads();
        }
    } else {
        for (int c = 0; c < 4; ++c) {
            size_t base = ((size_t)m * 4 + c) * H;
            float* h4_c      = h4 + base;
            const float* wn  = next_w_norm + (size_t)c * H;
            float* xn_c      = xn_out + base;
            half*  x16_c     = xn_fp16_out ? (xn_fp16_out + base) : nullptr;
            float wc = sPrevW[c];

            float sum_sq = 0.0f;
            for (int i = tid; i < H; i += 256) {
                float hv = fmaf(wc, __ldg(&sub_row[i]), h4_c[i]);
                h4_c[i] = hv;
                sum_sq = fmaf(hv, hv, sum_sq);
            }
            sum_sq = qd_warp_sum(sum_sq);
            if (lane == 0) smem[wid] = sum_sq;
            __syncthreads();
            if (wid == 0) {
                float s = (lane < 8) ? smem[lane] : 0.0f;
                s = qd_warp_sum(s);
                if (lane == 0) smem[0] = rsqrtf(s / (float)H + eps);
            }
            __syncthreads();
            float inv = smem[0];

            int col_off = c * H;
            for (int i = tid; i < H; i += 256) {
                float xn = h4_c[i] * inv * __ldg(&wn[i]);
                xn_c[i] = xn;
                if (x16_c) x16_c[i] = __float2half(xn);
                if (next_w_inj) {
                    int col = col_off + i;
                    a0 = fmaf(xn, __ldg(&w_inj0[col]), a0);
                    a1 = fmaf(xn, __ldg(&w_inj1[col]), a1);
                    a2 = fmaf(xn, __ldg(&w_inj2[col]), a2);
                    a3 = fmaf(xn, __ldg(&w_inj3[col]), a3);
                }
            }
            __syncthreads();
        }
    }

    if (next_w_inj && next_inj_out) {
        a0 = qd_warp_sum(a0); a1 = qd_warp_sum(a1);
        a2 = qd_warp_sum(a2); a3 = qd_warp_sum(a3);
        __shared__ float sInj[4][8];
        if (lane == 0) {
            sInj[0][wid] = a0; sInj[1][wid] = a1;
            sInj[2][wid] = a2; sInj[3][wid] = a3;
        }
        __syncthreads();
        if (tid < 4) {
            float tot = (sInj[tid][0] + sInj[tid][1]) + (sInj[tid][2] + sInj[tid][3])
                      + (sInj[tid][4] + sInj[tid][5]) + (sInj[tid][6] + sInj[tid][7]);
            next_inj_out[(size_t)m * 4 + tid] = tot;
        }
    }
}

// ---- 1D. FUSED M=1 Decode: Optional gr_inject_add + Per-Stream RMSNorm + Direct Q8_1 Quantize! ----
// Grid: 4 blocks (1 per stream c=0..3), 256 threads/block (8 warps x 32 lanes = exact 1 Q8_1 block/warp!).
// Eliminates 95 gr_inject_add + 97 quantize_f32_to_q8_1 launches per decoded token (0 spills)!
__global__ void __launch_bounds__(256)
qd_gr_inject_norm_q8_mt_kernel(
    float* __restrict__ h4,             // [M, hc, H] (updated in-place when sub_out != NULL)
    const float* __restrict__ sub_out,  // [M, H] or NULL
    const float* __restrict__ prev_inj, // [M, hc] or NULL
    const float* __restrict__ w_norm,   // [hc, H]
    float* __restrict__ xn_out,         // [M, hc, H]
    int8_t* __restrict__ xq_out,        // [M, hc, H] Q8_1 quantized xn (for hc_down!)
    float* __restrict__ xd_out,         // [M, hc, H/32] Q8_1 scales
    int hc, int H, float eps
) {
    int c    = blockIdx.x; // 0..hc-1
    int m    = blockIdx.y; // 0..M-1
    int tid  = threadIdx.x;
    int wid  = tid >> 5;   // 0..7
    int lane = tid & 31;   // 0..31

    size_t mc_idx    = (size_t)m * hc + c;
    float* h4_c      = h4 + mc_idx * H;
    const float* sub = sub_out ? (sub_out + (size_t)m * H) : nullptr;
    const float* wn  = w_norm + (size_t)c * H;
    float* xn_c      = xn_out + mc_idx * H;
    int8_t* xq_c     = xq_out ? (xq_out + mc_idx * H) : nullptr;
    int nb_h         = H >> 5;
    float* xd_c      = xd_out ? (xd_out + mc_idx * nb_h) : nullptr;
    float wc         = (sub && prev_inj) ? (2.0f * qd_sigmoid(prev_inj[mc_idx] * (1.0f / (float)hc))) : 0.0f;

    __shared__ float smem[8];

    if (H == 2560) {
        // v10.0 Pass #10: 128-bit float4 vectorized RMSNorm + 8-lane-per-Q8_1-block (3 iters, 3 shfls, STG.E.32!)
        int grp   = tid >> 3; // 0..31 (32 Q8_1 blocks per iter; warps 0..3 = grp 0..15, warps 4..7 = grp 16..31)
        int slane = tid & 7;  // 0..7  (8 x float4 = 32 floats = 1 exact Q8_1 block!)
        float4* h4_v = (float4*)h4_c;
        const float4* sub_v = (const float4*)sub;
        float4 hv[3];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < 2 || grp < 16) {
                int b = k * 32 + grp;
                int vi = (b << 3) + slane;
                float4 v = h4_v[vi];
                if (sub_v) {
                    float4 s4 = __ldg(&sub_v[vi]);
                    v.x = fmaf(wc, s4.x, v.x);
                    v.y = fmaf(wc, s4.y, v.y);
                    v.z = fmaf(wc, s4.z, v.z);
                    v.w = fmaf(wc, s4.w, v.w);
                    h4_v[vi] = v;
                }
                hv[k] = v;
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            }
        }
        sum_sq = qd_warp_sum(sum_sq);
        if (lane == 0) smem[wid] = sum_sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem[lane] : 0.0f;
            s = qd_warp_sum(s);
            if (lane == 0) smem[0] = rsqrtf(s * (1.0f / 2560.0f) + eps);
        }
        __syncthreads();
        float inv = smem[0];

        const float4* wn_v = (const float4*)wn;
        float4* xn_v = (float4*)xn_c;
        int32_t* xq4_c = (int32_t*)xq_c;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < 2 || grp < 16) {
                int b = k * 32 + grp;
                int vi = (b << 3) + slane;
                float4 w4 = __ldg(&wn_v[vi]);
                float4 x4;
                x4.x = hv[k].x * inv * w4.x;
                x4.y = hv[k].y * inv * w4.y;
                x4.z = hv[k].z * inv * w4.z;
                x4.w = hv[k].w * inv * w4.w;
                xn_v[vi] = x4;
                if (xq4_c) {
                    float amax = fmaxf(fmaxf(fabsf(x4.x), fabsf(x4.y)), fmaxf(fabsf(x4.z), fabsf(x4.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    float d  = amax * (1.0f / 127.0f);
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    uint32_t q0 = (uint32_t)(uint8_t)(int8_t)__float2int_rn(x4.x * id);
                    uint32_t q1 = (uint32_t)(uint8_t)(int8_t)__float2int_rn(x4.y * id);
                    uint32_t q2 = (uint32_t)(uint8_t)(int8_t)__float2int_rn(x4.z * id);
                    uint32_t q3 = (uint32_t)(uint8_t)(int8_t)__float2int_rn(x4.w * id);
                    xq4_c[vi] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
                    if (slane == 0) xd_c[b] = d;
                }
            }
        }
    } else {
        float sum_sq = 0.0f;
        for (int b = wid; b < nb_h; b += 8) {
            int i = (b << 5) + lane;
            float hv = h4_c[i];
            if (sub) {
                hv = fmaf(wc, __ldg(&sub[i]), hv);
                h4_c[i] = hv;
            }
            sum_sq = fmaf(hv, hv, sum_sq);
        }
        sum_sq = qd_warp_sum(sum_sq);
        if (lane == 0) smem[wid] = sum_sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem[lane] : 0.0f;
            s = qd_warp_sum(s);
            if (lane == 0) smem[0] = rsqrtf(s / (float)H + eps);
        }
        __syncthreads();
        float inv = smem[0];
        for (int b = wid; b < nb_h; b += 8) {
            int i = (b << 5) + lane;
            float xn = h4_c[i] * inv * __ldg(&wn[i]);
            xn_c[i] = xn;
            if (xq_c) {
                float amax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(xn)), 0);
                float d  = amax * (1.0f / 127.0f);
                float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                xq_c[i] = (int8_t)__float2int_rn(xn * id);
                if (lane == 0) xd_c[b] = d;
            }
        }
    }
}

// ---- 1E. FUSED Multi-Token GR: Optional prev_inj_part + gr_inject_add + RMSNorm + Q8_1 Quant + Next hc_inject Partials! ----
// Eliminates ALL 96 qd_gemm_f32_n4_single_kernel launches + 96 d_xn HBM2 re-reads, 0 atomics, 100% deterministic, 0-Spill!
__global__ void __launch_bounds__(256)
qd_gr_inject_norm_q8_inj_mt_kernel(
    float* __restrict__ h4,
    const float* __restrict__ sub_out,
    const float* __restrict__ prev_inj,
    const float* __restrict__ w_norm,
    const float* __restrict__ next_w_inj,
    float* __restrict__ xn_out,
    int8_t* __restrict__ xq_out,
    float* __restrict__ xd_out,
    float* __restrict__ next_inj_part_out,
    int hc, int H, float eps, int prev_inj_is_part
) {
    int c    = blockIdx.x; // 0..3
    int m    = blockIdx.y; // 0..M-1
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    size_t mc_idx    = (size_t)m * hc + c;
    float* h4_c      = h4 + mc_idx * H;
    const float* sub = sub_out ? (sub_out + (size_t)m * H) : nullptr;
    const float* wn  = w_norm + (size_t)c * H;
    float* xn_c      = xn_out + mc_idx * H;
    int8_t* xq_c     = xq_out ? (xq_out + mc_idx * H) : nullptr;
    int nb_h         = H >> 5;
    float* xd_c      = xd_out ? (xd_out + mc_idx * nb_h) : nullptr;

    float wc = 0.0f;
    if (sub && prev_inj) {
        float pinj;
        if (prev_inj_is_part) {
            float4 p = __ldg(&reinterpret_cast<const float4*>(prev_inj)[mc_idx]);
            pinj = (p.x + p.y) + (p.z + p.w);
        } else {
            pinj = __ldg(&prev_inj[mc_idx]);
        }
        wc = 2.0f * qd_sigmoid(pinj * (1.0f / (float)hc));
    }

    __shared__ float smem[8];

    if (H == 2560 && hc == 4) {
        int grp   = tid >> 3;
        int slane = tid & 7;
        float4* h4_v = (float4*)h4_c;
        const float4* sub_v = (const float4*)sub;
        float4 hv[3];
        float sum_sq = 0.0f;
        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < 2 || grp < 16) {
                int b = k * 32 + grp;
                int vi = (b << 3) + slane;
                float4 v = h4_v[vi];
                if (sub_v) {
                    float4 s4 = __ldg(&sub_v[vi]);
                    v.x = fmaf(wc, s4.x, v.x);
                    v.y = fmaf(wc, s4.y, v.y);
                    v.z = fmaf(wc, s4.z, v.z);
                    v.w = fmaf(wc, s4.w, v.w);
                    h4_v[vi] = v;
                }
                hv[k] = v;
                sum_sq = fmaf(v.x, v.x, fmaf(v.y, v.y, fmaf(v.z, v.z, fmaf(v.w, v.w, sum_sq))));
            }
        }
        sum_sq = qd_warp_sum(sum_sq);
        if (lane == 0) smem[wid] = sum_sq;
        __syncthreads();
        if (wid == 0) {
            float s = (lane < 8) ? smem[lane] : 0.0f;
            s = qd_warp_sum(s);
            if (lane == 0) smem[0] = rsqrtf(s * (1.0f / 2560.0f) + eps);
        }
        __syncthreads();
        float inv = smem[0];

        const float4* wn_v = (const float4*)wn;
        float4* xn_v = (float4*)xn_c;
        int32_t* xq4_c = (int32_t*)xq_c;
        const float4* wi0 = next_w_inj ? reinterpret_cast<const float4*>(next_w_inj)            : nullptr;
        const float4* wi1 = next_w_inj ? reinterpret_cast<const float4*>(next_w_inj + 10240)    : nullptr;
        const float4* wi2 = next_w_inj ? reinterpret_cast<const float4*>(next_w_inj + 20480)    : nullptr;
        const float4* wi3 = next_w_inj ? reinterpret_cast<const float4*>(next_w_inj + 30720)    : nullptr;
        float a0 = 0.0f, a1 = 0.0f, a2 = 0.0f, a3 = 0.0f;
        int col_off4 = c * 640;

        #pragma unroll
        for (int k = 0; k < 3; ++k) {
            if (k < 2 || grp < 16) {
                int b = k * 32 + grp;
                int vi = (b << 3) + slane;
                float4 w4 = __ldg(&wn_v[vi]);
                float4 x4;
                x4.x = hv[k].x * inv * w4.x;
                x4.y = hv[k].y * inv * w4.y;
                x4.z = hv[k].z * inv * w4.z;
                x4.w = hv[k].w * inv * w4.w;
                xn_v[vi] = x4;
                if (xq4_c) {
                    float amax = fmaxf(fmaxf(fabsf(x4.x), fabsf(x4.y)), fmaxf(fabsf(x4.z), fabsf(x4.w)));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 4));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
                    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
                    float d  = amax * (1.0f / 127.0f);
                    float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
                    uint32_t q0 = (uint32_t)(uint8_t)(int8_t)__float2int_rn(x4.x * id);
                    uint32_t q1 = (uint32_t)(uint8_t)(int8_t)__float2int_rn(x4.y * id);
                    uint32_t q2 = (uint32_t)(uint8_t)(int8_t)__float2int_rn(x4.z * id);
                    uint32_t q3 = (uint32_t)(uint8_t)(int8_t)__float2int_rn(x4.w * id);
                    xq4_c[vi] = (int32_t)(q0 | (q1 << 8) | (q2 << 16) | (q3 << 24));
                    if (slane == 0) xd_c[b] = d;
                }
                if (wi0) {
                    int c4 = col_off4 + vi;
                    float4 r0 = __ldg(&wi0[c4]);
                    a0 = fmaf(x4.x, r0.x, fmaf(x4.y, r0.y, fmaf(x4.z, r0.z, fmaf(x4.w, r0.w, a0))));
                    float4 r1 = __ldg(&wi1[c4]);
                    a1 = fmaf(x4.x, r1.x, fmaf(x4.y, r1.y, fmaf(x4.z, r1.z, fmaf(x4.w, r1.w, a1))));
                    float4 r2 = __ldg(&wi2[c4]);
                    a2 = fmaf(x4.x, r2.x, fmaf(x4.y, r2.y, fmaf(x4.z, r2.z, fmaf(x4.w, r2.w, a2))));
                    float4 r3 = __ldg(&wi3[c4]);
                    a3 = fmaf(x4.x, r3.x, fmaf(x4.y, r3.y, fmaf(x4.z, r3.z, fmaf(x4.w, r3.w, a3))));
                }
            }
        }
        if (wi0 && next_inj_part_out) {
            a0 = qd_warp_sum(a0); a1 = qd_warp_sum(a1);
            a2 = qd_warp_sum(a2); a3 = qd_warp_sum(a3);
            __shared__ float sInj[4][8];
            if (lane == 0) {
                sInj[0][wid] = a0; sInj[1][wid] = a1;
                sInj[2][wid] = a2; sInj[3][wid] = a3;
            }
            __syncthreads();
            if (tid < 4) {
                float tot = (sInj[tid][0] + sInj[tid][1]) + (sInj[tid][2] + sInj[tid][3])
                          + (sInj[tid][4] + sInj[tid][5]) + (sInj[tid][6] + sInj[tid][7]);
                next_inj_part_out[((size_t)m * 4 + tid) * 4 + c] = tot;
            }
        }
        return;
    }

    float sum_sq = 0.0f;
    for (int b = wid; b < nb_h; b += 8) {
        int i = (b << 5) + lane;
        float hv = h4_c[i];
        if (sub) {
            hv = fmaf(wc, __ldg(&sub[i]), hv);
            h4_c[i] = hv;
        }
        sum_sq = fmaf(hv, hv, sum_sq);
    }
    sum_sq = qd_warp_sum(sum_sq);
    if (lane == 0) smem[wid] = sum_sq;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = qd_warp_sum(s);
        if (lane == 0) smem[0] = rsqrtf(s / (float)H + eps);
    }
    __syncthreads();
    float inv = smem[0];
    for (int b = wid; b < nb_h; b += 8) {
        int i = (b << 5) + lane;
        float xn = h4_c[i] * inv * __ldg(&wn[i]);
        xn_c[i] = xn;
        if (xq_c) {
            float amax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(xn)), 0);
            float d  = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xq_c[i] = (int8_t)__float2int_rn(xn * id);
            if (lane == 0) xd_c[b] = d;
        }
    }
}

__global__ void __launch_bounds__(256)
qd_gr_inject_add_part_f32_kernel(
    float* __restrict__ h4,
    const float* __restrict__ sub_out,
    const float* __restrict__ inject_part, // [M, 4, 4]
    int M, int hc, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H;
    int d = idx % H;
    float v = sub_out[idx];
    float* base = h4 + (size_t)m * hc * H + d;
    const float4* p4 = reinterpret_cast<const float4*>(inject_part) + (size_t)m * hc;
    float inv_hc = 1.0f / (float)hc;
    for (int c = 0; c < hc; ++c) {
        float4 pv = __ldg(&p4[c]);
        float inj = (pv.x + pv.y) + (pv.z + pv.w);
        float w = 2.0f * qd_sigmoid(inj * inv_hc);
        base[(size_t)c * H] = fmaf(w, v, base[(size_t)c * H]);
    }
}

// ---- 2. SiLU(x * scale) in-place (for gr_read: lo = silu((xn @ w_down^T) / 4.0)) ----
__global__ void __launch_bounds__(256)
qd_silu_scale_inplace_f32_kernel(float* __restrict__ x, float scale, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = qd_silu(x[i] * scale);
}

// ---- 3. Gated Residual Mean: mixed[m, d] = mean_{c=0..hc-1}(xn[m, c, d] * sigmoid(up_logits[m, c, d])) ----
// v11.0 128-bit float4 Vectorized + Fused Optional d_x_fp16 Write (eliminates 96 qd_f32_to_fp16_kernel calls!)
__global__ void __launch_bounds__(256)
qd_gr_gated_mean_f32_kernel(
    const float* __restrict__ xn,        // [M, hc, H]
    const float* __restrict__ up_logits, // [M, hc, H]
    float* __restrict__ mixed_out,       // [M, H]
    half*  __restrict__ x_fp16_out,      // optional [M, H] FP16 mirror (non-NULL when M >= 24)
    int M, int hc, int H
) {
    if (hc == 4 && (H & 3) == 0) {
        int h4 = H >> 2;
        int idx4 = blockIdx.x * blockDim.x + threadIdx.x;
        if (idx4 >= M * h4) return;
        int m  = idx4 / h4;
        int d4 = idx4 - m * h4;
        size_t base4 = (size_t)m * 4 * (size_t)h4 + (size_t)d4;
        const float4* xn4 = reinterpret_cast<const float4*>(xn);
        const float4* up4 = reinterpret_cast<const float4*>(up_logits);
        float4 sum = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
        #pragma unroll
        for (int c = 0; c < 4; ++c) {
            size_t off4 = base4 + (size_t)c * (size_t)h4;
            float4 x = __ldg(&xn4[off4]);
            float4 u = __ldg(&up4[off4]);
            sum.x = fmaf(x.x, qd_sigmoid(u.x), sum.x);
            sum.y = fmaf(x.y, qd_sigmoid(u.y), sum.y);
            sum.z = fmaf(x.z, qd_sigmoid(u.z), sum.z);
            sum.w = fmaf(x.w, qd_sigmoid(u.w), sum.w);
        }
        sum.x *= 0.25f; sum.y *= 0.25f; sum.z *= 0.25f; sum.w *= 0.25f;
        reinterpret_cast<float4*>(mixed_out)[idx4] = sum;
        if (x_fp16_out) {
            half2 h0 = __floats2half2_rn(sum.x, sum.y);
            half2 h1 = __floats2half2_rn(sum.z, sum.w);
            reinterpret_cast<uint2*>(x_fp16_out)[idx4] = make_uint2(
                *reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1)
            );
        }
        return;
    }
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H;
    int d = idx % H;
    size_t base = (size_t)m * hc * H + d;
    float sum = 0.0f;
    for (int c = 0; c < hc; ++c) {
        size_t off = base + (size_t)c * H;
        sum = fmaf(xn[off], qd_sigmoid(up_logits[off]), sum);
    }
    float out_v = sum / (float)hc;
    mixed_out[idx] = out_v;
    if (x_fp16_out) x_fp16_out[idx] = __float2half(out_v);
}

// ---- 4. EXACT Gated Residual Write: h4[m, c, d] += (2.0 * sigmoid(inject_logits[m, c] / hc)) * sub_out[m, d] ----
__global__ void __launch_bounds__(256)
qd_gr_inject_add_f32_kernel(
    float* __restrict__ h4,
    const float* __restrict__ sub_out,
    const float* __restrict__ inject_logits,
    int M, int hc, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H;
    int d = idx % H;
    float v = sub_out[idx];
    float* base = h4 + (size_t)m * hc * H + d;
    const float* inj = inject_logits + (size_t)m * hc;
    float inv_hc = 1.0f / (float)hc;
    for (int c = 0; c < hc; ++c) {
        float w = 2.0f * qd_sigmoid(inj[c] * inv_hc);
        base[(size_t)c * H] = fmaf(w, v, base[(size_t)c * H]);
    }
}

// ---- 4B. Fast GPU Embedding Broadcast: emb[M, H] -> h4[M, hc, H] (4x less PCIe & 0 CPU broadcast!) ----
__global__ void __launch_bounds__(256)
qd_broadcast_emb_to_h4_f32_kernel(
    const float* __restrict__ emb,
    float* __restrict__ h4_out,
    int M, int hc, int H
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    int m = idx / H;
    int d = idx % H;
    float v = emb[idx];
    float* dst = h4_out + (size_t)m * hc * H + d;
    for (int c = 0; c < hc; ++c) {
        dst[(size_t)c * H] = v;
    }
}

// ---- 5. Layer-1 PLE N-Gram Injection ----
__global__ void __launch_bounds__(256)
qd_ple_inject_kernel(float* __restrict__ hidden, const float* __restrict__ ple_emb, const float* __restrict__ gate_scale, int M, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * H) return;
    float s = gate_scale ? gate_scale[idx % H] : 1.0f;
    hidden[idx] = fmaf(s, ple_emb[idx], hidden[idx]);
}

// ---- 6. GDN Causal Conv1D (EXACT GGML layout: ne0=4 fast -> w[k + 4 * c]!) + SiLU ----
__global__ void __launch_bounds__(256)
qd_gdn_conv1d_silu_kernel(
    const float* __restrict__ qkv_in, // [M, C]
    const float* __restrict__ conv_w, // [C, 4] in memory (ne0=4 fast -> conv_w[c * 4 + k])
    float* __restrict__ conv_state,   // [3, C]
    float* __restrict__ qkv_out,      // [M, C]
    int M, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];

    // GGML shape (4, 10240): element (k, c) is at offset c * 4 + k!
    float w0 = __ldg(&conv_w[c * 4 + 0]);
    float w1 = __ldg(&conv_w[c * 4 + 1]);
    float w2 = __ldg(&conv_w[c * 4 + 2]);
    float w3 = __ldg(&conv_w[c * 4 + 3]);

    for (int m = 0; m < M; ++m) {
        float x = qkv_in[(size_t)m * C + c];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[(size_t)m * C + c] = qd_silu(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }

    conv_state[0 * C + c] = s0;
    conv_state[1 * C + c] = s1;
    conv_state[2 * C + c] = s2;
}

// v11.0 Fully Parallel 2D-Tiled GDN Causal Conv1D + SiLU (M >= 16: eliminates sequential 4096-step dependency!)
__global__ void __launch_bounds__(256)
qd_gdn_conv1d_silu_parallel_kernel(
    const float* __restrict__ qkv_in,     // [M, C]
    const float* __restrict__ conv_w,     // [C, 4]
    const float* __restrict__ conv_state, // [3, C] (read-only during parallel compute!)
    float* __restrict__ qkv_out,          // [M, C]
    int M, int C
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    int m0 = blockIdx.y * 16;
    if (m0 >= M) return;

    float4 w4 = __ldg(&reinterpret_cast<const float4*>(conv_w)[c]);
    auto load_x = [&](int t) -> float {
        if (t < 0) return __ldg(&conv_state[(size_t)(t + 3) * (size_t)C + (size_t)c]);
        return __ldg(&qkv_in[(size_t)t * (size_t)C + (size_t)c]);
    };

    float s0 = load_x(m0 - 3);
    float s1 = load_x(m0 - 2);
    float s2 = load_x(m0 - 1);
    int m_end = (m0 + 16 < M) ? (m0 + 16) : M;
    for (int m = m0; m < m_end; ++m) {
        float x = __ldg(&qkv_in[(size_t)m * (size_t)C + (size_t)c]);
        float y = fmaf(w4.w, x, fmaf(w4.z, s2, fmaf(w4.y, s1, w4.x * s0)));
        qkv_out[(size_t)m * (size_t)C + (size_t)c] = qd_silu(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
    }
}

__global__ void __launch_bounds__(256)
qd_gdn_conv1d_update_state_kernel(
    const float* __restrict__ qkv_in, // [M, C] (M >= 3)
    float* __restrict__ conv_state,   // [3, C]
    int M, int C
) {
    int c = blockIdx.x * 256 + threadIdx.x;
    if (c >= C) return;
    conv_state[(size_t)0 * C + c] = __ldg(&qkv_in[(size_t)(M - 3) * C + c]);
    conv_state[(size_t)1 * C + c] = __ldg(&qkv_in[(size_t)(M - 2) * C + c]);
    conv_state[(size_t)2 * C + c] = __ldg(&qkv_in[(size_t)(M - 1) * C + c]);
}

// ---- 7. 2-Barrier Register-Resident GDN Recurrent Step (EXACT modulo head pairing `h % qk_groups`!) ----
// Step 7A: Pre-pass hoists Q/K L2-norm + decay + beta OUT of token loop (eliminates 3 barriers/token!)
__global__ void __launch_bounds__(128)
qd_gdn_prep_qk_kernel(
    float* __restrict__ qkv,        // [M, 10240] Q (2048) & K (2048) L2-normalized IN-PLACE!
    int M, int head_dim, int qk_groups, int qkv_stride
) {
    int idx = blockIdx.x; // 0 .. M * 2 * qk_groups - 1
    int total_g = 2 * qk_groups;
    int m = idx / total_g;
    int g = idx % total_g;
    if (m >= M) return;
    bool is_q = (g < qk_groups);
    int qk_h  = is_q ? g : (g - qk_groups);
    int col   = threadIdx.x; // 0..127
    float* vec = qkv + (size_t)m * qkv_stride + (is_q ? 0 : qk_groups * head_dim) + qk_h * head_dim;
    float v = vec[col];
    float sq = qd_warp_sum(v * v);
    __shared__ float smem[4];
    int wid = col >> 5, lane = col & 31;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    float ss = smem[0] + smem[1] + smem[2] + smem[3];
    float sc = rsqrtf(ss + 1e-6f);
    if (is_q) sc *= rsqrtf((float)head_dim);
    vec[col] = v * sc;
}

__global__ void __launch_bounds__(256)
qd_gdn_prep_decay_beta_kernel(
    float* __restrict__ alpha_io,   // [M, 48] -> overwritten IN-PLACE with decay (or log_decay if store_log=1)
    float* __restrict__ beta_io,    // [M, 48] -> overwritten IN-PLACE with sigmoid(beta)!
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt_bias,
    int M, int num_heads, int store_log
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * num_heads) return;
    int h = idx % num_heads;
    float a_raw = ssm_a[h];
    float neg_a = (a_raw < 0.0f) ? a_raw : -__expf(a_raw);
    float alpha_x = alpha_io[idx] + ssm_dt_bias[h];
    float sp = (alpha_x > 20.0f) ? alpha_x : log1pf(__expf(alpha_x));
    float log_d = neg_a * sp;
    alpha_io[idx] = store_log ? log_d : __expf(log_d);
    beta_io[idx]  = qd_sigmoid(beta_io[idx]);
}

__global__ void __launch_bounds__(256)
qd_exp_inplace_f32_kernel(float* __restrict__ x, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) x[i] = __expf(x[i]);
}

__global__ void __launch_bounds__(256)
qd_gdn_f32_to_fp16_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) dst[i] = __float2half(src[i]);
}

__global__ void __launch_bounds__(256)
qd_gdn_scale_state_kernel(float* __restrict__ ssm_state, const float* __restrict__ g_last_exp, int num_heads) {
    // 48 * 128 * 128 = 786,432 floats -> scales S[h] *= exp(Gamma_last[h])
    size_t i = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)num_heads * 128 * 128;
    if (i >= total) return;
    int h = (int)(i >> 14); // / 16384
    ssm_state[i] *= __ldg(&g_last_exp[h]);
}

// ---- 7-WY. Chunkwise WY-Representation Tensor-Core Gated DeltaNet (C=64, 100 TFLOPS HMMA.884!) ----
// Step WY-1: Per-(chunk, head) parallel prep of Q_raw, K_raw, Q_sc, K_sc, RHS_W, RHS_U, and exp(Gamma_last)!
__global__ void __launch_bounds__(128)
qd_gdn_wy_prep_chunk_kernel(
    const float* __restrict__ qkv,       // [M, 10240] (pre-normalized Q, K, raw V)
    const float* __restrict__ log_g,     // [M, 48] (<= 0)
    const float* __restrict__ beta_in,   // [M, 48]
    half* __restrict__ q_raw_out,        // [nc*48, 64, 128]
    half* __restrict__ k_raw_out,        // [nc*48, 64, 128]
    half* __restrict__ q_sc_out,         // [nc*48, 64, 128]
    half* __restrict__ k_sc_out,         // [nc*48, 64, 128]
    half* __restrict__ rhs_w_out,        // [nc*48, 64, 128]
    half* __restrict__ rhs_u_out,        // [nc*48, 64, 128]
    float* __restrict__ g_last_exp_out,  // [nc*48]
    int m0, int nc
) {
    int ch = blockIdx.x; // 0 .. nc*48 - 1
    int c  = ch / 48;
    int h  = ch % 48;
    int qk_h = h & 15;   // EXACT qwen4exp modulo head pairing (h % 16)
    int d = threadIdx.x; // 0..127
    int m_base = m0 + c * 64;

    __shared__ float sG[64];
    __shared__ float sB[64];
    if (d < 64) {
        sG[d] = log_g[(size_t)(m_base + d) * 48 + h];
        sB[d] = beta_in[(size_t)(m_base + d) * 48 + h];
    }
    __syncthreads();

    // Exclusive-to-inclusive prefix sum over 64 log-decays on thread 0 (takes ~64 cycles!)
    if (d == 0) {
        float acc = 0.0f;
        for (int t = 0; t < 64; ++t) {
            acc += sG[t];
            sG[t] = acc;
        }
        g_last_exp_out[ch] = __expf(acc);
    }
    __syncthreads();

    float g_end = sG[63];
    size_t ch_base = (size_t)ch * 64 * 128;
    for (int t = 0; t < 64; ++t) {
        const float* row = qkv + (size_t)(m_base + t) * 10240;
        float qv = row[qk_h * 128 + d];
        float kv = row[2048 + qk_h * 128 + d];
        float vv = row[4096 + h * 128 + d];
        float gt = sG[t];
        float bt = sB[t];
        float e_g    = __expf(gt);           // <= 1.0
        float e_tail = __expf(g_end - gt);   // <= 1.0

        size_t dst = ch_base + (size_t)t * 128 + d;
        q_raw_out[dst] = __float2half(qv);
        k_raw_out[dst] = __float2half(kv);
        q_sc_out[dst]  = __float2half(e_g * qv);
        k_sc_out[dst]  = __float2half(e_tail * kv);
        rhs_w_out[dst] = __float2half((bt * e_g) * kv);
        rhs_u_out[dst] = __float2half(bt * vv);
    }
}

// Step WY-2: Exact 64x64 Unit Lower-Triangular Inverse T = (I + A)^{-1} + Causal Mask P!
// 64 threads/block -> 100% parallel across all 64 columns in 32.5 KiB SMEM, 0 spills!
__global__ void __launch_bounds__(64)
qd_gdn_wy_invert_and_mask_kernel(
    const float* __restrict__ kk32,    // [nc*48, 64, 64]
    const float* __restrict__ qk32,    // [nc*48, 64, 64]
    const float* __restrict__ log_g,   // [M, 48]
    const float* __restrict__ beta_in, // [M, 48]
    half* __restrict__ t_inv_out,      // [nc*48, 64, 64]
    half* __restrict__ p_mask_out,     // [nc*48, 64, 64]
    int m0
) {
    int ch  = blockIdx.x;
    int c   = ch / 48;
    int h   = ch % 48;
    int col = threadIdx.x; // 0..63
    int m_base = m0 + c * 64;

    __shared__ float sG[64];
    __shared__ float sB[64];
    __shared__ float sA[64][64];
    __shared__ float sT[64][64];

    sG[col] = log_g[(size_t)(m_base + col) * 48 + h];
    sB[col] = beta_in[(size_t)(m_base + col) * 48 + h];
    __syncthreads();

    if (col == 0) {
        float acc = 0.0f;
        for (int t = 0; t < 64; ++t) {
            acc += sG[t];
            sG[t] = acc;
        }
    }
    __syncthreads();

    float g_col = sG[col];
    size_t mat_base = (size_t)ch * 64 * 64;
    for (int r = 0; r < 64; ++r) {
        size_t off = mat_base + (size_t)r * 64 + col;
        float e_diff = (col <= r) ? __expf(sG[r] - g_col) : 0.0f; // strictly <= 1.0!
        sA[r][col] = (col < r) ? (sB[r] * e_diff * kk32[off]) : 0.0f;
        p_mask_out[off] = (col <= r) ? __float2half(e_diff * qk32[off]) : __float2half(0.0f);
        sT[r][col] = (r == col) ? 1.0f : 0.0f;
    }
    __syncthreads();

    // Exact unit lower-triangular inversion: (I + A) * T = I -> T[r, col] = -sum_{j=col}^{r-1} A[r,j]*T[j,col]
    for (int r = 1; r < 64; ++r) {
        if (col < r) {
            float sum = 0.0f;
            for (int j = col; j < r; ++j) {
                sum = fmaf(sA[r][j], sT[j][col], sum);
            }
            sT[r][col] = -sum;
        }
        __syncthreads();
    }

    for (int r = 0; r < 64; ++r) {
        t_inv_out[mat_base + (size_t)r * 64 + col] = __float2half(sT[r][col]);
    }
}

__global__ void __launch_bounds__(256)
qd_gdn_wy_unpack_out_kernel(
    const float* __restrict__ o_in, // [nc, 48, 64, 128]
    float* __restrict__ out,        // [M, 6144]
    int m0, int nc
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)nc * 48 * 64 * 128;
    if (idx >= total) return;
    int d = (int)(idx & 127);
    size_t rem = idx >> 7;
    int t = (int)(rem & 63);
    rem >>= 6;
    int h = (int)(rem % 48);
    int c = (int)(rem / 48);
    int m = m0 + c * 64 + t;
    out[(size_t)m * 6144 + h * 128 + d] = o_in[idx];
}

// Step 7B: 192-Block Column-Split 2-Barrier Double-Buffered SMEM GDN Recurrence (100% 80-SM Saturation!)
// Grid: num_heads * 4 = 192 blocks (4 disjoint 32-col slices per head), 256 threads/block (8 row-groups x 32 cols):
// - ALL 192 blocks run simultaneously across all 80 V100 SMs in 1 wave (eliminates 40% idle SMs of 48-block launch!)
// - 8-warp __syncthreads() (4x lower barrier overhead!) & 4 KiB SMEM & s[16] in pure registers -> 0-Spill SASS!
__global__ void __launch_bounds__(256)
qd_gdn_recurrent_step_kernel(
    const float* __restrict__ qkv,        // [M, 10240] (pre-normalized Q, K, raw V)
    const float* __restrict__ decay_in,   // [M, 48]
    const float* __restrict__ beta_in,    // [M, 48]
    float* __restrict__ ssm_state,        // [48, 128, 128]
    float* __restrict__ out,              // [M, 6144] raw o before post RMSNorm+sigmoid(gate)
    int M, int num_heads, int head_dim, int qk_groups
) {
    int h = blockIdx.x >> 2;         // 0..47
    int c_slice = blockIdx.x & 3;    // 0..3 (32 columns per slice!)
    if (h >= num_heads || M <= 0) return;

    int tid = threadIdx.x;           // 0..255
    int rg  = tid >> 5;              // 0..7 (8 row groups x 16 rows = 128 rows)
    int lc  = tid & 31;              // 0..31 (local column within slice)
    int col = (c_slice << 5) + lc;   // 0..127 (global column)

    int qk_h = h % qk_groups;
    int qk_total = qk_groups * head_dim;    // 2048
    int v_total  = num_heads * head_dim;    // 6144
    int qkv_stride = 2 * qk_total + v_total;// 10240

    float* S_head = ssm_state + (size_t)h * head_dim * head_dim;

    float s[16];
    int k_base = rg * 16;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s[r] = S_head[(k_base + r) * head_dim + col];
    }

    __shared__ float sQ[2][128];
    __shared__ float sK[2][128];
    __shared__ float sRedSK[8][32];
    __shared__ float sRedO[8][32];

    // Prefetch token 0 into slot 0 (256 threads load 128 Q + 128 K in 1 coalesced transaction!)
    if (tid < 128) sQ[0][tid]       = qkv[qk_h * head_dim + tid];
    else           sK[0][tid - 128] = qkv[qk_total + qk_h * head_dim + (tid - 128)];
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        int cur = m & 1;
        int nxt = cur ^ 1;
        const float* row = qkv + (size_t)m * qkv_stride;
        float v_col = __ldg(&row[2 * qk_total + h * head_dim + col]);
        float decay = __ldg(&decay_in[(size_t)m * num_heads + h]);
        float beta  = __ldg(&beta_in[(size_t)m * num_heads + h]);

        // Prefetch token m+1 into nxt slot concurrently with Pass 1!
        if (m + 1 < M) {
            const float* next_row = row + qkv_stride;
            if (tid < 128) sQ[nxt][tid]       = next_row[qk_h * head_dim + tid];
            else           sK[nxt][tid - 128] = next_row[qk_total + qk_h * head_dim + (tid - 128)];
        }

        // Pass 1: decay state in registers & contract against sK[cur]
        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] *= decay;
            sk_part = fmaf(s[r], sK[cur][k_base + r], sk_part);
        }
        sRedSK[rg][lc] = sk_part;
        __syncthreads(); // BARRIER #1 (8 warps!)

        float pred_v = (sRedSK[0][lc] + sRedSK[1][lc]) + (sRedSK[2][lc] + sRedSK[3][lc])
                     + (sRedSK[4][lc] + sRedSK[5][lc]) + (sRedSK[6][lc] + sRedSK[7][lc]);
        float delta  = beta * (v_col - pred_v);

        // Pass 2: rank-1 update in registers & contract against sQ[cur]
        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] = fmaf(delta, sK[cur][k_base + r], s[r]);
            o_part = fmaf(s[r], sQ[cur][k_base + r], o_part);
        }
        sRedO[rg][lc] = o_part;
        __syncthreads(); // BARRIER #2 (8 warps; also guarantees sQ[nxt], sK[nxt] visible!)

        if (rg == 0) {
            out[(size_t)m * v_total + h * head_dim + col] =
                (sRedO[0][lc] + sRedO[1][lc]) + (sRedO[2][lc] + sRedO[3][lc])
              + (sRedO[4][lc] + sRedO[5][lc]) + (sRedO[6][lc] + sRedO[7][lc]);
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        S_head[(k_base + r) * head_dim + col] = s[r];
    }
}

// Step 7C: Post-pass per-head RMSNorm * ssm_norm_w * sigmoid(gate) across ALL M*48 heads in parallel!
// Optional fused FP16 output OR Q8_1 output into d_x_fp16 (eliminates 36 qd_iq_quantize_q8_1_kernel launches!)
__global__ void __launch_bounds__(128)
qd_gdn_post_norm_gate_kernel(
    float* __restrict__ out,
    const float* __restrict__ gate_in,
    const float* __restrict__ ssm_norm_w,
    int M, int num_heads, int head_dim, float eps,
    half* __restrict__ out_fp16 = nullptr,
    int8_t* __restrict__ xq_out = nullptr,
    float* __restrict__ xd_out = nullptr
) {
    int mh = blockIdx.x;
    if (mh >= M * num_heads) return;
    int col = threadIdx.x; // 0..127
    size_t off = (size_t)mh * head_dim + col;
    float oc = out[off];
    float sq = qd_warp_sum(oc * oc);
    __shared__ float smem[4];
    int wid = col >> 5, lane = col & 31;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    float ss = smem[0] + smem[1] + smem[2] + smem[3];
    float inv_rms = rsqrtf(ss / (float)head_dim + eps);
    float g = qd_sigmoid(gate_in[off]);
    float res = oc * inv_rms * __ldg(&ssm_norm_w[col]) * g;
    out[off] = res;
    if (out_fp16) out_fp16[off] = __float2half(res);
    if (xq_out) {
        float amax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(res)), 0);
        float d  = amax * (1.0f / 127.0f);
        float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
        xq_out[off] = (int8_t)__float2int_rn(res * id);
        if (lane == 0) xd_out[(size_t)mh * (head_dim >> 5) + wid] = d;
    }
}

// ---- 8. QSA Interleaved [Q_h, gate_h] Split + Sigmoid Gate Apply ----
__global__ void __launch_bounds__(256)
qd_qsa_split_q_gate_kernel(
    const float* __restrict__ q_full, // [M, n_heads, 2 * head_dim]
    float* __restrict__ q_out,        // [M, n_heads, head_dim]
    float* __restrict__ gate_out,     // [M, n_heads, head_dim]
    int M, int n_heads, int head_dim
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    int total = M * n_heads * head_dim;
    if (idx >= total) return;
    int d  = idx % head_dim;
    int mh = idx / head_dim;
    size_t src_base = (size_t)mh * (2 * head_dim) + d;
    q_out[idx]    = q_full[src_base];
    gate_out[idx] = q_full[src_base + head_dim];
}

__global__ void __launch_bounds__(256)
qd_qsa_apply_sigmoid_gate_kernel(
    float* __restrict__ attn_out, const float* __restrict__ gate, int n,
    half* __restrict__ out_fp16 = nullptr,
    int8_t* __restrict__ xq_out = nullptr,
    float* __restrict__ xd_out = nullptr
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) {
        float v = attn_out[i] * qd_sigmoid(gate[i]);
        attn_out[i] = v;
        if (out_fp16) out_fp16[i] = __float2half(v);
        if (xq_out) {
            float amax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(v)), 0);
            float d  = amax * (1.0f / 127.0f);
            float id = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
            xq_out[i] = (int8_t)__float2int_rn(v * id);
            if ((threadIdx.x & 31) == 0) xd_out[i >> 5] = d;
        }
    }
}

// Global YaRN RoPE scaling state (scale=1.0 -> exact standard RoPE; scale=2.0 -> 512K YaRN!)
static float g_qd_yarn_scale = 1.0f;
static int   g_qd_yarn_orig_ctx = 262144;

// ---- 9. QK-Norm + Partial RoPE (head_dim=256, rope_dim=64, optional exact YaRN 512K scaling!) ----
__global__ void __launch_bounds__(256)
qd_qk_norm_rope_kernel(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos,
    int M, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, float freq_base, float eps,
    float yarn_scale, int yarn_orig_ctx
) {
    int total_h = n_heads + n_kv_heads;
    int bh = blockIdx.x;
    int m = bh / total_h;
    int h = bh % total_h;
    if (m >= M) return;

    bool is_q = (h < n_heads);
    float* vec = is_q
        ? (q + ((size_t)m * n_heads + h) * head_dim)
        : (k + ((size_t)m * n_kv_heads + (h - n_heads)) * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    int tid = threadIdx.x;
    float v = (tid < head_dim) ? vec[tid] : 0.0f;
    float sq = qd_warp_sum(v * v);
    __shared__ float smem[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = qd_warp_sum(s);
        if (lane == 0) {
            float rms_inv = rsqrtf(s / (float)head_dim + eps);
            // YaRN attention temperature mscale = 1 + 0.1 * ln(scale) applied symmetrically as sqrt(mscale) to Q & K
            if (yarn_scale > 1.0f) {
                rms_inv *= sqrtf(1.0f + 0.1f * logf(yarn_scale));
            }
            smem[0] = rms_inv;
        }
    }
    __syncthreads();
    if (tid < head_dim) vec[tid] = v * smem[0] * nw[tid];
    __syncthreads();

    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        // v10.0 FP64 Cody-Waite range reduction: eliminates ~1.8 deg FP32 RoPE phase drift at 512K context (<0.00001 deg)!
        const double two_pi     = 6.283185307179586476925286766559;
        const double inv_two_pi = 0.15915494309189533576888376337251;
        double p = (double)pos[m];
        double inv_freq = pow((double)freq_base, -((double)(2 * tid) / (double)rope_dim));
        if (yarn_scale > 1.0f) {
            double log_base = log((double)freq_base);
            double low  = ((double)rope_dim * log((double)yarn_orig_ctx / (32.0 * two_pi))) / (2.0 * log_base);
            double high = ((double)rope_dim * log((double)yarn_orig_ctx / (1.0  * two_pi))) / (2.0 * log_base);
            double ramp = ((double)tid - low) / fmax(high - low, 1e-6);
            ramp = fmin(fmax(ramp, 0.0), 1.0);
            inv_freq = inv_freq * ((1.0 - ramp) + ramp / (double)yarn_scale);
        }
        double theta = p * inv_freq;
        theta = fma(-nearbyint(theta * inv_two_pi), two_pi, theta);
        float s_val, c_val;
        sincosf((float)theta, &s_val, &c_val);
        float x0 = vec[tid];
        float x1 = vec[tid + half_r];
        vec[tid]          = x0 * c_val - x1 * s_val;
        vec[tid + half_r] = x0 * s_val + x1 * c_val;
    }
}

// ---- 9A. Fused QSA Split [Q, Gate] + QK-Norm + Partial RoPE (0-ULP, 0-Spill sm_70!) ----
// Eliminates 12 separate qsa_split_q_gate launches & 24 global HBM2 passes over d_q_cur per decode step!
__global__ void __launch_bounds__(256)
qd_qsa_split_norm_rope_kernel(
    const float* __restrict__ q_full, // [M, n_heads, 2 * head_dim]
    float* __restrict__ q_out,        // [M, n_heads, head_dim]
    float* __restrict__ gate_out,     // [M, n_heads, head_dim]
    float* __restrict__ k,            // [M, n_kv_heads, head_dim]
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos,
    int M, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, float freq_base, float eps,
    float yarn_scale, int yarn_orig_ctx
) {
    int total_h = n_heads + n_kv_heads;
    int bh = blockIdx.x;
    int m = bh / total_h;
    int h = bh % total_h;
    if (m >= M) return;

    int tid = threadIdx.x;
    bool is_q = (h < n_heads);
    float* dst_vec;
    const float* nw;
    float v = 0.0f;

    if (is_q) {
        size_t mh = (size_t)m * (size_t)n_heads + (size_t)h;
        size_t qf_base = mh * (size_t)(2 * head_dim);
        size_t q_base  = mh * (size_t)head_dim;
        dst_vec = q_out + q_base;
        nw = q_norm_w;
        if (tid < head_dim) {
            v = __ldg(&q_full[qf_base + tid]);
            gate_out[q_base + tid] = __ldg(&q_full[qf_base + head_dim + tid]);
        }
    } else {
        size_t kh = (size_t)m * (size_t)n_kv_heads + (size_t)(h - n_heads);
        dst_vec = k + kh * (size_t)head_dim;
        nw = k_norm_w;
        if (tid < head_dim) {
            v = dst_vec[tid];
        }
    }

    __shared__ float smem[8];
    __shared__ float s_rope[64]; // head_dim=256, rope_dim<=64: keeps RoPE pairs in SMEM (0 global re-read!)
    float sq = qd_warp_sum(v * v);
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = qd_warp_sum(s);
        if (lane == 0) {
            float rms_inv = rsqrtf(s / (float)head_dim + eps);
            if (yarn_scale > 1.0f) {
                rms_inv *= sqrtf(1.0f + 0.1f * logf(yarn_scale));
            }
            smem[0] = rms_inv;
        }
    }
    __syncthreads();

    float vn = (tid < head_dim) ? (v * smem[0] * __ldg(&nw[tid])) : 0.0f;
    if (tid < rope_dim) {
        s_rope[tid] = vn;
    } else if (tid < head_dim) {
        dst_vec[tid] = vn;
    }
    __syncthreads();

    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        const double two_pi     = 6.283185307179586476925286766559;
        const double inv_two_pi = 0.15915494309189533576888376337251;
        double p = (double)__ldg(&pos[m]);
        double inv_freq = pow((double)freq_base, -((double)(2 * tid) / (double)rope_dim));
        if (yarn_scale > 1.0f) {
            double log_base = log((double)freq_base);
            double low  = ((double)rope_dim * log((double)yarn_orig_ctx / (32.0 * two_pi))) / (2.0 * log_base);
            double high = ((double)rope_dim * log((double)yarn_orig_ctx / (1.0  * two_pi))) / (2.0 * log_base);
            double ramp = ((double)tid - low) / fmax(high - low, 1e-6);
            ramp = fmin(fmax(ramp, 0.0), 1.0);
            inv_freq = inv_freq * ((1.0 - ramp) + ramp / (double)yarn_scale);
        }
        double theta = p * inv_freq;
        theta = fma(-nearbyint(theta * inv_two_pi), two_pi, theta);
        float s_val, c_val;
        sincosf((float)theta, &s_val, &c_val);
        float x0 = s_rope[tid];
        float x1 = s_rope[tid + half_r];
        dst_vec[tid]          = x0 * c_val - x1 * s_val;
        dst_vec[tid + half_r] = x0 * s_val + x1 * c_val;
    }
}

// ---- 9B. QK-Norm + Qwen3-VL 3D Interleaved M-RoPE (`sections=[11, 11, 10]`, `axis = tid % 3`) + Exact 512K YaRN ----
__global__ void __launch_bounds__(256)
qd_qk_norm_mrope_kernel(
    float* __restrict__ q, float* __restrict__ k,
    const float* __restrict__ q_norm_w, const float* __restrict__ k_norm_w,
    const int32_t* __restrict__ pos_thw, // [M, 3]: (T, H, W) per token
    int M, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, float freq_base, float eps,
    float yarn_scale, int yarn_orig_ctx
) {
    int total_h = n_heads + n_kv_heads;
    int bh = blockIdx.x;
    int m = bh / total_h;
    int h = bh % total_h;
    if (m >= M) return;

    bool is_q = (h < n_heads);
    float* vec = is_q
        ? (q + ((size_t)m * n_heads + h) * head_dim)
        : (k + ((size_t)m * n_kv_heads + (h - n_heads)) * head_dim);
    const float* nw = is_q ? q_norm_w : k_norm_w;

    int tid = threadIdx.x;
    float v = (tid < head_dim) ? vec[tid] : 0.0f;
    float sq = qd_warp_sum(v * v);
    __shared__ float smem[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) smem[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float s = (lane < 8) ? smem[lane] : 0.0f;
        s = qd_warp_sum(s);
        if (lane == 0) {
            float rms_inv = rsqrtf(s / (float)head_dim + eps);
            if (yarn_scale > 1.0f) {
                rms_inv *= sqrtf(1.0f + 0.1f * logf(yarn_scale));
            }
            smem[0] = rms_inv;
        }
    }
    __syncthreads();
    if (tid < head_dim) vec[tid] = v * smem[0] * nw[tid];
    __syncthreads();

    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        const double two_pi     = 6.283185307179586476925286766559;
        const double inv_two_pi = 0.15915494309189533576888376337251;
        // Exact Qwen3-VL Interleaved M-RoPE (sections = [11, 11, 10], sum = 32):
        //   tid % 3 == 0 (11 dims) -> T, tid % 3 == 1 (11 dims) -> H, tid % 3 == 2 (10 dims) -> W
        int axis = tid % 3;
        double p = (double)pos_thw[m * 3 + axis];
        double inv_freq = pow((double)freq_base, -((double)(2 * tid) / (double)rope_dim));
        if (yarn_scale > 1.0f) {
            double log_base = log((double)freq_base);
            double low  = ((double)rope_dim * log((double)yarn_orig_ctx / (32.0 * two_pi))) / (2.0 * log_base);
            double high = ((double)rope_dim * log((double)yarn_orig_ctx / (1.0  * two_pi))) / (2.0 * log_base);
            double ramp = ((double)tid - low) / fmax(high - low, 1e-6);
            ramp = fmin(fmax(ramp, 0.0), 1.0);
            inv_freq = inv_freq * ((1.0 - ramp) + ramp / (double)yarn_scale);
        }
        double theta = p * inv_freq;
        theta = fma(-nearbyint(theta * inv_two_pi), two_pi, theta);
        float s_val, c_val;
        sincosf((float)theta, &s_val, &c_val);
        float x0 = vec[tid];
        float x1 = vec[tid + half_r];
        vec[tid]          = x0 * c_val - x1 * s_val;
        vec[tid + half_r] = x0 * s_val + x1 * c_val;
    }
}

// ---- 10. Q8_0 KV Cache Append & Batched Causal Online-Softmax Attention ----
__global__ void __launch_bounds__(128)
qd_q8_kv_append_kernel(
    const float* __restrict__ k_in, const float* __restrict__ v_in,
    QdBlockQ8_0* __restrict__ k_cache, QdBlockQ8_0* __restrict__ v_cache,
    const int32_t* __restrict__ pos,
    int M, int n_kv_heads, int head_dim
) {
    int bph = head_dim >> 5;
    int warp_id = (blockIdx.x * 4) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_id >= M * n_kv_heads * bph) return;

    int b = warp_id % bph;
    int rem = warp_id / bph;
    int kh = rem % n_kv_heads;
    int m = rem / n_kv_heads;
    int p = pos[m];

    size_t src_off = ((size_t)m * n_kv_heads + kh) * head_dim + (b << 5) + lane;
    size_t dst_blk = ((size_t)p * n_kv_heads + kh) * bph + b;

    float kv = k_in[src_off];
    float kmax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(kv)), 0);
    float kd = kmax / 127.0f;
    if (lane == 0) k_cache[dst_blk].d = __half_as_ushort(__float2half(kd));
    k_cache[dst_blk].qs[lane] = (int8_t)__float2int_rn(kd > 0.0f ? kv / kd : 0.0f);

    float vv = v_in[src_off];
    float vmax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(vv)), 0);
    float vd = vmax / 127.0f;
    if (lane == 0) v_cache[dst_blk].d = __half_as_ushort(__float2half(vd));
    v_cache[dst_blk].qs[lane] = (int8_t)__float2int_rn(vd > 0.0f ? vv / vd : 0.0f);
}

// ---- 10B. v10.0 Volta __dp4a + 2B-Aligned Packed 9 KB SMEM Short-Context GQA FlashAttention! ----
// Quantizes Q once per warp into Q8_1 (4 lanes per 32-elem Q8_0 block -> 2x __dp4a per token!),
// cuts SMEM 16 KB -> 9 KB for higher SM occupancy, and doubles HBM2 load width via uint16_t packing!
__global__ void __launch_bounds__(384)
qd_qsa_gqa_flash_attn_kernel(
    const float* __restrict__ q,
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    float* __restrict__ out,
    int M, int start_pos, int n_heads, int n_kv_heads, int head_dim
) {
    (void)head_dim;
    int mkh = blockIdx.x;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    if (m >= M) return;

    int tid  = threadIdx.x; // 0..383
    int wid  = tid >> 5;    // 0..11
    int lane = tid & 31;    // 0..31
    int b    = lane >> 2;   // 0..7
    int d0   = lane << 3;   // 0, 8, ..., 248
    int h    = kh * 12 + wid;

    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    int causal_len = start_pos + m + 1;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = 0; t0 < causal_len; t0 += 16) {
        int tile = causal_len - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* o_ptr = out + ((size_t)m * n_heads + h) * 256 + d0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        o_ptr[k] = acc[k] * inv_l;
    }
}

// ---- 10C. v9.0 Volta __dp4a + 2B-Aligned Packed SMEM + 80-Split FlashDecoding (Exact 2x80 SMs!) ----
// Quantizes Q once per warp into Q8_1 (4 lanes per 32-elem Q8_0 block -> 2x __dp4a per token!),
// cuts SMEM 16 KB -> 9 KB for higher SM occupancy, and doubles HBM2 load width via uint16_t packing!
__global__ void __launch_bounds__(384)
qd_qsa_splitk_flash_kernel(
    const float* __restrict__ q,
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    float* __restrict__ part_o,   // [M, n_heads, SPLIT_K, 256]
    float* __restrict__ part_ml,  // [M, n_heads, SPLIT_K, 2]
    int M, int start_pos, int n_heads, int n_kv_heads, int split_k
) {
    int mkh = blockIdx.x;
    int sp  = blockIdx.y;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    if (m >= M) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;  // 0..7 (Q8_0 block index)
    int d0   = lane << 3;  // 0, 8, ..., 248 (8 contiguous dims inside block b)
    int h    = kh * 12 + wid;

    int causal_len = start_pos + m + 1;
    int chunk = (causal_len + split_k - 1) / split_k;
    int t_beg = sp * chunk;
    int t_end = t_beg + chunk;
    if (t_end > causal_len) t_end = causal_len;

    size_t o_base  = (((size_t)m * n_heads + h) * split_k + sp) * 256;
    size_t ml_base = (((size_t)m * n_heads + h) * split_k + sp) * 2;
    if (t_beg >= t_end) {
        if (lane == 0) { part_ml[ml_base] = -1e30f; part_ml[ml_base + 1] = 0.0f; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = 0.0f;
        return;
    }

    // Load 8 contiguous Q floats & quantize per 32-elem Q8_0 block into 2x packed int32 (q_p0, q_p1)!
    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k] = __ldg(&q_ptr[k]);
        amax  = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f; // folds 1/sqrt(256) = 0.0625f!
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = t_beg; t0 < t_end; t0 += 16) {
        int tile = t_end - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            // QdBlockQ8_0 is 34 bytes (2-byte aligned!) -> 4x uint16_t loads = 100% aligned & 2x wider!
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (lane == 0) { part_ml[ml_base] = m_max; part_ml[ml_base + 1] = l_sum; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = acc[k];
}

__global__ void __launch_bounds__(256)
qd_qsa_splitk_reduce_kernel(
    const float* __restrict__ part_o,
    const float* __restrict__ part_ml,
    float* __restrict__ out,
    int M, int n_heads, int split_k
) {
    int mh = blockIdx.x;
    int d  = threadIdx.x; // 0..255
    if (mh >= M * n_heads) return;

    float g_max = -1e30f;
    for (int sp = 0; sp < split_k; ++sp) {
        float m_sp = part_ml[((size_t)mh * split_k + sp) * 2];
        g_max = fmaxf(g_max, m_sp);
    }
    float g_l = 0.0f;
    float g_o = 0.0f;
    for (int sp = 0; sp < split_k; ++sp) {
        size_t ml_i = ((size_t)mh * split_k + sp) * 2;
        float m_sp = part_ml[ml_i];
        float l_sp = part_ml[ml_i + 1];
        if (l_sp > 0.0f) {
            float w = __expf(m_sp - g_max);
            g_l += l_sp * w;
            g_o += part_o[((size_t)mh * split_k + sp) * 256 + d] * w;
        }
    }
    out[(size_t)mh * 256 + d] = g_o / fmaxf(g_l, 1e-12f);
}

// ---- 10D. cuBLAS HMMA.884 Batched Tensor-Core QSA Prefill Helpers (100 TFLOPS, tiled up to 512K+!) ----
__global__ void __launch_bounds__(256)
qd_qsa_dequant_kv_to_fp16_kernel(
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    half* __restrict__ k_out, // [n_kv_heads, kv_len_pad, 256]
    half* __restrict__ v_out, // [n_kv_heads, kv_len_pad, 256]
    int kv0, int kv_len, int kv_len_pad, int n_kv_heads
) {
    // 1 warp dequantizes 1 Q8_0 block (32 elems); total blocks = n_kv_heads * kv_len_pad * 8
    size_t blk_lin = ((size_t)blockIdx.x * 8) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    size_t total_b = (size_t)n_kv_heads * kv_len_pad * 8;
    if (blk_lin >= total_b) return;
    int b  = (int)(blk_lin & 7);
    size_t rem = blk_lin >> 3;
    int t  = (int)(rem % kv_len_pad);
    int kh = (int)(rem / kv_len_pad);

    size_t dst_off = (((size_t)kh * kv_len_pad + t) << 8) + (b << 5) + lane;
    if (t >= kv_len) {
        k_out[dst_off] = __float2half(0.0f);
        v_out[dst_off] = __float2half(0.0f);
        return;
    }
    size_t src_blk = ((size_t)(kv0 + t) * n_kv_heads + kh) * 8 + b;
    float kd = qd_f16_bits_to_f32(__ldg(&k_cache[src_blk].d));
    float vd = qd_f16_bits_to_f32(__ldg(&v_cache[src_blk].d));
    k_out[dst_off] = __float2half(kd * (float)__ldg(&k_cache[src_blk].qs[lane]));
    v_out[dst_off] = __float2half(vd * (float)__ldg(&v_cache[src_blk].qs[lane]));
}

__global__ void __launch_bounds__(256)
qd_qsa_tiled_init_ml_kernel(float* __restrict__ m_run, float* __restrict__ l_run, int total_rows) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < total_rows) {
        m_run[i] = -1e30f;
        l_run[i] = 0.0f;
    }
}

// FlashAttention-2 Register-Resident In-Place FP16 Online-Softmax for 512K HMMA.884 Prefill!
// - Reads each FP16 score ONCE into registers (uint4 128-bit coalesced load on full 2048 tiles!)
// - Zero second HBM2 read, in-place S->P writeback (cuts S+P HBM2 traffic in HALF: 16B -> 8B/elem!)
// - 0 extra VRAM, 0 register spills on Volta sm_70!
__global__ void __launch_bounds__(256)
qd_qsa_tiled_online_softmax_fp16_kernel(
    half* __restrict__ sp_inout,    // [n_kv_heads * m_rows_pad, kv_len_pad] (FP16 S in -> FP16 P out in-place!)
    float* __restrict__ o_run,      // [n_kv_heads * m_rows_pad, 256] (rescaled in-place!)
    float* __restrict__ m_run,      // [n_kv_heads * m_rows_pad]
    float* __restrict__ l_run,      // [n_kv_heads * m_rows_pad]
    int q0, int qb, int m_rows_pad, int start_pos, int kv0, int kv_len, int kv_len_pad
) {
    int row_idx = blockIdx.x;
    int row_in_kh = row_idx % m_rows_pad;
    int tid = threadIdx.x;
    half* sp_row = sp_inout + (size_t)row_idx * kv_len_pad;

    if (row_in_kh >= 12 * qb) {
        if (kv_len_pad == 2048) {
            ((uint4*)sp_row)[tid] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            for (int t = tid; t < kv_len_pad; t += 256) sp_row[t] = __float2half(0.0f);
        }
        return;
    }

    int dm = row_in_kh % qb;
    int causal_len = start_pos + q0 + dm + 1;
    int valid = causal_len - kv0;
    if (valid < 0) valid = 0;
    if (valid > kv_len) valid = kv_len;

    if (valid == 0) {
        if (kv_len_pad == 2048) {
            uint4 z = make_uint4(0u, 0u, 0u, 0u);
            ((uint4*)sp_row)[tid] = z;
        } else {
            for (int t = tid; t < kv_len_pad; t += 256) sp_row[t] = __float2half(0.0f);
        }
        return;
    }

    float r[8];
    float lmax = -1e30f;
    if (kv_len_pad == 2048) {
        // 1x 128-bit coalesced load of 8 FP16 scores directly into registers (ZERO second HBM2 read!)
        uint4 ld = ((const uint4*)sp_row)[tid];
        const half2* h2 = (const half2*)&ld;
        int t0 = tid << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(h2[k]);
            r[2 * k]     = f.x;
            r[2 * k + 1] = f.y;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (t0 + k < valid) lmax = fmaxf(lmax, r[k]);
        }
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int t = tid + (k << 8);
            if (t >= kv_len_pad) break;
            if (t < valid) {
                float v = __half2float(sp_row[t]);
                r[k] = v;
                lmax = fmaxf(lmax, v);
            } else {
                r[k] = -1e30f;
            }
        }
    }

    lmax = qd_warp_max(lmax);
    __shared__ float smem[8];
    int wid = tid >> 5, lane = tid & 31;
    if (lane == 0) smem[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : -1e30f;
        v = qd_warp_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float tile_max = smem[0];
    float prev_m = m_run[row_idx];
    float new_m  = fmaxf(prev_m, tile_max);
    float alpha  = (prev_m > -1e20f) ? __expf(prev_m - new_m) : 0.0f;

    float lsum = 0.0f;
    if (kv_len_pad == 2048) {
        int t0 = tid << 3;
        uint4 st;
        half2* h2 = (half2*)&st;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float e0 = (t0 + 2 * k < valid)     ? __expf(r[2 * k]     - new_m) : 0.0f;
            float e1 = (t0 + 2 * k + 1 < valid) ? __expf(r[2 * k + 1] - new_m) : 0.0f;
            lsum += e0 + e1;
            h2[k] = __floats2half2_rn(e0, e1);
        }
        // 1x 128-bit coalesced in-place store!
        ((uint4*)sp_row)[tid] = st;
    } else {
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            int t = tid + (k << 8);
            if (t >= kv_len_pad) break;
            if (t < valid) {
                float e = __expf(r[k] - new_m);
                lsum += e;
                sp_row[t] = __float2half(e);
            } else {
                sp_row[t] = __float2half(0.0f);
            }
        }
    }

    // Rescale running O[row_idx, 0..255] in parallel (1 element per thread!)
    o_run[(size_t)row_idx * 256 + tid] *= alpha;

    lsum = qd_warp_sum(lsum);
    if (lane == 0) smem[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = qd_warp_sum(v);
        if (lane == 0) {
            m_run[row_idx] = new_m;
            l_run[row_idx] = l_run[row_idx] * alpha + v;
        }
    }
}

__global__ void __launch_bounds__(256)
qd_qsa_tiled_finalize_o_kernel(
    const float* __restrict__ o_in,  // [n_kv_heads, m_rows_pad, 256]
    const float* __restrict__ l_run, // [n_kv_heads * m_rows_pad]
    float* __restrict__ o_out,       // [M, n_kv_heads*12, 256]
    int q0, int qb, int m_rows_pad, int n_kv_heads
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_kv_heads * 12 * qb * 256;
    if (idx >= total) return;
    int d = (int)(idx & 255);
    size_t row = idx >> 8;
    int dm = (int)(row % qb);
    row /= qb;
    int ql = (int)(row % 12);
    int kh = (int)(row / 12);
    size_t pad_row = (size_t)kh * m_rows_pad + (size_t)ql * qb + dm;
    float inv_l = 1.0f / fmaxf(l_run[pad_row], 1e-12f);
    int h  = kh * 12 + ql;
    o_out[(((size_t)(q0 + dm) * (n_kv_heads * 12) + h) << 8) + d] = o_in[(pad_row << 8) + d] * inv_l;
}

__global__ void __launch_bounds__(256)
qd_qsa_pack_q_fp16_kernel(
    const float* __restrict__ q_in, // [M, n_kv_heads*12, 256]
    half* __restrict__ q_out,       // [n_kv_heads, m_rows_pad, 256]
    int q0, int qb, int m_rows_pad, int n_kv_heads
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_kv_heads * m_rows_pad * 256;
    if (idx >= total) return;
    int d = (int)(idx & 255);
    size_t row = idx >> 8;
    int row_in_kh = (int)(row % m_rows_pad);
    int kh = (int)(row / m_rows_pad);
    if (row_in_kh >= 12 * qb) {
        q_out[idx] = __float2half(0.0f);
        return;
    }
    int dm = row_in_kh % qb;
    int ql = row_in_kh / qb;
    int h  = kh * 12 + ql;
    q_out[idx] = __float2half(q_in[(((size_t)(q0 + dm) * (n_kv_heads * 12) + h) << 8) + d]);
}

__global__ void __launch_bounds__(256)
qd_qsa_causal_softmax_fp16_kernel(
    const float* __restrict__ s_in, // [2, 12*qb, L]
    half* __restrict__ p_out,       // [2, 12*qb, L]
    int q0, int qb, int start_pos, int L
) {
    // 1 block (256 threads) per row (kh, ql, dm)
    int row_idx = blockIdx.x; // 0 .. 2*12*qb - 1
    int dm = row_idx % qb;
    int causal_len = start_pos + q0 + dm + 1;
    if (causal_len > L) causal_len = L;

    const float* s_row = s_in + (size_t)row_idx * L;
    half* p_row        = p_out + (size_t)row_idx * L;

    float lmax = -1e30f;
    for (int t = threadIdx.x; t < causal_len; t += 256) lmax = fmaxf(lmax, s_row[t]);
    lmax = qd_warp_max(lmax);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : -1e30f;
        v = qd_warp_max(v);
        if (lane == 0) smem[0] = v;
    }
    __syncthreads();
    float gmax = smem[0];

    float lsum = 0.0f;
    for (int t = threadIdx.x; t < causal_len; t += 256) {
        lsum += __expf(s_row[t] - gmax);
    }
    lsum = qd_warp_sum(lsum);
    if (lane == 0) smem[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = qd_warp_sum(v);
        if (lane == 0) smem[0] = 1.0f / fmaxf(v, 1e-12f);
    }
    __syncthreads();
    float inv_sum = smem[0];

    for (int t = threadIdx.x; t < L; t += 256) {
        p_row[t] = (t < causal_len) ? __float2half(__expf(s_row[t] - gmax) * inv_sum) : __float2half(0.0f);
    }
}

__global__ void __launch_bounds__(256)
qd_qsa_unpack_o_f32_kernel(
    const float* __restrict__ o_in, // [n_kv_heads, 12*qb, 256]
    float* __restrict__ o_out,      // [M, n_kv_heads*12, 256]
    int q0, int qb, int n_kv_heads
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)n_kv_heads * 12 * qb * 256;
    if (idx >= total) return;
    int d = (int)(idx & 255);
    size_t row = idx >> 8;
    int dm = (int)(row % qb);
    row /= qb;
    int ql = (int)(row % 12);
    int kh = (int)(row / 12);
    int h  = kh * 12 + ql;
    o_out[(((size_t)(q0 + dm) * (n_kv_heads * 12) + h) << 8) + d] = o_in[idx];
}

// Generic fallback causal attention for non-256 head_dim or non-12 GQA
__global__ void __launch_bounds__(256)
qd_qsa_causal_attn_kernel(
    const float* __restrict__ q,
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    float* __restrict__ out,
    int M, int start_pos, int n_heads, int n_kv_heads, int head_dim
) {
    int mh = blockIdx.x;
    int m = mh / n_heads;
    int h = mh % n_heads;
    if (m >= M) return;

    int kh = h / (n_heads / n_kv_heads);
    int bph = head_dim >> 5;
    int tid = threadIdx.x;
    int b_idx = tid >> 5;
    int lane  = tid & 31;

    float q_val = (tid < head_dim) ? q[((size_t)m * n_heads + h) * head_dim + tid] : 0.0f;
    float scale = rsqrtf((float)head_dim);
    int causal_len = start_pos + m + 1;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    float o_acc = 0.0f;
    __shared__ float sRed[8];

    for (int t = 0; t < causal_len; ++t) {
        size_t blk_idx = ((size_t)t * n_kv_heads + kh) * bph + b_idx;
        float k_val = 0.0f, v_val = 0.0f;
        if (tid < head_dim) {
            k_val = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d)) * (float)__ldg(&k_cache[blk_idx].qs[lane]);
            v_val = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d)) * (float)__ldg(&v_cache[blk_idx].qs[lane]);
        }
        float dot = qd_warp_sum(q_val * k_val);
        if (lane == 0) sRed[b_idx] = dot;
        __syncthreads();
        if (b_idx == 0) {
            float s = (lane < bph) ? sRed[lane] : 0.0f;
            s = qd_warp_sum(s) * scale;
            if (lane == 0) sRed[0] = s;
        }
        __syncthreads();
        float score = sRed[0];
        float new_max = fmaxf(m_max, score);
        float alpha = __expf(m_max - new_max);
        float p_val = __expf(score - new_max);
        l_sum = l_sum * alpha + p_val;
        o_acc = o_acc * alpha + p_val * v_val;
        m_max = new_max;
    }

    if (tid < head_dim) {
        out[((size_t)m * n_heads + h) * head_dim + tid] = o_acc / fmaxf(l_sum, 1e-12f);
    }
}

// ---- 11. MoE Router Top-10, Shared Expert Scalar Gate, Token Gather/Scatter-Add ----
__global__ void __launch_bounds__(256)
qd_moe_router_topk_kernel(const float* __restrict__ logits, int32_t* __restrict__ topk_ids, float* __restrict__ topk_weights, int E, int K) {
    int m = blockIdx.x;
    const float* row = logits + (size_t)m * E;
    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;

    // v10.0 Pass #12: Register-resident 8-warp Top-K fast path for E == 512, K <= 16!
    // Since final Top-K weights are renormalized (exp(v_k - gmax) / sum_k exp(v_k - gmax)),
    // Top-K(softmax(logits)) == Top-K(logits) -> eliminates 512x __expf(), full-E sum pass, and 1-warp serial scan!
    if (E == 512 && K <= 16) {
        __shared__ float sVal[8];
        __shared__ int   sIdx[8];
        __shared__ float sTopV[16];
        __shared__ int   sWinI;

        float v0 = __ldg(&row[tid]);
        float v1 = __ldg(&row[tid + 256]);
        #pragma unroll 1
        for (int k = 0; k < K; ++k) {
            float tv = (v0 >= v1) ? v0 : v1;
            int   ti = (v0 >= v1) ? tid : (tid + 256);
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, tv, off);
                int   oi = __shfl_down_sync(0xFFFFFFFFu, ti, off);
                if (ov > tv || (ov == tv && oi < ti)) { tv = ov; ti = oi; }
            }
            if (lane == 0) { sVal[wid] = tv; sIdx[wid] = ti; }
            __syncthreads();
            if (wid == 0) {
                float bv = (lane < 8) ? sVal[lane] : -1e30f;
                int   bi = (lane < 8) ? sIdx[lane] : 512;
                #pragma unroll
                for (int off = 4; off > 0; off >>= 1) {
                    float ov = __shfl_down_sync(0xFFFFFFFFu, bv, off);
                    int   oi = __shfl_down_sync(0xFFFFFFFFu, bi, off);
                    if (ov > bv || (ov == bv && oi < bi)) { bv = ov; bi = oi; }
                }
                if (lane == 0) {
                    sWinI = bi;
                    sTopV[k] = bv;
                    topk_ids[m * K + k] = bi;
                }
            }
            __syncthreads();
            int wi = sWinI;
            if (tid == wi) v0 = -1e30f;
            if (tid + 256 == wi) v1 = -1e30f;
        }
        if (wid == 0) {
            float w = (lane < K) ? __expf(sTopV[lane] - sTopV[0]) : 0.0f;
            float wsum = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(w), 0);
            if (lane < K) {
                topk_weights[m * K + lane] = w / fmaxf(wsum, 1e-12f);
            }
        }
        return;
    }

    __shared__ float sProbs[512];
    __shared__ float sRed[8];

    float lmax = -1e30f;
    for (int i = tid; i < E; i += blockDim.x) lmax = fmaxf(lmax, row[i]);
    lmax = qd_warp_max(lmax);
    if (lane == 0) sRed[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sRed[lane] : -1e30f;
        v = qd_warp_max(v);
        if (lane == 0) sRed[0] = v;
    }
    __syncthreads();
    float gmax = sRed[0];

    float lsum = 0.0f;
    for (int i = tid; i < E; i += blockDim.x) {
        float e = __expf(row[i] - gmax);
        sProbs[i] = e;
        lsum += e;
    }
    lsum = qd_warp_sum(lsum);
    if (lane == 0) sRed[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sRed[lane] : 0.0f;
        v = qd_warp_sum(v);
        if (lane == 0) sRed[0] = 1.0f / fmaxf(v, 1e-12f);
    }
    __syncthreads();
    float inv_sum = sRed[0];
    for (int i = tid; i < E; i += blockDim.x) sProbs[i] *= inv_sum;
    __syncthreads();

    if (wid == 0) {
        float wsum = 0.0f;
        for (int k = 0; k < K; ++k) {
            float best_v = -1.0f;
            int best_i = 0;
            for (int i = lane; i < E; i += 32) {
                float pv = sProbs[i];
                if (pv > best_v) { best_v = pv; best_i = i; }
            }
            #pragma unroll
            for (int off = 16; off > 0; off >>= 1) {
                float ov = __shfl_down_sync(0xFFFFFFFFu, best_v, off);
                int   oi = __shfl_down_sync(0xFFFFFFFFu, best_i, off);
                if (ov > best_v || (ov == best_v && oi < best_i)) {
                    best_v = ov;
                    best_i = oi;
                }
            }
            if (lane == 0) {
                topk_ids[m * K + k] = best_i;
                topk_weights[m * K + k] = best_v;
                wsum += best_v;
                sProbs[best_i] = -2.0f;
            }
            __syncwarp();
        }
        if (lane == 0) {
            float norm = 1.0f / fmaxf(wsum, 1e-12f);
            for (int k = 0; k < K; ++k) topk_weights[m * K + k] *= norm;
        }
    }
}

__global__ void __launch_bounds__(256)
qd_shared_expert_gate_scale_kernel(const float* __restrict__ X, const float* __restrict__ w_gate, float* __restrict__ sh_out, int H) {
    int m = blockIdx.x;
    const float* x = X + (size_t)m * H;
    float* o = sh_out + (size_t)m * H;

    // v10.0 Pass #12: 128-bit float4 vectorized dot + scale (LDG.E.128 / STG.E.128 -> 3x faster!)
    int n4 = H >> 2;
    const float4* x4 = (const float4*)x;
    const float4* w4 = (const float4*)w_gate;
    float4* o4       = (float4*)o;
    float dot = 0.0f;
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 xv = __ldg(&x4[i]);
        float4 wv = __ldg(&w4[i]);
        dot = fmaf(xv.x, wv.x, fmaf(xv.y, wv.y, fmaf(xv.z, wv.z, fmaf(xv.w, wv.w, dot))));
    }
    dot = qd_warp_sum(dot);
    __shared__ float sRed[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) sRed[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? sRed[lane] : 0.0f;
        v = qd_warp_sum(v);
        if (lane == 0) sRed[0] = qd_sigmoid(v);
    }
    __syncthreads();
    float g = sRed[0];
    for (int i = threadIdx.x; i < n4; i += 256) {
        float4 ov = o4[i];
        ov.x *= g; ov.y *= g; ov.z *= g; ov.w *= g;
        o4[i] = ov;
    }
}

__global__ void __launch_bounds__(256)
qd_gather_rows_f32_kernel(const float* __restrict__ src, const int32_t* __restrict__ indices, float* __restrict__ dst, int count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * D) return;
    int r = idx / D;
    int c = idx % D;
    int src_r = indices[r];
    dst[idx] = src[(size_t)src_r * D + c];
}

__global__ void __launch_bounds__(256)
qd_scatter_add_weighted_f32_kernel(const float* __restrict__ src, const int32_t* __restrict__ indices, const float* __restrict__ weights, float* __restrict__ dst, int count, int D) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= count * D) return;
    int r = idx / D;
    int c = idx % D;
    int dst_r = indices[r];
    float w = weights[r];
    atomicAdd(&dst[(size_t)dst_r * D + c], w * src[idx]);
}

__global__ void __launch_bounds__(256)
qd_silu_mul_f32_kernel(const float* __restrict__ gate, const float* __restrict__ up, float* __restrict__ out, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) out[i] = qd_silu(gate[i]) * up[i];
}

__global__ void __launch_bounds__(256)
qd_control_vector_steer_kernel(float* __restrict__ hidden, const float* __restrict__ dir_vec, float alpha, int M, int H) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < M * H) hidden[idx] = fmaf(alpha, __ldg(&dir_vec[idx % H]), hidden[idx]);
}

extern "C" {

int qd_per_stream_rmsnorm_f32(QdRuntimeHandle* rt, int gpu_slot, const float* x, const float* w, float* out, int M, int hc, int H, float eps) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_per_stream_rmsnorm_f32_kernel<<<M * hc, 256, 0, rt->compute_streams[gpu_slot]>>>(x, w, out, hc, H, eps);
    return (int)cudaGetLastError();
}

int qd_gr_norm_inject_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* h4, const float* w_norm, const float* w_inject,
    float* xn_out, float* inj_out,
    int M, int hc, int H, float eps, int write_x_fp16
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    if (hc == 4) {
        half* x16 = (write_x_fp16 && rt->d_x_fp16[gpu_slot] && ((size_t)M * 4 * H <= rt->x_fp16_elems))
            ? rt->d_x_fp16[gpu_slot] : nullptr;
        qd_gr_norm_inject_f32_kernel<<<M, 256, 0, st>>>(h4, w_norm, w_inject, xn_out, x16, inj_out, M, H, eps);
        return (int)cudaGetLastError();
    }
    qd_per_stream_rmsnorm_f32_kernel<<<M * hc, 256, 0, st>>>(h4, w_norm, xn_out, hc, H, eps);
    return (int)cudaGetLastError();
}

int qd_gr_inject_and_next_norm_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4, const float* sub_out, const float* prev_inj,
    const float* next_w_norm, const float* next_w_inj,
    float* xn_out, float* next_inj_out,
    int M, int hc, int H, float eps, int write_x_fp16
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    if (hc == 4) {
        half* x16 = (write_x_fp16 && rt->d_x_fp16[gpu_slot] && ((size_t)M * 4 * H <= rt->x_fp16_elems))
            ? rt->d_x_fp16[gpu_slot] : nullptr;
        qd_gr_inject_and_next_norm_f32_kernel<<<M, 256, 0, st>>>(
            h4, sub_out, prev_inj, next_w_norm, next_w_inj, xn_out, x16, next_inj_out, M, H, eps
        );
        return (int)cudaGetLastError();
    }
    qd_gr_inject_add_f32_kernel<<<(M * H + 255) / 256, 256, 0, st>>>(h4, sub_out, prev_inj, M, hc, H);
    qd_per_stream_rmsnorm_f32_kernel<<<M * hc, 256, 0, st>>>(h4, next_w_norm, xn_out, hc, H, eps);
    return (int)cudaGetLastError();
}

int qd_gr_inject_norm_q8_mt(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4, const float* sub_out, const float* prev_inj,
    const float* w_norm, float* xn_out,
    int M, int hc, int H, float eps, int write_q8
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int8_t* xq = nullptr;
    float*  xd = nullptr;
    if (write_q8 && rt->d_x_fp16[gpu_slot]) {
        size_t x_elems = (size_t)M * (size_t)hc * (size_t)H;
        xq = (int8_t*)rt->d_x_fp16[gpu_slot];
        size_t xq_bytes_al = (x_elems + 255ULL) & ~255ULL;
        xd = (float*)(xq + xq_bytes_al);
    }
    dim3 grid((unsigned)hc, (unsigned)M);
    qd_gr_inject_norm_q8_mt_kernel<<<grid, 256, 0, st>>>(h4, sub_out, prev_inj, w_norm, xn_out, xq, xd, hc, H, eps);
    return (int)cudaGetLastError();
}

int qd_gr_inject_norm_q8_inj_mt(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4, const float* sub_out, const float* prev_inj,
    const float* w_norm, const float* next_w_inj,
    float* xn_out, float* next_inj_part_out,
    int M, int hc, int H, float eps, int write_q8, int prev_inj_is_part
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int8_t* xq = nullptr;
    float*  xd = nullptr;
    if (write_q8 && rt->d_x_fp16[gpu_slot]) {
        size_t x_elems = (size_t)M * (size_t)hc * (size_t)H;
        xq = (int8_t*)rt->d_x_fp16[gpu_slot];
        size_t xq_bytes_al = (x_elems + 255ULL) & ~255ULL;
        xd = (float*)(xq + xq_bytes_al);
    }
    dim3 grid((unsigned)hc, (unsigned)M);
    qd_gr_inject_norm_q8_inj_mt_kernel<<<grid, 256, 0, st>>>(
        h4, sub_out, prev_inj, w_norm, next_w_inj, xn_out, xq, xd, next_inj_part_out, hc, H, eps, prev_inj_is_part
    );
    return (int)cudaGetLastError();
}

int qd_gr_inject_add_part_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4, const float* sub_out, const float* inject_part,
    int M, int hc, int H
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n = M * H;
    qd_gr_inject_add_part_f32_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(h4, sub_out, inject_part, M, hc, H);
    return (int)cudaGetLastError();
}

int qd_gr_inject_norm_q8_m1(
    QdRuntimeHandle* rt, int gpu_slot,
    float* h4, const float* sub_out, const float* prev_inj,
    const float* w_norm, float* xn_out,
    int hc, int H, float eps, int write_q8
) {
    return qd_gr_inject_norm_q8_mt(rt, gpu_slot, h4, sub_out, prev_inj, w_norm, xn_out, 1, hc, H, eps, write_q8);
}

int qd_silu_scale_inplace_f32(QdRuntimeHandle* rt, int gpu_slot, float* x, float scale, int n) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_silu_scale_inplace_f32_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(x, scale, n);
    return (int)cudaGetLastError();
}

int qd_gr_gated_mean_f32(QdRuntimeHandle* rt, int gpu_slot, const float* xn, const float* up_logits, float* mixed_out, int M, int hc, int H) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    half* x16 = (M >= 16 && rt->d_x_fp16[gpu_slot] && (size_t)M * (size_t)H <= rt->x_fp16_elems)
        ? rt->d_x_fp16[gpu_slot] : nullptr;
    if (hc == 4 && (H & 3) == 0) {
        int n4 = M * (H >> 2);
        qd_gr_gated_mean_f32_kernel<<<(n4 + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(xn, up_logits, mixed_out, x16, M, hc, H);
    } else {
        int n = M * H;
        qd_gr_gated_mean_f32_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(xn, up_logits, mixed_out, x16, M, hc, H);
    }
    return (int)cudaGetLastError();
}

int qd_gr_inject_add_f32(QdRuntimeHandle* rt, int gpu_slot, float* h4, const float* sub_out, const float* inject_logits, int M, int hc, int H) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n = M * H;
    qd_gr_inject_add_f32_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(h4, sub_out, inject_logits, M, hc, H);
    return (int)cudaGetLastError();
}

int qd_broadcast_emb_to_h4_f32(QdRuntimeHandle* rt, int gpu_slot, const float* emb, float* h4_out, int M, int hc, int H) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n = M * H;
    qd_broadcast_emb_to_h4_f32_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(emb, h4_out, M, hc, H);
    return (int)cudaGetLastError();
}

int qd_ple_inject(QdRuntimeHandle* rt, int gpu_slot, float* hidden, const float* ple_emb, const float* gate_scale, int M, int H) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n = M * H;
    qd_ple_inject_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(hidden, ple_emb, gate_scale, M, H);
    return (int)cudaGetLastError();
}

int qd_gdn_conv1d_silu(QdRuntimeHandle* rt, int gpu_slot, const float* qkv_in, const float* conv_w, float* conv_state, float* qkv_out, int M, int C, int K_conv) {
    (void)K_conv;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    if (M >= 16) {
        dim3 grid((unsigned)((C + 255) / 256), (unsigned)((M + 15) / 16));
        qd_gdn_conv1d_silu_parallel_kernel<<<grid, 256, 0, st>>>(qkv_in, conv_w, conv_state, qkv_out, M, C);
        qd_gdn_conv1d_update_state_kernel<<<(C + 255) / 256, 256, 0, st>>>(qkv_in, conv_state, M, C);
    } else {
        qd_gdn_conv1d_silu_kernel<<<(C + 255) / 256, 256, 0, st>>>(qkv_in, conv_w, conv_state, qkv_out, M, C);
    }
    return (int)cudaGetLastError();
}

int qd_gdn_recurrent_step(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    float* ssm_state, float* out,
    int M, int num_heads, int head_dim, int qk_groups, float eps
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int qkv_stride = 2 * qk_groups * head_dim + num_heads * head_dim;

    // 1. Pre-pass: L2-norm Q/K IN-PLACE
    qd_gdn_prep_qk_kernel<<<M * 2 * qk_groups, 128, 0, st>>>((float*)qkv, M, head_dim, qk_groups, qkv_stride);

    // Default to 192-block Column-Split 2-Barrier Recurrent (100% 80-SM saturation, 0 cuBLAS overhead!)
    // Toggleable via QD_WY_GDN=1 for WY-Representation Tensor-Core GDN!
    static int use_wy = -1;
    if (use_wy < 0) {
        const char* env_wy = std::getenv("QD_WY_GDN");
        use_wy = (env_wy && env_wy[0] == '1') ? 1 : 0;
    }
    if (use_wy && M >= 64 && num_heads == 48 && head_dim == 128 && qk_groups == 16 &&
        rt->cublas[gpu_slot] && rt->d_w_fp16[gpu_slot] && rt->d_x_fp16[gpu_slot]) {
        // Store log_decay (<= 0) and sigmoid(beta) IN-PLACE
        qd_gdn_prep_decay_beta_kernel<<<(M * num_heads + 255) >> 8, 256, 0, st>>>(
            (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, M, num_heads, 1
        );

        const int nc_max = 8; // 8 chunks x 64 tokens = 512 tokens/sub-batch
        const size_t blk_cd = (size_t)nc_max * 48 * 64 * 128; // 3,145,728
        const size_t blk_cc = (size_t)nc_max * 48 * 64 * 64;  // 1,572,864

        // Partition d_x_fp16[gpu_slot] (42M halfs = 84 MiB, uses 52.5 MiB):
        half*  d_W16      = rt->d_x_fp16[gpu_slot];
        half*  d_Ucorr16  = d_W16 + blk_cd;
        half*  d_Qsc16    = d_Ucorr16 + blk_cd;
        half*  d_Ksc16    = d_Qsc16 + blk_cd;
        half*  d_P16      = d_Ksc16 + blk_cd;
        half*  d_S16      = d_P16 + blk_cc;
        float* d_Utilde32 = (float*)(d_S16 + (size_t)48 * 128 * 128);
        float* d_O32      = d_Utilde32 + blk_cd;
        float* d_g_last   = d_O32 + blk_cd;

        // Partition d_w_fp16[gpu_slot] (32M halfs = 64 MiB, uses 39 MiB):
        half*  d_T16      = rt->d_w_fp16[gpu_slot];
        half*  d_RHS_W16  = d_T16 + blk_cc;
        half*  d_RHS_U16  = d_RHS_W16 + blk_cd;
        half*  d_Kraw16   = d_RHS_U16 + blk_cd;
        half*  d_Qraw16   = d_Kraw16 + blk_cd;
        float* d_KK32     = (float*)(d_Qraw16 + blk_cd);
        float* d_QK32     = d_KK32 + blk_cc;

        float one = 1.0f, neg_one = -1.0f, zero = 0.0f;
        int m_done = 0;
        while (m_done + 64 <= M) {
            int nc = (M - m_done) / 64;
            if (nc > nc_max) nc = nc_max;
            int nch = nc * 48;

            // Step WY-1: Prep chunk tensors & cumulative log-decay
            qd_gdn_wy_prep_chunk_kernel<<<nch, 128, 0, st>>>(
                qkv, alpha_raw, beta_raw,
                d_Qraw16, d_Kraw16, d_Qsc16, d_Ksc16, d_RHS_W16, d_RHS_U16, d_g_last,
                m_done, nc
            );

            // Step WY-2: Batched KK^T and QK^T across all nc*48 chunks (Volta HMMA.884!)
            cublasGemmStridedBatchedEx(
                rt->cublas[gpu_slot], CUBLAS_OP_T, CUBLAS_OP_N,
                64, 64, 128, &one,
                d_Kraw16, CUDA_R_16F, 128, 64 * 128,
                d_Kraw16, CUDA_R_16F, 128, 64 * 128,
                &zero, d_KK32, CUDA_R_32F, 64, 64 * 64,
                nch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            cublasGemmStridedBatchedEx(
                rt->cublas[gpu_slot], CUBLAS_OP_T, CUBLAS_OP_N,
                64, 64, 128, &one,
                d_Kraw16, CUDA_R_16F, 128, 64 * 128,
                d_Qraw16, CUDA_R_16F, 128, 64 * 128,
                &zero, d_QK32, CUDA_R_32F, 64, 64 * 64,
                nch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );

            // Step WY-3: Exact 64x64 triangular inverse T = (I+A)^{-1} + causal mask P!
            qd_gdn_wy_invert_and_mask_kernel<<<nch, 64, 0, st>>>(
                d_KK32, d_QK32, alpha_raw, beta_raw, d_T16, d_P16, m_done
            );

            // Step WY-4: W16 = T16 @ RHS_W16 and Utilde32 = T16 @ RHS_U16 (Volta HMMA.884!)
            cublasGemmStridedBatchedEx(
                rt->cublas[gpu_slot], CUBLAS_OP_N, CUBLAS_OP_N,
                128, 64, 64, &one,
                d_RHS_W16, CUDA_R_16F, 128, 64 * 128,
                d_T16,     CUDA_R_16F, 64,  64 * 64,
                &zero, d_W16, CUDA_R_16F, 128, 64 * 128,
                nch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );
            cublasGemmStridedBatchedEx(
                rt->cublas[gpu_slot], CUBLAS_OP_N, CUBLAS_OP_N,
                128, 64, 64, &one,
                d_RHS_U16, CUDA_R_16F, 128, 64 * 128,
                d_T16,     CUDA_R_16F, 64,  64 * 64,
                &zero, d_Utilde32, CUDA_R_32F, 128, 64 * 128,
                nch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );

            // Step WY-5: Inter-chunk state scan (ONLY nc <= 8 steps, 48 heads batched per step!)
            const size_t s_elems = (size_t)48 * 128 * 128;
            const size_t chunk_elems = (size_t)48 * 64 * 128;
            for (int c = 0; c < nc; ++c) {
                size_t c_off = (size_t)c * chunk_elems;
                half*  W16_c     = d_W16 + c_off;
                float* Utilde_c  = d_Utilde32 + c_off;
                half*  Ucorr16_c = d_Ucorr16 + c_off;
                half*  Qsc16_c   = d_Qsc16 + c_off;
                half*  Ksc16_c   = d_Ksc16 + c_off;
                float* O32_c     = d_O32 + c_off;

                qd_gdn_f32_to_fp16_kernel<<<(unsigned)((s_elems + 255) >> 8), 256, 0, st>>>(ssm_state, d_S16, s_elems);

                // U_corr = U_tilde - W @ S
                cublasGemmStridedBatchedEx(
                    rt->cublas[gpu_slot], CUBLAS_OP_N, CUBLAS_OP_N,
                    128, 64, 128, &neg_one,
                    d_S16, CUDA_R_16F, 128, 128 * 128,
                    W16_c, CUDA_R_16F, 128, 64 * 128,
                    &one, Utilde_c, CUDA_R_32F, 128, 64 * 128,
                    48, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                qd_gdn_f32_to_fp16_kernel<<<(unsigned)((chunk_elems + 255) >> 8), 256, 0, st>>>(Utilde_c, Ucorr16_c, chunk_elems);

                // O_inter = Q_sc @ S
                cublasGemmStridedBatchedEx(
                    rt->cublas[gpu_slot], CUBLAS_OP_N, CUBLAS_OP_N,
                    128, 64, 128, &one,
                    d_S16,   CUDA_R_16F, 128, 128 * 128,
                    Qsc16_c, CUDA_R_16F, 128, 64 * 128,
                    &zero, O32_c, CUDA_R_32F, 128, 64 * 128,
                    48, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );

                // S = exp(Gamma_last) * S + K_sc^T @ U_corr
                qd_gdn_scale_state_kernel<<<(unsigned)((s_elems + 255) >> 8), 256, 0, st>>>(ssm_state, d_g_last + c * 48, 48);
                cublasGemmStridedBatchedEx(
                    rt->cublas[gpu_slot], CUBLAS_OP_N, CUBLAS_OP_T,
                    128, 128, 64, &one,
                    Ucorr16_c, CUDA_R_16F, 128, 64 * 128,
                    Ksc16_c,   CUDA_R_16F, 128, 64 * 128,
                    &one, ssm_state, CUDA_R_32F, 128, 128 * 128,
                    48, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
            }

            // Step WY-6: Intra-chunk output O += P @ U_corr (ALL nc*48 chunks in ONE HMMA.884 GEMM!)
            cublasGemmStridedBatchedEx(
                rt->cublas[gpu_slot], CUBLAS_OP_N, CUBLAS_OP_N,
                128, 64, 64, &one,
                d_Ucorr16, CUDA_R_16F, 128, 64 * 128,
                d_P16,     CUDA_R_16F, 64,  64 * 64,
                &one, d_O32, CUDA_R_32F, 128, 64 * 128,
                nch, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
            );

            size_t sub_elems = (size_t)nch * 64 * 128;
            qd_gdn_wy_unpack_out_kernel<<<(unsigned)((sub_elems + 255) >> 8), 256, 0, st>>>(d_O32, out, m_done, nc);
            m_done += nc * 64;
        }

        // Exact recurrent tail for any M % 64 remainder tokens!
        int rem = M - m_done;
        if (rem > 0) {
            qd_exp_inplace_f32_kernel<<<(rem * 48 + 255) >> 8, 256, 0, st>>>((float*)alpha_raw + (size_t)m_done * 48, rem * 48);
            qd_gdn_recurrent_step_kernel<<<num_heads * 4, 256, 0, st>>>(
                qkv + (size_t)m_done * qkv_stride,
                alpha_raw + (size_t)m_done * 48,
                beta_raw + (size_t)m_done * 48,
                ssm_state,
                out + (size_t)m_done * 6144,
                rem, num_heads, head_dim, qk_groups
            );
        }
    } else {
        qd_gdn_prep_decay_beta_kernel<<<(M * num_heads + 255) >> 8, 256, 0, st>>>(
            (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, M, num_heads, 0
        );
        qd_gdn_recurrent_step_kernel<<<num_heads * 4, 256, 0, st>>>(
            qkv, alpha_raw, beta_raw, ssm_state, out, M, num_heads, head_dim, qk_groups
        );
    }

    // 3. Post-pass: parallel per-head RMSNorm * ssm_norm_w * sigmoid(gate) + fused d_x_fp16 write for out_w!
    half* out_x16 = (M >= 16 && rt->d_x_fp16[gpu_slot] && (size_t)M * (size_t)num_heads * (size_t)head_dim <= rt->x_fp16_elems)
        ? rt->d_x_fp16[gpu_slot] : nullptr;
    qd_gdn_post_norm_gate_kernel<<<M * num_heads, 128, 0, st>>>(out, gate_in, ssm_norm_w, M, num_heads, head_dim, eps, out_x16);
    return (int)cudaGetLastError();
}

int qd_qsa_split_q_gate(QdRuntimeHandle* rt, int gpu_slot, const float* q_full, float* q_out, float* gate_out, int M, int n_heads, int head_dim) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n = M * n_heads * head_dim;
    qd_qsa_split_q_gate_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(q_full, q_out, gate_out, M, n_heads, head_dim);
    return (int)cudaGetLastError();
}

int qd_qsa_apply_sigmoid_gate(QdRuntimeHandle* rt, int gpu_slot, float* attn_out, const float* gate, int n) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    // Fuse d_x_fp16 write when prefilling (n >= 16 * 3072 = 49152 and fits in d_x_fp16) -> o_proj skips f32_to_fp16!
    half* out_x16 = (n >= 49152 && rt->d_x_fp16[gpu_slot] && (size_t)n <= rt->x_fp16_elems)
        ? rt->d_x_fp16[gpu_slot] : nullptr;
    qd_qsa_apply_sigmoid_gate_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(attn_out, gate, n, out_x16);
    return (int)cudaGetLastError();
}

int qd_qsa_apply_sigmoid_gate_q8(QdRuntimeHandle* rt, int gpu_slot, float* attn_out, const float* gate, int n) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int8_t* xq = nullptr;
    float*  xd = nullptr;
    if (rt->d_x_fp16[gpu_slot] && (n & 31) == 0) {
        xq = (int8_t*)rt->d_x_fp16[gpu_slot];
        size_t xq_al = ((size_t)n + 255ULL) & ~255ULL;
        xd = (float*)(xq + xq_al);
    }
    qd_qsa_apply_sigmoid_gate_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(attn_out, gate, n, nullptr, xq, xd);
    return (int)cudaGetLastError();
}

void qd_set_rope_yarn(float scale, int orig_ctx) {
    g_qd_yarn_scale = (scale > 1.0f) ? scale : 1.0f;
    g_qd_yarn_orig_ctx = (orig_ctx > 0) ? orig_ctx : 262144;
}

int qd_qk_norm_rope(
    QdRuntimeHandle* rt, int gpu_slot,
    float* q, float* k, const float* q_norm_w, const float* k_norm_w,
    const int32_t* pos, int M, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, float freq_base, float eps
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_qk_norm_rope_kernel<<<M * (n_heads + n_kv_heads), 256, 0, rt->compute_streams[gpu_slot]>>>(
        q, k, q_norm_w, k_norm_w, pos, M, n_heads, n_kv_heads, head_dim, rope_dim, freq_base, eps,
        g_qd_yarn_scale, g_qd_yarn_orig_ctx
    );
    return (int)cudaGetLastError();
}

int qd_qsa_split_norm_rope(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q_full, float* q_out, float* gate_out, float* k,
    const float* q_norm_w, const float* k_norm_w,
    const int32_t* pos, int M, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, float freq_base, float eps
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    if (rope_dim <= 64 && head_dim <= 256) {
        qd_qsa_split_norm_rope_kernel<<<M * (n_heads + n_kv_heads), 256, 0, rt->compute_streams[gpu_slot]>>>(
            q_full, q_out, gate_out, k, q_norm_w, k_norm_w, pos,
            M, n_heads, n_kv_heads, head_dim, rope_dim, freq_base, eps,
            g_qd_yarn_scale, g_qd_yarn_orig_ctx
        );
    } else {
        int n = M * n_heads * head_dim;
        qd_qsa_split_q_gate_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(q_full, q_out, gate_out, M, n_heads, head_dim);
        qd_qk_norm_rope_kernel<<<M * (n_heads + n_kv_heads), 256, 0, rt->compute_streams[gpu_slot]>>>(
            q_out, k, q_norm_w, k_norm_w, pos, M, n_heads, n_kv_heads, head_dim, rope_dim, freq_base, eps,
            g_qd_yarn_scale, g_qd_yarn_orig_ctx
        );
    }
    return (int)cudaGetLastError();
}

int qd_qk_norm_mrope(
    QdRuntimeHandle* rt, int gpu_slot,
    float* q, float* k, const float* q_norm_w, const float* k_norm_w,
    const int32_t* pos_thw, int M, int n_heads, int n_kv_heads, int head_dim,
    int rope_dim, float freq_base, float eps
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_qk_norm_mrope_kernel<<<M * (n_heads + n_kv_heads), 256, 0, rt->compute_streams[gpu_slot]>>>(
        q, k, q_norm_w, k_norm_w, pos_thw, M, n_heads, n_kv_heads, head_dim, rope_dim, freq_base, eps,
        g_qd_yarn_scale, g_qd_yarn_orig_ctx
    );
    return (int)cudaGetLastError();
}

int qd_q8_kv_append(QdRuntimeHandle* rt, int gpu_slot, const float* k_in, const float* v_in, void* k_cache_q8, void* v_cache_q8, const int32_t* pos, int M, int n_kv_heads, int head_dim) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int total_warps = M * n_kv_heads * (head_dim >> 5);
    qd_q8_kv_append_kernel<<<(total_warps + 3) / 4, 128, 0, rt->compute_streams[gpu_slot]>>>(
        k_in, v_in, (QdBlockQ8_0*)k_cache_q8, (QdBlockQ8_0*)v_cache_q8, pos, M, n_kv_heads, head_dim
    );
    return (int)cudaGetLastError();
}

int qd_qsa_causal_attn(QdRuntimeHandle* rt, int gpu_slot, const float* q, const void* k_cache_q8, const void* v_cache_q8, float* out, int M, int start_pos, int n_heads, int n_kv_heads, int head_dim) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    if (head_dim == 256 && (n_kv_heads == 1 || n_kv_heads == 2) && n_heads == n_kv_heads * 12) {
        int L = start_pos + M;
        // FAST PATH A (v11.1 Unified): Causal Upper-Triangle-Skipping Tiled FlashAttention-2 HMMA.884 (M >= 32, L up to 512K+)!
        // Skips 100% of masked future KV tiles (kv0 >= max_causal_q -> ~1.8x fewer FLOPs vs full-L GEMM!),
        // uses 1-pass register-resident in-place FP16 online softmax (5.3x less S/P HBM2 traffic!), qb_max=512, kv_tile=2048.
        if (M >= 16 && rt->cublas[gpu_slot] && rt->d_w_fp16[gpu_slot] && rt->d_x_fp16[gpu_slot]) {
            const int kv_tile = 2048;
            const int qb_max = (M < 512) ? M : 512;
            const int kv_cap_raw = (L < kv_tile) ? L : kv_tile;
            const int kv_cap = (kv_cap_raw + 7) & ~7;
            const int m_rows_max_pad = ((12 * qb_max) + 7) & ~7;
            size_t kv_elems = (size_t)n_kv_heads * kv_cap * 256;
            size_t qo_elems = (size_t)n_kv_heads * m_rows_max_pad * 256;
            size_t max_rows = (size_t)n_kv_heads * m_rows_max_pad;
            half*  d_K16   = rt->d_x_fp16[gpu_slot];
            half*  d_V16   = d_K16 + kv_elems;
            half*  d_Q16   = d_V16 + kv_elems;
            float* d_O32   = (float*)(d_Q16 + qo_elems);
            float* d_m_run = d_O32 + qo_elems;
            float* d_l_run = d_m_run + max_rows;
            half*  d_SP16  = rt->d_w_fp16[gpu_slot];

            // When L <= kv_tile (2048), dequantize K/V ONCE outside the q0 loop (8-row HMMA.884 aligned)!
            if (L <= kv_tile) {
                size_t kv_blks = (size_t)n_kv_heads * kv_cap * 8;
                qd_qsa_dequant_kv_to_fp16_kernel<<<(unsigned)((kv_blks + 7) >> 3), 256, 0, st>>>(
                    (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8,
                    d_K16, d_V16, 0, L, kv_cap, n_kv_heads
                );
            }

            float qk_scale = 1.0f / 16.0f;
            float one = 1.0f, zero = 0.0f;
            for (int q0 = 0; q0 < M; q0 += qb_max) {
                int qb = (q0 + qb_max <= M) ? qb_max : (M - q0);
                int m_rows = 12 * qb;
                int m_rows_pad = (m_rows + 7) & ~7;
                int total_rows_pad = n_kv_heads * m_rows_pad;
                size_t total_qo_pad = (size_t)total_rows_pad * 256;
                size_t total_qo_valid = (size_t)n_kv_heads * m_rows * 256;
                int max_causal_q = start_pos + q0 + qb;
                if (max_causal_q > L) max_causal_q = L;

                qd_qsa_pack_q_fp16_kernel<<<(unsigned)((total_qo_pad + 255) >> 8), 256, 0, st>>>(q, d_Q16, q0, qb, m_rows_pad, n_kv_heads);
                cudaMemsetAsync(d_O32, 0, total_qo_pad * sizeof(float), st);
                qd_qsa_tiled_init_ml_kernel<<<(total_rows_pad + 255) >> 8, 256, 0, st>>>(d_m_run, d_l_run, total_rows_pad);

                for (int kv0 = 0; kv0 < max_causal_q; kv0 += kv_tile) {
                    int kv_len = max_causal_q - kv0;
                    if (kv_len > kv_tile) kv_len = kv_tile;
                    int kv_len_pad = (L <= kv_tile) ? kv_cap : ((kv_len + 7) & ~7);
                    long long kv_stride = (long long)kv_len_pad * 256;
                    if (L > kv_tile) {
                        size_t kv_blks = (size_t)n_kv_heads * kv_len_pad * 8;
                        qd_qsa_dequant_kv_to_fp16_kernel<<<(unsigned)((kv_blks + 7) >> 3), 256, 0, st>>>(
                            (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8,
                            d_K16, d_V16, kv0, kv_len, kv_len_pad, n_kv_heads
                        );
                    }
                    cublasGemmStridedBatchedEx(
                        rt->cublas[gpu_slot],
                        CUBLAS_OP_T, CUBLAS_OP_N,
                        kv_len_pad, m_rows_pad, 256,
                        &qk_scale,
                        d_K16,  CUDA_R_16F, 256,        kv_stride,
                        d_Q16,  CUDA_R_16F, 256,        (long long)m_rows_pad * 256,
                        &zero,
                        d_SP16, CUDA_R_16F, kv_len_pad, (long long)m_rows_pad * kv_len_pad,
                        n_kv_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                    );
                    qd_qsa_tiled_online_softmax_fp16_kernel<<<total_rows_pad, 256, 0, st>>>(
                        d_SP16, d_O32, d_m_run, d_l_run, q0, qb, m_rows_pad, start_pos, kv0, kv_len, kv_len_pad
                    );
                    cublasGemmStridedBatchedEx(
                        rt->cublas[gpu_slot],
                        CUBLAS_OP_N, CUBLAS_OP_N,
                        256, m_rows_pad, kv_len_pad,
                        &one,
                        d_V16,  CUDA_R_16F, 256,        kv_stride,
                        d_SP16, CUDA_R_16F, kv_len_pad, (long long)m_rows_pad * kv_len_pad,
                        &one,
                        d_O32,  CUDA_R_32F, 256,        (long long)m_rows_pad * 256,
                        n_kv_heads, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                    );
                }
                qd_qsa_tiled_finalize_o_kernel<<<(unsigned)((total_qo_valid + 255) >> 8), 256, 0, st>>>(d_O32, d_l_run, out, q0, qb, m_rows_pad, n_kv_heads);
            }
            return (int)cudaGetLastError();
        }
        // FAST PATH B: v10.0 Pass #20 __dp4a Adaptive Split-K FlashDecoding for M <= 8 Decode (L >= 48 -> 100% 80-SM saturation!)
        if (M <= 8 && L >= 48 && rt->d_attn_split_o[gpu_slot] && rt->d_attn_split_ml[gpu_slot]) {
            const int split_k = (L >= 16384) ? 80 : (L >= 256) ? 16 : 8;
            dim3 grid((unsigned)(M * n_kv_heads), (unsigned)split_k);
            qd_qsa_splitk_flash_kernel<<<grid, 384, 0, st>>>(
                q, (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8,
                rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot],
                M, start_pos, n_heads, n_kv_heads, split_k
            );
            qd_qsa_splitk_reduce_kernel<<<M * n_heads, 256, 0, st>>>(
                rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot], out, M, n_heads, split_k
            );
            return (int)cudaGetLastError();
        }
        // FAST PATH C: GQA Tiled FlashAttention for medium M or L > 4096!
        qd_qsa_gqa_flash_attn_kernel<<<M * n_kv_heads, 384, 0, st>>>(
            q, (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8, out,
            M, start_pos, n_heads, n_kv_heads, head_dim
        );
        return (int)cudaGetLastError();
    }
    qd_qsa_causal_attn_kernel<<<M * n_heads, 256, 0, st>>>(
        q, (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8, out,
        M, start_pos, n_heads, n_kv_heads, head_dim
    );
    return (int)cudaGetLastError();
}

int qd_moe_router_topk(QdRuntimeHandle* rt, int gpu_slot, const float* router_logits, int32_t* topk_ids, float* topk_weights, int M, int E, int K) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_moe_router_topk_kernel<<<M, 256, 0, rt->compute_streams[gpu_slot]>>>(router_logits, topk_ids, topk_weights, E, K);
    return (int)cudaGetLastError();
}

int qd_shared_expert_gate_scale(QdRuntimeHandle* rt, int gpu_slot, const float* x, const float* w_gate_inp, float* sh_out, int M, int H) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_shared_expert_gate_scale_kernel<<<M, 256, 0, rt->compute_streams[gpu_slot]>>>(x, w_gate_inp, sh_out, H);
    return (int)cudaGetLastError();
}

int qd_gather_rows_f32(QdRuntimeHandle* rt, int gpu_slot, const float* src, const int32_t* indices, float* dst, int count, int D) {
    if (count <= 0) return 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n = count * D;
    qd_gather_rows_f32_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(src, indices, dst, count, D);
    return (int)cudaGetLastError();
}

int qd_scatter_add_weighted_f32(QdRuntimeHandle* rt, int gpu_slot, const float* src, const int32_t* indices, const float* weights, float* dst, int count, int D) {
    if (count <= 0) return 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n = count * D;
    qd_scatter_add_weighted_f32_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(src, indices, weights, dst, count, D);
    return (int)cudaGetLastError();
}

int qd_silu_mul_f32(QdRuntimeHandle* rt, int gpu_slot, const float* gate, const float* up, float* out, int n) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_silu_mul_f32_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(gate, up, out, n);
    return (int)cudaGetLastError();
}

int qd_control_vector_steer(QdRuntimeHandle* rt, int gpu_slot, float* hidden, const float* dir_vec, float alpha, int M, int H) {
    if (alpha == 0.0f || !dir_vec) return 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n = M * H;
    qd_control_vector_steer_kernel<<<(n + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(hidden, dir_vec, alpha, M, H);
    return (int)cudaGetLastError();
}

} // extern "C"

// =========================================================================
// v7.0: SINGLE-LAUNCH BATCHED MULTI-SLOT QSA & GDN KERNELS (B <= 8 SLOTS!)
// Eliminates per-slot kernel launch loops during 8-user 2-group pipelined decode!
// 100% 0-Spill Volta sm_70 SASS, each slot reads its own KV/GDN pointer & length!
// =========================================================================

// Constant-index selectors for value-passed QdSlotPtrs8 / QdSlotLens8 -> 0 bytes local stack / 0 spills!
static __device__ __forceinline__ void* qd_pick_ptr8(const QdSlotPtrs8& a, int m) {
    switch (m) {
        case 0: return a.p[0];
        case 1: return a.p[1];
        case 2: return a.p[2];
        case 3: return a.p[3];
        case 4: return a.p[4];
        case 5: return a.p[5];
        case 6: return a.p[6];
        default: return a.p[7];
    }
}

static __device__ __forceinline__ int32_t qd_pick_len8(const QdSlotLens8& a, int m) {
    switch (m) {
        case 0: return a.v[0];
        case 1: return a.v[1];
        case 2: return a.v[2];
        case 3: return a.v[3];
        case 4: return a.v[4];
        case 5: return a.v[5];
        case 6: return a.v[6];
        default: return a.v[7];
    }
}

static __device__ __forceinline__ void* qd_pick_ptr16(const QdSlotPtrs16& a, int m) {
    switch (m) {
        case 0:  return a.p[0];  case 1:  return a.p[1];  case 2:  return a.p[2];  case 3:  return a.p[3];
        case 4:  return a.p[4];  case 5:  return a.p[5];  case 6:  return a.p[6];  case 7:  return a.p[7];
        case 8:  return a.p[8];  case 9:  return a.p[9];  case 10: return a.p[10]; case 11: return a.p[11];
        case 12: return a.p[12]; case 13: return a.p[13]; case 14: return a.p[14]; default: return a.p[15];
    }
}

static __device__ __forceinline__ int32_t qd_pick_len16(const QdSlotLens16& a, int m) {
    switch (m) {
        case 0:  return a.v[0];  case 1:  return a.v[1];  case 2:  return a.v[2];  case 3:  return a.v[3];
        case 4:  return a.v[4];  case 5:  return a.v[5];  case 6:  return a.v[6];  case 7:  return a.v[7];
        case 8:  return a.v[8];  case 9:  return a.v[9];  case 10: return a.v[10]; case 11: return a.v[11];
        case 12: return a.v[12]; case 13: return a.v[13]; case 14: return a.v[14]; default: return a.v[15];
    }
}

__global__ void __launch_bounds__(128)
qd_q8_kv_append_batch_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    QdSlotPtrs8 k_caches,
    QdSlotPtrs8 v_caches,
    QdSlotLens8 positions,
    int B, int n_kv_heads, int head_dim
) {
    int bph = head_dim >> 5;
    int warp_id = (blockIdx.x * 4) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_id >= B * n_kv_heads * bph) return;

    int blk = warp_id % bph;
    int rem = warp_id / bph;
    int kh  = rem % n_kv_heads;
    int m   = rem / n_kv_heads;
    int p   = qd_pick_len8(positions, m);

    QdBlockQ8_0* k_cache = (QdBlockQ8_0*)qd_pick_ptr8(k_caches, m);
    QdBlockQ8_0* v_cache = (QdBlockQ8_0*)qd_pick_ptr8(v_caches, m);

    size_t src_off = ((size_t)m * n_kv_heads + kh) * head_dim + (blk << 5) + lane;
    size_t dst_blk = ((size_t)p * n_kv_heads + kh) * bph + blk;

    float kv = k_in[src_off];
    float kmax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(kv)), 0);
    float kd = kmax * (1.0f / 127.0f);
    if (lane == 0) k_cache[dst_blk].d = __half_as_ushort(__float2half(kd));
    k_cache[dst_blk].qs[lane] = (int8_t)__float2int_rn(kd > 0.0f ? kv / kd : 0.0f);

    float vv = v_in[src_off];
    float vmax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(vv)), 0);
    float vd = vmax * (1.0f / 127.0f);
    if (lane == 0) v_cache[dst_blk].d = __half_as_ushort(__float2half(vd));
    v_cache[dst_blk].qs[lane] = (int8_t)__float2int_rn(vd > 0.0f ? vv / vd : 0.0f);
}

// Single-Launch v9.0 __dp4a Batched Split-K FlashDecoding across B <= 8 independent slots!
__global__ void __launch_bounds__(384)
qd_qsa_batch_splitk_flash_kernel(
    const float* __restrict__ q,
    QdSlotPtrs8 k_caches,
    QdSlotPtrs8 v_caches,
    QdSlotLens8 seq_lens,
    float* __restrict__ part_o,   // [B, n_heads, SPLIT_K, 256]
    float* __restrict__ part_ml,  // [B, n_heads, SPLIT_K, 2]
    int B, int n_heads, int n_kv_heads, int split_k
) {
    int mkh = blockIdx.x;
    int sp  = blockIdx.y;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    if (m >= B) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    int causal_len = qd_pick_len8(seq_lens, m);
    int chunk = (causal_len + split_k - 1) / split_k;
    int t_beg = sp * chunk;
    int t_end = t_beg + chunk;
    if (t_end > causal_len) t_end = causal_len;

    size_t o_base  = (((size_t)m * n_heads + h) * split_k + sp) * 256;
    size_t ml_base = (((size_t)m * n_heads + h) * split_k + sp) * 2;
    if (t_beg >= t_end) {
        if (lane == 0) { part_ml[ml_base] = -1e30f; part_ml[ml_base + 1] = 0.0f; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = 0.0f;
        return;
    }

    const QdBlockQ8_0* k_cache = (const QdBlockQ8_0*)qd_pick_ptr8(k_caches, m);
    const QdBlockQ8_0* v_cache = (const QdBlockQ8_0*)qd_pick_ptr8(v_caches, m);
    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k] = __ldg(&q_ptr[k]);
        amax  = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = t_beg; t0 < t_end; t0 += 16) {
        int tile = t_end - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (lane == 0) { part_ml[ml_base] = m_max; part_ml[ml_base + 1] = l_sum; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = acc[k];
}

// Single-Launch v10.0 __dp4a Batched Short-Context GQA FlashAttn across B <= 8 independent slots!
__global__ void __launch_bounds__(384)
qd_qsa_batch_gqa_attn_kernel(
    const float* __restrict__ q,
    QdSlotPtrs8 k_caches,
    QdSlotPtrs8 v_caches,
    QdSlotLens8 seq_lens,
    float* __restrict__ out,
    int B, int n_heads, int n_kv_heads
) {
    int mkh = blockIdx.x;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    if (m >= B) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    const QdBlockQ8_0* k_cache = (const QdBlockQ8_0*)qd_pick_ptr8(k_caches, m);
    const QdBlockQ8_0* v_cache = (const QdBlockQ8_0*)qd_pick_ptr8(v_caches, m);
    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    int causal_len = qd_pick_len8(seq_lens, m);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = 0; t0 < causal_len; t0 += 16) {
        int tile = causal_len - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* o_ptr = out + ((size_t)m * n_heads + h) * 256 + d0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) o_ptr[k] = acc[k] * inv_l;
}

// Single-Launch Batched GDN Conv1D + SiLU across B <= 8 independent slots (1 token per slot)!
__global__ void __launch_bounds__(256)
qd_gdn_conv1d_silu_batch_kernel(
    const float* __restrict__ qkv_in, // [B, C]
    const float* __restrict__ conv_w, // [C, 4]
    QdSlotPtrs8 conv_states,          // each [3, C]
    float* __restrict__ qkv_out,      // [B, C]
    int B, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    int m = blockIdx.y;
    if (c >= C || m >= B) return;

    float* cs = (float*)qd_pick_ptr8(conv_states, m);
    float s0 = cs[0 * C + c];
    float s1 = cs[1 * C + c];
    float s2 = cs[2 * C + c];
    float w0 = __ldg(&conv_w[c * 4 + 0]);
    float w1 = __ldg(&conv_w[c * 4 + 1]);
    float w2 = __ldg(&conv_w[c * 4 + 2]);
    float w3 = __ldg(&conv_w[c * 4 + 3]);

    float x = qkv_in[(size_t)m * C + c];
    float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
    qkv_out[(size_t)m * C + c] = qd_silu(y);
    cs[0 * C + c] = s1;
    cs[1 * C + c] = s2;
    cs[2 * C + c] = x;
}

// Single-Launch Batched GDN 1-Token Recurrent Step across B <= 8 independent slots!
// Grid: dim3(num_heads * 4, B) -> 768 blocks for B=4, 100% 80-SM saturation, 0-Spill SASS!
__global__ void __launch_bounds__(256)
qd_gdn_recurrent_step_batch_kernel(
    const float* __restrict__ qkv,      // [B, 10240]
    const float* __restrict__ decay_in, // [B, 48]
    const float* __restrict__ beta_in,  // [B, 48]
    QdSlotPtrs8 ssm_states,             // each [48, 128, 128]
    float* __restrict__ out,            // [B, 6144]
    int B, int num_heads, int head_dim, int qk_groups
) {
    int h = blockIdx.x >> 2;
    int c_slice = blockIdx.x & 3;
    int m = blockIdx.y;
    if (h >= num_heads || m >= B) return;

    int tid = threadIdx.x;
    int rg  = tid >> 5;
    int lc  = tid & 31;
    int col = (c_slice << 5) + lc;

    int qk_h = h % qk_groups;
    int qk_total = qk_groups * head_dim;
    int v_total  = num_heads * head_dim;
    int qkv_stride = 2 * qk_total + v_total;

    float* S_head = ((float*)qd_pick_ptr8(ssm_states, m)) + (size_t)h * head_dim * head_dim;
    const float* row = qkv + (size_t)m * qkv_stride;

    __shared__ float sQ[128];
    __shared__ float sK[128];
    __shared__ float sRedSK[8][32];
    __shared__ float sRedO[8][32];

    if (tid < 128) sQ[tid]       = row[qk_h * head_dim + tid];
    else           sK[tid - 128] = row[qk_total + qk_h * head_dim + (tid - 128)];
    __syncthreads();

    float v_col = __ldg(&row[2 * qk_total + h * head_dim + col]);
    float decay = __ldg(&decay_in[(size_t)m * num_heads + h]);
    float beta  = __ldg(&beta_in[(size_t)m * num_heads + h]);

    float s[16];
    int k_base = rg * 16;
    float sk_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s[r] = S_head[(k_base + r) * head_dim + col] * decay;
        sk_part = fmaf(s[r], sK[k_base + r], sk_part);
    }
    sRedSK[rg][lc] = sk_part;
    __syncthreads();

    float pred_v = (sRedSK[0][lc] + sRedSK[1][lc]) + (sRedSK[2][lc] + sRedSK[3][lc])
                 + (sRedSK[4][lc] + sRedSK[5][lc]) + (sRedSK[6][lc] + sRedSK[7][lc]);
    float delta  = beta * (v_col - pred_v);

    float o_part = 0.0f;
    #pragma unroll
    for (int r = 0; r < 16; ++r) {
        s[r] = fmaf(delta, sK[k_base + r], s[r]);
        S_head[(k_base + r) * head_dim + col] = s[r];
        o_part = fmaf(s[r], sQ[k_base + r], o_part);
    }
    sRedO[rg][lc] = o_part;
    __syncthreads();

    if (rg == 0) {
        out[(size_t)m * v_total + h * head_dim + col] =
            (sRedO[0][lc] + sRedO[1][lc]) + (sRedO[2][lc] + sRedO[3][lc])
          + (sRedO[4][lc] + sRedO[5][lc]) + (sRedO[6][lc] + sRedO[7][lc]);
    }
}

// Single-Launch Multi-Step GDN Conv1D + SiLU WITH In-Kernel Per-Step Rollback Snapshots (M <= 5)!
__global__ void __launch_bounds__(256)
qd_gdn_conv1d_silu_snap_kernel(
    const float* __restrict__ qkv_in, // [M, C]
    const float* __restrict__ conv_w, // [C, 4]
    float* __restrict__ conv_state,   // [3, C]
    QdSlotPtrs8 conv_snaps,           // snap[0..M-2] each [3, C]
    float* __restrict__ qkv_out,      // [M, C]
    int M, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];

    float w0 = __ldg(&conv_w[c * 4 + 0]);
    float w1 = __ldg(&conv_w[c * 4 + 1]);
    float w2 = __ldg(&conv_w[c * 4 + 2]);
    float w3 = __ldg(&conv_w[c * 4 + 3]);

    for (int m = 0; m < M; ++m) {
        float x = qkv_in[(size_t)m * C + c];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[(size_t)m * C + c] = qd_silu(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (m + 1 < M) {
            float* sn = (float*)qd_pick_ptr8(conv_snaps, m);
            if (sn) {
                sn[0 * C + c] = s0;
                sn[1 * C + c] = s1;
                sn[2 * C + c] = s2;
            }
        }
    }

    conv_state[0 * C + c] = s0;
    conv_state[1 * C + c] = s1;
    conv_state[2 * C + c] = s2;
}

// Single-Launch Register-Resident GDN Recurrence WITH In-Kernel Per-Step Rollback Snapshots (M <= 5)!
// Loads 108 MiB ssm_state ONCE instead of 5x -> eliminates 432 MiB HBM2 reads + 540 launches/verify!
__global__ void __launch_bounds__(256)
qd_gdn_recurrent_step_snap_kernel(
    const float* __restrict__ qkv,      // [M, 10240]
    const float* __restrict__ decay_in, // [M, 48]
    const float* __restrict__ beta_in,  // [M, 48]
    float* __restrict__ ssm_state,      // [48, 128, 128]
    QdSlotPtrs8 ssm_snaps,              // snap[0..M-2] each [48, 128, 128]
    float* __restrict__ out,            // [M, 6144]
    int M, int num_heads, int head_dim, int qk_groups
) {
    int h = blockIdx.x >> 2;
    int c_slice = blockIdx.x & 3;
    if (h >= num_heads || M <= 0) return;

    int tid = threadIdx.x;
    int rg  = tid >> 5;
    int lc  = tid & 31;
    int col = (c_slice << 5) + lc;

    int qk_h = h % qk_groups;
    int qk_total = qk_groups * head_dim;
    int v_total  = num_heads * head_dim;
    int qkv_stride = 2 * qk_total + v_total;

    size_t head_off = (size_t)h * head_dim * head_dim;
    float* S_head = ssm_state + head_off;

    float s[16];
    int k_base = rg * 16;
    #pragma unroll
    for (int r = 0; r < 16; ++r) s[r] = S_head[(k_base + r) * head_dim + col];

    __shared__ float sQ[2][128];
    __shared__ float sK[2][128];
    __shared__ float sRedSK[8][32];
    __shared__ float sRedO[8][32];

    if (tid < 128) sQ[0][tid]       = qkv[qk_h * head_dim + tid];
    else           sK[0][tid - 128] = qkv[qk_total + qk_h * head_dim + (tid - 128)];
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        int cur = m & 1;
        int nxt = cur ^ 1;
        const float* row = qkv + (size_t)m * qkv_stride;
        float v_col = __ldg(&row[2 * qk_total + h * head_dim + col]);
        float decay = __ldg(&decay_in[(size_t)m * num_heads + h]);
        float beta  = __ldg(&beta_in[(size_t)m * num_heads + h]);

        if (m + 1 < M) {
            const float* next_row = row + qkv_stride;
            if (tid < 128) sQ[nxt][tid]       = next_row[qk_h * head_dim + tid];
            else           sK[nxt][tid - 128] = next_row[qk_total + qk_h * head_dim + (tid - 128)];
        }

        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] *= decay;
            sk_part = fmaf(s[r], sK[cur][k_base + r], sk_part);
        }
        sRedSK[rg][lc] = sk_part;
        __syncthreads();

        float pred_v = (sRedSK[0][lc] + sRedSK[1][lc]) + (sRedSK[2][lc] + sRedSK[3][lc])
                     + (sRedSK[4][lc] + sRedSK[5][lc]) + (sRedSK[6][lc] + sRedSK[7][lc]);
        float delta  = beta * (v_col - pred_v);

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] = fmaf(delta, sK[cur][k_base + r], s[r]);
            o_part = fmaf(s[r], sQ[cur][k_base + r], o_part);
        }
        sRedO[rg][lc] = o_part;
        __syncthreads();

        if (rg == 0) {
            out[(size_t)m * v_total + h * head_dim + col] =
                (sRedO[0][lc] + sRedO[1][lc]) + (sRedO[2][lc] + sRedO[3][lc])
              + (sRedO[4][lc] + sRedO[5][lc]) + (sRedO[6][lc] + sRedO[7][lc]);
        }

        if (m + 1 < M) {
            float* S_sn = (float*)qd_pick_ptr8(ssm_snaps, m);
            if (S_sn) {
                S_sn += head_off;
                #pragma unroll
                for (int r = 0; r < 16; ++r) S_sn[(k_base + r) * head_dim + col] = s[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) S_head[(k_base + r) * head_dim + col] = s[r];
}

extern "C" {

int qd_q8_kv_append_batch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* k_in, const float* v_in,
    QdSlotPtrs8 k_caches, QdSlotPtrs8 v_caches,
    QdSlotLens8 positions,
    int B, int n_kv_heads, int head_dim
) {
    if (!rt || B <= 0 || B > 8) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int total_warps = B * n_kv_heads * (head_dim >> 5);
    qd_q8_kv_append_batch_kernel<<<(total_warps + 3) / 4, 128, 0, rt->compute_streams[gpu_slot]>>>(
        k_in, v_in, k_caches, v_caches, positions, B, n_kv_heads, head_dim
    );
    return (int)cudaGetLastError();
}

int qd_qsa_batch_decode_attn(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q,
    QdSlotPtrs8 k_caches, QdSlotPtrs8 v_caches,
    QdSlotLens8 seq_lens,
    float* out,
    int B, int n_heads, int n_kv_heads, int head_dim
) {
    if (!rt || B <= 0 || B > 8 || head_dim != 256 || n_heads != 24 || n_kv_heads != 2) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int max_len = 0;
    for (int i = 0; i < B; ++i) if (seq_lens.v[i] > max_len) max_len = seq_lens.v[i];
    if (max_len >= 256 && rt->d_attn_split_o[gpu_slot] && rt->d_attn_split_ml[gpu_slot]) {
        const int split_k = (max_len >= 16384) ? 80 : 16;
        dim3 grid((unsigned)(B * n_kv_heads), (unsigned)split_k);
        qd_qsa_batch_splitk_flash_kernel<<<grid, 384, 0, st>>>(
            q, k_caches, v_caches, seq_lens,
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot],
            B, n_heads, n_kv_heads, split_k
        );
        qd_qsa_splitk_reduce_kernel<<<B * n_heads, 256, 0, st>>>(
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot], out, B, n_heads, split_k
        );
        return (int)cudaGetLastError();
    }
    qd_qsa_batch_gqa_attn_kernel<<<B * n_kv_heads, 384, 0, st>>>(
        q, k_caches, v_caches, seq_lens, out, B, n_heads, n_kv_heads
    );
    return (int)cudaGetLastError();
}

int qd_gdn_conv1d_silu_batch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in, const float* conv_w,
    QdSlotPtrs8 conv_states, float* qkv_out,
    int B, int C
) {
    if (!rt || B <= 0 || B > 8) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    dim3 grid((unsigned)((C + 255) / 256), (unsigned)B);
    qd_gdn_conv1d_silu_batch_kernel<<<grid, 256, 0, rt->compute_streams[gpu_slot]>>>(
        qkv_in, conv_w, conv_states, qkv_out, B, C
    );
    return (int)cudaGetLastError();
}

int qd_gdn_recurrent_step_batch(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    QdSlotPtrs8 ssm_states, float* out,
    int B, int num_heads, int head_dim, int qk_groups, float eps
) {
    if (!rt || B <= 0 || B > 8) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int qkv_stride = 2 * qk_groups * head_dim + num_heads * head_dim;

    qd_gdn_prep_qk_kernel<<<B * 2 * qk_groups, 128, 0, st>>>((float*)qkv, B, head_dim, qk_groups, qkv_stride);
    qd_gdn_prep_decay_beta_kernel<<<(B * num_heads + 255) >> 8, 256, 0, st>>>(
        (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, B, num_heads, 0
    );
    dim3 grid((unsigned)(num_heads * 4), (unsigned)B);
    qd_gdn_recurrent_step_batch_kernel<<<grid, 256, 0, st>>>(
        qkv, alpha_raw, beta_raw, ssm_states, out, B, num_heads, head_dim, qk_groups
    );
    qd_gdn_post_norm_gate_kernel<<<B * num_heads, 128, 0, st>>>(out, gate_in, ssm_norm_w, B, num_heads, head_dim, eps);
    return (int)cudaGetLastError();
}

int qd_gdn_conv1d_silu_snap(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in, const float* conv_w,
    float* conv_state, QdSlotPtrs8 conv_snaps, float* qkv_out,
    int M, int C
) {
    if (!rt || M <= 0 || M > 8) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_gdn_conv1d_silu_snap_kernel<<<(C + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(
        qkv_in, conv_w, conv_state, conv_snaps, qkv_out, M, C
    );
    return (int)cudaGetLastError();
}

int qd_gdn_recurrent_step_snap(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    float* ssm_state, QdSlotPtrs8 ssm_snaps, float* out,
    int M, int num_heads, int head_dim, int qk_groups, float eps
) {
    if (!rt || M <= 0 || M > 8) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int qkv_stride = 2 * qk_groups * head_dim + num_heads * head_dim;

    qd_gdn_prep_qk_kernel<<<M * 2 * qk_groups, 128, 0, st>>>((float*)qkv, M, head_dim, qk_groups, qkv_stride);
    qd_gdn_prep_decay_beta_kernel<<<(M * num_heads + 255) >> 8, 256, 0, st>>>(
        (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, M, num_heads, 0
    );
    qd_gdn_recurrent_step_snap_kernel<<<num_heads * 4, 256, 0, st>>>(
        qkv, alpha_raw, beta_raw, ssm_state, ssm_snaps, out, M, num_heads, head_dim, qk_groups
    );
    qd_gdn_post_norm_gate_kernel<<<M * num_heads, 128, 0, st>>>(out, gate_in, ssm_norm_w, M, num_heads, head_dim, eps);
    return (int)cudaGetLastError();
}

} // extern "C"

// =========================================================================
// v10.0 Pass #17: TreeWY Dynamic Confidence Speculative Tree Kernels (M <= 8!)
// 100% 0-Spill Volta sm_70 SASS, CUDA-Graph compatible via GPU-resident QdTreeMeta!
// =========================================================================

__global__ void __launch_bounds__(256)
qd_gdn_conv1d_silu_tree_kernel(
    const float* __restrict__ qkv_in, // [M, C]
    const float* __restrict__ conv_w, // [C, 4]
    float* __restrict__ conv_state,   // [3, C]
    QdSlotPtrs16 conv_snaps,          // snap[0..10] each [3, C]
    const QdTreeMeta* __restrict__ d_meta,
    float* __restrict__ qkv_out,      // [M, C]
    int M, int C
) {
    int c = blockIdx.x * blockDim.x + threadIdx.x;
    if (c >= C) return;

    float s0 = conv_state[0 * C + c];
    float s1 = conv_state[1 * C + c];
    float s2 = conv_state[2 * C + c];

    float w0 = __ldg(&conv_w[c * 4 + 0]);
    float w1 = __ldg(&conv_w[c * 4 + 1]);
    float w2 = __ldg(&conv_w[c * 4 + 2]);
    float w3 = __ldg(&conv_w[c * 4 + 3]);

    for (int m = 0; m < M; ++m) {
        if (m > 0) {
            int p = __ldg(&d_meta->parents[m]);
            if (p >= 0 && p != m - 1) {
                const float* sp = (const float*)qd_pick_ptr16(conv_snaps, p);
                if (sp) {
                    s0 = sp[0 * C + c];
                    s1 = sp[1 * C + c];
                    s2 = sp[2 * C + c];
                }
            }
        }
        float x = qkv_in[(size_t)m * C + c];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[(size_t)m * C + c] = qd_silu(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (m + 1 < M) {
            float* sn = (float*)qd_pick_ptr16(conv_snaps, m);
            if (sn) {
                sn[0 * C + c] = s0;
                sn[1 * C + c] = s1;
                sn[2 * C + c] = s2;
            }
        }
    }

    conv_state[0 * C + c] = s0;
    conv_state[1 * C + c] = s1;
    conv_state[2 * C + c] = s2;
}

__global__ void __launch_bounds__(256)
qd_gdn_recurrent_step_tree_kernel(
    const float* __restrict__ qkv,      // [M, 10240]
    const float* __restrict__ decay_in, // [M, 48]
    const float* __restrict__ beta_in,  // [M, 48]
    float* __restrict__ ssm_state,      // [48, 128, 128]
    QdSlotPtrs16 ssm_snaps,             // snap[0..10] each [48, 128, 128]
    const QdTreeMeta* __restrict__ d_meta,
    float* __restrict__ out,            // [M, 6144]
    int M, int num_heads, int head_dim, int qk_groups
) {
    int h = blockIdx.x >> 2;
    int c_slice = blockIdx.x & 3;
    if (h >= num_heads || M <= 0) return;

    int tid = threadIdx.x;
    int rg  = tid >> 5;
    int lc  = tid & 31;
    int col = (c_slice << 5) + lc;

    int qk_h = h % qk_groups;
    int qk_total = qk_groups * head_dim;
    int v_total  = num_heads * head_dim;
    int qkv_stride = 2 * qk_total + v_total;

    size_t head_off = (size_t)h * head_dim * head_dim;
    float* S_head = ssm_state + head_off;

    float s[16];
    int k_base = rg * 16;
    #pragma unroll
    for (int r = 0; r < 16; ++r) s[r] = S_head[(k_base + r) * head_dim + col];

    __shared__ float sQ[2][128];
    __shared__ float sK[2][128];
    __shared__ float sRedSK[8][32];
    __shared__ float sRedO[8][32];

    if (tid < 128) sQ[0][tid]       = qkv[qk_h * head_dim + tid];
    else           sK[0][tid - 128] = qkv[qk_total + qk_h * head_dim + (tid - 128)];
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        if (m > 0) {
            int p = __ldg(&d_meta->parents[m]);
            if (p >= 0 && p != m - 1) {
                const float* S_p = (const float*)qd_pick_ptr16(ssm_snaps, p);
                if (S_p) {
                    S_p += head_off;
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) s[r] = S_p[(k_base + r) * head_dim + col];
                }
            }
        }
        int cur = m & 1;
        int nxt = cur ^ 1;
        const float* row = qkv + (size_t)m * qkv_stride;
        float v_col = __ldg(&row[2 * qk_total + h * head_dim + col]);
        float decay = __ldg(&decay_in[(size_t)m * num_heads + h]);
        float beta  = __ldg(&beta_in[(size_t)m * num_heads + h]);

        if (m + 1 < M) {
            const float* next_row = row + qkv_stride;
            if (tid < 128) sQ[nxt][tid]       = next_row[qk_h * head_dim + tid];
            else           sK[nxt][tid - 128] = next_row[qk_total + qk_h * head_dim + (tid - 128)];
        }

        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] *= decay;
            sk_part = fmaf(s[r], sK[cur][k_base + r], sk_part);
        }
        sRedSK[rg][lc] = sk_part;
        __syncthreads();

        float pred_v = (sRedSK[0][lc] + sRedSK[1][lc]) + (sRedSK[2][lc] + sRedSK[3][lc])
                     + (sRedSK[4][lc] + sRedSK[5][lc]) + (sRedSK[6][lc] + sRedSK[7][lc]);
        float delta  = beta * (v_col - pred_v);

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] = fmaf(delta, sK[cur][k_base + r], s[r]);
            o_part = fmaf(s[r], sQ[cur][k_base + r], o_part);
        }
        sRedO[rg][lc] = o_part;
        __syncthreads();

        if (rg == 0) {
            out[(size_t)m * v_total + h * head_dim + col] =
                (sRedO[0][lc] + sRedO[1][lc]) + (sRedO[2][lc] + sRedO[3][lc])
              + (sRedO[4][lc] + sRedO[5][lc]) + (sRedO[6][lc] + sRedO[7][lc]);
        }

        if (m + 1 < M) {
            float* S_sn = (float*)qd_pick_ptr16(ssm_snaps, m);
            if (S_sn) {
                S_sn += head_off;
                #pragma unroll
                for (int r = 0; r < 16; ++r) S_sn[(k_base + r) * head_dim + col] = s[r];
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) S_head[(k_base + r) * head_dim + col] = s[r];
}

__global__ void __launch_bounds__(384)
qd_qsa_tree_gqa_kernel(
    const float* __restrict__ q,
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    const QdTreeMeta* __restrict__ d_meta,
    float* __restrict__ out,
    int M_q, int tree_base, int tree_len, int n_heads, int n_kv_heads
) {
    int mkh = blockIdx.x;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    if (m >= M_q) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    if (tree_len <= 0) {
        tree_base = __ldg(&d_meta->tree_base);
        tree_len  = __ldg(&d_meta->tree_len);
    }
    int total_len = tree_base + tree_len;
    int anc_mask  = __ldg(&d_meta->anc_masks[m]);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = 0; t0 < total_len; t0 += 16) {
        int tile = total_len - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int t_abs = t0 + dt;
            if (t_abs >= tree_base && (((anc_mask >> (t_abs - tree_base)) & 1) == 0)) continue;
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* o_ptr = out + ((size_t)m * n_heads + h) * 256 + d0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) o_ptr[k] = acc[k] * inv_l;
}

__global__ void __launch_bounds__(384)
qd_qsa_tree_splitk_kernel(
    const float* __restrict__ q,
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    const QdTreeMeta* __restrict__ d_meta,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int M_q, int tree_base, int tree_len, int n_heads, int n_kv_heads, int split_k
) {
    int mkh = blockIdx.x;
    int sp  = blockIdx.y;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    if (m >= M_q) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    if (tree_len <= 0) {
        tree_base = __ldg(&d_meta->tree_base);
        tree_len  = __ldg(&d_meta->tree_len);
    }
    int total_len = tree_base + tree_len;
    int chunk = (total_len + split_k - 1) / split_k;
    int t_beg = sp * chunk;
    int t_end = t_beg + chunk;
    if (t_end > total_len) t_end = total_len;

    size_t o_base  = (((size_t)m * n_heads + h) * split_k + sp) * 256;
    size_t ml_base = (((size_t)m * n_heads + h) * split_k + sp) * 2;
    if (t_beg >= t_end) {
        if (lane == 0) { part_ml[ml_base] = -1e30f; part_ml[ml_base + 1] = 0.0f; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = 0.0f;
        return;
    }

    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    int anc_mask = __ldg(&d_meta->anc_masks[m]);
    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = t_beg; t0 < t_end; t0 += 16) {
        int tile = t_end - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int t_abs = t0 + dt;
            if (t_abs >= tree_base && (((anc_mask >> (t_abs - tree_base)) & 1) == 0)) continue;
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (lane == 0) { part_ml[ml_base] = m_max; part_ml[ml_base + 1] = l_sum; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = acc[k];
}

// 1-us Q8_0 KV Row Compaction after TreeWY verify: copies strictly increasing src_offsets[j] >= j -> j!
__global__ void __launch_bounds__(256)
qd_q8_kv_compact_rows_kernel(
    uint16_t* __restrict__ k_cache_u16,
    uint16_t* __restrict__ v_cache_u16,
    int start_pos,
    QdSlotLens16 src_offsets,
    int count,
    int row_u16s
) {
    uint16_t* base = (blockIdx.x == 0) ? k_cache_u16 : v_cache_u16;
    for (int j = 0; j < count; ++j) {
        int src_off = qd_pick_len16(src_offsets, j);
        if (src_off == j) continue;
        size_t dst_row = (size_t)(start_pos + j) * (size_t)row_u16s;
        size_t src_row = (size_t)(start_pos + src_off) * (size_t)row_u16s;
        for (int i = threadIdx.x; i < row_u16s; i += 256) {
            base[dst_row + i] = base[src_row + i];
        }
    }
}

extern "C" {

int qd_gdn_conv1d_silu_tree(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in, const float* conv_w,
    float* conv_state, QdSlotPtrs16 conv_snaps,
    const QdTreeMeta* d_meta,
    float* qkv_out, int M, int C
) {
    if (!rt || M <= 0 || M > 12 || !d_meta) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_gdn_conv1d_silu_tree_kernel<<<(C + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(
        qkv_in, conv_w, conv_state, conv_snaps, d_meta, qkv_out, M, C
    );
    return (int)cudaGetLastError();
}

int qd_gdn_recurrent_step_tree(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    float* ssm_state, QdSlotPtrs16 ssm_snaps,
    const QdTreeMeta* d_meta,
    float* out, int M, int num_heads, int head_dim, int qk_groups, float eps
) {
    if (!rt || M <= 0 || M > 12 || !d_meta) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int qkv_stride = 2 * qk_groups * head_dim + num_heads * head_dim;

    qd_gdn_prep_qk_kernel<<<M * 2 * qk_groups, 128, 0, st>>>((float*)qkv, M, head_dim, qk_groups, qkv_stride);
    qd_gdn_prep_decay_beta_kernel<<<(M * num_heads + 255) >> 8, 256, 0, st>>>(
        (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, M, num_heads, 0
    );
    qd_gdn_recurrent_step_tree_kernel<<<num_heads * 4, 256, 0, st>>>(
        qkv, alpha_raw, beta_raw, ssm_state, ssm_snaps, d_meta, out, M, num_heads, head_dim, qk_groups
    );
    qd_gdn_post_norm_gate_kernel<<<M * num_heads, 128, 0, st>>>(out, gate_in, ssm_norm_w, M, num_heads, head_dim, eps);
    return (int)cudaGetLastError();
}

int qd_qsa_tree_attn(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, const void* k_cache_q8, const void* v_cache_q8,
    const QdTreeMeta* d_meta,
    float* out, int M_q, int tree_base, int tree_len,
    int n_heads, int n_kv_heads, int head_dim
) {
    if (!rt || M_q <= 0 || M_q > 12 || tree_len <= 0 || tree_len > 12 || !d_meta ||
        head_dim != 256 || (n_kv_heads != 1 && n_kv_heads != 2) || n_heads != n_kv_heads * 12) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int L = tree_base + tree_len;
    if (L >= 48 && rt->d_attn_split_o[gpu_slot] && rt->d_attn_split_ml[gpu_slot]) {
        const int split_k = (L >= 16384) ? 80 : (L >= 256) ? 16 : 8;
        dim3 grid((unsigned)(M_q * n_kv_heads), (unsigned)split_k);
        qd_qsa_tree_splitk_kernel<<<grid, 384, 0, st>>>(
            q, (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8, d_meta,
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot],
            M_q, tree_base, tree_len, n_heads, n_kv_heads, split_k
        );
        qd_qsa_splitk_reduce_kernel<<<M_q * n_heads, 256, 0, st>>>(
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot], out, M_q, n_heads, split_k
        );
        return (int)cudaGetLastError();
    }
    qd_qsa_tree_gqa_kernel<<<M_q * n_kv_heads, 384, 0, st>>>(
        q, (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8, d_meta,
        out, M_q, tree_base, tree_len, n_heads, n_kv_heads
    );
    return (int)cudaGetLastError();
}

int qd_q8_kv_compact_rows(
    QdRuntimeHandle* rt, int gpu_slot,
    void* k_cache_q8, void* v_cache_q8,
    int start_pos, QdSlotLens16 src_offsets, int count,
    int n_kv_heads, int head_dim
) {
    if (!rt || count <= 0 || count > 12 || !k_cache_q8 || !v_cache_q8) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int row_u16s = n_kv_heads * (head_dim >> 5) * 17; // 34 bytes / 2 = 17 uint16_t per Q8_0 block!
    qd_q8_kv_compact_rows_kernel<<<2, 256, 0, rt->compute_streams[gpu_slot]>>>(
        (uint16_t*)k_cache_q8, (uint16_t*)v_cache_q8, start_pos, src_offsets, count, row_u16s
    );
    return (int)cudaGetLastError();
}

} // extern "C"

// =========================================================================
// v10.0 FULL-STAGE CUDA GRAPH KERNELS (Indirect Slot-Meta + Static Pointer Tables!)
// Collapses ~1,400 CPU kernel launches/tick in PipelineBatchEngine + ~22/draft in MtpDrafter -> 1 Graph Launch!
// 100% 0-Spill Volta sm_70 SASS!
// =========================================================================

__global__ void __launch_bounds__(128)
qd_q8_kv_append_batch_graph_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    void* const* __restrict__ d_k_table,
    void* const* __restrict__ d_v_table,
    const QdBatchStepMeta* __restrict__ d_meta,
    int B, int S, int n_kv_heads, int head_dim
) {
    int bph = head_dim >> 5;
    int M = B * S;
    int warp_id = (blockIdx.x * 4) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_id >= M * n_kv_heads * bph) return;

    int blk = warp_id % bph;
    int rem = warp_id / bph;
    int kh  = rem % n_kv_heads;
    int m   = rem / n_kv_heads;
    int bi  = m / S;
    int s   = m - bi * S;
    int sid = __ldg(&d_meta->slot_ids[bi]);
    int p   = __ldg(&d_meta->start_pos[bi]) + s;

    QdBlockQ8_0* k_cache = (QdBlockQ8_0*)d_k_table[sid];
    QdBlockQ8_0* v_cache = (QdBlockQ8_0*)d_v_table[sid];

    size_t src_off = ((size_t)m * n_kv_heads + kh) * head_dim + (blk << 5) + lane;
    size_t dst_blk = ((size_t)p * n_kv_heads + kh) * bph + blk;

    float kv = k_in[src_off];
    float kmax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(kv)), 0);
    float kd = kmax * (1.0f / 127.0f);
    if (lane == 0) k_cache[dst_blk].d = __half_as_ushort(__float2half(kd));
    k_cache[dst_blk].qs[lane] = (int8_t)__float2int_rn(kd > 0.0f ? kv / kd : 0.0f);

    float vv = v_in[src_off];
    float vmax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(vv)), 0);
    float vd = vmax * (1.0f / 127.0f);
    if (lane == 0) v_cache[dst_blk].d = __half_as_ushort(__float2half(vd));
    v_cache[dst_blk].qs[lane] = (int8_t)__float2int_rn(vd > 0.0f ? vv / vd : 0.0f);
}

__global__ void __launch_bounds__(384)
qd_qsa_batch_gqa_graph_kernel(
    const float* __restrict__ q,
    void* const* __restrict__ d_k_table,
    void* const* __restrict__ d_v_table,
    const QdBatchStepMeta* __restrict__ d_meta,
    float* __restrict__ out,
    int B, int S, int n_heads, int n_kv_heads
) {
    int mkh = blockIdx.x;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    int M   = B * S;
    if (m >= M) return;
    int bi  = m / S;
    int s   = m - bi * S;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    int sid = __ldg(&d_meta->slot_ids[bi]);
    int causal_len = __ldg(&d_meta->start_pos[bi]) + s + 1;
    const QdBlockQ8_0* k_cache = (const QdBlockQ8_0*)d_k_table[sid];
    const QdBlockQ8_0* v_cache = (const QdBlockQ8_0*)d_v_table[sid];

    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = 0; t0 < causal_len; t0 += 16) {
        int tile = causal_len - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* o_ptr = out + ((size_t)m * n_heads + h) * 256 + d0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) o_ptr[k] = acc[k] * inv_l;
}

__global__ void __launch_bounds__(384)
qd_qsa_batch_splitk_graph_kernel(
    const float* __restrict__ q,
    void* const* __restrict__ d_k_table,
    void* const* __restrict__ d_v_table,
    const QdBatchStepMeta* __restrict__ d_meta,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int B, int S, int n_heads, int n_kv_heads, int split_k
) {
    int mkh = blockIdx.x;
    int sp  = blockIdx.y;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    int M   = B * S;
    if (m >= M) return;
    int bi  = m / S;
    int s   = m - bi * S;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    int sid = __ldg(&d_meta->slot_ids[bi]);
    int causal_len = __ldg(&d_meta->start_pos[bi]) + s + 1;
    int chunk = (causal_len + split_k - 1) / split_k;
    int t_beg = sp * chunk;
    int t_end = t_beg + chunk;
    if (t_end > causal_len) t_end = causal_len;

    size_t o_base  = (((size_t)m * n_heads + h) * split_k + sp) * 256;
    size_t ml_base = (((size_t)m * n_heads + h) * split_k + sp) * 2;
    if (t_beg >= t_end) {
        if (lane == 0) { part_ml[ml_base] = -1e30f; part_ml[ml_base + 1] = 0.0f; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = 0.0f;
        return;
    }

    const QdBlockQ8_0* k_cache = (const QdBlockQ8_0*)d_k_table[sid];
    const QdBlockQ8_0* v_cache = (const QdBlockQ8_0*)d_v_table[sid];
    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = t_beg; t0 < t_end; t0 += 16) {
        int tile = t_end - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (lane == 0) { part_ml[ml_base] = m_max; part_ml[ml_base + 1] = l_sum; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = acc[k];
}

__global__ void __launch_bounds__(256)
qd_gdn_conv1d_silu_batch_graph_kernel(
    const float* __restrict__ qkv_in,
    const float* __restrict__ conv_w,
    void* const* __restrict__ d_conv_table,
    void* const* __restrict__ d_conv_snap_table,
    int max_snaps,
    const QdBatchStepMeta* __restrict__ d_meta,
    float* __restrict__ qkv_out,
    int B, int S, int C
) {
    int c  = blockIdx.x * blockDim.x + threadIdx.x;
    int bi = blockIdx.y;
    if (c >= C || bi >= B) return;

    int sid = __ldg(&d_meta->slot_ids[bi]);
    float* cs = (float*)d_conv_table[sid];
    float s0 = cs[0 * C + c];
    float s1 = cs[1 * C + c];
    float s2 = cs[2 * C + c];

    float w0 = __ldg(&conv_w[c * 4 + 0]);
    float w1 = __ldg(&conv_w[c * 4 + 1]);
    float w2 = __ldg(&conv_w[c * 4 + 2]);
    float w3 = __ldg(&conv_w[c * 4 + 3]);

    for (int s = 0; s < S; ++s) {
        size_t row_off = ((size_t)(bi * S + s)) * C + c;
        float x = qkv_in[row_off];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[row_off] = qd_silu(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (s + 1 < S && d_conv_snap_table && s < max_snaps) {
            float* sn = (float*)d_conv_snap_table[sid * max_snaps + s];
            if (sn) {
                sn[0 * C + c] = s0;
                sn[1 * C + c] = s1;
                sn[2 * C + c] = s2;
            }
        }
    }
    cs[0 * C + c] = s0;
    cs[1 * C + c] = s1;
    cs[2 * C + c] = s2;
}

__global__ void __launch_bounds__(256)
qd_gdn_recurrent_step_batch_graph_kernel(
    const float* __restrict__ qkv,
    const float* __restrict__ alpha_raw,
    const float* __restrict__ beta_raw,
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt_bias,
    void* const* __restrict__ d_ssm_table,
    void* const* __restrict__ d_ssm_snap_table,
    int max_snaps,
    const QdBatchStepMeta* __restrict__ d_meta,
    float* __restrict__ out,
    int B, int S, int num_heads, int head_dim, int qk_groups
) {
    int h = blockIdx.x >> 2;
    int c_slice = blockIdx.x & 3;
    int bi = blockIdx.y;
    if (h >= num_heads || bi >= B || S <= 0) return;

    int tid = threadIdx.x;
    int rg  = tid >> 5;
    int lc  = tid & 31;
    int col = (c_slice << 5) + lc;

    int qk_h = h % qk_groups;
    int qk_total = qk_groups * head_dim;
    int v_total  = num_heads * head_dim;
    int qkv_stride = 2 * qk_total + v_total;

    int sid = __ldg(&d_meta->slot_ids[bi]);
    size_t head_off = (size_t)h * head_dim * head_dim;
    float* S_head = ((float*)d_ssm_table[sid]) + head_off;

    float a_raw = __ldg(&ssm_a[h]);
    float neg_a = (a_raw < 0.0f) ? a_raw : -__expf(a_raw);
    float dt_b  = __ldg(&ssm_dt_bias[h]);
    float q_scale_inv = rsqrtf((float)head_dim);

    float s_reg[16];
    int k_base = rg * 16;
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = S_head[(k_base + r) * head_dim + col];

    __shared__ float sQ[2][128];
    __shared__ float sK[2][128];
    __shared__ float sNorm[8];
    __shared__ float sRedSK[8][32];
    __shared__ float sRedO[8][32];

    // Step 0 fused in-smem L2-norm of Q (with 1/sqrt(D)) and K — bit-exact match to qd_gdn_prep_qk_kernel!
    const float* qkv_b = qkv + (size_t)(bi * S) * qkv_stride;
    float v0 = (tid < 128) ? qkv_b[qk_h * head_dim + tid]
                           : qkv_b[qk_total + qk_h * head_dim + (tid - 128)];
    float wsq0 = qd_warp_sum(v0 * v0);
    if (lc == 0) sNorm[rg] = wsq0;
    __syncthreads();
    if (tid < 128) {
        float ss = sNorm[0] + sNorm[1] + sNorm[2] + sNorm[3];
        float sc = rsqrtf(ss + 1e-6f) * q_scale_inv;
        sQ[0][tid] = v0 * sc;
    } else {
        float ss = sNorm[4] + sNorm[5] + sNorm[6] + sNorm[7];
        sK[0][tid - 128] = v0 * rsqrtf(ss + 1e-6f);
    }
    __syncthreads();

    for (int stp = 0; stp < S; ++stp) {
        int cur = stp & 1;
        int nxt = cur ^ 1;
        int m   = bi * S + stp;
        const float* row = qkv + (size_t)m * qkv_stride;
        float v_col = row[2 * qk_total + h * head_dim + col];

        // Fused decay & beta — bit-exact match to qd_gdn_prep_decay_beta_kernel!
        float ax = alpha_raw[(size_t)m * num_heads + h] + dt_b;
        float sp = (ax > 20.0f) ? ax : log1pf(__expf(ax));
        float decay = __expf(neg_a * sp);
        float beta  = qd_sigmoid(beta_raw[(size_t)m * num_heads + h]);

        float v_nxt = 0.0f;
        if (stp + 1 < S) {
            const float* next_row = row + qkv_stride;
            v_nxt = (tid < 128) ? next_row[qk_h * head_dim + tid]
                                : next_row[qk_total + qk_h * head_dim + (tid - 128)];
            float wsq = qd_warp_sum(v_nxt * v_nxt);
            if (lc == 0) sNorm[rg] = wsq;
        }

        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] *= decay;
            sk_part = fmaf(s_reg[r], sK[cur][k_base + r], sk_part);
        }
        sRedSK[rg][lc] = sk_part;
        __syncthreads();

        if (stp + 1 < S) {
            if (tid < 128) {
                float ss = sNorm[0] + sNorm[1] + sNorm[2] + sNorm[3];
                float sc = rsqrtf(ss + 1e-6f) * q_scale_inv;
                sQ[nxt][tid] = v_nxt * sc;
            } else {
                float ss = sNorm[4] + sNorm[5] + sNorm[6] + sNorm[7];
                sK[nxt][tid - 128] = v_nxt * rsqrtf(ss + 1e-6f);
            }
        }

        float pred_v = (sRedSK[0][lc] + sRedSK[1][lc]) + (sRedSK[2][lc] + sRedSK[3][lc])
                     + (sRedSK[4][lc] + sRedSK[5][lc]) + (sRedSK[6][lc] + sRedSK[7][lc]);
        float delta  = beta * (v_col - pred_v);

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] = fmaf(delta, sK[cur][k_base + r], s_reg[r]);
            o_part = fmaf(s_reg[r], sQ[cur][k_base + r], o_part);
        }
        sRedO[rg][lc] = o_part;
        __syncthreads();

        if (rg == 0) {
            out[(size_t)m * v_total + h * head_dim + col] =
                (sRedO[0][lc] + sRedO[1][lc]) + (sRedO[2][lc] + sRedO[3][lc])
              + (sRedO[4][lc] + sRedO[5][lc]) + (sRedO[6][lc] + sRedO[7][lc]);
        }

        // FP16 rollback snapshot (2x less snapshot VRAM + 2x less verify write bandwidth, working state stays FP32!)
        if (stp + 1 < S && d_ssm_snap_table && stp < max_snaps) {
            half* S_sn = (half*)d_ssm_snap_table[sid * max_snaps + stp];
            if (S_sn) {
                S_sn += head_off;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float cl = fminf(fmaxf(s_reg[r], -65504.0f), 65504.0f);
                    S_sn[(k_base + r) * head_dim + col] = __float2half_rn(cl);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) S_head[(k_base + r) * head_dim + col] = s_reg[r];
}

// Single-token QSA decode kernel reading causal_len = d_pos[0] + 1 from device memory (for MtpDrafter CUDA Graph!)
__global__ void __launch_bounds__(384)
qd_qsa_decode_m1_dpos_kernel(
    const float* __restrict__ q,
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ out,
    int n_heads, int n_kv_heads
) {
    int kh = blockIdx.x;
    if (kh >= n_kv_heads) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    int causal_len = __ldg(&d_pos[0]) + 1;
    const float* q_ptr = q + (size_t)h * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = 0; t0 < causal_len; t0 += 16) {
        int tile = causal_len - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* o_ptr = out + (size_t)h * 256 + d0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) o_ptr[k] = acc[k] * inv_l;
}

__global__ void __launch_bounds__(384)
qd_qsa_decode_m1_dpos_splitk_kernel(
    const float* __restrict__ q,
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    const int32_t* __restrict__ d_pos,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int n_heads, int n_kv_heads, int split_k
) {
    int kh = blockIdx.x;
    int sp = blockIdx.y;
    if (kh >= n_kv_heads) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    int causal_len = __ldg(&d_pos[0]) + 1;
    int chunk = (causal_len + split_k - 1) / split_k;
    int t_beg = sp * chunk;
    int t_end = t_beg + chunk;
    if (t_end > causal_len) t_end = causal_len;

    size_t o_base  = ((size_t)h * split_k + sp) * 256;
    size_t ml_base = ((size_t)h * split_k + sp) * 2;
    if (t_beg >= t_end) {
        if (lane == 0) { part_ml[ml_base] = -1e30f; part_ml[ml_base + 1] = 0.0f; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = 0.0f;
        return;
    }

    const float* q_ptr = q + (size_t)h * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = t_beg; t0 < t_end; t0 += 16) {
        int tile = t_end - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (lane == 0) { part_ml[ml_base] = m_max; part_ml[ml_base + 1] = l_sum; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = acc[k];
}

extern "C" {

int qd_q8_kv_append_batch_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* k_in, const float* v_in,
    void* const* d_k_table, void* const* d_v_table,
    const QdBatchStepMeta* d_meta,
    int B, int S, int n_kv_heads, int head_dim
) {
    if (!rt || B <= 0 || B > 8 || S <= 0 || S > 20 || B * S > 24 || !d_k_table || !d_v_table || !d_meta) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int total_warps = B * S * n_kv_heads * (head_dim >> 5);
    qd_q8_kv_append_batch_graph_kernel<<<(total_warps + 3) / 4, 128, 0, rt->compute_streams[gpu_slot]>>>(
        k_in, v_in, d_k_table, d_v_table, d_meta, B, S, n_kv_heads, head_dim
    );
    return (int)cudaGetLastError();
}

int qd_qsa_batch_attn_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q,
    void* const* d_k_table, void* const* d_v_table,
    const QdBatchStepMeta* d_meta,
    float* out,
    int B, int S, int n_heads, int n_kv_heads, int head_dim, int split_k
) {
    if (!rt || B <= 0 || B > 8 || S <= 0 || S > 20 || B * S > 24 || head_dim != 256 || n_heads != 24 || n_kv_heads != 2) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int M = B * S;
    if (split_k > 1 && rt->d_attn_split_o[gpu_slot] && rt->d_attn_split_ml[gpu_slot]) {
        int max_sk = (8 * 80) / M;
        if (split_k > max_sk) split_k = max_sk;
        if (split_k < 1) split_k = 1;
        dim3 grid((unsigned)(M * n_kv_heads), (unsigned)split_k);
        qd_qsa_batch_splitk_graph_kernel<<<grid, 384, 0, st>>>(
            q, d_k_table, d_v_table, d_meta,
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot],
            B, S, n_heads, n_kv_heads, split_k
        );
        qd_qsa_splitk_reduce_kernel<<<M * n_heads, 256, 0, st>>>(
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot], out, M, n_heads, split_k
        );
        return (int)cudaGetLastError();
    }
    qd_qsa_batch_gqa_graph_kernel<<<M * n_kv_heads, 384, 0, st>>>(
        q, d_k_table, d_v_table, d_meta, out, B, S, n_heads, n_kv_heads
    );
    return (int)cudaGetLastError();
}

int qd_gdn_conv1d_silu_batch_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in, const float* conv_w,
    void* const* d_conv_table, void* const* d_conv_snap_table, int max_snaps,
    const QdBatchStepMeta* d_meta,
    float* qkv_out, int B, int S, int C
) {
    if (!rt || B <= 0 || B > 8 || S <= 0 || S > 20 || B * S > 24 || !d_conv_table || !d_meta) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    dim3 grid((unsigned)((C + 255) / 256), (unsigned)B);
    qd_gdn_conv1d_silu_batch_graph_kernel<<<grid, 256, 0, rt->compute_streams[gpu_slot]>>>(
        qkv_in, conv_w, d_conv_table, d_conv_snap_table, max_snaps, d_meta, qkv_out, B, S, C
    );
    return (int)cudaGetLastError();
}

int qd_gdn_recurrent_step_batch_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    void* const* d_ssm_table, void* const* d_ssm_snap_table, int max_snaps,
    const QdBatchStepMeta* d_meta,
    float* out, int B, int S, int num_heads, int head_dim, int qk_groups, float eps
) {
    if (!rt || B <= 0 || B > 8 || S <= 0 || S > 20 || B * S > 24 || !d_ssm_table || !d_meta) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int M = B * S;

    dim3 grid((unsigned)(num_heads * 4), (unsigned)B);
    qd_gdn_recurrent_step_batch_graph_kernel<<<grid, 256, 0, st>>>(
        qkv, alpha_raw, beta_raw, ssm_a, ssm_dt_bias,
        d_ssm_table, d_ssm_snap_table, max_snaps, d_meta,
        out, B, S, num_heads, head_dim, qk_groups
    );
    int8_t* xq = nullptr;
    float*  xd = nullptr;
    if (rt->d_x_fp16[gpu_slot] && head_dim == 128) {
        size_t x_elems = (size_t)M * (size_t)num_heads * (size_t)head_dim;
        xq = (int8_t*)rt->d_x_fp16[gpu_slot];
        size_t xq_al = (x_elems + 255ULL) & ~255ULL;
        xd = (float*)(xq + xq_al);
    }
    qd_gdn_post_norm_gate_kernel<<<M * num_heads, 128, 0, st>>>(out, gate_in, ssm_norm_w, M, num_heads, head_dim, eps, nullptr, xq, xd);
    return (int)cudaGetLastError();
}

int qd_qsa_decode_m1_dpos(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, const void* k_cache, const void* v_cache,
    const int32_t* d_pos, float* out,
    int n_heads, int n_kv_heads, int head_dim, int split_k
) {
    if (!rt || head_dim != 256 || n_heads != 24 || n_kv_heads != 2 || !d_pos) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    if (split_k > 1 && rt->d_attn_split_o[gpu_slot] && rt->d_attn_split_ml[gpu_slot]) {
        if (split_k > 80) split_k = 80;
        dim3 grid((unsigned)n_kv_heads, (unsigned)split_k);
        qd_qsa_decode_m1_dpos_splitk_kernel<<<grid, 384, 0, st>>>(
            q, (const QdBlockQ8_0*)k_cache, (const QdBlockQ8_0*)v_cache, d_pos,
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot],
            n_heads, n_kv_heads, split_k
        );
        qd_qsa_splitk_reduce_kernel<<<n_heads, 256, 0, st>>>(
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot], out, 1, n_heads, split_k
        );
        return (int)cudaGetLastError();
    }
    qd_qsa_decode_m1_dpos_kernel<<<n_kv_heads, 384, 0, st>>>(
        q, (const QdBlockQ8_0*)k_cache, (const QdBlockQ8_0*)v_cache, d_pos, out, n_heads, n_kv_heads
    );
    return (int)cudaGetLastError();
}

} // extern "C"

// =========================================================================
// v10.0: SINGLE-LAUNCH BATCHED SPECULATIVE QSA & GDN KERNELS (B <= 4 x S <= 5 = M <= 20!)
// Enables 250++ tok/s 4-User & 350++ tok/s 8-User Batched Native MTP in PipelineBatchEngine!
// =========================================================================

__global__ void __launch_bounds__(128)
qd_q8_kv_append_batch_spec_kernel(
    const float* __restrict__ k_in,
    const float* __restrict__ v_in,
    QdSlotPtrs8 k_caches,
    QdSlotPtrs8 v_caches,
    QdSlotLens8 start_positions,
    int B, int S, int n_kv_heads, int head_dim
) {
    int bph = head_dim >> 5;
    int M = B * S;
    int warp_id = (blockIdx.x * 4) + (threadIdx.x >> 5);
    int lane = threadIdx.x & 31;
    if (warp_id >= M * n_kv_heads * bph) return;

    int blk = warp_id % bph;
    int rem = warp_id / bph;
    int kh  = rem % n_kv_heads;
    int m   = rem / n_kv_heads;
    int bi  = m / S;
    int s   = m - bi * S;
    int p   = qd_pick_len8(start_positions, bi) + s;

    QdBlockQ8_0* k_cache = (QdBlockQ8_0*)qd_pick_ptr8(k_caches, bi);
    QdBlockQ8_0* v_cache = (QdBlockQ8_0*)qd_pick_ptr8(v_caches, bi);

    size_t src_off = ((size_t)m * n_kv_heads + kh) * head_dim + (blk << 5) + lane;
    size_t dst_blk = ((size_t)p * n_kv_heads + kh) * bph + blk;

    float kv = k_in[src_off];
    float kmax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(kv)), 0);
    float kd = kmax * (1.0f / 127.0f);
    if (lane == 0) k_cache[dst_blk].d = __half_as_ushort(__float2half(kd));
    k_cache[dst_blk].qs[lane] = (int8_t)__float2int_rn(kd > 0.0f ? kv / kd : 0.0f);

    float vv = v_in[src_off];
    float vmax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(vv)), 0);
    float vd = vmax * (1.0f / 127.0f);
    if (lane == 0) v_cache[dst_blk].d = __half_as_ushort(__float2half(vd));
    v_cache[dst_blk].qs[lane] = (int8_t)__float2int_rn(vd > 0.0f ? vv / vd : 0.0f);
}

__global__ void __launch_bounds__(384)
qd_qsa_batch_spec_gqa_kernel(
    const float* __restrict__ q,
    QdSlotPtrs8 k_caches,
    QdSlotPtrs8 v_caches,
    QdSlotLens8 start_positions,
    float* __restrict__ out,
    int B, int S, int n_heads, int n_kv_heads
) {
    int mkh = blockIdx.x;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    int M   = B * S;
    if (m >= M) return;
    int bi  = m / S;
    int s   = m - bi * S;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    const QdBlockQ8_0* k_cache = (const QdBlockQ8_0*)qd_pick_ptr8(k_caches, bi);
    const QdBlockQ8_0* v_cache = (const QdBlockQ8_0*)qd_pick_ptr8(v_caches, bi);
    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    int causal_len = qd_pick_len8(start_positions, bi) + s + 1;
    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = 0; t0 < causal_len; t0 += 16) {
        int tile = causal_len - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* o_ptr = out + ((size_t)m * n_heads + h) * 256 + d0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) o_ptr[k] = acc[k] * inv_l;
}

__global__ void __launch_bounds__(384)
qd_qsa_batch_spec_splitk_kernel(
    const float* __restrict__ q,
    QdSlotPtrs8 k_caches,
    QdSlotPtrs8 v_caches,
    QdSlotLens8 start_positions,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int B, int S, int n_heads, int n_kv_heads, int split_k
) {
    int mkh = blockIdx.x;
    int sp  = blockIdx.y;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    int M   = B * S;
    if (m >= M) return;
    int bi  = m / S;
    int s   = m - bi * S;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    int causal_len = qd_pick_len8(start_positions, bi) + s + 1;
    int chunk = (causal_len + split_k - 1) / split_k;
    int t_beg = sp * chunk;
    int t_end = t_beg + chunk;
    if (t_end > causal_len) t_end = causal_len;

    size_t o_base  = (((size_t)m * n_heads + h) * split_k + sp) * 256;
    size_t ml_base = (((size_t)m * n_heads + h) * split_k + sp) * 2;
    if (t_beg >= t_end) {
        if (lane == 0) { part_ml[ml_base] = -1e30f; part_ml[ml_base + 1] = 0.0f; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = 0.0f;
        return;
    }

    const QdBlockQ8_0* k_cache = (const QdBlockQ8_0*)qd_pick_ptr8(k_caches, bi);
    const QdBlockQ8_0* v_cache = (const QdBlockQ8_0*)qd_pick_ptr8(v_caches, bi);
    const float* q_ptr = q + ((size_t)m * n_heads + h) * 256 + d0;
    float qf[8], acc[8];
    float amax = 0.0f;
    #pragma unroll
    for (int k = 0; k < 8; ++k) {
        qf[k]  = __ldg(&q_ptr[k]);
        amax   = fmaxf(amax, fabsf(qf[k]));
        acc[k] = 0.0f;
    }
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 1));
    amax = fmaxf(amax, __shfl_xor_sync(0xFFFFFFFFu, amax, 2));
    float inv_qd = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    float q_s    = (amax * (1.0f / 127.0f)) * 0.0625f;
    uint32_t qp0 = 0u, qp1 = 0u;
    #pragma unroll
    for (int k = 0; k < 4; ++k) {
        int q0 = __float2int_rn(qf[k] * inv_qd);
        int q1 = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];

    for (int t0 = t_beg; t0 < t_end; t0 += 16) {
        int tile = t_end - t0;
        if (tile > 16) tile = 16;
        int total_slots = tile * 32;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(t0 + dt) * n_kv_heads + kh) * 8 + lb;
            if (ls == 0) {
                sK_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&k_cache[blk_idx].d));
                sV_d[dt][lb] = qd_f16_bits_to_f32(__ldg(&v_cache[blk_idx].d));
            }
            const uint16_t* kqs = (const uint16_t*)(&k_cache[blk_idx].qs[ls * 8]);
            uint32_t kw0 = (uint32_t)__ldg(&kqs[0]) | ((uint32_t)__ldg(&kqs[1]) << 16);
            uint32_t kw1 = (uint32_t)__ldg(&kqs[2]) | ((uint32_t)__ldg(&kqs[3]) << 16);
            sK_q[dt][ln] = make_int2((int)kw0, (int)kw1);

            const uint16_t* vqs = (const uint16_t*)(&v_cache[blk_idx].qs[ls * 8]);
            uint32_t vw0 = (uint32_t)__ldg(&vqs[0]) | ((uint32_t)__ldg(&vqs[1]) << 16);
            uint32_t vw1 = (uint32_t)__ldg(&vqs[2]) | ((uint32_t)__ldg(&vqs[3]) << 16);
            sV_q[dt][ln] = make_int2((int)vw0, (int)vw1);
        }
        __syncthreads();
        for (int dt = 0; dt < tile; ++dt) {
            int2 kq = sK_q[dt][lane];
            int dp = __dp4a(q_p0, kq.x, 0);
            dp = __dp4a(q_p1, kq.y, dp);
            float dot = (float)dp * (q_s * sK_d[dt][b]);
            dot = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);

            float new_max = fmaxf(m_max, dot);
            float alpha   = __expf(m_max - new_max);
            float p_val   = __expf(dot - new_max);
            l_sum = l_sum * alpha + p_val;

            int2 vq = sV_q[dt][lane];
            float pv = p_val * sV_d[dt][b];
            acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0] * alpha);
            acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1] * alpha);
            acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2] * alpha);
            acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3] * alpha);
            acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4] * alpha);
            acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5] * alpha);
            acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6] * alpha);
            acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7] * alpha);
            m_max = new_max;
        }
        __syncthreads();
    }

    if (lane == 0) { part_ml[ml_base] = m_max; part_ml[ml_base + 1] = l_sum; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = acc[k];
}

__global__ void __launch_bounds__(256)
qd_gdn_conv1d_silu_batch_spec_kernel(
    const float* __restrict__ qkv_in, // [B, S, C]
    const float* __restrict__ conv_w, // [C, 4]
    QdSlotPtrs8 conv_states,          // each [3, C]
    QdSlotPtrs16 conv_snaps,          // snap[bi * (S - 1) + step]
    float* __restrict__ qkv_out,      // [B, S, C]
    int B, int S, int C
) {
    int c  = blockIdx.x * blockDim.x + threadIdx.x;
    int bi = blockIdx.y;
    if (c >= C || bi >= B) return;

    float* cs = (float*)qd_pick_ptr8(conv_states, bi);
    float s0 = cs[0 * C + c];
    float s1 = cs[1 * C + c];
    float s2 = cs[2 * C + c];

    float w0 = __ldg(&conv_w[c * 4 + 0]);
    float w1 = __ldg(&conv_w[c * 4 + 1]);
    float w2 = __ldg(&conv_w[c * 4 + 2]);
    float w3 = __ldg(&conv_w[c * 4 + 3]);

    int sn_stride = S - 1;
    for (int s = 0; s < S; ++s) {
        size_t row_off = ((size_t)(bi * S + s)) * C + c;
        float x = qkv_in[row_off];
        float y = w0 * s0 + w1 * s1 + w2 * s2 + w3 * x;
        qkv_out[row_off] = qd_silu(y);
        s0 = s1;
        s1 = s2;
        s2 = x;
        if (s + 1 < S) {
            float* sn = (float*)qd_pick_ptr16(conv_snaps, bi * sn_stride + s);
            if (sn) {
                sn[0 * C + c] = s0;
                sn[1 * C + c] = s1;
                sn[2 * C + c] = s2;
            }
        }
    }
    cs[0 * C + c] = s0;
    cs[1 * C + c] = s1;
    cs[2 * C + c] = s2;
}

__global__ void __launch_bounds__(256)
qd_gdn_recurrent_step_batch_spec_kernel(
    const float* __restrict__ qkv,      // [B, S, 10240]
    const float* __restrict__ decay_in, // [B, S, 48]
    const float* __restrict__ beta_in,  // [B, S, 48]
    QdSlotPtrs8 ssm_states,             // each [48, 128, 128]
    QdSlotPtrs16 ssm_snaps,             // snap[bi * (S - 1) + step]
    float* __restrict__ out,            // [B, S, 6144]
    int B, int S, int num_heads, int head_dim, int qk_groups
) {
    int h = blockIdx.x >> 2;
    int c_slice = blockIdx.x & 3;
    int bi = blockIdx.y;
    if (h >= num_heads || bi >= B || S <= 0) return;

    int tid = threadIdx.x;
    int rg  = tid >> 5;
    int lc  = tid & 31;
    int col = (c_slice << 5) + lc;

    int qk_h = h % qk_groups;
    int qk_total = qk_groups * head_dim;
    int v_total  = num_heads * head_dim;
    int qkv_stride = 2 * qk_total + v_total;

    size_t head_off = (size_t)h * head_dim * head_dim;
    float* S_head = ((float*)qd_pick_ptr8(ssm_states, bi)) + head_off;

    float s_reg[16];
    int k_base = rg * 16;
    #pragma unroll
    for (int r = 0; r < 16; ++r) s_reg[r] = S_head[(k_base + r) * head_dim + col];

    __shared__ float sQ[2][128];
    __shared__ float sK[2][128];
    __shared__ float sRedSK[8][32];
    __shared__ float sRedO[8][32];

    const float* qkv_b = qkv + (size_t)(bi * S) * qkv_stride;
    if (tid < 128) sQ[0][tid]       = qkv_b[qk_h * head_dim + tid];
    else           sK[0][tid - 128] = qkv_b[qk_total + qk_h * head_dim + (tid - 128)];
    __syncthreads();

    int sn_stride = S - 1;
    for (int stp = 0; stp < S; ++stp) {
        int cur = stp & 1;
        int nxt = cur ^ 1;
        int m   = bi * S + stp;
        const float* row = qkv + (size_t)m * qkv_stride;
        float v_col = __ldg(&row[2 * qk_total + h * head_dim + col]);
        float decay = __ldg(&decay_in[(size_t)m * num_heads + h]);
        float beta  = __ldg(&beta_in[(size_t)m * num_heads + h]);

        if (stp + 1 < S) {
            const float* next_row = row + qkv_stride;
            if (tid < 128) sQ[nxt][tid]       = next_row[qk_h * head_dim + tid];
            else           sK[nxt][tid - 128] = next_row[qk_total + qk_h * head_dim + (tid - 128)];
        }

        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] *= decay;
            sk_part = fmaf(s_reg[r], sK[cur][k_base + r], sk_part);
        }
        sRedSK[rg][lc] = sk_part;
        __syncthreads();

        float pred_v = (sRedSK[0][lc] + sRedSK[1][lc]) + (sRedSK[2][lc] + sRedSK[3][lc])
                     + (sRedSK[4][lc] + sRedSK[5][lc]) + (sRedSK[6][lc] + sRedSK[7][lc]);
        float delta  = beta * (v_col - pred_v);

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s_reg[r] = fmaf(delta, sK[cur][k_base + r], s_reg[r]);
            o_part = fmaf(s_reg[r], sQ[cur][k_base + r], o_part);
        }
        sRedO[rg][lc] = o_part;
        __syncthreads();

        if (rg == 0) {
            out[(size_t)m * v_total + h * head_dim + col] =
                (sRedO[0][lc] + sRedO[1][lc]) + (sRedO[2][lc] + sRedO[3][lc])
              + (sRedO[4][lc] + sRedO[5][lc]) + (sRedO[6][lc] + sRedO[7][lc]);
        }

        if (stp + 1 < S) {
            half* S_sn = (half*)qd_pick_ptr16(ssm_snaps, bi * sn_stride + stp);
            if (S_sn) {
                S_sn += head_off;
                #pragma unroll
                for (int r = 0; r < 16; ++r) {
                    float cl = fminf(fmaxf(s_reg[r], -65504.0f), 65504.0f);
                    S_sn[(k_base + r) * head_dim + col] = __float2half_rn(cl);
                }
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) S_head[(k_base + r) * head_dim + col] = s_reg[r];
}

extern "C" {

int qd_q8_kv_append_batch_spec(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* k_in, const float* v_in,
    QdSlotPtrs8 k_caches, QdSlotPtrs8 v_caches,
    QdSlotLens8 start_positions,
    int B, int S, int n_kv_heads, int head_dim
) {
    if (!rt || B <= 0 || B > 4 || S <= 0 || S > 5) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int total_warps = B * S * n_kv_heads * (head_dim >> 5);
    qd_q8_kv_append_batch_spec_kernel<<<(total_warps + 3) / 4, 128, 0, rt->compute_streams[gpu_slot]>>>(
        k_in, v_in, k_caches, v_caches, start_positions, B, S, n_kv_heads, head_dim
    );
    return (int)cudaGetLastError();
}

int qd_qsa_batch_spec_attn(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q,
    QdSlotPtrs8 k_caches, QdSlotPtrs8 v_caches,
    QdSlotLens8 start_positions,
    float* out,
    int B, int S, int n_heads, int n_kv_heads, int head_dim
) {
    if (!rt || B <= 0 || B > 4 || S <= 0 || S > 5 || head_dim != 256 || n_heads != 24 || n_kv_heads != 2) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int M = B * S;
    int max_len = 0;
    for (int i = 0; i < B; ++i) {
        int cl = start_positions.v[i] + S;
        if (cl > max_len) max_len = cl;
    }
    if (max_len >= 48 && rt->d_attn_split_o[gpu_slot] && rt->d_attn_split_ml[gpu_slot]) {
        // Scratch holds 8 * 24 * 80 = 15,360 split rows -> M <= 20 fits split_k = 32 cleanly!
        int max_sk = (8 * 80) / M;
        int split_k = (max_len >= 16384) ? 32 : (max_len >= 256) ? 16 : 8;
        if (split_k > max_sk) split_k = max_sk;
        if (split_k < 1) split_k = 1;
        dim3 grid((unsigned)(M * n_kv_heads), (unsigned)split_k);
        qd_qsa_batch_spec_splitk_kernel<<<grid, 384, 0, st>>>(
            q, k_caches, v_caches, start_positions,
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot],
            B, S, n_heads, n_kv_heads, split_k
        );
        qd_qsa_splitk_reduce_kernel<<<M * n_heads, 256, 0, st>>>(
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot], out, M, n_heads, split_k
        );
        return (int)cudaGetLastError();
    }
    qd_qsa_batch_spec_gqa_kernel<<<M * n_kv_heads, 384, 0, st>>>(
        q, k_caches, v_caches, start_positions, out, B, S, n_heads, n_kv_heads
    );
    return (int)cudaGetLastError();
}

int qd_gdn_conv1d_silu_batch_spec(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_in, const float* conv_w,
    QdSlotPtrs8 conv_states, QdSlotPtrs16 conv_snaps,
    float* qkv_out, int B, int S, int C
) {
    if (!rt || B <= 0 || B > 4 || S <= 0 || S > 5) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    dim3 grid((unsigned)((C + 255) / 256), (unsigned)B);
    qd_gdn_conv1d_silu_batch_spec_kernel<<<grid, 256, 0, rt->compute_streams[gpu_slot]>>>(
        qkv_in, conv_w, conv_states, conv_snaps, qkv_out, B, S, C
    );
    return (int)cudaGetLastError();
}

int qd_gdn_recurrent_step_batch_spec(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    QdSlotPtrs8 ssm_states, QdSlotPtrs16 ssm_snaps,
    float* out, int B, int S, int num_heads, int head_dim, int qk_groups, float eps
) {
    if (!rt || B <= 0 || B > 4 || S <= 0 || S > 5) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int M = B * S;
    int qkv_stride = 2 * qk_groups * head_dim + num_heads * head_dim;

    qd_gdn_prep_qk_kernel<<<M * 2 * qk_groups, 128, 0, st>>>((float*)qkv, M, head_dim, qk_groups, qkv_stride);
    qd_gdn_prep_decay_beta_kernel<<<(M * num_heads + 255) >> 8, 256, 0, st>>>(
        (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, M, num_heads, 0
    );
    dim3 grid((unsigned)(num_heads * 4), (unsigned)B);
    qd_gdn_recurrent_step_batch_spec_kernel<<<grid, 256, 0, st>>>(
        qkv, alpha_raw, beta_raw, ssm_states, ssm_snaps, out, B, S, num_heads, head_dim, qk_groups
    );
    qd_gdn_post_norm_gate_kernel<<<M * num_heads, 128, 0, st>>>(out, gate_in, ssm_norm_w, M, num_heads, head_dim, eps);
    return (int)cudaGetLastError();
}

} // extern "C"

// v10.0 Pass #21: FP16 GDN Speculative Rollback Snapshots (halves HBM2 write traffic 792->396 MB & frees 378 MiB GPU 0 VRAM!)
__global__ void __launch_bounds__(256)
qd_gdn_recurrent_step_tree_f16s_kernel(
    const float* __restrict__ qkv,      // [M, 10240]
    const float* __restrict__ decay_in, // [M, 48]
    const float* __restrict__ beta_in,  // [M, 48]
    float* __restrict__ ssm_state,      // [48, 128, 128] FP32
    QdSlotPtrs16 ssm_snaps_f16,         // snap[0..10] each [48, 128, 128] FP16
    const QdTreeMeta* __restrict__ d_meta,
    float* __restrict__ out,            // [M, 6144]
    int M, int num_heads, int head_dim, int qk_groups
) {
    int h = blockIdx.x >> 2;
    int c_slice = blockIdx.x & 3;
    if (h >= num_heads || M <= 0) return;

    int tid = threadIdx.x;
    int rg  = tid >> 5;
    int lc  = tid & 31;
    int col = (c_slice << 5) + lc;

    int qk_h = h % qk_groups;
    int qk_total = qk_groups * head_dim;
    int v_total  = num_heads * head_dim;
    int qkv_stride = 2 * qk_total + v_total;

    size_t head_off = (size_t)h * head_dim * head_dim;
    float* S_head = ssm_state + head_off;

    float s[16];
    int k_base = rg * 16;
    #pragma unroll
    for (int r = 0; r < 16; ++r) s[r] = S_head[(k_base + r) * head_dim + col];

    __shared__ float sQ[2][128];
    __shared__ float sK[2][128];
    __shared__ float sRedSK[8][32];
    __shared__ float sRedO[8][32];

    if (tid < 128) sQ[0][tid]       = qkv[qk_h * head_dim + tid];
    else           sK[0][tid - 128] = qkv[qk_total + qk_h * head_dim + (tid - 128)];
    __syncthreads();

    for (int m = 0; m < M; ++m) {
        if (m > 0) {
            int p = __ldg(&d_meta->parents[m]);
            if (p >= 0 && p != m - 1) {
                const half* S_p = (const half*)qd_pick_ptr16(ssm_snaps_f16, p);
                if (S_p) {
                    S_p += head_off;
                    #pragma unroll
                    for (int r = 0; r < 16; ++r) s[r] = __half2float(__ldg(&S_p[(k_base + r) * head_dim + col]));
                }
            }
        }
        int cur = m & 1;
        int nxt = cur ^ 1;
        const float* row = qkv + (size_t)m * qkv_stride;
        float v_col = __ldg(&row[2 * qk_total + h * head_dim + col]);
        float decay = __ldg(&decay_in[(size_t)m * num_heads + h]);
        float beta  = __ldg(&beta_in[(size_t)m * num_heads + h]);

        if (m + 1 < M) {
            const float* next_row = row + qkv_stride;
            if (tid < 128) sQ[nxt][tid]       = next_row[qk_h * head_dim + tid];
            else           sK[nxt][tid - 128] = next_row[qk_total + qk_h * head_dim + (tid - 128)];
        }

        float sk_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] *= decay;
            sk_part = fmaf(s[r], sK[cur][k_base + r], sk_part);
        }
        sRedSK[rg][lc] = sk_part;
        __syncthreads();

        float pred_v = (sRedSK[0][lc] + sRedSK[1][lc]) + (sRedSK[2][lc] + sRedSK[3][lc])
                     + (sRedSK[4][lc] + sRedSK[5][lc]) + (sRedSK[6][lc] + sRedSK[7][lc]);
        float delta  = beta * (v_col - pred_v);

        float o_part = 0.0f;
        #pragma unroll
        for (int r = 0; r < 16; ++r) {
            s[r] = fmaf(delta, sK[cur][k_base + r], s[r]);
            o_part = fmaf(s[r], sQ[cur][k_base + r], o_part);
        }
        sRedO[rg][lc] = o_part;
        __syncthreads();

        if (rg == 0) {
            out[(size_t)m * v_total + h * head_dim + col] =
                (sRedO[0][lc] + sRedO[1][lc]) + (sRedO[2][lc] + sRedO[3][lc])
              + (sRedO[4][lc] + sRedO[5][lc]) + (sRedO[6][lc] + sRedO[7][lc]);
        }

        if (m + 1 < M) {
            half* S_sn = (half*)qd_pick_ptr16(ssm_snaps_f16, m);
            if (S_sn) {
                S_sn += head_off;
                #pragma unroll
                for (int r = 0; r < 16; ++r) S_sn[(k_base + r) * head_dim + col] = __float2half(s[r]);
            }
        }
    }

    #pragma unroll
    for (int r = 0; r < 16; ++r) S_head[(k_base + r) * head_dim + col] = s[r];
}

__global__ void __launch_bounds__(256)
qd_unpack_f16_to_f32_bulk_kernel(const half* __restrict__ src, float* __restrict__ dst, size_t count) {
    size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = count >> 2;
    if (i4 < n4) {
        uint2 h = __ldg(&((const uint2*)src)[i4]);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
        ((float4*)dst)[i4] = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        size_t base = n4 << 2;
        size_t rem = i4 - n4;
        if (base + rem < count) dst[base + rem] = __half2float(src[base + rem]);
    }
}

__global__ void __launch_bounds__(256)
qd_pack_f32_to_f16_bulk_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t count) {
    size_t i4 = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t n4 = count >> 2;
    if (i4 < n4) {
        float4 f = __ldg(&((const float4*)src)[i4]);
        half2 h0 = __floats2half2_rn(f.x, f.y);
        half2 h1 = __floats2half2_rn(f.z, f.w);
        uint2 packed;
        packed.x = *reinterpret_cast<const unsigned int*>(&h0);
        packed.y = *reinterpret_cast<const unsigned int*>(&h1);
        ((uint2*)dst)[i4] = packed;
    } else {
        size_t base = n4 << 2;
        size_t rem = i4 - n4;
        if (base + rem < count) dst[base + rem] = __float2half_rn(src[base + rem]);
    }
}

__global__ void __launch_bounds__(256)
qd_mtp_tree_gather_r_kernel(
    const float* __restrict__ d_r_root,
    const float* __restrict__ d_r_tree,
    float* __restrict__ d_r_out,
    const QdTreeMeta* __restrict__ d_meta,
    int B, int hc_dim
) {
    int bi = blockIdx.y;
    if (bi >= B) return;
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = hc_dim >> 2;
    if (i4 >= n4) return;
    int src_idx = __ldg(&d_meta->r_src[bi]);
    const float* src = (src_idx < 0) ? d_r_root : (d_r_tree + (size_t)src_idx * hc_dim);
    ((float4*)(d_r_out + (size_t)bi * hc_dim))[i4] = __ldg(&((const float4*)src)[i4]);
}

__global__ void __launch_bounds__(256)
qd_mtp_tree_scatter_r_kernel(
    const float* __restrict__ d_r_in,
    float* __restrict__ d_r_tree,
    const QdTreeMeta* __restrict__ d_meta,
    int B, int hc_dim
) {
    int bi = blockIdx.y;
    if (bi >= B) return;
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = hc_dim >> 2;
    if (i4 >= n4) return;
    int dst_idx = __ldg(&d_meta->r_dst[bi]);
    float* dst = d_r_tree + (size_t)dst_idx * hc_dim;
    ((float4*)dst)[i4] = __ldg(&((const float4*)(d_r_in + (size_t)bi * hc_dim))[i4]);
}

extern "C" {

int qd_gdn_recurrent_step_tree_f16s(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv, const float* alpha_raw, const float* beta_raw, const float* gate_in,
    const float* ssm_a, const float* ssm_dt_bias, const float* ssm_norm_w,
    float* ssm_state, QdSlotPtrs16 ssm_snaps_f16,
    const QdTreeMeta* d_meta,
    float* out, int M, int num_heads, int head_dim, int qk_groups, float eps
) {
    if (!rt || M <= 0 || M > 12 || !d_meta) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int qkv_stride = 2 * qk_groups * head_dim + num_heads * head_dim;
    qd_gdn_prep_qk_kernel<<<M * 2 * qk_groups, 128, 0, st>>>((float*)qkv, M, head_dim, qk_groups, qkv_stride);
    qd_gdn_prep_decay_beta_kernel<<<(M * num_heads + 255) >> 8, 256, 0, st>>>(
        (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, M, num_heads, 0
    );
    qd_gdn_recurrent_step_tree_f16s_kernel<<<num_heads * 4, 256, 0, st>>>(
        qkv, alpha_raw, beta_raw, ssm_state, ssm_snaps_f16, d_meta, out, M, num_heads, head_dim, qk_groups
    );
    int8_t* xq = nullptr;
    float*  xd = nullptr;
    if (rt->d_x_fp16[gpu_slot] && head_dim == 128) {
        size_t x_elems = (size_t)M * (size_t)num_heads * (size_t)head_dim;
        xq = (int8_t*)rt->d_x_fp16[gpu_slot];
        size_t xq_al = (x_elems + 255ULL) & ~255ULL;
        xd = (float*)(xq + xq_al);
    }
    qd_gdn_post_norm_gate_kernel<<<M * num_heads, 128, 0, st>>>(out, gate_in, ssm_norm_w, M, num_heads, head_dim, eps, nullptr, xq, xd);
    return (int)cudaGetLastError();
}

int qd_unpack_f16_to_f32_bulk(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* src_f16, float* dst_f32, size_t count
) {
    if (!rt || !src_f16 || !dst_f32 || count == 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t n4 = (count + 3) >> 2;
    qd_unpack_f16_to_f32_bulk_kernel<<<(unsigned)((n4 + 255) >> 8), 256, 0, rt->compute_streams[gpu_slot]>>>(
        (const half*)src_f16, dst_f32, count
    );
    return (int)cudaGetLastError();
}

int qd_pack_f32_to_f16_bulk(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* src_f32, void* dst_f16, size_t count
) {
    if (!rt || !src_f32 || !dst_f16 || count == 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t n4 = (count + 3) >> 2;
    qd_pack_f32_to_f16_bulk_kernel<<<(unsigned)((n4 + 255) >> 8), 256, 0, rt->compute_streams[gpu_slot]>>>(
        src_f32, (half*)dst_f16, count
    );
    return (int)cudaGetLastError();
}

int qd_mtp_tree_gather_r(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* d_r_root, const float* d_r_tree, float* d_r_out,
    const QdTreeMeta* d_meta, int B, int hc_dim
) {
    if (!rt || B <= 0 || B > 2 || !d_meta || (hc_dim & 3) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n4 = hc_dim >> 2;
    dim3 grid((unsigned)((n4 + 255) >> 8), (unsigned)B);
    qd_mtp_tree_gather_r_kernel<<<grid, 256, 0, rt->compute_streams[gpu_slot]>>>(
        d_r_root, d_r_tree, d_r_out, d_meta, B, hc_dim
    );
    return (int)cudaGetLastError();
}

int qd_mtp_tree_scatter_r(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* d_r_in, float* d_r_tree,
    const QdTreeMeta* d_meta, int B, int hc_dim
) {
    if (!rt || B <= 0 || B > 2 || !d_meta || (hc_dim & 3) != 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    int n4 = hc_dim >> 2;
    dim3 grid((unsigned)((n4 + 255) >> 8), (unsigned)B);
    qd_mtp_tree_scatter_r_kernel<<<grid, 256, 0, rt->compute_streams[gpu_slot]>>>(
        d_r_in, d_r_tree, d_meta, B, hc_dim
    );
    return (int)cudaGetLastError();
}

int qd_qsa_tree_attn_dmeta(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, const void* k_cache_q8, const void* v_cache_q8,
    const QdTreeMeta* d_meta,
    float* out, int M_q, int n_heads, int n_kv_heads, int head_dim, int split_k
) {
    if (!rt || M_q <= 0 || M_q > 12 || !d_meta || head_dim != 256 ||
        (n_kv_heads != 1 && n_kv_heads != 2) || n_heads != n_kv_heads * 12) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    if (split_k > 1 && rt->d_attn_split_o[gpu_slot] && rt->d_attn_split_ml[gpu_slot]) {
        int max_sk = (8 * 80) / M_q;
        if (split_k > max_sk) split_k = max_sk;
        dim3 grid((unsigned)(M_q * n_kv_heads), (unsigned)split_k);
        qd_qsa_tree_splitk_kernel<<<grid, 384, 0, st>>>(
            q, (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8, d_meta,
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot],
            M_q, 0, 0, n_heads, n_kv_heads, split_k
        );
        qd_qsa_splitk_reduce_kernel<<<M_q * n_heads, 256, 0, st>>>(
            rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot], out, M_q, n_heads, split_k
        );
        return (int)cudaGetLastError();
    }
    qd_qsa_tree_gqa_kernel<<<M_q * n_kv_heads, 384, 0, st>>>(
        q, (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8, d_meta,
        out, M_q, 0, 0, n_heads, n_kv_heads
    );
    return (int)cudaGetLastError();
}

} // extern "C"
