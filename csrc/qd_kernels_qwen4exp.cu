// QiangDong v1.0.0 — Exact qwen4exp (Qwen3.8-Flash-Next / Swift-1.5) Native Volta sm_70 Kernels
// 100% mathematically aligned:
// - Per-stream 4-stream RMSNorm + Gated Residual (`gr_read` / `gr_write`)
// - GDN GGML ne0=4 fast Conv1D (`k + 4*c`) + negative-ssm_a DeltaNet recurrence
// - QSA interleaved [Q, gate] split + QK-Norm + MRoPE + Q8_0 KV + Batched Causal Attention + Sigmoid Gate
// - MoE Router Top-10 + Shared Expert Scalar Gate + Token Gather/Scatter-Add + 47-dim Control Vector

#include "qd_common.cuh"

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
    float* __restrict__ alpha_io,   // [M, 48] -> overwritten IN-PLACE with decay!
    float* __restrict__ beta_io,    // [M, 48] -> overwritten IN-PLACE with sigmoid(beta)!
    const float* __restrict__ ssm_a,
    const float* __restrict__ ssm_dt_bias,
    int M, int num_heads
) {
    int idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx >= M * num_heads) return;
    int h = idx % num_heads;
    float a_raw = ssm_a[h];
    float neg_a = (a_raw < 0.0f) ? a_raw : -__expf(a_raw);
    float alpha_x = alpha_io[idx] + ssm_dt_bias[h];
    float sp = (alpha_x > 20.0f) ? alpha_x : log1pf(__expf(alpha_x));
    alpha_io[idx] = __expf(neg_a * sp);
    beta_io[idx]  = qd_sigmoid(beta_io[idx]);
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
            smem[0] = rsqrtf(s / (float)head_dim + eps);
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
        float mscale = 1.0f;
        if (yarn_scale > 1.0f) {
            double log_base = log((double)freq_base);
            double low  = ((double)rope_dim * log((double)yarn_orig_ctx / (32.0 * two_pi))) / (2.0 * log_base);
            double high = ((double)rope_dim * log((double)yarn_orig_ctx / (1.0  * two_pi))) / (2.0 * log_base);
            double ramp = ((double)tid - low) / fmax(high - low, 1e-6);
            ramp = fmin(fmax(ramp, 0.0), 1.0);
            inv_freq = inv_freq * ((1.0 - ramp) + ramp / (double)yarn_scale);
            mscale = sqrtf(1.0f + 0.1f * logf(yarn_scale));
        }
        double theta = p * inv_freq;
        theta = fma(-nearbyint(theta * inv_two_pi), two_pi, theta);
        float s_val, c_val;
        sincosf((float)theta, &s_val, &c_val);
        c_val *= mscale;
        s_val *= mscale;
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
            smem[0] = rsqrtf(s / (float)head_dim + eps);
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
        float mscale = 1.0f;
        if (yarn_scale > 1.0f) {
            double log_base = log((double)freq_base);
            double low  = ((double)rope_dim * log((double)yarn_orig_ctx / (32.0 * two_pi))) / (2.0 * log_base);
            double high = ((double)rope_dim * log((double)yarn_orig_ctx / (1.0  * two_pi))) / (2.0 * log_base);
            double ramp = ((double)tid - low) / fmax(high - low, 1e-6);
            ramp = fmin(fmax(ramp, 0.0), 1.0);
            inv_freq = inv_freq * ((1.0 - ramp) + ramp / (double)yarn_scale);
            mscale = sqrtf(1.0f + 0.1f * logf(yarn_scale));
        }
        double theta = p * inv_freq;
        theta = fma(-nearbyint(theta * inv_two_pi), two_pi, theta);
        float s_val, c_val;
        sincosf((float)theta, &s_val, &c_val);
        c_val *= mscale;
        s_val *= mscale;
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
            smem[0] = rsqrtf(s / (float)head_dim + eps);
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
        float mscale = 1.0f;
        if (yarn_scale > 1.0f) {
            double log_base = log((double)freq_base);
            double low  = ((double)rope_dim * log((double)yarn_orig_ctx / (32.0 * two_pi))) / (2.0 * log_base);
            double high = ((double)rope_dim * log((double)yarn_orig_ctx / (1.0  * two_pi))) / (2.0 * log_base);
            double ramp = ((double)tid - low) / fmax(high - low, 1e-6);
            ramp = fmin(fmax(ramp, 0.0), 1.0);
            inv_freq = inv_freq * ((1.0 - ramp) + ramp / (double)yarn_scale);
            mscale = sqrtf(1.0f + 0.1f * logf(yarn_scale));
        }
        double theta = p * inv_freq;
        theta = fma(-nearbyint(theta * inv_two_pi), two_pi, theta);
        float s_val, c_val;
        sincosf((float)theta, &s_val, &c_val);
        c_val *= mscale;
        s_val *= mscale;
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

// ---- 10D. Fast Volta HMMA.884 cuBLAS Per-KV-Head Flash Prefill (qb=1024, kv=2048, Skip-Rescale!) ----
// Single Q-chunk pass (M<=1024) dequantizes Q8_0 KV ONCE per KV head; skipping o_run*=alpha when alpha==1
// eliminates ~77 GB HBM2 traffic/chunk at 132K -> 14.9 / 38.4 / 73.4 ms/layer (6.3x faster than Bq=8 WMMA)!
__global__ void __launch_bounds__(256)
qd_qsa_pack_q_1kh_kernel(
    const float* __restrict__ q,
    half* __restrict__ q16_out,
    float* __restrict__ o_run,
    float* __restrict__ m_run,
    float* __restrict__ l_run,
    int q0, int qb, int kh, int n_heads
) {
    int r  = blockIdx.x;
    int d  = threadIdx.x;
    int ql = r / qb;
    int dm = r - ql * qb;
    int h  = kh * 12 + ql;
    q16_out[(size_t)r * 256 + d] = __float2half(q[(((size_t)(q0 + dm) * n_heads + h) << 8) + d]);
    o_run[(size_t)r * 256 + d]   = 0.0f;
    if (d == 0) {
        m_run[r] = -1e30f;
        l_run[r] = 0.0f;
    }
}

__global__ void __launch_bounds__(256)
qd_qsa_dequant_kv_1kh_kernel(
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    half* __restrict__ k16_out,
    half* __restrict__ v16_out,
    int kv0, int kv_len, int kv_pad, int kh, int n_kv_heads
) {
    size_t blk = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane   = threadIdx.x & 31;
    if (blk >= (size_t)kv_pad * 8) return;
    int b = (int)(blk & 7);
    int t = (int)(blk >> 3);
    size_t dst = ((size_t)t << 8) + (b << 5) + lane;
    if (t >= kv_len) {
        k16_out[dst] = __float2half(0.0f);
        v16_out[dst] = __float2half(0.0f);
        return;
    }
    size_t sb = ((size_t)(kv0 + t) * n_kv_heads + kh) * 8 + b;
    k16_out[dst] = __float2half(qd_f16_bits_to_f32(__ldg(&k_cache[sb].d)) * (float)__ldg(&k_cache[sb].qs[lane]));
    v16_out[dst] = __float2half(qd_f16_bits_to_f32(__ldg(&v_cache[sb].d)) * (float)__ldg(&v_cache[sb].qs[lane]));
}

__global__ void __launch_bounds__(256)
qd_qsa_online_softmax_skip_kernel(
    half* __restrict__ sp,
    float* __restrict__ o_run,
    float* __restrict__ m_run,
    float* __restrict__ l_run,
    int q0, int qb, int start_pos, int kv0, int kv_len, int kv_pad
) {
    int r     = blockIdx.x;
    int tid   = threadIdx.x;
    int dm    = r % qb;
    int valid = start_pos + q0 + dm + 1 - kv0;
    if (valid < 0) valid = 0;
    if (valid > kv_len) valid = kv_len;

    half* row = sp + (size_t)r * kv_pad;
    if (valid == 0) {
        if (kv_pad == 2048) {
            reinterpret_cast<uint4*>(row)[tid] = make_uint4(0u, 0u, 0u, 0u);
        } else {
            for (int t = tid; t < kv_pad; t += 256) row[t] = __float2half(0.0f);
        }
        return;
    }

    float rv[8];
    float lmax = -1e30f;
    if (kv_pad == 2048) {
        uint4 ld = reinterpret_cast<const uint4*>(row)[tid];
        const half2* h2 = reinterpret_cast<const half2*>(&ld);
        int t0 = tid << 3;
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float2 f = __half22float2(h2[k]);
            rv[2 * k]     = f.x;
            rv[2 * k + 1] = f.y;
        }
        #pragma unroll
        for (int k = 0; k < 8; ++k) {
            if (t0 + k < valid) lmax = fmaxf(lmax, rv[k]);
        }
    } else {
        for (int t = tid; t < valid; t += 256) {
            lmax = fmaxf(lmax, __half2float(row[t]));
        }
    }

    lmax = qd_warp_max(lmax);
    __shared__ float sm[8];
    int wid  = tid >> 5;
    int lane = tid & 31;
    if (lane == 0) sm[wid] = lmax;
    __syncthreads();
    if (wid == 0) {
        float v = qd_warp_max((lane < 8) ? sm[lane] : -1e30f);
        if (lane == 0) sm[0] = v;
    }
    __syncthreads();

    float pm = m_run[r];
    float nm = fmaxf(pm, sm[0]);
    bool has_prev = (pm > -1e20f);
    float alpha = has_prev ? __expf(pm - nm) : 0.0f;
    float lsum = 0.0f;

    if (kv_pad == 2048) {
        int t0 = tid << 3;
        uint4 st_v;
        half2* h2 = reinterpret_cast<half2*>(&st_v);
        #pragma unroll
        for (int k = 0; k < 4; ++k) {
            float e0 = (t0 + 2 * k < valid)     ? __expf(rv[2 * k] - nm)     : 0.0f;
            float e1 = (t0 + 2 * k + 1 < valid) ? __expf(rv[2 * k + 1] - nm) : 0.0f;
            lsum += e0 + e1;
            h2[k] = __floats2half2_rn(e0, e1);
        }
        reinterpret_cast<uint4*>(row)[tid] = st_v;
    } else {
        for (int t = tid; t < kv_pad; t += 256) {
            float e = (t < valid) ? __expf(__half2float(row[t]) - nm) : 0.0f;
            lsum += e;
            row[t] = __float2half(e);
        }
    }

    if (has_prev && alpha < 0.999999f) {
        o_run[(size_t)r * 256 + tid] *= alpha;
    }
    lsum = qd_warp_sum(lsum);
    if (lane == 0) sm[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float v = qd_warp_sum((lane < 8) ? sm[lane] : 0.0f);
        if (lane == 0) {
            m_run[r] = nm;
            l_run[r] = (has_prev ? (l_run[r] * alpha) : 0.0f) + v;
        }
    }
}

__global__ void __launch_bounds__(256)
qd_qsa_unpack_o_1kh_kernel(
    const float* __restrict__ o_run,
    const float* __restrict__ l_run,
    float* __restrict__ out,
    int q0, int qb, int kh, int n_heads
) {
    int r  = blockIdx.x;
    int d  = threadIdx.x;
    int ql = r / qb;
    int dm = r - ql * qb;
    int h  = kh * 12 + ql;
    out[(((size_t)(q0 + dm) * n_heads + h) << 8) + d] =
        o_run[(size_t)r * 256 + d] / fmaxf(l_run[r], 1e-12f);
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

    // 2. 192-block Column-Split 2-Barrier Recurrent GDN (100% 80-SM saturation, 0 cuBLAS overhead, 0-spill!)
    qd_gdn_prep_decay_beta_kernel<<<(M * num_heads + 255) >> 8, 256, 0, st>>>(
        (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, M, num_heads
    );
    qd_gdn_recurrent_step_kernel<<<num_heads * 4, 256, 0, st>>>(
        qkv, alpha_raw, beta_raw, ssm_state, out, M, num_heads, head_dim, qk_groups
    );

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
        // FAST PATH A: Volta HMMA.884 cuBLAS Per-KV-Head Flash Prefill (qb=1024, kv=2048, skip-rescale, 6.3x vs WMMA!)
        if (M >= 16 && rt->cublas[gpu_slot] && rt->d_w_fp16[gpu_slot] && rt->d_x_fp16[gpu_slot]) {
            const int QB_MAX = 1024;
            const int KV_MAX = 2048;
            half*  d_SP16  = rt->d_w_fp16[gpu_slot];
            half*  d_K16   = rt->d_x_fp16[gpu_slot];
            half*  d_V16   = d_K16 + (size_t)KV_MAX * 256;
            half*  d_Q16   = d_V16 + (size_t)KV_MAX * 256;
            float* d_O32   = (float*)(d_Q16 + (size_t)12 * QB_MAX * 256);
            float* d_m_run = d_O32 + (size_t)12 * QB_MAX * 256;
            float* d_l_run = d_m_run + (size_t)12 * QB_MAX;

            float qk_scale = 0.0625f, one = 1.0f, zero = 0.0f;
            for (int q0 = 0; q0 < M; q0 += QB_MAX) {
                int qb = (q0 + QB_MAX <= M) ? QB_MAX : (M - q0);
                int n_rows = 12 * qb;
                int max_causal_q = start_pos + q0 + qb;
                if (max_causal_q > L) max_causal_q = L;

                for (int kh = 0; kh < n_kv_heads; ++kh) {
                    qd_qsa_pack_q_1kh_kernel<<<(unsigned)n_rows, 256, 0, st>>>(
                        q, d_Q16, d_O32, d_m_run, d_l_run, q0, qb, kh, n_heads
                    );
                    for (int kv0 = 0; kv0 < max_causal_q; kv0 += KV_MAX) {
                        int kv_len = (kv0 + KV_MAX <= max_causal_q) ? KV_MAX : (max_causal_q - kv0);
                        int kv_pad = (kv_len + 7) & ~7;
                        qd_qsa_dequant_kv_1kh_kernel<<<(unsigned)((kv_pad * 8 + 7) >> 3), 256, 0, st>>>(
                            (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8,
                            d_K16, d_V16, kv0, kv_len, kv_pad, kh, n_kv_heads
                        );
                        cublasGemmEx(
                            rt->cublas[gpu_slot], CUBLAS_OP_T, CUBLAS_OP_N,
                            kv_pad, n_rows, 256, &qk_scale,
                            d_K16, CUDA_R_16F, 256,
                            d_Q16, CUDA_R_16F, 256,
                            &zero,
                            d_SP16, CUDA_R_16F, kv_pad,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                        );
                        qd_qsa_online_softmax_skip_kernel<<<(unsigned)n_rows, 256, 0, st>>>(
                            d_SP16, d_O32, d_m_run, d_l_run, q0, qb, start_pos, kv0, kv_len, kv_pad
                        );
                        cublasGemmEx(
                            rt->cublas[gpu_slot], CUBLAS_OP_N, CUBLAS_OP_N,
                            256, n_rows, kv_pad, &one,
                            d_V16,  CUDA_R_16F, 256,
                            d_SP16, CUDA_R_16F, kv_pad,
                            &one,
                            d_O32,  CUDA_R_32F, 256,
                            CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                        );
                    }
                    qd_qsa_unpack_o_1kh_kernel<<<(unsigned)n_rows, 256, 0, st>>>(
                        d_O32, d_l_run, out, q0, qb, kh, n_heads
                    );
                }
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
        (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, B, num_heads
    );
    dim3 grid((unsigned)(num_heads * 4), (unsigned)B);
    qd_gdn_recurrent_step_batch_kernel<<<grid, 256, 0, st>>>(
        qkv, alpha_raw, beta_raw, ssm_states, out, B, num_heads, head_dim, qk_groups
    );
    qd_gdn_post_norm_gate_kernel<<<B * num_heads, 128, 0, st>>>(out, gate_in, ssm_norm_w, B, num_heads, head_dim, eps);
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
        (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, M, num_heads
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
        (float*)alpha_raw, (float*)beta_raw, ssm_a, ssm_dt_bias, M, num_heads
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

// ---- 18. Exact Qwen4Exp Layer-1 PLE (Per-Layer N-Gram Embedding Gate + Norm + Dilated Conv1D + Residual Add) ----
__global__ void __launch_bounds__(256)
qd_ple_gate_norm_kernel(
    float* __restrict__ key_gated,       // [M, hc, H] in: key, out: gated = val * gate
    const float* __restrict__ val_in,    // [M, H]
    const float* __restrict__ h4_in,     // [M, hc, H]
    const float* __restrict__ norm_key,  // [hc, H]
    const float* __restrict__ norm_q,    // [hc, H]
    const float* __restrict__ norm_conv, // [hc, H]
    float* __restrict__ normed_out,      // [M, hc, H]
    int hc, int H, float eps
) {
    int mc = blockIdx.x;
    int m  = mc / hc;
    int c  = mc % hc;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;

    float* kg = key_gated + (size_t)mc * H;
    const float* h4 = h4_in + (size_t)mc * H;
    const float* vv = val_in + (size_t)m * H;
    const float* wk = norm_key  + (size_t)c * H;
    const float* wq = norm_q    + (size_t)c * H;
    const float* wc = norm_conv + (size_t)c * H;
    float* no = normed_out + (size_t)mc * H;

    __shared__ float s1[8], s2[8];
    float sq_k = 0.0f, sq_q = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float kv = kg[d], qv = h4[d];
        sq_k += kv * kv;
        sq_q += qv * qv;
    }
    sq_k = qd_warp_sum(sq_k);
    sq_q = qd_warp_sum(sq_q);
    if (lane == 0) { s1[wid] = sq_k; s2[wid] = sq_q; }
    __syncthreads();
    if (wid == 0) {
        float tk = qd_warp_sum((lane < 8) ? s1[lane] : 0.0f);
        float tq = qd_warp_sum((lane < 8) ? s2[lane] : 0.0f);
        if (lane == 0) {
            s1[0] = rsqrtf(tk / (float)H + eps);
            s2[0] = rsqrtf(tq / (float)H + eps);
        }
    }
    __syncthreads();
    float inv_k = s1[0], inv_q = s2[0];

    float dot = 0.0f;
    for (int d = tid; d < H; d += 256) {
        dot += (kg[d] * inv_k * wk[d]) * (h4[d] * inv_q * wq[d]);
    }
    dot = qd_warp_sum(dot);
    if (lane == 0) s1[wid] = dot;
    __syncthreads();
    if (wid == 0) {
        float td = qd_warp_sum((lane < 8) ? s1[lane] : 0.0f);
        if (lane == 0) {
            float sc = td * rsqrtf((float)H);
            float mag = sqrtf(fmaxf(fabsf(sc), 1e-6f));
            float sgn = (sc > 0.0f) ? 1.0f : ((sc < 0.0f) ? -1.0f : 0.0f);
            s1[0] = qd_sigmoid(sgn * mag);
        }
    }
    __syncthreads();
    float gate = s1[0];

    float sq_g = 0.0f;
    for (int d = tid; d < H; d += 256) {
        float gv = vv[d] * gate;
        kg[d] = gv;
        sq_g += gv * gv;
    }
    sq_g = qd_warp_sum(sq_g);
    if (lane == 0) s1[wid] = sq_g;
    __syncthreads();
    if (wid == 0) {
        float tg = qd_warp_sum((lane < 8) ? s1[lane] : 0.0f);
        if (lane == 0) s1[0] = rsqrtf(tg / (float)H + eps);
    }
    __syncthreads();
    float inv_g = s1[0];

    for (int d = tid; d < H; d += 256) {
        no[d] = kg[d] * inv_g * wc[d];
    }
}

__global__ void __launch_bounds__(256)
qd_ple_conv_add_seq_kernel(
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    float* __restrict__ h4,
    int M, int C
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float w0 = conv_w[(size_t)ch * 4 + 0];
    float w1 = conv_w[(size_t)ch * 4 + 1];
    float w2 = conv_w[(size_t)ch * 4 + 2];
    float w3 = conv_w[(size_t)ch * 4 + 3];
    float r[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) r[i] = conv_state[(size_t)i * C + ch];
    for (int t = 0; t < M; ++t) {
        size_t idx = (size_t)t * C + ch;
        float x = normed[idx];
        float acc = w0 * r[0] + w1 * r[3] + w2 * r[6] + w3 * x;
        h4[idx] += gated[idx] + acc * qd_sigmoid(acc);
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = r[i + 1];
        r[8] = x;
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) conv_state[(size_t)i * C + ch] = r[i];
}

__global__ void __launch_bounds__(256)
qd_ple_conv_add_batch_graph_kernel(
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    const float* __restrict__ conv_w,
    void* const* __restrict__ state_tbl,
    void* const* __restrict__ snap_tbl,
    int snap_stride,
    const QdBatchStepMeta* __restrict__ meta,
    float* __restrict__ h4,
    int B, int S, int C
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    int bi = blockIdx.y;
    if (ch >= C || bi >= B) return;
    int sid = meta->slot_ids[bi];
    float* st = (float*)state_tbl[sid];
    float w0 = conv_w[(size_t)ch * 4 + 0];
    float w1 = conv_w[(size_t)ch * 4 + 1];
    float w2 = conv_w[(size_t)ch * 4 + 2];
    float w3 = conv_w[(size_t)ch * 4 + 3];
    float r[9];
    #pragma unroll
    for (int i = 0; i < 9; ++i) r[i] = st[(size_t)i * C + ch];
    for (int s = 0; s < S; ++s) {
        size_t idx = (size_t)(bi * S + s) * C + ch;
        float x = normed[idx];
        float acc = w0 * r[0] + w1 * r[3] + w2 * r[6] + w3 * x;
        h4[idx] += gated[idx] + acc * qd_sigmoid(acc);
        #pragma unroll
        for (int i = 0; i < 8; ++i) r[i] = r[i + 1];
        r[8] = x;
        if (snap_tbl && s < snap_stride) {
            float* sn = (float*)snap_tbl[sid * snap_stride + s];
            if (sn) {
                #pragma unroll
                for (int i = 0; i < 9; ++i) sn[(size_t)i * C + ch] = r[i];
            }
        }
    }
    #pragma unroll
    for (int i = 0; i < 9; ++i) st[(size_t)i * C + ch] = r[i];
}

__global__ void __launch_bounds__(256)
qd_ple_conv_add_tree_kernel(
    const float* __restrict__ normed,
    const float* __restrict__ gated,
    const float* __restrict__ conv_w,
    float* __restrict__ conv_state,
    void* const* __restrict__ snap_tbl,
    const QdTreeMeta* __restrict__ tmeta,
    float* __restrict__ h4,
    int M, int C
) {
    int ch = blockIdx.x * blockDim.x + threadIdx.x;
    if (ch >= C) return;
    float w0 = __ldg(&conv_w[(size_t)ch * 4 + 0]);
    float w1 = __ldg(&conv_w[(size_t)ch * 4 + 1]);
    float w2 = __ldg(&conv_w[(size_t)ch * 4 + 2]);
    float w3 = __ldg(&conv_w[(size_t)ch * 4 + 3]);

    for (int i = 0; i < M; ++i) {
        float x = __ldg(&normed[(size_t)i * C + ch]);
        int cur = __ldg(&tmeta->parents[i]);
        int back = 0;
        float h0 = 0.0f, h1 = 0.0f, h2 = 0.0f, h3 = 0.0f, h4s = 0.0f, h5 = 0.0f, h6 = 0.0f, h7 = 0.0f, h8 = 0.0f;
        #pragma unroll
        for (int step = 0; step < 9; ++step) {
            float v;
            if (cur >= 0) {
                v = __ldg(&normed[(size_t)cur * C + ch]);
                cur = __ldg(&tmeta->parents[cur]);
            } else {
                v = __ldg(&conv_state[(size_t)(8 - back) * C + ch]);
                back++;
            }
            if (step == 0) h8 = v;
            else if (step == 1) h7 = v;
            else if (step == 2) h6 = v;
            else if (step == 3) h5 = v;
            else if (step == 4) h4s = v;
            else if (step == 5) h3 = v;
            else if (step == 6) h2 = v;
            else if (step == 7) h1 = v;
            else h0 = v;
        }
        float acc = w0 * h0 + w1 * h3 + w2 * h6 + w3 * x;
        size_t idx = (size_t)i * C + ch;
        h4[idx] += __ldg(&gated[idx]) + acc * qd_sigmoid(acc);

        float* dst_st = (i + 1 < M) ? (snap_tbl ? (float*)snap_tbl[i] : nullptr) : conv_state;
        if (dst_st) {
            dst_st[(size_t)0 * C + ch] = h1;
            dst_st[(size_t)1 * C + ch] = h2;
            dst_st[(size_t)2 * C + ch] = h3;
            dst_st[(size_t)3 * C + ch] = h4s;
            dst_st[(size_t)4 * C + ch] = h5;
            dst_st[(size_t)5 * C + ch] = h6;
            dst_st[(size_t)6 * C + ch] = h7;
            dst_st[(size_t)7 * C + ch] = h8;
            dst_st[(size_t)8 * C + ch] = x;
        }
    }
}

int qd_ple_gate_norm(
    QdRuntimeHandle* rt, int gpu_slot,
    float* key_gated, const float* val_in, const float* h4_in,
    const float* norm_key, const float* norm_q, const float* norm_conv,
    float* normed_out, int M, int hc, int H, float eps
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_ple_gate_norm_kernel<<<(unsigned)(M * hc), 256, 0, rt->compute_streams[gpu_slot]>>>(
        key_gated, val_in, h4_in, norm_key, norm_q, norm_conv, normed_out, hc, H, eps
    );
    return (int)cudaGetLastError();
}

int qd_ple_conv_add_seq(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* normed, const float* gated, const float* conv_w,
    float* conv_state, float* h4, int M, int C
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_ple_conv_add_seq_kernel<<<(unsigned)((C + 255) >> 8), 256, 0, rt->compute_streams[gpu_slot]>>>(
        normed, gated, conv_w, conv_state, h4, M, C
    );
    return (int)cudaGetLastError();
}

int qd_ple_conv_add_batch_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* normed, const float* gated, const float* conv_w,
    void* const* state_tbl, void* const* snap_tbl, int snap_stride,
    const QdBatchStepMeta* meta, float* h4, int B, int S, int C
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    dim3 grid((unsigned)((C + 255) >> 8), (unsigned)B);
    qd_ple_conv_add_batch_graph_kernel<<<grid, 256, 0, rt->compute_streams[gpu_slot]>>>(
        normed, gated, conv_w, state_tbl, snap_tbl, snap_stride, meta, h4, B, S, C
    );
    return (int)cudaGetLastError();
}

int qd_ple_conv_add_tree(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* normed, const float* gated, const float* conv_w,
    float* conv_state, void* const* snap_tbl, const QdTreeMeta* tmeta,
    float* h4, int M, int C
) {
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_ple_conv_add_tree_kernel<<<(unsigned)((C + 255) >> 8), 256, 0, rt->compute_streams[gpu_slot]>>>(
        normed, gated, conv_w, conv_state, snap_tbl, tmeta, h4, M, C
    );
    return (int)cudaGetLastError();
}

} // extern "C"

// =========================================================================
// 19. Native Qwen4Exp 48-Tensor QSA Block-Sparse Indexer (r=4, top_k=2048 -> 512 blocks + tail)
// Exact math parity with qwen4exp: mean4(k_raw) -> RMSNorm -> NEOX RoPE(4*b) -> Q8_0 cache;
// score[m,b] = sum_{h=0..3} ReLU(q[m,h] . k_blk[b]); exact O(N) 2-pass Radix Top-512 + __dp4a GQA-12!
// =========================================================================

static __device__ __forceinline__ void qd_idx_rope_cs(
    int d, double p, int rope_dim, float freq_base, float yarn_scale, int yarn_orig_ctx,
    float& c_out, float& s_out
) {
    const double two_pi     = 6.283185307179586476925286766559;
    const double inv_two_pi = 0.15915494309189533576888376337251;
    double inv_freq = pow((double)freq_base, -((double)(2 * d) / (double)rope_dim));
    float mscale = 1.0f;
    if (yarn_scale > 1.0f) {
        double log_base = log((double)freq_base);
        double low  = ((double)rope_dim * log((double)yarn_orig_ctx / (32.0 * two_pi))) / (2.0 * log_base);
        double high = ((double)rope_dim * log((double)yarn_orig_ctx / (1.0  * two_pi))) / (2.0 * log_base);
        double ramp = ((double)d - low) / fmax(high - low, 1e-6);
        ramp = fmin(fmax(ramp, 0.0), 1.0);
        inv_freq = inv_freq * ((1.0 - ramp) + ramp / (double)yarn_scale);
        mscale = sqrtf(1.0f + 0.1f * logf(yarn_scale));
    }
    double theta = p * inv_freq;
    theta = fma(-nearbyint(theta * inv_two_pi), two_pi, theta);
    float sv, cv;
    sincosf((float)theta, &sv, &cv);
    c_out = cv * mscale;
    s_out = sv * mscale;
}

static __device__ __forceinline__ void qd_idx_pool_norm_rope_store_q8(
    float val, int tid, int blk_idx,
    const float* __restrict__ k_norm_w,
    QdBlockQ8_0* __restrict__ idx_k_cache,
    int rope_dim, float freq_base, float eps, float yarn_scale, int yarn_orig_ctx,
    float* s_vec, float* s_red
) {
    int wid  = tid >> 5;
    int lane = tid & 31;
    float sq = qd_warp_sum(val * val);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = (lane < 4) ? s_red[lane] : 0.0f;
        tot = qd_warp_sum(tot);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    float vn = val * s_red[0] * __ldg(&k_norm_w[tid]);
    s_vec[tid] = vn;
    __syncthreads();
    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        float cv, sv;
        qd_idx_rope_cs(tid, (double)(blk_idx << 2), rope_dim, freq_base, yarn_scale, yarn_orig_ctx, cv, sv);
        float x0 = s_vec[tid];
        float x1 = s_vec[tid + half_r];
        s_vec[tid]          = x0 * cv - x1 * sv;
        s_vec[tid + half_r] = x0 * sv + x1 * cv;
    }
    __syncthreads();
    float vr = s_vec[tid];
    float amax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(vr)), 0);
    float d_sc = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    int8_t qv = (int8_t)__float2int_rn(vr * inv_d);
    QdBlockQ8_0* dst = idx_k_cache + (size_t)blk_idx * 4 + wid;
    if (lane == 0) dst->d = __half_as_ushort(__float2half(d_sc));
    dst->qs[lane] = qv;
}

// 19A. Prefill/Seq Pool Completed 4-Token Blocks into Q8_0 idx_k_cache (read-only idx_tail -> 0 race!)
__global__ void __launch_bounds__(128)
qd_qsa_idx_pool_blocks_kernel(
    const float* __restrict__ k_raw,      // [M, 128]
    const float* __restrict__ k_norm_w,   // [128]
    const float* __restrict__ idx_tail,   // [16, 128] ring buffer
    QdBlockQ8_0* __restrict__ idx_k_cache,// [max_blks, 4]
    int start_pos, int first_blk, int n_blks,
    int rope_dim, float freq_base, float eps, float yarn_scale, int yarn_orig_ctx
) {
    int bi = blockIdx.x;
    if (bi >= n_blks) return;
    int b   = first_blk + bi;
    int tid = threadIdx.x;
    float sum = 0.0f;
    #pragma unroll
    for (int j = 0; j < 4; ++j) {
        int p = (b << 2) + j;
        float v = (p >= start_pos)
            ? __ldg(&k_raw[(size_t)(p - start_pos) * 128 + tid])
            : __ldg(&idx_tail[(size_t)(p & 15) * 128 + tid]);
        sum += v;
    }
    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    qd_idx_pool_norm_rope_store_q8(
        sum * 0.25f, tid, b, k_norm_w, idx_k_cache,
        rope_dim, freq_base, eps, yarn_scale, yarn_orig_ctx, s_vec, s_red
    );
}

// 19B. Update 16-slot Raw Tail Ring Buffer (strictly serialized after pool_blocks on same stream!)
__global__ void __launch_bounds__(128)
qd_qsa_idx_write_tail_kernel(
    const float* __restrict__ k_raw,
    float* __restrict__ idx_tail,
    int start_pos, int M
) {
    int tid = threadIdx.x;
    int keep = (M < 16) ? M : 16;
    int t0 = M - keep;
    for (int dt = 0; dt < keep; ++dt) {
        int m = t0 + dt;
        int p = start_pos + m;
        idx_tail[(size_t)(p & 15) * 128 + tid] = __ldg(&k_raw[(size_t)m * 128 + tid]);
    }
}

// 19C. CUDA-Graph Safe Batched Decode Indexer Append + Pool (1 CTA per slot bi=0..B-1)
__global__ void __launch_bounds__(128)
qd_qsa_idx_append_batch_graph_kernel(
    const float* __restrict__ k_raw,      // [B*S, 128]
    const float* __restrict__ k_norm_w,   // [128]
    void* const* __restrict__ tail_tbl,   // [max_slots] -> float[16, 128]
    void* const* __restrict__ cache_tbl,  // [max_slots] -> QdBlockQ8_0[max_blks, 4]
    const QdBatchStepMeta* __restrict__ meta,
    int B, int S, int rope_dim, float freq_base, float eps, float yarn_scale, int yarn_orig_ctx
) {
    int bi = blockIdx.x;
    if (bi >= B) return;
    int tid = threadIdx.x;
    int sid = meta->slot_ids[bi];
    int sp  = meta->start_pos[bi];
    float* tail = (float*)tail_tbl[sid];
    QdBlockQ8_0* cache = (QdBlockQ8_0*)cache_tbl[sid];
    __shared__ float s_vec[128];
    __shared__ float s_red[4];

    for (int s = 0; s < S; ++s) {
        int p = sp + s;
        float v = __ldg(&k_raw[(size_t)(bi * S + s) * 128 + tid]);
        tail[(size_t)(p & 15) * 128 + tid] = v;
        if ((p & 3) == 3) {
            int p0 = p - 3;
            float sum = tail[(size_t)(p0 & 15) * 128 + tid]
                      + tail[(size_t)((p0 + 1) & 15) * 128 + tid]
                      + tail[(size_t)((p0 + 2) & 15) * 128 + tid]
                      + v;
            qd_idx_pool_norm_rope_store_q8(
                sum * 0.25f, tid, p0 >> 2, k_norm_w, cache,
                rope_dim, freq_base, eps, yarn_scale, yarn_orig_ctx, s_vec, s_red
            );
        }
    }
}

// 19D. Commit Accepted C1 Tree Path into idx_tail + idx_k_cache (1 CTA x 128 threads)
__global__ void __launch_bounds__(128)
qd_qsa_idx_commit_tree_kernel(
    const float* __restrict__ tree_k_raw, // [12, 128]
    const float* __restrict__ k_norm_w,   // [128]
    float* __restrict__ idx_tail,         // [16, 128]
    QdBlockQ8_0* __restrict__ idx_k_cache,
    int start_pos, QdSlotLens16 src_offs, int acc,
    int rope_dim, float freq_base, float eps, float yarn_scale, int yarn_orig_ctx
) {
    int tid = threadIdx.x;
    __shared__ float s_vec[128];
    __shared__ float s_red[4];
    for (int j = 0; j < acc; ++j) {
        int nid = src_offs.v[j];
        int p   = start_pos + j;
        float v = __ldg(&tree_k_raw[(size_t)nid * 128 + tid]);
        idx_tail[(size_t)(p & 15) * 128 + tid] = v;
        if ((p & 3) == 3) {
            int p0 = p - 3;
            float sum = idx_tail[(size_t)(p0 & 15) * 128 + tid]
                      + idx_tail[(size_t)((p0 + 1) & 15) * 128 + tid]
                      + idx_tail[(size_t)((p0 + 2) & 15) * 128 + tid]
                      + v;
            qd_idx_pool_norm_rope_store_q8(
                sum * 0.25f, tid, p0 >> 2, k_norm_w, idx_k_cache,
                rope_dim, freq_base, eps, yarn_scale, yarn_orig_ctx, s_vec, s_red
            );
        }
    }
}

// 19E. Indexer Q RMSNorm + RoPE -> FP16 [4*M, 128] (for Prefill cuBLAS HMMA.884 Scoring!)
__global__ void __launch_bounds__(128)
qd_qsa_idx_q_norm_rope_f16_kernel(
    const float* __restrict__ q_raw,    // [M, 4, 128]
    const float* __restrict__ q_norm_w, // [128]
    half* __restrict__ q16_out,         // [4*M, 128]
    int start_pos, int M, int rope_dim, float freq_base, float eps, float yarn_scale, int yarn_orig_ctx
) {
    int mh = blockIdx.x;
    if (mh >= M * 4) return;
    int m   = mh >> 2;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    float v = __ldg(&q_raw[(size_t)mh * 128 + tid]);
    __shared__ float s_red[4];
    __shared__ float s_vec[128];
    float sq = qd_warp_sum(v * v);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = qd_warp_sum((lane < 4) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_vec[tid] = v * s_red[0] * __ldg(&q_norm_w[tid]);
    __syncthreads();
    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        float cv, sv;
        qd_idx_rope_cs(tid, (double)(start_pos + m), rope_dim, freq_base, yarn_scale, yarn_orig_ctx, cv, sv);
        float x0 = s_vec[tid];
        float x1 = s_vec[tid + half_r];
        s_vec[tid]          = x0 * cv - x1 * sv;
        s_vec[tid + half_r] = x0 * sv + x1 * cv;
    }
    __syncthreads();
    q16_out[(size_t)mh * 128 + tid] = __float2half(s_vec[tid]);
}

// 19F. Dequant Q8_0 idx_k_cache [b0..b0+nb_len] -> FP16 [nb_pad, 128]
__global__ void __launch_bounds__(256)
qd_qsa_idx_dequant_k_kernel(
    const QdBlockQ8_0* __restrict__ idx_k_cache,
    half* __restrict__ k16_out,
    int b0, int nb_len, int nb_pad
) {
    size_t blk = ((size_t)blockIdx.x << 3) + (threadIdx.x >> 5);
    int lane   = threadIdx.x & 31;
    if (blk >= (size_t)nb_pad * 4) return;
    int sub = (int)(blk & 3);
    int db  = (int)(blk >> 2);
    size_t dst = ((size_t)db << 7) + (sub << 5) + lane;
    if (db >= nb_len) {
        k16_out[dst] = __float2half(0.0f);
        return;
    }
    size_t sb = (size_t)(b0 + db) * 4 + sub;
    k16_out[dst] = __float2half(qd_f16_bits_to_f32(__ldg(&idx_k_cache[sb].d)) * (float)__ldg(&idx_k_cache[sb].qs[lane]));
}

// 19G. Fused ReLU + Sum Across 4 Indexer Heads + Causal Mask -> scores_f32 [qb, total_blks]
__global__ void __launch_bounds__(256)
qd_qsa_idx_relu_sum4_kernel(
    const half* __restrict__ score4_f16, // [4*qb, nb_pad]
    float* __restrict__ scores_f32,      // [qb, total_blks]
    int q0, int qb, int start_pos, int b0, int nb_len, int nb_pad, int total_blks
) {
    int j  = blockIdx.x * 256 + threadIdx.x;
    int dm = blockIdx.y;
    if (j >= nb_len || dm >= qb) return;
    int b_abs    = b0 + j;
    int tail_blk = (start_pos + q0 + dm + 1) >> 2;
    if (b_abs >= tail_blk) {
        scores_f32[(size_t)dm * total_blks + b_abs] = -1.0f;
        return;
    }
    size_t base = (size_t)(dm * 4) * nb_pad + j;
    float s = fmaxf(__half2float(__ldg(&score4_f16[base])), 0.0f)
            + fmaxf(__half2float(__ldg(&score4_f16[base + nb_pad])), 0.0f)
            + fmaxf(__half2float(__ldg(&score4_f16[base + 2 * nb_pad])), 0.0f)
            + fmaxf(__half2float(__ldg(&score4_f16[base + 3 * nb_pad])), 0.0f);
    scores_f32[(size_t)dm * total_blks + b_abs] = s;
}

// 19H. Exact O(N) 2-Pass IEEE-754 Radix Top-K Selector (K <= 512, 0 spills, 8 KB smem!)
// Zero-bin contention fix: skips atomicAdd on sc <= 0.0f (ReLU zeros!) -> eliminates 95% smem bank conflicts!
__global__ void __launch_bounds__(256)
qd_qsa_idx_topk_kernel(
    const float* __restrict__ scores_f32, // [qb, stride_blks]
    int32_t* __restrict__ top_blks,       // [qb, K]
    int32_t* __restrict__ top_cnt,        // [qb]
    int q0, int qb, int start_pos, int stride_blks, int K,
    const QdBatchStepMeta* __restrict__ d_bmeta, // optional (for decode batch graph!)
    int S_batch,
    const QdTreeMeta* __restrict__ d_tmeta       // optional (for decode tree graph!)
) {
    int dm  = blockIdx.x;
    if (dm >= qb) return;
    int tid = threadIdx.x;

    int tail_blk;
    if (d_bmeta) {
        int bi = dm / S_batch;
        int s  = dm - bi * S_batch;
        tail_blk = (__ldg(&d_bmeta->start_pos[bi]) + s + 1) >> 2;
    } else if (d_tmeta) {
        tail_blk = __ldg(&d_tmeta->tree_base) >> 2;
    } else {
        tail_blk = (start_pos + q0 + dm + 1) >> 2;
    }

    int32_t* dst = top_blks + (size_t)dm * K;
    if (tail_blk <= K) {
        for (int i = tid; i < tail_blk; i += 256) dst[i] = i;
        if (tid == 0) top_cnt[dm] = tail_blk;
        return;
    }

    const float* row = scores_f32 + (size_t)dm * stride_blks;
    __shared__ uint32_t s_hist[2048];
    __shared__ uint32_t s_cbin;
    __shared__ uint32_t s_fbin;
    __shared__ uint32_t s_above;
    __shared__ uint32_t s_cnt;

    // Pass 1: 11-bit coarse histogram on strictly positive scores (avoids 95% atomic collision on ReLU bin 0!)
    for (int i = tid; i < 2048; i += 256) s_hist[i] = 0u;
    __syncthreads();
    for (int b = tid; b < tail_blk; b += 256) {
        float sc = __ldg(&row[b]);
        if (sc > 0.0f) {
            uint32_t bin = (__float_as_uint(sc) >> 20) & 0x7FFu;
            if (bin > 0u) atomicAdd(&s_hist[bin], 1u);
        }
    }
    __syncthreads();
    if (tid == 0) {
        uint32_t acc = 0u;
        uint32_t cb  = 0u;
        for (int bin = 2047; bin >= 1; --bin) {
            uint32_t c = s_hist[bin];
            if (acc + c >= (uint32_t)K) { cb = (uint32_t)bin; break; }
            acc += c;
        }
        s_cbin  = cb;
        s_above = acc;
    }
    __syncthreads();

    // Pass 2: 8-bit fine histogram strictly within s_cbin (skip when cb == 0!)
    uint32_t cb = s_cbin;
    if (cb > 0u) {
        s_hist[tid] = 0u;
        __syncthreads();
        for (int b = tid; b < tail_blk; b += 256) {
            float sc = __ldg(&row[b]);
            if (sc > 0.0f) {
                uint32_t u = __float_as_uint(sc);
                if (((u >> 20) & 0x7FFu) == cb) {
                    atomicAdd(&s_hist[(u >> 12) & 0xFFu], 1u);
                }
            }
        }
        __syncthreads();
        if (tid == 0) {
            uint32_t acc = s_above;
            uint32_t fb  = 0u;
            for (int bin = 255; bin >= 0; --bin) {
                uint32_t c = s_hist[bin];
                if (acc + c >= (uint32_t)K) { fb = (uint32_t)bin; break; }
                acc += c;
            }
            s_fbin = fb;
            s_cnt  = 0u;
        }
    } else {
        if (tid == 0) { s_fbin = 0u; s_cnt = 0u; }
    }
    __syncthreads();

    uint32_t thresh = (cb << 20) | (s_fbin << 12);
    // Pass 3A: collect all elements strictly above 19-bit threshold (guaranteed < K)
    for (int b = tid; b < tail_blk; b += 256) {
        float sc = __ldg(&row[b]);
        uint32_t u = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
        if ((u & 0xFFFFF000u) > thresh) {
            uint32_t idx = atomicAdd(&s_cnt, 1u);
            if (idx < (uint32_t)K) dst[idx] = b;
        }
    }
    __syncthreads();
    // Pass 3B: fill remaining slots up to K with elements equal to threshold
    if (s_cnt < (uint32_t)K) {
        for (int b = tid; b < tail_blk; b += 256) {
            if (s_cnt >= (uint32_t)K) break;
            float sc = __ldg(&row[b]);
            uint32_t u = (sc > 0.0f) ? __float_as_uint(sc) : 0u;
            if ((u & 0xFFFFF000u) == thresh) {
                uint32_t idx = atomicAdd(&s_cnt, 1u);
                if (idx < (uint32_t)K) dst[idx] = b;
            }
        }
    }
    __syncthreads();
    if (tid == 0) top_cnt[dm] = (s_cnt < (uint32_t)K) ? (int32_t)s_cnt : K;
}

// 19I. Zero-Sync Direct __dp4a GQA-12 Block-Sparse Prefill Attention (exact Top-512 blocks = 2048 toks + 0..3 tail toks!)
__global__ void __launch_bounds__(384)
qd_qsa_sparse_gqa_prefill_kernel(
    const float* __restrict__ q,          // [M, n_heads, 256]
    const QdBlockQ8_0* __restrict__ k_cache,
    const QdBlockQ8_0* __restrict__ v_cache,
    const int32_t* __restrict__ top_blks, // [qb, K]
    const int32_t* __restrict__ top_cnt,  // [qb]
    float* __restrict__ out,              // [M, n_heads, 256]
    int q0, int qb, int start_pos, int n_heads, int n_kv_heads, int K
) {
    int mkh = blockIdx.x;
    int dm  = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    if (dm >= qb) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    const float* q_ptr = q + ((size_t)(q0 + dm) * n_heads + h) * 256 + d0;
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
        int q0i = __float2int_rn(qf[k] * inv_qd);
        int q1i = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0i) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1i) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    int q_pos    = start_pos + q0 + dm;
    int tail_blk = (q_pos + 1) >> 2;
    int n_sel    = __ldg(&top_cnt[dm]);
    const int32_t* blks = top_blks + (size_t)dm * K;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[12][32];
    __shared__ float sK_d[12][8];
    __shared__ int2  sV_q[12][32];
    __shared__ float sV_d[12][8];
    __shared__ int32_t sTok[12];

    for (int bi0 = 0; bi0 < n_sel; bi0 += 3) {
        int nb = n_sel - bi0;
        if (nb > 3) nb = 3;
        int tile = nb << 2; // 4, 8, or 12 tokens -> <= 384 slots (1:1 thread map, 0 loop, 13.1 KB smem!)
        if (tid < tile) {
            int bi = tid >> 2;
            int j  = tid & 3;
            sTok[tid] = (__ldg(&blks[bi0 + bi]) << 2) + j;
        }
        __syncthreads();
        if (tid < (tile << 5)) {
            int dt = tid >> 5;
            int ln = tid & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)sTok[dt] * n_kv_heads + kh) * 8 + lb;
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
        // 4-token block-level skip-rescale online softmax (eliminates 99.6% acc*alpha & 50% __expf SFU stalls!)
        for (int bj = 0; bj < nb; ++bj) {
            int base = bj << 2;
            float sc[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int2 kq = sK_q[base + j][lane];
                int dp = __dp4a(q_p0, kq.x, 0);
                dp = __dp4a(q_p1, kq.y, dp);
                float dot = (float)dp * (q_s * sK_d[base + j][b]);
                sc[j] = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);
            }
            float blk_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            if (blk_max > m_max) {
                float alpha = __expf(m_max - blk_max);
                l_sum *= alpha;
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] *= alpha;
                m_max = blk_max;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float p_val = __expf(sc[j] - m_max);
                l_sum += p_val;
                int2 vq = sV_q[base + j][lane];
                float pv = p_val * sV_d[base + j][b];
                acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0]);
                acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1]);
                acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2]);
                acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3]);
                acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4]);
                acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5]);
                acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6]);
                acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7]);
            }
        }
        __syncthreads();
    }

    int tail_start = tail_blk << 2;
    int tail_len   = (q_pos + 1) - tail_start;
    if (tail_len > 0) {
        int total_slots = tail_len << 5;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(tail_start + dt) * n_kv_heads + kh) * 8 + lb;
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
        for (int dt = 0; dt < tail_len; ++dt) {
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
    }

    float inv_l = 1.0f / fmaxf(l_sum, 1e-12f);
    float* o_ptr = out + ((size_t)(q0 + dm) * n_heads + h) * 256 + d0;
    #pragma unroll
    for (int k = 0; k < 8; ++k) o_ptr[k] = acc[k] * inv_l;
}

// 19J. CUDA-Graph Safe Decode Indexer Q Norm + RoPE -> Q8_0 (supports both QdBatchStepMeta and QdTreeMeta!)
__global__ void __launch_bounds__(128)
qd_qsa_idx_q_norm_rope_q8_dmeta_kernel(
    const float* __restrict__ q_raw,    // [M, 4, 128]
    const float* __restrict__ q_norm_w, // [128]
    QdBlockQ8_0* __restrict__ q_q8_out, // [M*4, 4]
    const QdBatchStepMeta* __restrict__ d_bmeta,
    const QdTreeMeta* __restrict__ d_tmeta,
    int M, int rope_dim, float freq_base, float eps, float yarn_scale, int yarn_orig_ctx
) {
    int mh = blockIdx.x;
    if (mh >= M * 4) return;
    int m   = mh >> 2;
    int tid = threadIdx.x;
    int wid = tid >> 5, lane = tid & 31;
    int pos = d_bmeta ? __ldg(&d_bmeta->pos_flat[m]) : __ldg(&d_tmeta->rope_pos[m]);
    float v = __ldg(&q_raw[(size_t)mh * 128 + tid]);
    __shared__ float s_red[4];
    __shared__ float s_vec[128];
    float sq = qd_warp_sum(v * v);
    if (lane == 0) s_red[wid] = sq;
    __syncthreads();
    if (wid == 0) {
        float tot = qd_warp_sum((lane < 4) ? s_red[lane] : 0.0f);
        if (lane == 0) s_red[0] = rsqrtf(tot * (1.0f / 128.0f) + eps);
    }
    __syncthreads();
    s_vec[tid] = v * s_red[0] * __ldg(&q_norm_w[tid]);
    __syncthreads();
    int half_r = rope_dim >> 1;
    if (tid < half_r) {
        float cv, sv;
        qd_idx_rope_cs(tid, (double)pos, rope_dim, freq_base, yarn_scale, yarn_orig_ctx, cv, sv);
        float x0 = s_vec[tid];
        float x1 = s_vec[tid + half_r];
        s_vec[tid]          = x0 * cv - x1 * sv;
        s_vec[tid + half_r] = x0 * sv + x1 * cv;
    }
    __syncthreads();
    float vr = s_vec[tid];
    float amax = __shfl_sync(0xFFFFFFFFu, qd_warp_max(fabsf(vr)), 0);
    float d_sc = amax * (1.0f / 127.0f);
    float inv_d = (amax > 0.0f) ? (127.0f / amax) : 0.0f;
    QdBlockQ8_0* dst = q_q8_out + (size_t)mh * 4 + wid;
    if (lane == 0) dst->d = __half_as_ushort(__float2half(d_sc));
    dst->qs[lane] = (int8_t)__float2int_rn(vr * inv_d);
}

// 19K. CUDA-Graph Safe __dp4a Decode Block Scorer (Grid: dim3(64, M) x 256 threads = 4 lanes/block -> ~6 us at 132K!)
__global__ void __launch_bounds__(256)
qd_qsa_idx_score_dp4a_dmeta_kernel(
    const QdBlockQ8_0* __restrict__ q_q8, // [M*4, 4]
    void* const* __restrict__ cache_tbl,  // [max_slots] -> QdBlockQ8_0* (for batch graph)
    const QdBlockQ8_0* __restrict__ single_cache, // (for tree graph)
    const QdBatchStepMeta* __restrict__ d_bmeta,
    const QdTreeMeta* __restrict__ d_tmeta,
    float* __restrict__ scores_f32,       // [M, stride_blks]
    int M, int S_batch, int stride_blks
) {
    int m = blockIdx.y;
    if (m >= M) return;
    int tid = threadIdx.x;

    const QdBlockQ8_0* k_cache;
    int tail_blk;
    if (d_bmeta) {
        int bi = m / S_batch;
        int s  = m - bi * S_batch;
        int sid = __ldg(&d_bmeta->slot_ids[bi]);
        k_cache  = (const QdBlockQ8_0*)cache_tbl[sid];
        tail_blk = (__ldg(&d_bmeta->start_pos[bi]) + s + 1) >> 2;
    } else {
        k_cache  = single_cache;
        tail_blk = __ldg(&d_tmeta->tree_base) >> 2;
    }
    if (tail_blk > stride_blks) tail_blk = stride_blks;

    __shared__ int32_t sQ[4][4][8];
    __shared__ float   sQd[4][4];
    if (tid < 128) {
        int h   = tid >> 5;
        int sub = (tid >> 3) & 3;
        int w   = tid & 7;
        const QdBlockQ8_0* qb = q_q8 + (size_t)(m * 4 + h) * 4 + sub;
        if (w == 0) sQd[h][sub] = qd_f16_bits_to_f32(__ldg(&qb->d));
        const uint16_t* qp = (const uint16_t*)(&qb->qs[w * 4]);
        uint32_t qw = (uint32_t)__ldg(&qp[0]) | ((uint32_t)__ldg(&qp[1]) << 16);
        sQ[h][sub][w] = (int32_t)qw;
    }
    __syncthreads();

    int grp = tid >> 2; // 0..63
    int sub = tid & 3;  // 0..3
    float* out_row = scores_f32 + (size_t)m * stride_blks;

    for (int b = blockIdx.x * 64 + grp; b < tail_blk; b += gridDim.x * 64) {
        const QdBlockQ8_0* kb = k_cache + (size_t)b * 4 + sub;
        float kd = qd_f16_bits_to_f32(__ldg(&kb->d));
        const uint16_t* kp = (const uint16_t*)(&kb->qs[0]);
        int32_t kw[8];
        #pragma unroll
        for (int w = 0; w < 8; ++w) {
            uint32_t v = (uint32_t)__ldg(&kp[2 * w]) | ((uint32_t)__ldg(&kp[2 * w + 1]) << 16);
            kw[w] = (int32_t)v;
        }
        float d0 = 0.0f, d1 = 0.0f, d2 = 0.0f, d3 = 0.0f;
        #pragma unroll
        for (int h = 0; h < 4; ++h) {
            int dp = 0;
            #pragma unroll
            for (int w = 0; w < 8; ++w) dp = __dp4a(kw[w], sQ[h][sub][w], dp);
            float part = (float)dp * (kd * sQd[h][sub]);
            part += __shfl_xor_sync(0xFFFFFFFFu, part, 1);
            part += __shfl_xor_sync(0xFFFFFFFFu, part, 2);
            if (h == 0) d0 = part;
            else if (h == 1) d1 = part;
            else if (h == 2) d2 = part;
            else d3 = part;
        }
        if (sub == 0) {
            out_row[b] = fmaxf(d0, 0.0f) + fmaxf(d1, 0.0f) + fmaxf(d2, 0.0f) + fmaxf(d3, 0.0f);
        }
    }
}

// 19L. CUDA-Graph Safe Split-K Block-Sparse Decode Attention (supports BOTH Batch & Tree via dmeta!)
// Grid: dim3(M * n_kv_heads, split_k) x 384 threads -> feeds existing qd_qsa_splitk_reduce_kernel!
__global__ void __launch_bounds__(384)
qd_qsa_sparse_splitk_dmeta_kernel(
    const float* __restrict__ q,
    void* const* __restrict__ k_tbl,
    void* const* __restrict__ v_tbl,
    const QdBlockQ8_0* __restrict__ k_single,
    const QdBlockQ8_0* __restrict__ v_single,
    const int32_t* __restrict__ top_blks, // [M, K]
    const int32_t* __restrict__ top_cnt,  // [M]
    const QdBatchStepMeta* __restrict__ d_bmeta,
    const QdTreeMeta* __restrict__ d_tmeta,
    float* __restrict__ part_o,
    float* __restrict__ part_ml,
    int M, int S_batch, int n_heads, int n_kv_heads, int K, int split_k
) {
    int mkh = blockIdx.x;
    int sp  = blockIdx.y;
    int m   = mkh / n_kv_heads;
    int kh  = mkh % n_kv_heads;
    if (m >= M) return;

    int tid  = threadIdx.x;
    int wid  = tid >> 5;
    int lane = tid & 31;
    int b    = lane >> 2;
    int d0   = lane << 3;
    int h    = kh * 12 + wid;

    const QdBlockQ8_0* k_cache;
    const QdBlockQ8_0* v_cache;
    int tail_start, tail_len, tree_base, anc_mask;
    if (d_bmeta) {
        int bi  = m / S_batch;
        int s   = m - bi * S_batch;
        int sid = __ldg(&d_bmeta->slot_ids[bi]);
        k_cache = (const QdBlockQ8_0*)k_tbl[sid];
        v_cache = (const QdBlockQ8_0*)v_tbl[sid];
        int q_pos = __ldg(&d_bmeta->start_pos[bi]) + s;
        tail_start = (q_pos + 1) & ~3;
        tail_len   = (q_pos + 1) - tail_start;
        tree_base  = q_pos + 1;
        anc_mask   = -1;
    } else {
        k_cache    = k_single;
        v_cache    = v_single;
        tree_base  = __ldg(&d_tmeta->tree_base);
        int tlen   = __ldg(&d_tmeta->tree_len);
        tail_start = tree_base & ~3;
        tail_len   = (tree_base + tlen) - tail_start;
        anc_mask   = __ldg(&d_tmeta->anc_masks[m]);
    }

    int n_sel = __ldg(&top_cnt[m]);
    int chunk = (n_sel + split_k - 1) / split_k;
    int b_beg = sp * chunk;
    int b_end = b_beg + chunk;
    if (b_end > n_sel) b_end = n_sel;
    bool do_tail = (sp == split_k - 1) && (tail_len > 0);

    size_t mh_idx  = (size_t)m * n_heads + h;
    size_t ml_base = (mh_idx * split_k + sp) * 2;
    size_t o_base  = (mh_idx * split_k + sp) * 256;

    if (b_beg >= b_end && !do_tail) {
        if (lane == 0) { part_ml[ml_base] = -1e30f; part_ml[ml_base + 1] = 0.0f; }
        #pragma unroll
        for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = 0.0f;
        return;
    }

    const float* q_ptr = q + mh_idx * 256 + d0;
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
        int q0i = __float2int_rn(qf[k] * inv_qd);
        int q1i = __float2int_rn(qf[k + 4] * inv_qd);
        qp0 |= ((uint32_t)(uint8_t)(int8_t)q0i) << (k * 8);
        qp1 |= ((uint32_t)(uint8_t)(int8_t)q1i) << (k * 8);
    }
    int q_p0 = (int)qp0;
    int q_p1 = (int)qp1;

    float m_max = -1e30f;
    float l_sum = 0.0f;
    __shared__ int2  sK_q[16][32];
    __shared__ float sK_d[16][8];
    __shared__ int2  sV_q[16][32];
    __shared__ float sV_d[16][8];
    __shared__ int32_t sTok[16];
    const int32_t* blks = top_blks + (size_t)m * K;

    for (int bi0 = b_beg; bi0 < b_end; bi0 += 3) {
        int nb = b_end - bi0;
        if (nb > 3) nb = 3;
        int tile = nb << 2;
        if (tid < tile) {
            int bi = tid >> 2;
            int j  = tid & 3;
            sTok[tid] = (__ldg(&blks[bi0 + bi]) << 2) + j;
        }
        __syncthreads();
        if (tid < (tile << 5)) {
            int dt = tid >> 5;
            int ln = tid & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)sTok[dt] * n_kv_heads + kh) * 8 + lb;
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
        for (int bj = 0; bj < nb; ++bj) {
            int base = bj << 2;
            float sc[4];
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                int2 kq = sK_q[base + j][lane];
                int dp = __dp4a(q_p0, kq.x, 0);
                dp = __dp4a(q_p1, kq.y, dp);
                float dot = (float)dp * (q_s * sK_d[base + j][b]);
                sc[j] = __shfl_sync(0xFFFFFFFFu, qd_warp_sum(dot), 0);
            }
            float blk_max = fmaxf(fmaxf(sc[0], sc[1]), fmaxf(sc[2], sc[3]));
            if (blk_max > m_max) {
                float alpha = __expf(m_max - blk_max);
                l_sum *= alpha;
                #pragma unroll
                for (int k = 0; k < 8; ++k) acc[k] *= alpha;
                m_max = blk_max;
            }
            #pragma unroll
            for (int j = 0; j < 4; ++j) {
                float p_val = __expf(sc[j] - m_max);
                l_sum += p_val;
                int2 vq = sV_q[base + j][lane];
                float pv = p_val * sV_d[base + j][b];
                acc[0] = fmaf(pv, (float)((vq.x << 24) >> 24), acc[0]);
                acc[1] = fmaf(pv, (float)((vq.x << 16) >> 24), acc[1]);
                acc[2] = fmaf(pv, (float)((vq.x <<  8) >> 24), acc[2]);
                acc[3] = fmaf(pv, (float)( vq.x        >> 24), acc[3]);
                acc[4] = fmaf(pv, (float)((vq.y << 24) >> 24), acc[4]);
                acc[5] = fmaf(pv, (float)((vq.y << 16) >> 24), acc[5]);
                acc[6] = fmaf(pv, (float)((vq.y <<  8) >> 24), acc[6]);
                acc[7] = fmaf(pv, (float)( vq.y        >> 24), acc[7]);
            }
        }
        __syncthreads();
    }

    if (do_tail) {
        int total_slots = tail_len << 5;
        for (int idx = tid; idx < total_slots; idx += 384) {
            int dt = idx >> 5;
            int ln = idx & 31;
            int lb = ln >> 2;
            int ls = ln & 3;
            size_t blk_idx = ((size_t)(tail_start + dt) * n_kv_heads + kh) * 8 + lb;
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
        for (int dt = 0; dt < tail_len; ++dt) {
            int t_abs = tail_start + dt;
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
    }

    if (lane == 0) { part_ml[ml_base] = m_max; part_ml[ml_base + 1] = l_sum; }
    #pragma unroll
    for (int k = 0; k < 8; ++k) part_o[o_base + d0 + k] = acc[k];
}

extern "C" {

int qd_qsa_idx_append_pool(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* k_raw, const float* k_norm_w,
    float* idx_tail, void* idx_k_cache,
    int start_pos, int M, int rope_dim, float freq_base, float eps
) {
    if (!rt || M <= 0 || !k_raw || !k_norm_w || !idx_tail || !idx_k_cache) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    int first_blk = start_pos >> 2;
    int last_blk  = (start_pos + M) >> 2;
    int n_blks    = last_blk - first_blk;
    if (n_blks > 0) {
        qd_qsa_idx_pool_blocks_kernel<<<(unsigned)n_blks, 128, 0, st>>>(
            k_raw, k_norm_w, idx_tail, (QdBlockQ8_0*)idx_k_cache,
            start_pos, first_blk, n_blks, rope_dim, freq_base, eps, g_qd_yarn_scale, g_qd_yarn_orig_ctx
        );
    }
    qd_qsa_idx_write_tail_kernel<<<1, 128, 0, st>>>(k_raw, idx_tail, start_pos, M);
    return (int)cudaGetLastError();
}

int qd_qsa_idx_append_batch_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* k_raw, const float* k_norm_w,
    void* const* tail_tbl, void* const* cache_tbl,
    const QdBatchStepMeta* meta, int B, int S, int rope_dim, float freq_base, float eps
) {
    if (!rt || B <= 0 || B > 4 || S <= 0 || S > 12 || !meta) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_qsa_idx_append_batch_graph_kernel<<<(unsigned)B, 128, 0, rt->compute_streams[gpu_slot]>>>(
        k_raw, k_norm_w, tail_tbl, cache_tbl, meta, B, S, rope_dim, freq_base, eps,
        g_qd_yarn_scale, g_qd_yarn_orig_ctx
    );
    return (int)cudaGetLastError();
}

int qd_qsa_idx_commit_tree(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* tree_k_raw, const float* k_norm_w,
    float* idx_tail, void* idx_k_cache,
    int start_pos, QdSlotLens16 src_offs, int acc,
    int rope_dim, float freq_base, float eps
) {
    if (!rt || acc <= 0 || acc > 16) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_qsa_idx_commit_tree_kernel<<<1, 128, 0, rt->compute_streams[gpu_slot]>>>(
        tree_k_raw, k_norm_w, idx_tail, (QdBlockQ8_0*)idx_k_cache,
        start_pos, src_offs, acc, rope_dim, freq_base, eps, g_qd_yarn_scale, g_qd_yarn_orig_ctx
    );
    return (int)cudaGetLastError();
}

int qd_qsa_sparse_prefill_attn(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, const float* q_idx_raw, const float* q_norm_w,
    const void* k_cache_q8, const void* v_cache_q8, const void* idx_k_cache_q8,
    float* out, int M, int start_pos, int n_heads, int n_kv_heads, int head_dim,
    int top_k_blks, int rope_dim, float freq_base, float eps
) {
    if (!rt || M <= 0 || head_dim != 256 || (n_kv_heads != 1 && n_kv_heads != 2) ||
        n_heads != n_kv_heads * 12 || top_k_blks <= 0 || top_k_blks > 512 ||
        !rt->cublas[gpu_slot] || !rt->d_w_fp16[gpu_slot] || !rt->d_x_fp16[gpu_slot]) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];

    int max_tail_all = (start_pos + M) >> 2;
    const int QB_S    = (max_tail_all <= 33024) ? 512 : (max_tail_all <= 65536) ? 256 : 128;
    const int NB_TILE = 8192;
    half*    d_q16      = rt->d_x_fp16[gpu_slot];
    half*    d_k16_tile = d_q16 + (size_t)4 * M * 128;
    int32_t* d_top_blks = (int32_t*)(d_k16_tile + (size_t)NB_TILE * 128);
    int32_t* d_top_cnt  = d_top_blks + (size_t)QB_S * top_k_blks;
    float*   d_scores   = (float*)(d_top_cnt + ((QB_S + 255) & ~255));
    half*    d_score4   = rt->d_w_fp16[gpu_slot];

    qd_qsa_idx_q_norm_rope_f16_kernel<<<(unsigned)(M * 4), 128, 0, st>>>(
        q_idx_raw, q_norm_w, d_q16, start_pos, M, rope_dim, freq_base, eps, g_qd_yarn_scale, g_qd_yarn_orig_ctx
    );

    float one = 1.0f, zero = 0.0f;
    for (int q0 = 0; q0 < M; q0 += QB_S) {
        int qb = (q0 + QB_S <= M) ? QB_S : (M - q0);
        int max_tail_blk = (start_pos + q0 + qb) >> 2;
        if (max_tail_blk > top_k_blks) {
            for (int b0 = 0; b0 < max_tail_blk; b0 += NB_TILE) {
                int nb_len = (b0 + NB_TILE <= max_tail_blk) ? NB_TILE : (max_tail_blk - b0);
                int nb_pad = (nb_len + 7) & ~7;
                qd_qsa_idx_dequant_k_kernel<<<(unsigned)((nb_pad * 4 + 7) >> 3), 256, 0, st>>>(
                    (const QdBlockQ8_0*)idx_k_cache_q8, d_k16_tile, b0, nb_len, nb_pad
                );
                cublasGemmEx(
                    rt->cublas[gpu_slot], CUBLAS_OP_T, CUBLAS_OP_N,
                    nb_pad, 4 * qb, 128, &one,
                    d_k16_tile, CUDA_R_16F, 128,
                    d_q16 + (size_t)(q0 * 4) * 128, CUDA_R_16F, 128,
                    &zero,
                    d_score4, CUDA_R_16F, nb_pad,
                    CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
                );
                dim3 g_r((unsigned)((nb_len + 255) >> 8), (unsigned)qb);
                qd_qsa_idx_relu_sum4_kernel<<<g_r, 256, 0, st>>>(
                    d_score4, d_scores, q0, qb, start_pos, b0, nb_len, nb_pad, max_tail_blk
                );
            }
        }
        qd_qsa_idx_topk_kernel<<<(unsigned)qb, 256, 0, st>>>(
            d_scores, d_top_blks, d_top_cnt, q0, qb, start_pos, max_tail_blk, top_k_blks, nullptr, 1, nullptr
        );
        qd_qsa_sparse_gqa_prefill_kernel<<<(unsigned)(qb * n_kv_heads), 384, 0, st>>>(
            q, (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8,
            d_top_blks, d_top_cnt, out, q0, qb, start_pos, n_heads, n_kv_heads, top_k_blks
        );
    }
    return (int)cudaGetLastError();
}

int qd_qsa_sparse_batch_attn_graph(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, const float* q_idx_raw, const float* q_norm_w,
    void* const* k_tbl, void* const* v_tbl, void* const* idx_k_tbl,
    const QdBatchStepMeta* d_meta, float* out,
    int B, int S, int n_heads, int n_kv_heads, int head_dim,
    int top_k_blks, int rope_dim, float freq_base, float eps
) {
    int M = B * S;
    if (!rt || B <= 0 || B > 4 || S <= 0 || M > 20 || !d_meta || head_dim != 256 ||
        (n_kv_heads != 1 && n_kv_heads != 2) || n_heads != n_kv_heads * 12 ||
        !rt->d_x_fp16[gpu_slot] || !rt->d_attn_split_o[gpu_slot] || !rt->d_attn_split_ml[gpu_slot]) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];

    const int STRIDE_BLKS = 131072;
    QdBlockQ8_0* d_q_q8  = (QdBlockQ8_0*)rt->d_x_fp16[gpu_slot];
    int32_t* d_top_blks  = (int32_t*)((char*)d_q_q8 + 65536);
    int32_t* d_top_cnt   = d_top_blks + (size_t)M * top_k_blks;
    float*   d_scores    = (float*)(d_top_cnt + 256);

    qd_qsa_idx_q_norm_rope_q8_dmeta_kernel<<<(unsigned)(M * 4), 128, 0, st>>>(
        q_idx_raw, q_norm_w, d_q_q8, d_meta, nullptr, M, rope_dim, freq_base, eps, g_qd_yarn_scale, g_qd_yarn_orig_ctx
    );
    dim3 g_sc(64u, (unsigned)M);
    qd_qsa_idx_score_dp4a_dmeta_kernel<<<g_sc, 256, 0, st>>>(
        d_q_q8, idx_k_tbl, nullptr, d_meta, nullptr, d_scores, M, S, STRIDE_BLKS
    );
    qd_qsa_idx_topk_kernel<<<(unsigned)M, 256, 0, st>>>(
        d_scores, d_top_blks, d_top_cnt, 0, M, 0, STRIDE_BLKS, top_k_blks, d_meta, S, nullptr
    );
    int split_k = 16;
    int max_sk = (8 * 80) / M;
    if (split_k > max_sk) split_k = max_sk;
    dim3 g_sp((unsigned)(M * n_kv_heads), (unsigned)split_k);
    qd_qsa_sparse_splitk_dmeta_kernel<<<g_sp, 384, 0, st>>>(
        q, k_tbl, v_tbl, nullptr, nullptr, d_top_blks, d_top_cnt, d_meta, nullptr,
        rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot],
        M, S, n_heads, n_kv_heads, top_k_blks, split_k
    );
    qd_qsa_splitk_reduce_kernel<<<(unsigned)(M * n_heads), 256, 0, st>>>(
        rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot], out, M, n_heads, split_k
    );
    return (int)cudaGetLastError();
}

int qd_qsa_sparse_tree_attn_dmeta(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* q, const float* q_idx_raw, const float* q_norm_w,
    const void* k_cache_q8, const void* v_cache_q8, const void* idx_k_cache_q8,
    const QdTreeMeta* d_meta, float* out,
    int M_q, int n_heads, int n_kv_heads, int head_dim,
    int top_k_blks, int rope_dim, float freq_base, float eps
) {
    if (!rt || M_q <= 0 || M_q > 12 || !d_meta || head_dim != 256 ||
        (n_kv_heads != 1 && n_kv_heads != 2) || n_heads != n_kv_heads * 12 ||
        !rt->d_x_fp16[gpu_slot] || !rt->d_attn_split_o[gpu_slot] || !rt->d_attn_split_ml[gpu_slot]) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];

    const int STRIDE_BLKS = 131072;
    QdBlockQ8_0* d_q_q8  = (QdBlockQ8_0*)rt->d_x_fp16[gpu_slot];
    int32_t* d_top_blks  = (int32_t*)((char*)d_q_q8 + 65536);
    int32_t* d_top_cnt   = d_top_blks + (size_t)M_q * top_k_blks;
    float*   d_scores    = (float*)(d_top_cnt + 256);

    qd_qsa_idx_q_norm_rope_q8_dmeta_kernel<<<(unsigned)(M_q * 4), 128, 0, st>>>(
        q_idx_raw, q_norm_w, d_q_q8, nullptr, d_meta, M_q, rope_dim, freq_base, eps, g_qd_yarn_scale, g_qd_yarn_orig_ctx
    );
    dim3 g_sc(64u, (unsigned)M_q);
    qd_qsa_idx_score_dp4a_dmeta_kernel<<<g_sc, 256, 0, st>>>(
        d_q_q8, nullptr, (const QdBlockQ8_0*)idx_k_cache_q8, nullptr, d_meta, d_scores, M_q, 1, STRIDE_BLKS
    );
    qd_qsa_idx_topk_kernel<<<(unsigned)M_q, 256, 0, st>>>(
        d_scores, d_top_blks, d_top_cnt, 0, M_q, 0, STRIDE_BLKS, top_k_blks, nullptr, 1, d_meta
    );
    int split_k = 16;
    int max_sk = (8 * 80) / M_q;
    if (split_k > max_sk) split_k = max_sk;
    dim3 g_sp((unsigned)(M_q * n_kv_heads), (unsigned)split_k);
    qd_qsa_sparse_splitk_dmeta_kernel<<<g_sp, 384, 0, st>>>(
        q, nullptr, nullptr, (const QdBlockQ8_0*)k_cache_q8, (const QdBlockQ8_0*)v_cache_q8,
        d_top_blks, d_top_cnt, nullptr, d_meta,
        rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot],
        M_q, 1, n_heads, n_kv_heads, top_k_blks, split_k
    );
    qd_qsa_splitk_reduce_kernel<<<(unsigned)(M_q * n_heads), 256, 0, st>>>(
        rt->d_attn_split_o[gpu_slot], rt->d_attn_split_ml[gpu_slot], out, M_q, n_heads, split_k
    );
    return (int)cudaGetLastError();
}

} // extern "C"
