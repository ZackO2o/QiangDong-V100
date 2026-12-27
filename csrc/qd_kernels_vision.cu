// QiangDong v1.0.0 — Native Volta (sm_70) 0-Spill Qwen3-VL Vision Encoder (ViT + 2D M-RoPE + HMMA.884 Attention)
// Supports `mmproj-Qwen3.8-Flash-Next-BF16.gguf` (27L ViT, dim=1152, 16 heads x 72, ffn=4304, qwen3vl_merger -> 2560)
// 100% Clean-Room Original Code, ZERO extra attention-score VRAM (reuses d_w_fp16 / d_x_fp16!).

#include "qd_common.cuh"
#include <math.h>

// Exact LayerNorm: y[n, d] = (x[n, d] - mean) * rsqrt(var + eps) * w[d] + b[d]
__global__ void __launch_bounds__(256)
qd_vit_layernorm_f32_kernel(
    const float* __restrict__ x,
    const float* __restrict__ w,
    const float* __restrict__ b,
    float* __restrict__ y,
    int D, float eps
) {
    int row = blockIdx.x;
    const float* xr = x + (size_t)row * D;
    float* yr = y + (size_t)row * D;

    float lsum = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) lsum += xr[i];
    lsum = qd_warp_sum(lsum);
    __shared__ float smem[8];
    int wid = threadIdx.x >> 5, lane = threadIdx.x & 31;
    if (lane == 0) smem[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = qd_warp_sum(v);
        if (lane == 0) smem[0] = v / (float)D;
    }
    __syncthreads();
    float mean = smem[0];

    float lvar = 0.0f;
    for (int i = threadIdx.x; i < D; i += 256) {
        float diff = xr[i] - mean;
        lvar = fmaf(diff, diff, lvar);
    }
    lvar = qd_warp_sum(lvar);
    if (lane == 0) smem[wid] = lvar;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = qd_warp_sum(v);
        if (lane == 0) smem[0] = rsqrtf(v / (float)D + eps);
    }
    __syncthreads();
    float inv_std = smem[0];

    for (int i = threadIdx.x; i < D; i += 256) {
        float norm = (xr[i] - mean) * inv_std;
        float wv = w ? __ldg(&w[i]) : 1.0f;
        float bv = b ? __ldg(&b[i]) : 0.0f;
        yr[i] = fmaf(norm, wv, bv);
    }
}

__global__ void __launch_bounds__(256)
qd_vit_add_bias_f32_kernel(float* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx < total) {
        y[idx] += __ldg(&bias[idx % N]);
    }
}

__global__ void __launch_bounds__(256)
qd_vit_add_residual_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] += src[idx];
}

// Exact PyTorch tanh-GELU used by Qwen3-VL ViT & Merger
__global__ void __launch_bounds__(256)
qd_vit_gelu_f32_kernel(float* __restrict__ x, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        float v = x[idx];
        float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        x[idx] = 0.5f * v * (1.0f + tanhf(c));
    }
}

__global__ void __launch_bounds__(256)
qd_vit_bf16_to_fp16_kernel(const uint16_t* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        dst[idx] = __float2half(qd_bf16_to_f32(__ldg(&src[idx])));
    }
}

__global__ void __launch_bounds__(256)
qd_vit_f32_to_fp16_kernel(const float* __restrict__ src, half* __restrict__ dst, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) dst[idx] = __float2half(src[idx]);
}

// Fused QKV split [N, 3*D] -> FP16 Q/K/V [n_heads, N, head_dim] + Exact Qwen3-VL 2D Vision RoPE!
// head_dim = 72, half_d = 36: d in [0..17] rotates by y * 10000^(-2*d/36), d in [18..35] rotates by x * 10000^(-2*(d-18)/36)!
__global__ void __launch_bounds__(256)
qd_vit_qkv_rope_split_kernel(
    const float* __restrict__ qkv,  // [N, 3 * D]
    const int32_t* __restrict__ pos_yx, // [N, 2] -> (y, x)
    half* __restrict__ q_out,       // [n_heads, N, head_dim]
    half* __restrict__ k_out,       // [n_heads, N, head_dim]
    half* __restrict__ v_out,       // [n_heads, N, head_dim]
    int N, int n_heads, int head_dim
) {
    int D = n_heads * head_dim;
    int half_d = head_dim >> 1; // 36
    int sec = half_d >> 1;      // 18
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total_pairs = (size_t)N * n_heads * half_d;
    if (idx >= total_pairs) return;

    int d = (int)(idx % half_d);
    size_t rem = idx / half_d;
    int h = (int)(rem % n_heads);
    int p = (int)(rem / n_heads);

    float coord = (d < sec) ? (float)__ldg(&pos_yx[p * 2]) : (float)__ldg(&pos_yx[p * 2 + 1]);
    int freq_i  = (d < sec) ? d : (d - sec);
    float inv_freq = __powf(10000.0f, -((float)(2 * freq_i) / (float)half_d));
    float s_val, c_val;
    __sincosf(coord * inv_freq, &s_val, &c_val);

    const float* row = qkv + (size_t)p * (3 * D);
    const float* q_src = row + h * head_dim;
    const float* k_src = row + D + h * head_dim;
    const float* v_src = row + 2 * D + h * head_dim;

    size_t dst_base = ((size_t)h * N + p) * head_dim;

    float q0 = q_src[d], q1 = q_src[d + half_d];
    q_out[dst_base + d]          = __float2half(q0 * c_val - q1 * s_val);
    q_out[dst_base + d + half_d] = __float2half(q0 * s_val + q1 * c_val);

    float k0 = k_src[d], k1 = k_src[d + half_d];
    k_out[dst_base + d]          = __float2half(k0 * c_val - k1 * s_val);
    k_out[dst_base + d + half_d] = __float2half(k0 * s_val + k1 * c_val);

    v_out[dst_base + d]          = __float2half(v_src[d]);
    v_out[dst_base + d + half_d] = __float2half(v_src[d + half_d]);
}

// Fused Bias + PyTorch tanh-GELU (Qwen3-VL) and Exact erf-GELU (Hy4.1-flash SigLIP2 & Projector)
__global__ void __launch_bounds__(256)
qd_vit_add_bias_gelu_f32_kernel(float* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx < total) {
        float v = y[idx] + (bias ? __ldg(&bias[idx % N]) : 0.0f);
        float c = 0.7978845608028654f * (v + 0.044715f * v * v * v);
        y[idx] = 0.5f * v * (1.0f + tanhf(c));
    }
}

__global__ void __launch_bounds__(256)
qd_vit_add_bias_gelu_erf_f32_kernel(float* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx < total) {
        float v = y[idx] + (bias ? __ldg(&bias[idx % N]) : 0.0f);
        y[idx] = 0.5f * v * (1.0f + erff(v * 0.7071067811865475f));
    }
}

// Fused Bias + Residual Add: dst[i] += y[i] + bias[i % N] (eliminates 54 full-tensor HBM2 passes per image!)
__global__ void __launch_bounds__(256)
qd_vit_add_bias_residual_f32_kernel(float* __restrict__ dst, const float* __restrict__ y, const float* __restrict__ bias, int M, int N) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)M * N;
    if (idx < total) {
        dst[idx] += y[idx] + (bias ? __ldg(&bias[idx % N]) : 0.0f);
    }
}

// In-Place Register-Resident FP16 Bidirectional Softmax [n_rows, N]:
// Single HBM2 read (<= 10 floats/thread in registers for N <= 2560!) + in-place FP16 writeback -> 2.5x less HBM2!
__global__ void __launch_bounds__(256)
qd_vit_softmax_fp16_inplace_kernel(half* __restrict__ sp_inout, int N) {
    int row = blockIdx.x;
    half* sr = sp_inout + (size_t)row * N;
    int tid = threadIdx.x;

    // Fast register-resident path for all N <= 2560 (covers up to full 768x768 = 2304 patches!)
    if (N <= 2560) {
        float r[10];
        float lmax = -1e30f;
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            int t = tid + (k << 8);
            if (t < N) {
                float v = __half2float(sr[t]);
                r[k] = v;
                lmax = fmaxf(lmax, v);
            } else {
                r[k] = -1e30f;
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
        float gmax = smem[0];

        float lsum = 0.0f;
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            int t = tid + (k << 8);
            if (t < N) {
                float e = __expf(r[k] - gmax);
                r[k] = e;
                lsum += e;
            }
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
        float inv_s = smem[0];
        #pragma unroll
        for (int k = 0; k < 10; ++k) {
            int t = tid + (k << 8);
            if (t < N) sr[t] = __float2half(r[k] * inv_s);
        }
        return;
    }

    float lmax = -1e30f;
    for (int t = tid; t < N; t += 256) lmax = fmaxf(lmax, __half2float(sr[t]));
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
    float gmax = smem[0];

    float lsum = 0.0f;
    for (int t = tid; t < N; t += 256) lsum += __expf(__half2float(sr[t]) - gmax);
    lsum = qd_warp_sum(lsum);
    if (lane == 0) smem[wid] = lsum;
    __syncthreads();
    if (wid == 0) {
        float v = (lane < 8) ? smem[lane] : 0.0f;
        v = qd_warp_sum(v);
        if (lane == 0) smem[0] = 1.0f / fmaxf(v, 1e-12f);
    }
    __syncthreads();
    float inv_s = smem[0];
    for (int t = tid; t < N; t += 256) {
        sr[t] = __float2half(__expf(__half2float(sr[t]) - gmax) * inv_s);
    }
}

// Unpack [h_cnt, N, head_dim] -> [N, n_heads * head_dim] starting at head h0
__global__ void __launch_bounds__(256)
qd_vit_unpack_heads_f32_kernel(
    const float* __restrict__ src, // [h_cnt, N, head_dim]
    float* __restrict__ dst,       // [N, n_heads * head_dim]
    int h0, int h_cnt, int N, int n_heads, int head_dim
) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t total = (size_t)h_cnt * N * head_dim;
    if (idx >= total) return;
    int d = (int)(idx % head_dim);
    size_t rem = idx / head_dim;
    int p = (int)(rem % N);
    int lh = (int)(rem / N);
    int h = h0 + lh;
    dst[((size_t)p * n_heads + h) * head_dim + d] = src[idx];
}

extern "C" {

int qd_vit_bf16_to_fp16(QdRuntimeHandle* rt, int gpu_slot, const void* src_bf16, void* dst_fp16, size_t n) {
    if (!rt || n == 0) return 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_vit_bf16_to_fp16_kernel<<<(unsigned)((n + 255) >> 8), 256, 0, rt->compute_streams[gpu_slot]>>>(
        (const uint16_t*)src_bf16, (half*)dst_fp16, n
    );
    return (int)cudaGetLastError();
}

int qd_vit_layernorm_f32(QdRuntimeHandle* rt, int gpu_slot, const float* x, const float* w, const float* b, float* y, int M, int D, float eps) {
    if (!rt || M <= 0 || D <= 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_vit_layernorm_f32_kernel<<<M, 256, 0, rt->compute_streams[gpu_slot]>>>(x, w, b, y, D, eps);
    return (int)cudaGetLastError();
}

int qd_vit_gelu_f32(QdRuntimeHandle* rt, int gpu_slot, float* x, size_t n) {
    if (!rt || n == 0) return 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_vit_gelu_f32_kernel<<<(unsigned)((n + 255) >> 8), 256, 0, rt->compute_streams[gpu_slot]>>>(x, n);
    return (int)cudaGetLastError();
}

int qd_vit_add_residual_f32(QdRuntimeHandle* rt, int gpu_slot, float* dst, const float* src, size_t n) {
    if (!rt || n == 0) return 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_vit_add_residual_f32_kernel<<<(unsigned)((n + 255) >> 8), 256, 0, rt->compute_streams[gpu_slot]>>>(dst, src, n);
    return (int)cudaGetLastError();
}

// 100 TFLOPS Volta HMMA.884 Linear + Bias: Y[M, N] = X[M, K] @ W_fp16[N, K]^T + bias[N]
int qd_vit_linear_fp16_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_fp16, const float* bias_f32,
    const float* x_f32, float* y_f32,
    int M, int N, int K
) {
    if (!rt || M <= 0 || N <= 0 || K <= 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    size_t x_elems = (size_t)M * K;
    if (x_elems > rt->x_fp16_elems || !rt->cublas[gpu_slot]) return -2;

    half* x16 = rt->d_x_fp16[gpu_slot];
    qd_vit_f32_to_fp16_kernel<<<(unsigned)((x_elems + 255) >> 8), 256, 0, st>>>(x_f32, x16, x_elems);

    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t cst = cublasGemmEx(
        rt->cublas[gpu_slot],
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        (const half*)w_fp16, CUDA_R_16F, K,
        x16,                 CUDA_R_16F, K,
        &beta,
        y_f32,               CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return -(int)cst;
    if (bias_f32) {
        size_t y_elems = (size_t)M * N;
        qd_vit_add_bias_f32_kernel<<<(unsigned)((y_elems + 255) >> 8), 256, 0, st>>>(y_f32, bias_f32, M, N);
    }
    return (int)cudaGetLastError();
}

// Fused Linear + Bias + GELU (or Residual Add into `res_dst`): eliminates 82 HBM2 passes/image!
int qd_vit_linear_fused_fp16_f32(
    QdRuntimeHandle* rt, int gpu_slot,
    const void* w_fp16, const float* bias_f32,
    const float* x_f32, float* y_f32, float* res_dst_f32, int apply_gelu,
    int M, int N, int K
) {
    if (!rt || M <= 0 || N <= 0 || K <= 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];
    size_t x_elems = (size_t)M * K;
    if (x_elems > rt->x_fp16_elems || !rt->cublas[gpu_slot]) return -2;

    half* x16 = rt->d_x_fp16[gpu_slot];
    qd_vit_f32_to_fp16_kernel<<<(unsigned)((x_elems + 255) >> 8), 256, 0, st>>>(x_f32, x16, x_elems);

    float alpha = 1.0f, beta = 0.0f;
    cublasStatus_t cst = cublasGemmEx(
        rt->cublas[gpu_slot],
        CUBLAS_OP_T, CUBLAS_OP_N,
        N, M, K,
        &alpha,
        (const half*)w_fp16, CUDA_R_16F, K,
        x16,                 CUDA_R_16F, K,
        &beta,
        y_f32,               CUDA_R_32F, N,
        CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
    );
    if (cst != CUBLAS_STATUS_SUCCESS) return -(int)cst;
    size_t y_elems = (size_t)M * N;
    unsigned grid = (unsigned)((y_elems + 255) >> 8);
    if (res_dst_f32) {
        qd_vit_add_bias_residual_f32_kernel<<<grid, 256, 0, st>>>(res_dst_f32, y_f32, bias_f32, M, N);
    } else if (apply_gelu == 2) {
        qd_vit_add_bias_gelu_erf_f32_kernel<<<grid, 256, 0, st>>>(y_f32, bias_f32, M, N);
    } else if (apply_gelu == 1) {
        qd_vit_add_bias_gelu_f32_kernel<<<grid, 256, 0, st>>>(y_f32, bias_f32, M, N);
    } else if (bias_f32) {
        qd_vit_add_bias_f32_kernel<<<grid, 256, 0, st>>>(y_f32, bias_f32, M, N);
    }
    return (int)cudaGetLastError();
}

// 100 TFLOPS Volta HMMA.884 Bidirectional Multi-Head ViT Attention + 2D Vision RoPE!
// v9.0 In-Place FP16 S->P inside d_w_fp16 (64 MiB): batches ALL 16 heads in 1 GEMM (N<=1024) or 2 GEMMs (768x768)!
int qd_vit_mha_2d_rope(
    QdRuntimeHandle* rt, int gpu_slot,
    const float* qkv_f32,   // [N, 3 * D]
    const int32_t* pos_yx,  // [N, 2]
    void* qkv_fp16_buf,     // [3 * n_heads * N * head_dim] FP16 scratch (~16 MiB)
    float* out_f32,         // [N, D]
    int N, int n_heads, int head_dim
) {
    if (!rt || N <= 0 || n_heads <= 0 || head_dim <= 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t st = rt->compute_streams[gpu_slot];

    size_t one_qkv = (size_t)n_heads * N * head_dim;
    half* d_Q16 = (half*)qkv_fp16_buf;
    half* d_K16 = d_Q16 + one_qkv;
    half* d_V16 = d_K16 + one_qkv;

    size_t total_pairs = (size_t)N * n_heads * (head_dim >> 1);
    qd_vit_qkv_rope_split_kernel<<<(unsigned)((total_pairs + 255) >> 8), 256, 0, st>>>(
        qkv_f32, pos_yx, d_Q16, d_K16, d_V16, N, n_heads, head_dim
    );

    // Choose head batch size so in-place SP16 [hc, N, N] <= 64 MiB (d_w_fp16) and O32 [hc, N, hd] <= 84 MiB (d_x_fp16)
    size_t nn = (size_t)N * N;
    int max_hc_sp = (int)(rt->w_fp16_elems / nn);
    int max_hc_o  = (int)(rt->x_fp16_elems / ((size_t)N * head_dim * 2ULL));
    int hc_step = (max_hc_sp < max_hc_o) ? max_hc_sp : max_hc_o;
    if (hc_step > n_heads) hc_step = n_heads;
    if (hc_step < 1) return -3;

    half*  d_SP16 = rt->d_w_fp16[gpu_slot];
    float* d_O32  = (float*)rt->d_x_fp16[gpu_slot];

    float scale = 1.0f / sqrtf((float)head_dim);
    float one = 1.0f, zero = 0.0f;

    for (int h0 = 0; h0 < n_heads; h0 += hc_step) {
        int hc = (h0 + hc_step <= n_heads) ? hc_step : (n_heads - h0);
        size_t head_off = (size_t)h0 * N * head_dim;

        // S[hc, N, N] = scale * Q[hc, N, hd] @ K[hc, N, hd]^T (FP32 Tensor Core accum -> FP16 in-place!)
        cublasStatus_t cst = cublasGemmStridedBatchedEx(
            rt->cublas[gpu_slot],
            CUBLAS_OP_T, CUBLAS_OP_N,
            N, N, head_dim,
            &scale,
            d_K16 + head_off, CUDA_R_16F, head_dim, (long long)N * head_dim,
            d_Q16 + head_off, CUDA_R_16F, head_dim, (long long)N * head_dim,
            &zero,
            d_SP16, CUDA_R_16F, N, (long long)N * N,
            hc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (cst != CUBLAS_STATUS_SUCCESS) return -(int)cst;

        qd_vit_softmax_fp16_inplace_kernel<<<hc * N, 256, 0, st>>>(d_SP16, N);

        // O[hc, N, hd] = P[hc, N, N] @ V[hc, N, hd]
        cst = cublasGemmStridedBatchedEx(
            rt->cublas[gpu_slot],
            CUBLAS_OP_N, CUBLAS_OP_N,
            head_dim, N, N,
            &one,
            d_V16 + head_off, CUDA_R_16F, head_dim, (long long)N * head_dim,
            d_SP16,           CUDA_R_16F, N,        (long long)N * N,
            &zero,
            d_O32,            CUDA_R_32F, head_dim, (long long)N * head_dim,
            hc, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        if (cst != CUBLAS_STATUS_SUCCESS) return -(int)cst;

        size_t out_n = (size_t)hc * N * head_dim;
        qd_vit_unpack_heads_f32_kernel<<<(unsigned)((out_n + 255) >> 8), 256, 0, st>>>(
            d_O32, out_f32, h0, hc, N, n_heads, head_dim
        );
    }
    return (int)cudaGetLastError();
}

} // extern "C"
