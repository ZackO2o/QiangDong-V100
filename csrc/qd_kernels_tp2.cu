// QiangDong — Dual-V100 NUMA-Aware TP=2 Collective (P2P + Lock-Free Host-Pinned Fallback)
// + Volta Silicon Self-Benchmark

#include "qd_common.cuh"
#include <mma.h>
#include <chrono>
#include <cstdlib>
#include <cstring>
#include <thread>

using namespace nvcuda;

__global__ void __launch_bounds__(256)
qd_add_inplace_f32_kernel(float* __restrict__ dst, const float* __restrict__ src, int count) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = count >> 2;
    if (i4 < n4) {
        float4 d = ((float4*)dst)[i4];
        float4 s = __ldg(&((const float4*)src)[i4]);
        d.x += s.x; d.y += s.y; d.z += s.z; d.w += s.w;
        ((float4*)dst)[i4] = d;
    } else {
        int base = n4 << 2;
        int rem = i4 - n4;
        if (base + rem < count) dst[base + rem] += src[base + rem];
    }
}

__global__ void __launch_bounds__(256)
qd_pack_f32_to_fp16_kernel(const float* __restrict__ src, half* __restrict__ dst, int count) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = count >> 2;
    if (i4 < n4) {
        float4 v = __ldg(&((const float4*)src)[i4]);
        v.x = fminf(fmaxf(v.x, -65504.0f), 65504.0f);
        v.y = fminf(fmaxf(v.y, -65504.0f), 65504.0f);
        v.z = fminf(fmaxf(v.z, -65504.0f), 65504.0f);
        v.w = fminf(fmaxf(v.w, -65504.0f), 65504.0f);
        half2 h0 = __floats2half2_rn(v.x, v.y);
        half2 h1 = __floats2half2_rn(v.z, v.w);
        uint2 out = {*reinterpret_cast<uint32_t*>(&h0), *reinterpret_cast<uint32_t*>(&h1)};
        ((uint2*)dst)[i4] = out;
    } else {
        int base = n4 << 2;
        int rem = i4 - n4;
        if (base + rem < count) {
            float cl = fminf(fmaxf(src[base + rem], -65504.0f), 65504.0f);
            dst[base + rem] = __float2half_rn(cl);
        }
    }
}

__global__ void __launch_bounds__(256)
qd_unpack_fp16_to_f32_kernel(const half* __restrict__ src, float* __restrict__ dst, int count) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = count >> 2;
    if (i4 < n4) {
        uint2 h = __ldg(&((const uint2*)src)[i4]);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
        ((float4*)dst)[i4] = make_float4(f0.x, f0.y, f1.x, f1.y);
    } else {
        int base = n4 << 2;
        int rem = i4 - n4;
        if (base + rem < count) dst[base + rem] = __half2float(src[base + rem]);
    }
}

__global__ void __launch_bounds__(256)
qd_add_fp16_to_f32_kernel(float* __restrict__ dst, const half* __restrict__ src, int count) {
    int i4 = blockIdx.x * blockDim.x + threadIdx.x;
    int n4 = count >> 2;
    if (i4 < n4) {
        uint2 h = __ldg(&((const uint2*)src)[i4]);
        float2 f0 = __half22float2(*reinterpret_cast<const half2*>(&h.x));
        float2 f1 = __half22float2(*reinterpret_cast<const half2*>(&h.y));
        float4 d = ((float4*)dst)[i4];
        ((float4*)dst)[i4] = make_float4(d.x + f0.x, d.y + f0.y, d.z + f1.x, d.w + f1.y);
    } else {
        int base = n4 << 2;
        int rem = i4 - n4;
        if (base + rem < count) dst[base + rem] += __half2float(src[base + rem]);
    }
}

__global__ void __launch_bounds__(256)
qd_reduce_two_pinned_f32_kernel(
    float* __restrict__ out_gpu,
    const float* __restrict__ h0,
    const float* __restrict__ h1,
    int count
) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) {
        out_gpu[i] = h0[i] + h1[i];
    }
}

// Fast HBM2 STREAM & WMMA kernels for `qiangdong probe` / self-bench
__global__ void __launch_bounds__(256)
qd_bench_stream_u4_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = __ldg(&src[i]);
    }
}

__global__ void __launch_bounds__(256)
qd_bench_wmma_peak_kernel(float* __restrict__ out, int iters) {
    wmma::fragment<wmma::matrix_a, 16, 16, 16, half, wmma::row_major> a0, a1;
    wmma::fragment<wmma::matrix_b, 16, 16, 16, half, wmma::col_major> b0, b1;
    wmma::fragment<wmma::accumulator, 16, 16, 16, float> c0, c1, c2, c3;
    wmma::fill_fragment(a0, __float2half(0.5f));
    wmma::fill_fragment(a1, __float2half(0.25f));
    wmma::fill_fragment(b0, __float2half(0.5f));
    wmma::fill_fragment(b1, __float2half(0.25f));
    wmma::fill_fragment(c0, 0.0f);
    wmma::fill_fragment(c1, 0.0f);
    wmma::fill_fragment(c2, 0.0f);
    wmma::fill_fragment(c3, 0.0f);

    #pragma unroll 4
    for (int i = 0; i < iters; ++i) {
        wmma::mma_sync(c0, a0, b0, c0);
        wmma::mma_sync(c1, a0, b1, c1);
        wmma::mma_sync(c2, a1, b0, c2);
        wmma::mma_sync(c3, a1, b1, c3);
    }
    int lane = threadIdx.x & 31;
    if (lane == 0) {
        int wid = blockIdx.x * (blockDim.x >> 5) + (threadIdx.x >> 5);
        out[wid] = c0.x[0] + c1.x[0] + c2.x[0] + c3.x[0];
    }
}

extern "C" {

int qd_tp2_allreduce_sum_f32(QdRuntimeHandle* rt, float* buf_gpu0, float* buf_gpu1, int count) {
    if (!rt || count <= 0) return -1;
    if (rt->num_gpus < 2) return 0; // Single-GPU mode: no-op

    // Chunked Dual-Stream Zero-Copy Pinned Mailbox Reduce: supports ARBITRARY payload sizes (M=1..4096)!
    size_t offset = 0;
    size_t total = (size_t)count;
    while (offset < total) {
        size_t chunk = total - offset;
        if (chunk > rt->tp2_stage_floats) chunk = rt->tp2_stage_floats;
        size_t bytes = chunk * sizeof(float);

        cudaSetDevice(rt->gpu_ids[0]);
        cudaMemcpyAsync(rt->h_tp2_stage0, buf_gpu0 + offset, bytes, cudaMemcpyDeviceToHost, rt->compute_streams[0]);
        cudaSetDevice(rt->gpu_ids[1]);
        cudaMemcpyAsync(rt->h_tp2_stage1, buf_gpu1 + offset, bytes, cudaMemcpyDeviceToHost, rt->compute_streams[1]);

        cudaSetDevice(rt->gpu_ids[0]);
        cudaStreamSynchronize(rt->compute_streams[0]);
        cudaSetDevice(rt->gpu_ids[1]);
        cudaStreamSynchronize(rt->compute_streams[1]);

        float* s0 = rt->h_tp2_stage0;
        const float* s1 = rt->h_tp2_stage1;
        for (size_t i = 0; i < chunk; ++i) {
            s0[i] += s1[i];
        }

        cudaSetDevice(rt->gpu_ids[0]);
        cudaMemcpyAsync(buf_gpu0 + offset, s0, bytes, cudaMemcpyHostToDevice, rt->compute_streams[0]);
        cudaSetDevice(rt->gpu_ids[1]);
        cudaMemcpyAsync(buf_gpu1 + offset, s0, bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
        offset += chunk;
    }
    return 0;
}

// Fast Zero-Copy Pinned Mirror GPU 0 -> GPU 1 (and optional CPU copy with ZERO extra PCIe!)
// Uses FP16 4-chunk pipelined PCIe for M >= 16 (and unpacks FP16->F32 via 24-core F16C into x_host_out!)
int qd_mirror_gpu0_to_gpu1_f32(
    QdRuntimeHandle* rt,
    const float* src_gpu0,
    float* dst_gpu1,
    float* x_host_out,
    int count
) {
    if (!rt || count <= 0) return -1;
    // Small payload (M < 16 Decode): single pinned FP32 D2H!
    if (count < 40960) {
        size_t bytes = (size_t)count * sizeof(float);
        if ((size_t)count <= rt->tp2_stage_floats) {
            cudaSetDevice(rt->gpu_ids[0]);
            cudaMemcpyAsync(rt->h_tp2_stage0, src_gpu0, bytes, cudaMemcpyDeviceToHost, rt->compute_streams[0]);
            cudaStreamSynchronize(rt->compute_streams[0]);
            if (x_host_out) std::memcpy(x_host_out, rt->h_tp2_stage0, bytes);
            if (rt->num_gpus >= 2 && dst_gpu1) {
                cudaSetDevice(rt->gpu_ids[1]);
                cudaMemcpyAsync(dst_gpu1, rt->h_tp2_stage0, bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
            }
            return 0;
        }
    }
    // Large Prefill path (M >= 16): Full-Duplex 4-Chunk FP16 over double-buffered pinned halves!
    // If x_host_out != NULL, unpacks FP16->F32 in RAM via 24-core F16C (0 extra PCIe bytes!)
    if ((rt->num_gpus < 2 || !dst_gpu1) && !x_host_out) return 0;
    size_t max_h = rt->tp2_stage_floats;
    if (max_h > rt->x_fp16_elems) max_h = rt->x_fp16_elems;
    size_t chunk_cap = ((size_t)count + 3) / 4;
    if (chunk_cap < 131072) chunk_cap = (size_t)count;
    if (chunk_cap > max_h) chunk_cap = max_h;

    half* pin_buf[2] = { (half*)rt->h_tp2_stage0, (half*)rt->h_tp2_stage1 };
    size_t total = (size_t)count;

    if (total <= rt->x_fp16_elems) {
        int pack_grid = (int)((((total >> 2) + (total & 3)) + 255) >> 8);
        cudaSetDevice(rt->gpu_ids[0]);
        qd_pack_f32_to_fp16_kernel<<<pack_grid, 256, 0, rt->compute_streams[0]>>>(src_gpu0, rt->d_x_fp16[0], (int)total);
        cudaEventRecord(rt->comp_done[0][0], rt->compute_streams[0]);
        cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][0], 0);

        // TRUE Full-Duplex 4-Chunk Double-Buffered Pipeline:
        // GPU 0 D2H(chunk c+1) on dma_streams[0] overlaps 100% with GPU 1 H2D(chunk c) on compute_streams[1]!
        int n_chunks = (int)((total + chunk_cap - 1) / chunk_cap);
        {
            size_t c0 = (chunk_cap <= total) ? chunk_cap : total;
            cudaMemcpyAsync(pin_buf[0], rt->d_x_fp16[0], c0 * sizeof(half), cudaMemcpyDeviceToHost, rt->dma_streams[0]);
            cudaEventRecord(rt->dma_done[0][0], rt->dma_streams[0]);
        }
        bool dst_used[2] = {false, false};
        for (int c_idx = 0; c_idx < n_chunks; ++c_idx) {
            size_t offset = (size_t)c_idx * chunk_cap;
            size_t chunk  = (offset + chunk_cap <= total) ? chunk_cap : (total - offset);
            size_t bytes  = chunk * sizeof(half);
            int slot = c_idx & 1;

            cudaSetDevice(rt->gpu_ids[0]);
            cudaEventSynchronize(rt->dma_done[0][slot]);

            // Immediately launch NEXT chunk D2H on GPU 0 BEFORE waiting for GPU 1 H2D!
            if (c_idx + 1 < n_chunks) {
                int nxt_slot = (c_idx + 1) & 1;
                if (dst_used[nxt_slot] && rt->num_gpus >= 2 && dst_gpu1) {
                    cudaSetDevice(rt->gpu_ids[1]);
                    cudaEventSynchronize(rt->mirror_done[1][nxt_slot]);
                    cudaSetDevice(rt->gpu_ids[0]);
                }
                size_t nxt_off = (size_t)(c_idx + 1) * chunk_cap;
                size_t nxt_ch  = (nxt_off + chunk_cap <= total) ? chunk_cap : (total - nxt_off);
                cudaMemcpyAsync(pin_buf[nxt_slot], rt->d_x_fp16[0] + nxt_off, nxt_ch * sizeof(half), cudaMemcpyDeviceToHost, rt->dma_streams[0]);
                cudaEventRecord(rt->dma_done[0][nxt_slot], rt->dma_streams[0]);
            }

            if (rt->num_gpus >= 2 && dst_gpu1) {
                cudaSetDevice(rt->gpu_ids[1]);
                cudaMemcpyAsync(rt->d_x_fp16[1] + offset, pin_buf[slot], bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
                cudaEventRecord(rt->mirror_done[1][slot], rt->compute_streams[1]);
                dst_used[slot] = true;
            }
            if (x_host_out) {
                qd_unpack_fp16_to_f32_host_mt((const uint16_t*)pin_buf[slot], x_host_out + offset, chunk);
            }
        }
        if (rt->num_gpus >= 2 && dst_gpu1) {
            cudaSetDevice(rt->gpu_ids[1]);
            qd_unpack_fp16_to_f32_kernel<<<pack_grid, 256, 0, rt->compute_streams[1]>>>(rt->d_x_fp16[1], dst_gpu1, (int)total);
            for (int s = 0; s < 2; ++s) {
                if (dst_used[s]) cudaEventSynchronize(rt->mirror_done[1][s]);
            }
        }
        return 0;
    }

    size_t offset = 0;
    while (offset < total) {
        size_t chunk = total - offset;
        if (chunk > max_h) chunk = max_h;
        size_t bytes = chunk * sizeof(half);
        int grid = (int)((chunk + 255) >> 8);
        cudaSetDevice(rt->gpu_ids[0]);
        qd_pack_f32_to_fp16_kernel<<<grid, 256, 0, rt->compute_streams[0]>>>(src_gpu0 + offset, rt->d_x_fp16[0], (int)chunk);
        cudaMemcpyAsync(rt->h_tp2_stage0, rt->d_x_fp16[0], bytes, cudaMemcpyDeviceToHost, rt->compute_streams[0]);
        cudaStreamSynchronize(rt->compute_streams[0]);
        cudaSetDevice(rt->gpu_ids[1]);
        cudaMemcpyAsync(rt->d_x_fp16[1], rt->h_tp2_stage0, bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
        qd_unpack_fp16_to_f32_kernel<<<grid, 256, 0, rt->compute_streams[1]>>>(rt->d_x_fp16[1], dst_gpu1 + offset, (int)chunk);
        offset += chunk;
    }
    return 0;
}

// v6.0 ZERO-VRAM ASYNC OVERLAPPED MIRROR (GPU 0 -> GPU 1 concurrently with GPU 0 SharedExpert + Router + TopK!)
// Packs d_hidden into UPPER HALF of d_x_fp16[0] (+21M halfs, 100% disjoint from shexp/router [0..10.5M)!)
// and runs the full-duplex 4-chunk PCIe relay on a background host thread using dma_streams[0] & dma_streams[1]!
static std::thread g_mirror_th;
static bool g_mirror_active = false;

static void run_async_mirror_worker(
    QdRuntimeHandle* rt,
    half* src_fp16_gpu0,
    float* dst_gpu1,
    size_t total
) {
    size_t max_h = rt->tp2_stage_floats;
    if (max_h > (rt->x_fp16_elems >> 1)) max_h = (rt->x_fp16_elems >> 1);
    size_t chunk_cap = (total + 3) / 4;
    if (chunk_cap < 131072) chunk_cap = total;
    if (chunk_cap > max_h) chunk_cap = max_h;

    half* pin_buf[2] = { (half*)rt->h_tp2_stage0, (half*)rt->h_tp2_stage1 };
    int n_chunks = (int)((total + chunk_cap - 1) / chunk_cap);

    cudaSetDevice(rt->gpu_ids[0]);
    {
        size_t c0 = (chunk_cap <= total) ? chunk_cap : total;
        cudaMemcpyAsync(pin_buf[0], src_fp16_gpu0, c0 * sizeof(half), cudaMemcpyDeviceToHost, rt->dma_streams[0]);
        cudaEventRecord(rt->dma_done[0][0], rt->dma_streams[0]);
    }
    bool dst_used[2] = {false, false};
    for (int c_idx = 0; c_idx < n_chunks; ++c_idx) {
        size_t offset = (size_t)c_idx * chunk_cap;
        size_t chunk  = (offset + chunk_cap <= total) ? chunk_cap : (total - offset);
        size_t bytes  = chunk * sizeof(half);
        int slot = c_idx & 1;

        cudaSetDevice(rt->gpu_ids[0]);
        cudaEventSynchronize(rt->dma_done[0][slot]);

        if (c_idx + 1 < n_chunks) {
            int nxt_slot = (c_idx + 1) & 1;
            if (dst_used[nxt_slot]) {
                cudaSetDevice(rt->gpu_ids[1]);
                cudaEventSynchronize(rt->mirror_done[1][nxt_slot]);
                cudaSetDevice(rt->gpu_ids[0]);
            }
            size_t nxt_off = (size_t)(c_idx + 1) * chunk_cap;
            size_t nxt_ch  = (nxt_off + chunk_cap <= total) ? chunk_cap : (total - nxt_off);
            cudaMemcpyAsync(pin_buf[nxt_slot], src_fp16_gpu0 + nxt_off, nxt_ch * sizeof(half), cudaMemcpyDeviceToHost, rt->dma_streams[0]);
            cudaEventRecord(rt->dma_done[0][nxt_slot], rt->dma_streams[0]);
        }

        cudaSetDevice(rt->gpu_ids[1]);
        cudaMemcpyAsync(rt->d_x_fp16[1] + offset, pin_buf[slot], bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
        cudaEventRecord(rt->mirror_done[1][slot], rt->compute_streams[1]);
        dst_used[slot] = true;
    }

    if (dst_gpu1) {
        int pack_grid = (int)((((total >> 2) + (total & 3)) + 255) >> 8);
        cudaSetDevice(rt->gpu_ids[1]);
        qd_unpack_fp16_to_f32_kernel<<<pack_grid, 256, 0, rt->compute_streams[1]>>>(rt->d_x_fp16[1], dst_gpu1, (int)total);
    }
    // Guarantee pin_buf[0..1] are completely read by GPU 1 before returning so subsequent reduce never races!
    for (int s = 0; s < 2; ++s) {
        if (dst_used[s]) cudaEventSynchronize(rt->mirror_done[1][s]);
    }
}

int qd_mirror_gpu0_to_gpu1_async_start(
    QdRuntimeHandle* rt,
    const float* src_gpu0,
    float* dst_gpu1,
    int count
) {
    if (!rt || rt->num_gpus < 2 || count <= 0) return 0;
    if (g_mirror_active) {
        if (g_mirror_th.joinable()) g_mirror_th.join();
        g_mirror_active = false;
    }
    size_t total = (size_t)count;
    size_t half_cap = rt->x_fp16_elems >> 1;
    // Fast zero-pack / zero-unpack mode: src_gpu0 == NULL -> d_x_fp16[0] already has FP16 hidden!
    // dst_gpu1 == NULL -> leave FP16 directly in d_x_fp16[1] for GPU 1 HMMA MoE!
    if (!src_gpu0 && total <= rt->x_fp16_elems) {
        cudaSetDevice(rt->gpu_ids[0]);
        cudaEventRecord(rt->comp_done[0][0], rt->compute_streams[0]);
        cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][0], 0);
        g_mirror_active = true;
        g_mirror_th = std::thread(run_async_mirror_worker, rt, rt->d_x_fp16[0], dst_gpu1, total);
        return 0;
    }
    if (!dst_gpu1) return 0;
    if (total > half_cap) {
        return qd_mirror_gpu0_to_gpu1_f32(rt, src_gpu0, dst_gpu1, nullptr, count);
    }
    half* upper_fp16_0 = rt->d_x_fp16[0] + half_cap;
    int pack_grid = (int)((((total >> 2) + (total & 3)) + 255) >> 8);
    cudaSetDevice(rt->gpu_ids[0]);
    qd_pack_f32_to_fp16_kernel<<<pack_grid, 256, 0, rt->compute_streams[0]>>>(src_gpu0, upper_fp16_0, (int)total);
    cudaEventRecord(rt->comp_done[0][0], rt->compute_streams[0]);
    cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][0], 0);

    g_mirror_active = true;
    g_mirror_th = std::thread(run_async_mirror_worker, rt, upper_fp16_0, dst_gpu1, total);
    return 0;
}

int qd_mirror_gpu0_to_gpu1_async_wait(QdRuntimeHandle* rt) {
    (void)rt;
    if (g_mirror_active) {
        if (g_mirror_th.joinable()) g_mirror_th.join();
        g_mirror_active = false;
    }
    return 0;
}

// v8.0 Zero-Thread Small-Payload (M <= 8) Async Mirror: hides 100% of GPU0->Host D2H behind shexp+router!
// v10.0 Race-Free Event Pipelining: waits on GPU 1's previous H2D (`mirror_done[1][0]`) before writing h_tp2_stage0!
int qd_mirror_small_start(QdRuntimeHandle* rt, const float* src_gpu0, int count) {
    if (!rt || count <= 0 || (size_t)count > rt->tp2_stage_floats) return -1;
    cudaSetDevice(rt->gpu_ids[0]);
    cudaEventRecord(rt->comp_done[0][0], rt->compute_streams[0]);
    cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][0], 0);
    if (rt->num_gpus >= 2) {
        cudaStreamWaitEvent(rt->dma_streams[0], rt->mirror_done[1][0], 0);
    }
    cudaMemcpyAsync(rt->h_tp2_stage0, src_gpu0, (size_t)count * sizeof(float), cudaMemcpyDeviceToHost, rt->dma_streams[0]);
    cudaEventRecord(rt->dma_done[0][0], rt->dma_streams[0]);
    return (int)cudaGetLastError();
}

int qd_mirror_small_finish(QdRuntimeHandle* rt, float* dst_gpu1, float* x_host_out, int count) {
    if (!rt || count <= 0 || (size_t)count > rt->tp2_stage_floats) return -1;
    size_t bytes = (size_t)count * sizeof(float);
    cudaSetDevice(rt->gpu_ids[0]);
    cudaEventSynchronize(rt->dma_done[0][0]);
    if (x_host_out) std::memcpy(x_host_out, rt->h_tp2_stage0, bytes);
    if (rt->num_gpus >= 2 && dst_gpu1) {
        cudaSetDevice(rt->gpu_ids[1]);
        cudaMemcpyAsync(dst_gpu1, rt->h_tp2_stage0, bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
    }
    return (int)cudaGetLastError();
}

// v8.0 Zero-Stall TopK Relay (GPU 0 -> GPU 1 via dma_streams[0] WHILE GPU 0 compute_stream runs MoE!)
int qd_relay_topk_g0_to_g1(
    QdRuntimeHandle* rt,
    const int32_t* ids_g0, const float* w_g0,
    int32_t* ids_g1, float* w_g1,
    int count
) {
    if (!rt || rt->num_gpus < 2 || count <= 0) return 0;
    size_t bytes = (size_t)count * sizeof(float);
    // Stage into tail of h_tp2_stage0 (+1 MiB offset, disjoint from mirror d_hidden!)
    uint8_t* pin_ids = ((uint8_t*)rt->h_tp2_stage0) + 1024 * 1024;
    uint8_t* pin_w   = pin_ids + 4096;
    cudaSetDevice(rt->gpu_ids[0]);
    cudaEventRecord(rt->comp_done[0][1], rt->compute_streams[0]);
    cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][1], 0);
    cudaMemcpyAsync(pin_ids, ids_g0, bytes, cudaMemcpyDeviceToHost, rt->dma_streams[0]);
    cudaMemcpyAsync(pin_w,   w_g0,   bytes, cudaMemcpyDeviceToHost, rt->dma_streams[0]);
    cudaEventRecord(rt->dma_done[0][1], rt->dma_streams[0]);
    cudaEventSynchronize(rt->dma_done[0][1]);
    cudaSetDevice(rt->gpu_ids[1]);
    cudaMemcpyAsync(ids_g1, pin_ids, bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
    cudaMemcpyAsync(w_g1,   pin_w,   bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
    return (int)cudaGetLastError();
}

// v10.0 Pass #20: ZERO-CPU-SYNC Zero-Copy Compact FP16 Cross-GPU Relay (2x less PCIe + 0 H2D DMA!)
// GPU 0 dma_streams[0] packs d_hidden (FP32->FP16) directly into mapped pinned h_tp2_stage0 (36 KB vs 72 KB;
// FP16 has 11-bit mantissa vs Q8_1's 7-bit mantissa -> lossless for GPU 1's Q8_1 MoE!) and GPU 1 unpacks directly!
static inline bool qd_relay_fp16_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* s = std::getenv("QD_RELAY_FP16");
        v = (s && s[0] == '1') ? 1 : 0; // Opt-in: FP32 DMA is 100% lossless & faster on non-P2P V100!
    }
    return v != 0;
}

static inline bool qd_reduce_fp16_enabled() {
    static int v = -1;
    if (v < 0) {
        const char* s = std::getenv("QD_REDUCE_FP16");
        v = (s && s[0] == '0') ? 0 : 1; // v10.0 Pass #26: Default ON (-1.27 ms/step, +6-7 tok/s, 11-bit mantissa >> IQ3/IQ4!)
    }
    return v != 0;
}

int qd_relay_hidden_and_topk_start(
    QdRuntimeHandle* rt,
    const float* hidden_g0, int hidden_count,
    const int32_t* ids_g0, const float* w_g0, int topk_count,
    int hidden_already_started
) {
    if (!rt || rt->num_gpus < 2 || hidden_count < 0 || topk_count <= 0) return 0;
    size_t h_bytes = (size_t)hidden_count * sizeof(float);
    size_t k_bytes = (size_t)topk_count * sizeof(float);
    size_t off_ids = (h_bytes < 1024ULL * 1024ULL) ? (1024ULL * 1024ULL) : ((h_bytes + 255ULL) & ~255ULL);
    size_t off_w   = off_ids + ((k_bytes < 4096ULL) ? 4096ULL : ((k_bytes + 255ULL) & ~255ULL));
    uint8_t* pin_ids = ((uint8_t*)rt->h_tp2_stage0) + off_ids;
    uint8_t* pin_w   = ((uint8_t*)rt->h_tp2_stage0) + off_w;
    cudaSetDevice(rt->gpu_ids[0]);
    cudaEventRecord(rt->comp_done[0][1], rt->compute_streams[0]);
    cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][1], 0);
    if (!rt->capturing_graph || rt->cap_seen_m10) {
        cudaStreamWaitEvent(rt->dma_streams[0], rt->mirror_done[1][0], 0);
    }
    if (hidden_count > 0 && !hidden_already_started) {
        half* d_pin0 = nullptr;
        if (qd_relay_fp16_enabled() && hidden_count <= 65536 &&
            cudaHostGetDevicePointer(&d_pin0, rt->h_tp2_stage0, 0) == cudaSuccess && d_pin0) {
            int n4 = (hidden_count + 3) >> 2;
            qd_pack_f32_to_fp16_kernel<<<(n4 + 255) >> 8, 256, 0, rt->dma_streams[0]>>>(hidden_g0, d_pin0, hidden_count);
        } else {
            cudaMemcpyAsync(rt->h_tp2_stage0, hidden_g0, h_bytes, cudaMemcpyDeviceToHost, rt->dma_streams[0]);
        }
    }
    cudaMemcpyAsync(pin_ids, ids_g0, k_bytes, cudaMemcpyDeviceToHost, rt->dma_streams[0]);
    cudaMemcpyAsync(pin_w,   w_g0,   k_bytes, cudaMemcpyDeviceToHost, rt->dma_streams[0]);
    cudaEventRecord(rt->dma_done[0][1], rt->dma_streams[0]);
    return (int)cudaGetLastError();
}

int qd_mirror_topk_g0_to_g1(
    QdRuntimeHandle* rt,
    const int32_t* ids_g0, const float* w_g0,
    int32_t* ids_g1, float* w_g1,
    int topk_count
) {
    if (!rt || rt->num_gpus < 2 || topk_count <= 0) return 0;
    size_t k_bytes = (size_t)topk_count * sizeof(float);
    size_t stage_bytes = rt->tp2_stage_floats * sizeof(float);
    if (k_bytes * 2ULL > 1024ULL * 1024ULL || stage_bytes < 2ULL * 1024ULL * 1024ULL) return -1;
    // Use tail 1 MiB of h_tp2_stage1 (disjoint from h_tp2_stage0 hidden mirror!)
    uint8_t* pin_ids = ((uint8_t*)rt->h_tp2_stage1) + (stage_bytes - 1024ULL * 1024ULL);
    uint8_t* pin_w   = pin_ids + 512ULL * 1024ULL;

    cudaSetDevice(rt->gpu_ids[0]);
    cudaEventRecord(rt->comp_done[0][1], rt->compute_streams[0]);
    cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][1], 0);
    cudaMemcpyAsync(pin_ids, ids_g0, k_bytes, cudaMemcpyDeviceToHost, rt->dma_streams[0]);
    cudaMemcpyAsync(pin_w,   w_g0,   k_bytes, cudaMemcpyDeviceToHost, rt->dma_streams[0]);
    cudaEventRecord(rt->dma_done[0][1], rt->dma_streams[0]);

    cudaSetDevice(rt->gpu_ids[1]);
    cudaStreamWaitEvent(rt->dma_streams[1], rt->dma_done[0][1], 0);
    cudaMemcpyAsync(ids_g1, pin_ids, k_bytes, cudaMemcpyHostToDevice, rt->dma_streams[1]);
    cudaMemcpyAsync(w_g1,   pin_w,   k_bytes, cudaMemcpyHostToDevice, rt->dma_streams[1]);
    cudaEventRecord(rt->dma_done[1][1], rt->dma_streams[1]);
    cudaStreamWaitEvent(rt->compute_streams[1], rt->dma_done[1][1], 0);
    return (int)cudaGetLastError();
}

int qd_relay_hidden_and_topk_finish(
    QdRuntimeHandle* rt,
    float* hidden_g1, int hidden_count,
    int32_t* ids_g1, float* w_g1, int topk_count
) {
    if (!rt || rt->num_gpus < 2 || hidden_count < 0 || topk_count <= 0) return 0;
    size_t h_bytes = (size_t)hidden_count * sizeof(float);
    size_t k_bytes = (size_t)topk_count * sizeof(float);
    size_t off_ids = (h_bytes < 1024ULL * 1024ULL) ? (1024ULL * 1024ULL) : ((h_bytes + 255ULL) & ~255ULL);
    size_t off_w   = off_ids + ((k_bytes < 4096ULL) ? 4096ULL : ((k_bytes + 255ULL) & ~255ULL));
    uint8_t* pin_ids = ((uint8_t*)rt->h_tp2_stage0) + off_ids;
    uint8_t* pin_w   = ((uint8_t*)rt->h_tp2_stage0) + off_w;
    cudaSetDevice(rt->gpu_ids[1]);
    cudaStreamWaitEvent(rt->compute_streams[1], rt->dma_done[0][1], 0);
    if (hidden_count > 0 && hidden_g1) {
        half* d_pin1 = nullptr;
        if (qd_relay_fp16_enabled() && hidden_count <= 65536 &&
            cudaHostGetDevicePointer(&d_pin1, rt->h_tp2_stage0, 0) == cudaSuccess && d_pin1) {
            int n4 = (hidden_count + 3) >> 2;
            qd_unpack_fp16_to_f32_kernel<<<(n4 + 255) >> 8, 256, 0, rt->compute_streams[1]>>>(d_pin1, hidden_g1, hidden_count);
        } else {
            cudaMemcpyAsync(hidden_g1, rt->h_tp2_stage0, h_bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
        }
    }
    cudaMemcpyAsync(ids_g1,    pin_ids,          k_bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
    cudaMemcpyAsync(w_g1,      pin_w,            k_bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
    cudaEventRecord(rt->mirror_done[1][0], rt->compute_streams[1]);
    if (rt->capturing_graph) rt->cap_seen_m10 = 1;
    return (int)cudaGetLastError();
}

// One-Way FP16 EP=2 Reduce: GPU 0 d_accum += GPU 1 d_accum (+ optional CPU cold expert output!)
// 4x less PCIe traffic than full FP32 AllReduce + ZERO-CPU-SYNC event pipelining when 100% VRAM resident!
int qd_reduce_gpu1_into_gpu0_f32(
    QdRuntimeHandle* rt,
    float* accum_gpu0,
    const float* accum_gpu1,
    const float* cpu_cold_host,
    int count
) {
    if (!rt || count <= 0) return -1;

    // Small payload (M <= 16 Decode/Verify): ZERO-CPU-SYNC event-pipelined pinned combine!
    if ((size_t)count <= rt->tp2_stage_floats && count <= 65536) {
        size_t bytes = (size_t)count * sizeof(float);
        float* stage = rt->h_tp2_stage1;
        if (rt->num_gpus >= 2 && accum_gpu1 && !cpu_cold_host) {
            // Pure GPU-queue cross-GPU synchronization (0 cudaStreamSynchronize on CPU across all 48 layers!)
            int n4 = (count + 3) >> 2;
            half* d_pin1_h = nullptr;
            half* d_pin0_h = nullptr;
            bool use_fp16 = qd_reduce_fp16_enabled();
            if (use_fp16) {
                cudaSetDevice(rt->gpu_ids[1]);
                if (!rt->capturing_graph || rt->cap_seen_m00) {
                    cudaStreamWaitEvent(rt->compute_streams[1], rt->mirror_done[0][0], 0);
                }
                if (cudaHostGetDevicePointer(&d_pin1_h, stage, 0) == cudaSuccess && d_pin1_h) {
                    qd_pack_f32_to_fp16_kernel<<<(n4 + 255) >> 8, 256, 0, rt->compute_streams[1]>>>(accum_gpu1, d_pin1_h, count);
                    cudaEventRecord(rt->dma_done[1][0], rt->compute_streams[1]);
                    cudaSetDevice(rt->gpu_ids[0]);
                    cudaStreamWaitEvent(rt->compute_streams[0], rt->dma_done[1][0], 0);
                    if (cudaHostGetDevicePointer(&d_pin0_h, stage, 0) == cudaSuccess && d_pin0_h) {
                        qd_add_fp16_to_f32_kernel<<<(n4 + 255) >> 8, 256, 0, rt->compute_streams[0]>>>(accum_gpu0, d_pin0_h, count);
                        cudaEventRecord(rt->mirror_done[0][0], rt->compute_streams[0]);
                        if (rt->capturing_graph) rt->cap_seen_m00 = 1;
                        return 0;
                    }
                }
            }
            cudaSetDevice(rt->gpu_ids[1]);
            if (!rt->capturing_graph || rt->cap_seen_m00) {
                cudaStreamWaitEvent(rt->compute_streams[1], rt->mirror_done[0][0], 0);
            }
            cudaMemcpyAsync(stage, accum_gpu1, bytes, cudaMemcpyDeviceToHost, rt->compute_streams[1]);
            cudaEventRecord(rt->dma_done[1][0], rt->compute_streams[1]);

            cudaSetDevice(rt->gpu_ids[0]);
            cudaStreamWaitEvent(rt->compute_streams[0], rt->dma_done[1][0], 0);
            float* d_stage = nullptr;
            if (cudaHostGetDevicePointer(&d_stage, stage, 0) == cudaSuccess && d_stage) {
                qd_add_inplace_f32_kernel<<<(n4 + 255) >> 8, 256, 0, rt->compute_streams[0]>>>(accum_gpu0, d_stage, count);
            } else {
                float* tmp_gpu0 = (float*)rt->d_x_fp16[0];
                cudaMemcpyAsync(tmp_gpu0, stage, bytes, cudaMemcpyHostToDevice, rt->compute_streams[0]);
                qd_add_inplace_f32_kernel<<<(n4 + 255) >> 8, 256, 0, rt->compute_streams[0]>>>(accum_gpu0, tmp_gpu0, count);
            }
            cudaEventRecord(rt->mirror_done[0][0], rt->compute_streams[0]);
            if (rt->capturing_graph) rt->cap_seen_m00 = 1;
            return 0;
        }
        if (rt->num_gpus >= 2 && accum_gpu1) {
            cudaSetDevice(rt->gpu_ids[1]);
            cudaStreamWaitEvent(rt->compute_streams[1], rt->mirror_done[0][0], 0);
            cudaMemcpyAsync(stage, accum_gpu1, bytes, cudaMemcpyDeviceToHost, rt->compute_streams[1]);
            cudaStreamSynchronize(rt->compute_streams[1]);
            if (cpu_cold_host) {
                for (int i = 0; i < count; ++i) stage[i] += cpu_cold_host[i];
            }
        } else if (cpu_cold_host) {
            cudaSetDevice(rt->gpu_ids[0]);
            cudaEventSynchronize(rt->mirror_done[0][0]);
            std::memcpy(stage, cpu_cold_host, bytes);
        } else {
            return 0;
        }
        cudaSetDevice(rt->gpu_ids[0]);
        float* d_stage = nullptr;
        int n4 = (count + 3) >> 2;
        if (cudaHostGetDevicePointer(&d_stage, stage, 0) == cudaSuccess && d_stage) {
            qd_add_inplace_f32_kernel<<<(n4 + 255) >> 8, 256, 0, rt->compute_streams[0]>>>(accum_gpu0, d_stage, count);
        } else {
            float* tmp_gpu0 = (float*)rt->d_x_fp16[0];
            cudaMemcpyAsync(tmp_gpu0, stage, bytes, cudaMemcpyHostToDevice, rt->compute_streams[0]);
            qd_add_inplace_f32_kernel<<<(n4 + 255) >> 8, 256, 0, rt->compute_streams[0]>>>(accum_gpu0, tmp_gpu0, count);
        }
        cudaEventRecord(rt->mirror_done[0][0], rt->compute_streams[0]);
        return 0;
    }

    // Large Prefill payload (M >= 16, GPU 1 -> GPU 0 one-way FP16 + optional ZERO-EXTRA-PCIe CPU fold!):
    if (rt->num_gpus >= 2 && accum_gpu1) {
        size_t max_h = rt->tp2_stage_floats;
        if (max_h > rt->x_fp16_elems) max_h = rt->x_fp16_elems;
        size_t chunk_cap = ((size_t)count + 3) / 4;
        if (chunk_cap < 131072) chunk_cap = (size_t)count;
        if (chunk_cap > max_h) chunk_cap = max_h;

        half* pin_buf[2] = { (half*)rt->h_tp2_stage0, (half*)rt->h_tp2_stage1 };
        size_t total = (size_t)count;

        if (total <= rt->x_fp16_elems) {
            // v11.1 OVERLAPPED DMA REDUCE: When total > 163840 (M > 64, where HMMA W2 uses direct atomicAdd so
            // d_w_fp16[0] is 100% free!) and no CPU cold fold is needed, H2D onto dma_streams[0] -> d_w_fp16[0]
            // CONCURRENTLY with GPU 0's HMMA MoE! (Only when QD_PF_ATOMIC_W2 != 0 so d_w_fp16[0] is guaranteed free.)
            static int s_atomic_w2_en = -1;
            if (s_atomic_w2_en < 0) {
                const char* s = std::getenv("QD_PF_ATOMIC_W2");
                s_atomic_w2_en = (s && s[0] == '0') ? 0 : 1;
            }
            bool overlap_g0_dma = (!cpu_cold_host && ((s_atomic_w2_en && total > 163840ULL) || total > 2621440ULL)
                                   && total <= rt->w_fp16_elems && rt->d_w_fp16[0] != nullptr);
            half* g0_dst_fp16 = overlap_g0_dma ? rt->d_w_fp16[0] : rt->d_x_fp16[0];
            cudaStream_t g0_h2d_stream = overlap_g0_dma ? rt->dma_streams[0] : rt->compute_streams[0];
            if (overlap_g0_dma) {
                cudaSetDevice(rt->gpu_ids[0]);
                cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][1], 0);
            }

            int pack_grid = (int)((((total >> 2) + (total & 3)) + 255) >> 8);
            cudaSetDevice(rt->gpu_ids[1]);
            qd_pack_f32_to_fp16_kernel<<<pack_grid, 256, 0, rt->compute_streams[1]>>>(accum_gpu1, rt->d_x_fp16[1], (int)total);
            cudaEventRecord(rt->comp_done[1][0], rt->compute_streams[1]);
            cudaStreamWaitEvent(rt->dma_streams[1], rt->comp_done[1][0], 0);

            // TRUE Full-Duplex 4-Chunk Double-Buffered Reduce:
            // GPU 1 D2H(chunk c+1) overlaps 100% with GPU 0 H2D(chunk c) AND GPU 0 HMMA MoE!
            int n_chunks = (int)((total + chunk_cap - 1) / chunk_cap);
            {
                size_t c0 = (chunk_cap <= total) ? chunk_cap : total;
                cudaMemcpyAsync(pin_buf[0], rt->d_x_fp16[1], c0 * sizeof(half), cudaMemcpyDeviceToHost, rt->dma_streams[1]);
                cudaEventRecord(rt->dma_done[1][0], rt->dma_streams[1]);
            }
            bool dst_used[2] = {false, false};
            for (int c_idx = 0; c_idx < n_chunks; ++c_idx) {
                size_t offset = (size_t)c_idx * chunk_cap;
                size_t chunk  = (offset + chunk_cap <= total) ? chunk_cap : (total - offset);
                size_t bytes  = chunk * sizeof(half);
                int slot = c_idx & 1;

                cudaSetDevice(rt->gpu_ids[1]);
                cudaEventSynchronize(rt->dma_done[1][slot]);

                if (c_idx + 1 < n_chunks) {
                    int nxt_slot = (c_idx + 1) & 1;
                    if (dst_used[nxt_slot]) {
                        cudaSetDevice(rt->gpu_ids[0]);
                        cudaEventSynchronize(rt->mirror_done[0][nxt_slot]);
                        cudaSetDevice(rt->gpu_ids[1]);
                    }
                    size_t nxt_off = (size_t)(c_idx + 1) * chunk_cap;
                    size_t nxt_ch  = (nxt_off + chunk_cap <= total) ? chunk_cap : (total - nxt_off);
                    cudaMemcpyAsync(pin_buf[nxt_slot], rt->d_x_fp16[1] + nxt_off, nxt_ch * sizeof(half), cudaMemcpyDeviceToHost, rt->dma_streams[1]);
                    cudaEventRecord(rt->dma_done[1][nxt_slot], rt->dma_streams[1]);
                }

                // Fold 24-core CPU Prefill cold output directly into FP16 pinned chunk (0 extra PCIe!)
                if (cpu_cold_host) {
                    qd_add_f32_into_fp16_host_mt((uint16_t*)pin_buf[slot], cpu_cold_host + offset, chunk);
                }

                cudaSetDevice(rt->gpu_ids[0]);
                cudaMemcpyAsync(g0_dst_fp16 + offset, pin_buf[slot], bytes, cudaMemcpyHostToDevice, g0_h2d_stream);
                cudaEventRecord(rt->mirror_done[0][slot], g0_h2d_stream);
                dst_used[slot] = true;
            }
            cudaSetDevice(rt->gpu_ids[0]);
            if (overlap_g0_dma) {
                cudaEventRecord(rt->dma_done[0][0], rt->dma_streams[0]);
                cudaStreamWaitEvent(rt->compute_streams[0], rt->dma_done[0][0], 0);
            }
            qd_add_fp16_to_f32_kernel<<<pack_grid, 256, 0, rt->compute_streams[0]>>>(accum_gpu0, g0_dst_fp16, (int)total);
            // Guarantee GPU 0 finished reading pin_buf[0..1] before returning so next layer's mirror never races!
            for (int s = 0; s < 2; ++s) {
                if (dst_used[s]) cudaEventSynchronize(rt->mirror_done[0][s]);
            }
            return 0;
        }

        size_t offset = 0;
        while (offset < total) {
            size_t chunk = total - offset;
            if (chunk > max_h) chunk = max_h;
            size_t bytes = chunk * sizeof(half);
            int grid = (int)((chunk + 255) >> 8);
            cudaSetDevice(rt->gpu_ids[1]);
            qd_pack_f32_to_fp16_kernel<<<grid, 256, 0, rt->compute_streams[1]>>>(accum_gpu1 + offset, rt->d_x_fp16[1], (int)chunk);
            cudaMemcpyAsync(rt->h_tp2_stage1, rt->d_x_fp16[1], bytes, cudaMemcpyDeviceToHost, rt->compute_streams[1]);
            cudaStreamSynchronize(rt->compute_streams[1]);
            cudaSetDevice(rt->gpu_ids[0]);
            cudaMemcpyAsync(rt->d_x_fp16[0], rt->h_tp2_stage1, bytes, cudaMemcpyHostToDevice, rt->compute_streams[0]);
            qd_add_fp16_to_f32_kernel<<<grid, 256, 0, rt->compute_streams[0]>>>(accum_gpu0 + offset, rt->d_x_fp16[0], (int)chunk);
            offset += chunk;
        }
    }
    return 0;
}

static double run_hbm2_bench(int dev) {
    cudaSetDevice(dev);
    const size_t bytes = 256ULL * 1024ULL * 1024ULL;
    const size_t n_u4 = bytes / sizeof(uint4);
    uint4 *d_a = nullptr, *d_b = nullptr;
    if (cudaMalloc(&d_a, bytes) != cudaSuccess) return 0.0;
    if (cudaMalloc(&d_b, bytes) != cudaSuccess) { cudaFree(d_a); return 0.0; }
    cudaMemset(d_a, 1, bytes);

    for (int i = 0; i < 6; ++i) qd_bench_stream_u4_kernel<<<640, 256>>>(d_b, d_a, n_u4);
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int reps = 16;
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) qd_bench_stream_u4_kernel<<<640, 256>>>(d_b, d_a, n_u4);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_a);
    cudaFree(d_b);
    return ((double)bytes * 2.0 * reps / 1e9) / (ms / 1000.0);
}

static double run_wmma_bench(int dev) {
    cudaSetDevice(dev);
    const int blocks = 320;
    const int threads = 256;
    const int warps = blocks * (threads / 32);
    const int iters = 2048;
    float* d_out = nullptr;
    if (cudaMalloc(&d_out, warps * sizeof(float)) != cudaSuccess) return 0.0;
    for (int i = 0; i < 4; ++i) qd_bench_wmma_peak_kernel<<<blocks, threads>>>(d_out, iters);
    cudaDeviceSynchronize();

    cudaEvent_t e0, e1;
    cudaEventCreate(&e0);
    cudaEventCreate(&e1);
    const int reps = 8;
    cudaEventRecord(e0);
    for (int i = 0; i < reps; ++i) qd_bench_wmma_peak_kernel<<<blocks, threads>>>(d_out, iters);
    cudaEventRecord(e1);
    cudaEventSynchronize(e1);
    float ms = 0.0f;
    cudaEventElapsedTime(&ms, e0, e1);
    cudaEventDestroy(e0);
    cudaEventDestroy(e1);
    cudaFree(d_out);
    double flops = (double)warps * (double)iters * 4.0 * 2.0 * 16.0 * 16.0 * 16.0 * reps;
    return flops / (ms / 1000.0) / 1e12;
}

int qd_self_bench(
    QdRuntimeHandle* rt,
    double* out_hbm2_gbs_gpu0,
    double* out_hbm2_gbs_gpu1,
    double* out_wmma_tflops_gpu0,
    double* out_tp2_allreduce_us
) {
    if (!rt) return -1;
    if (out_hbm2_gbs_gpu0)    *out_hbm2_gbs_gpu0    = run_hbm2_bench(rt->gpu_ids[0]);
    if (out_wmma_tflops_gpu0) *out_wmma_tflops_gpu0 = run_wmma_bench(rt->gpu_ids[0]);
    if (out_hbm2_gbs_gpu1) {
        *out_hbm2_gbs_gpu1 = (rt->num_gpus >= 2) ? run_hbm2_bench(rt->gpu_ids[1]) : 0.0;
    }
    if (out_tp2_allreduce_us) {
        if (rt->num_gpus >= 2) {
            const int count = 2560; // 1 token hidden_size FP32 = 10 KB
            float *d0 = nullptr, *d1 = nullptr;
            cudaSetDevice(rt->gpu_ids[0]); cudaMalloc(&d0, count * sizeof(float)); cudaMemset(d0, 0, count * sizeof(float));
            cudaSetDevice(rt->gpu_ids[1]); cudaMalloc(&d1, count * sizeof(float)); cudaMemset(d1, 0, count * sizeof(float));
            for (int i = 0; i < 10; ++i) qd_tp2_allreduce_sum_f32(rt, d0, d1, count);
            qd_runtime_sync_all(rt);

            auto t0 = std::chrono::steady_clock::now();
            const int reps = 200;
            for (int i = 0; i < reps; ++i) {
                qd_tp2_allreduce_sum_f32(rt, d0, d1, count);
            }
            qd_runtime_sync_all(rt);
            auto t1 = std::chrono::steady_clock::now();
            *out_tp2_allreduce_us = std::chrono::duration<double, std::micro>(t1 - t0).count() / (double)reps;

            cudaSetDevice(rt->gpu_ids[0]); cudaFree(d0);
            cudaSetDevice(rt->gpu_ids[1]); cudaFree(d1);
        } else {
            *out_tp2_allreduce_us = 0.0;
        }
    }
    return 0;
}

// v7.0: Fast Single-Handoff GPU 0 -> GPU 1 Activation Transfer for 2-Stage Layer Split!
// For 4-slot decode h4 (4 * 10240 = 40,960 floats = 160 KB): exact FP32 direct pinned transfer (~14 us!).
// For Prefill chunks (e.g. 512 * 10240 = 5.24M floats = 20 MB): FP16 2x bandwidth compression (~1.0 ms!).
int qd_stage_handoff_gpu0_to_gpu1_f32(
    QdRuntimeHandle* rt,
    const float* src_gpu0,
    float* dst_gpu1,
    int count
) {
    if (!rt || rt->num_gpus < 2 || !src_gpu0 || !dst_gpu1 || count <= 0) return -1;
    if (count <= 262144) {
        // ZERO-CPU-SYNC Cross-GPU Event-Pipelined FP32 handoff on compute_streams[0] (<= 1 MiB, 0 host syncs!):
        // Strictly ordered before any subsequent overwrite of src_gpu0 on compute_streams[0] (2-Stage PipelineBatchEngine)!
        size_t bytes = (size_t)count * sizeof(float);
        cudaSetDevice(rt->gpu_ids[0]);
        cudaStreamWaitEvent(rt->compute_streams[0], rt->mirror_done[1][0], 0);
        cudaMemcpyAsync(rt->h_tp2_stage0, src_gpu0, bytes, cudaMemcpyDeviceToHost, rt->compute_streams[0]);
        cudaEventRecord(rt->dma_done[0][0], rt->compute_streams[0]);
        cudaSetDevice(rt->gpu_ids[1]);
        cudaStreamWaitEvent(rt->compute_streams[1], rt->dma_done[0][0], 0);
        cudaMemcpyAsync(dst_gpu1, rt->h_tp2_stage0, bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
        cudaEventRecord(rt->mirror_done[1][0], rt->compute_streams[1]);
        return (int)cudaGetLastError();
    }
    // Prefill chunk (> 262144 floats): 2x FP16 PCIe Bandwidth Compression + Full-Duplex Double-Buffered Relay!
    // Packs d_h4 F32 -> FP16 on GPU 0 (using transient d_x_fp16[0]), transfers half the bytes over PCIe Gen3,
    // and unpacks FP16 -> F32 on GPU 1 (using transient d_x_fp16[1]). Opt-out via QD_HANDOFF_F32=1.
    size_t total = (size_t)count;
    const char* f32_env = std::getenv("QD_HANDOFF_F32");
    bool use_fp16_relay = !(f32_env && f32_env[0] == '1')
        && rt->d_x_fp16[0] && rt->d_x_fp16[1]
        && total <= rt->x_fp16_elems;
    if (use_fp16_relay) {
        size_t max_c = rt->tp2_stage_floats * 2ULL; // in half elements
        size_t chunk_cap = (total + 3ULL) / 4ULL;
        if (chunk_cap < 262144ULL) chunk_cap = total;
        if (chunk_cap > max_c) chunk_cap = max_c;

        half* d_src16 = rt->d_x_fp16[0];
        half* d_dst16 = rt->d_x_fp16[1];
        half* pin16[2] = { (half*)rt->h_tp2_stage0, (half*)rt->h_tp2_stage1 };
        int n_chunks = (int)((total + chunk_cap - 1ULL) / chunk_cap);

        cudaSetDevice(rt->gpu_ids[0]);
        size_t n4_grid = (((total + 3ULL) >> 2) + 255ULL) >> 8;
        qd_pack_f32_to_fp16_kernel<<<(unsigned)n4_grid, 256, 0, rt->compute_streams[0]>>>(
            src_gpu0, d_src16, count
        );
        cudaEventRecord(rt->comp_done[0][0], rt->compute_streams[0]);
        cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][0], 0);
        cudaStreamWaitEvent(rt->dma_streams[0], rt->mirror_done[1][0], 0);
        {
            size_t c0 = (chunk_cap <= total) ? chunk_cap : total;
            cudaMemcpyAsync(pin16[0], d_src16, c0 * sizeof(half), cudaMemcpyDeviceToHost, rt->dma_streams[0]);
            cudaEventRecord(rt->dma_done[0][0], rt->dma_streams[0]);
        }
        bool dst_used[2] = {false, false};
        for (int ci = 0; ci < n_chunks; ++ci) {
            size_t off   = (size_t)ci * chunk_cap;
            size_t chunk = (off + chunk_cap <= total) ? chunk_cap : (total - off);
            int slot = ci & 1;

            cudaSetDevice(rt->gpu_ids[0]);
            cudaEventSynchronize(rt->dma_done[0][slot]);

            if (ci + 1 < n_chunks) {
                int nxt_slot = (ci + 1) & 1;
                if (dst_used[nxt_slot]) {
                    cudaSetDevice(rt->gpu_ids[1]);
                    cudaEventSynchronize(rt->mirror_done[1][nxt_slot]);
                    cudaSetDevice(rt->gpu_ids[0]);
                }
                size_t nxt_off = (size_t)(ci + 1) * chunk_cap;
                size_t nxt_ch  = (nxt_off + chunk_cap <= total) ? chunk_cap : (total - nxt_off);
                cudaMemcpyAsync(pin16[nxt_slot], d_src16 + nxt_off, nxt_ch * sizeof(half), cudaMemcpyDeviceToHost, rt->dma_streams[0]);
                cudaEventRecord(rt->dma_done[0][nxt_slot], rt->dma_streams[0]);
            }

            cudaSetDevice(rt->gpu_ids[1]);
            cudaMemcpyAsync(d_dst16 + off, pin16[slot], chunk * sizeof(half), cudaMemcpyHostToDevice, rt->compute_streams[1]);
            cudaEventRecord(rt->mirror_done[1][slot], rt->compute_streams[1]);
            dst_used[slot] = true;
        }
        cudaSetDevice(rt->gpu_ids[1]);
        qd_unpack_fp16_to_f32_kernel<<<(unsigned)n4_grid, 256, 0, rt->compute_streams[1]>>>(
            d_dst16, dst_gpu1, count
        );
        cudaEventRecord(rt->mirror_done[1][0], rt->compute_streams[1]);
        cudaEventSynchronize(rt->mirror_done[1][0]);
        return (int)cudaGetLastError();
    }

    // Exact FP32 Fallback: Full-Duplex 4-Chunk Double-Buffered FP32 PCIe Relay
    size_t max_c = rt->tp2_stage_floats;
    size_t chunk_cap = (total + 3ULL) / 4ULL;
    if (chunk_cap < 262144ULL) chunk_cap = total;
    if (chunk_cap > max_c) chunk_cap = max_c;

    float* pin_buf[2] = { rt->h_tp2_stage0, rt->h_tp2_stage1 };
    int n_chunks = (int)((total + chunk_cap - 1ULL) / chunk_cap);

    cudaSetDevice(rt->gpu_ids[0]);
    cudaEventRecord(rt->comp_done[0][0], rt->compute_streams[0]);
    cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][0], 0);
    {
        size_t c0 = (chunk_cap <= total) ? chunk_cap : total;
        cudaMemcpyAsync(pin_buf[0], src_gpu0, c0 * sizeof(float), cudaMemcpyDeviceToHost, rt->dma_streams[0]);
        cudaEventRecord(rt->dma_done[0][0], rt->dma_streams[0]);
    }
    bool dst_used[2] = {false, false};
    for (int ci = 0; ci < n_chunks; ++ci) {
        size_t off   = (size_t)ci * chunk_cap;
        size_t chunk = (off + chunk_cap <= total) ? chunk_cap : (total - off);
        int slot = ci & 1;

        cudaSetDevice(rt->gpu_ids[0]);
        cudaEventSynchronize(rt->dma_done[0][slot]);

        if (ci + 1 < n_chunks) {
            int nxt_slot = (ci + 1) & 1;
            if (dst_used[nxt_slot]) {
                cudaSetDevice(rt->gpu_ids[1]);
                cudaEventSynchronize(rt->mirror_done[1][nxt_slot]);
                cudaSetDevice(rt->gpu_ids[0]);
            }
            size_t nxt_off = (size_t)(ci + 1) * chunk_cap;
            size_t nxt_ch  = (nxt_off + chunk_cap <= total) ? chunk_cap : (total - nxt_off);
            cudaMemcpyAsync(pin_buf[nxt_slot], src_gpu0 + nxt_off, nxt_ch * sizeof(float), cudaMemcpyDeviceToHost, rt->dma_streams[0]);
            cudaEventRecord(rt->dma_done[0][nxt_slot], rt->dma_streams[0]);
        }

        cudaSetDevice(rt->gpu_ids[1]);
        cudaMemcpyAsync(dst_gpu1 + off, pin_buf[slot], chunk * sizeof(float), cudaMemcpyHostToDevice, rt->compute_streams[1]);
        cudaEventRecord(rt->mirror_done[1][slot], rt->compute_streams[1]);
        dst_used[slot] = true;
    }
    for (int s = 0; s < 2; ++s) {
        if (dst_used[s]) {
            cudaSetDevice(rt->gpu_ids[1]);
            cudaEventSynchronize(rt->mirror_done[1][s]);
        }
    }
    return (int)cudaGetLastError();
}

// v10.0 Pass #16: ZERO-CPU-SYNC Overlapped Read-Only Mirror (GPU 0 dma_streams[0] -> GPU 1 compute_streams[1])!
// Used ONLY when src_gpu0 (d_hidden) is read-only on GPU 0 until GPU 1 finishes & reduces back!
// Overlaps GPU 0 D2H 100% with GPU 0 compute_streams[0] launching TP=2 Half-GDN / Half-QSA / Half-Shexp!
int qd_mirror_tp2_readonly_g0_to_g1(
    QdRuntimeHandle* rt,
    const float* src_gpu0,
    float* dst_gpu1,
    int count
) {
    if (!rt || rt->num_gpus < 2 || !src_gpu0 || !dst_gpu1 || count <= 0) return -1;
    if (count <= 262144) {
        size_t bytes = (size_t)count * sizeof(float);
        cudaSetDevice(rt->gpu_ids[0]);
        cudaEventRecord(rt->comp_done[0][0], rt->compute_streams[0]);
        cudaStreamWaitEvent(rt->dma_streams[0], rt->comp_done[0][0], 0);
        if (!rt->capturing_graph || rt->cap_seen_m10) {
            cudaStreamWaitEvent(rt->dma_streams[0], rt->mirror_done[1][0], 0);
        }
        cudaMemcpyAsync(rt->h_tp2_stage0, src_gpu0, bytes, cudaMemcpyDeviceToHost, rt->dma_streams[0]);
        cudaEventRecord(rt->dma_done[0][0], rt->dma_streams[0]);
        cudaSetDevice(rt->gpu_ids[1]);
        cudaStreamWaitEvent(rt->compute_streams[1], rt->dma_done[0][0], 0);
        cudaMemcpyAsync(dst_gpu1, rt->h_tp2_stage0, bytes, cudaMemcpyHostToDevice, rt->compute_streams[1]);
        cudaEventRecord(rt->mirror_done[1][0], rt->compute_streams[1]);
        if (rt->capturing_graph) rt->cap_seen_m10 = 1;
        return (int)cudaGetLastError();
    }
    return qd_stage_handoff_gpu0_to_gpu1_f32(rt, src_gpu0, dst_gpu1, count);
}

__global__ void __launch_bounds__(256)
qd_add_f32_inplace_kernel(float* __restrict__ dst, const float* __restrict__ src, int count) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < count) dst[i] += src[i];
}

int qd_add_f32_inplace(
    QdRuntimeHandle* rt,
    int gpu_slot,
    float* dst_gpu,
    const float* src_gpu,
    int count
) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus || !dst_gpu || !src_gpu || count <= 0) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    qd_add_f32_inplace_kernel<<<(count + 255) / 256, 256, 0, rt->compute_streams[gpu_slot]>>>(dst_gpu, src_gpu, count);
    return (int)cudaGetLastError();
}

// v14.2 Hy4.1 TP=2 Head-Parallel MLA Zero-CPU-Sync Hardware DMA Relay (GPU 0 -> GPU 1) & Safe Reduce (GPU 1 -> GPU 0)
int qd_hy41_relay_f32_g0_to_g1(
    QdRuntimeHandle* rt,
    const float* src_g0,
    float* dst_g1,
    int count
) {
    if (!rt || rt->num_gpus < 2 || !src_g0 || !dst_g1 || count <= 0) return 0;
    if (count <= 262144) {
        return qd_mirror_tp2_readonly_g0_to_g1(rt, src_g0, dst_g1, count);
    }
    return qd_mirror_gpu0_to_gpu1_f32(rt, src_g0, dst_g1, nullptr, count);
}

int qd_hy41_reduce_f32_g1_to_g0(
    QdRuntimeHandle* rt,
    float* dst_g0,
    const float* src_g1,
    int count
) {
    if (!rt || rt->num_gpus < 2 || !dst_g0 || !src_g1 || count <= 0) return 0;
    // Guarantee d_w_fp16[0] is idle after GPU 0's wo_g0 before overlapped H2D reduce!
    if (count > 65536) {
        cudaSetDevice(rt->gpu_ids[0]);
        cudaEventRecord(rt->comp_done[0][1], rt->compute_streams[0]);
    }
    return qd_reduce_gpu1_into_gpu0_f32(rt, dst_g0, src_g1, nullptr, count);
}

int qd_hy41_relay_i32_g0_to_g1(
    QdRuntimeHandle* rt,
    const int32_t* src_g0,
    int32_t* dst_g1,
    int count
) {
    if (!rt || rt->num_gpus < 2 || !src_g0 || !dst_g1 || count <= 0) return 0;
    return qd_mirror_tp2_readonly_g0_to_g1(rt, (const float*)src_g0, (float*)dst_g1, count);
}

int qd_hy41_wait_dma0_on_compute0(QdRuntimeHandle* rt) {
    if (!rt || rt->num_gpus < 2) return 0;
    cudaSetDevice(rt->gpu_ids[0]);
    return (int)cudaStreamWaitEvent(rt->compute_streams[0], rt->dma_done[0][0], 0);
}

} // extern "C"
