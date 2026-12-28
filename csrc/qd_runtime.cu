// QiangDong v1.0.0 — Multi-GPU Volta Runtime Manager (VRAM, Pinned Staging, Interleaved Dual-DMA)

#include "qd_common.cuh"
#include <cstdlib>
#include <cstring>
#include <cstdio>
#include <cctype>
#include <thread>
#ifdef __linux__
#include <sched.h>
#endif

static void qd_pin_thread_to_gpu_numa(int device_id) {
#ifdef __linux__
    char bdf[64] = {0};
    if (cudaDeviceGetPCIBusId(bdf, (int)sizeof(bdf), device_id) != cudaSuccess) return;
    for (char* p = bdf; *p; ++p) *p = (char)std::tolower((unsigned char)*p);
    const char* bdf_s = (std::strncmp(bdf, "00000000:", 9) == 0) ? (bdf + 4) : bdf;
    char path[128];
    std::snprintf(path, sizeof(path), "/sys/bus/pci/devices/%s/local_cpulist", bdf_s);
    FILE* f = std::fopen(path, "r");
    if (!f) return;
    char line[128] = {0};
    bool ok = (std::fgets(line, (int)sizeof(line), f) != nullptr);
    std::fclose(f);
    if (!ok) return;
    // Pin to the first contiguous physical-core range (e.g., "0-11" or "12-23") to avoid SMT sibling contention.
    int a = -1, b = -1;
    if (std::sscanf(line, "%d-%d", &a, &b) == 2 && a >= 0 && b >= a && b < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        for (int cpu = a; cpu <= b; ++cpu) CPU_SET(cpu, &set);
        sched_setaffinity(0, sizeof(set), &set);
    } else if (std::sscanf(line, "%d", &a) == 1 && a >= 0 && a < CPU_SETSIZE) {
        cpu_set_t set;
        CPU_ZERO(&set);
        CPU_SET(a, &set);
        sched_setaffinity(0, sizeof(set), &set);
    }
#else
    (void)device_id;
#endif
}

extern "C" {

int qd_get_device_count(int* out_count) {
    if (!out_count) return -1;
    return (int)cudaGetDeviceCount(out_count);
}

int qd_get_device_info(int device_id, QdDeviceInfo* out_info) {
    if (!out_info) return -1;
    cudaDeviceProp p{};
    cudaError_t err = cudaGetDeviceProperties(&p, device_id);
    if (err != cudaSuccess) return (int)err;

    size_t free_b = 0, total_b = 0;
    cudaSetDevice(device_id);
    cudaMemGetInfo(&free_b, &total_b);

    out_info->device_id = device_id;
    out_info->major = p.major;
    out_info->minor = p.minor;
    out_info->sm_count = p.multiProcessorCount;
    out_info->pci_bus_id = p.pciBusID;
    out_info->total_mem_bytes = (uint64_t)total_b;
    out_info->free_mem_bytes = (uint64_t)free_b;
    std::strncpy(out_info->name, p.name, sizeof(out_info->name) - 1);
    out_info->name[sizeof(out_info->name) - 1] = '\0';
    return 0;
}

int qd_get_mem_info(QdRuntimeHandle* rt, int gpu_slot, uint64_t* out_free, uint64_t* out_total) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t f = 0, t = 0;
    cudaError_t err = cudaMemGetInfo(&f, &t);
    if (err != cudaSuccess) return (int)err;
    if (out_free) *out_free = (uint64_t)f;
    if (out_total) *out_total = (uint64_t)t;
    return 0;
}

int qd_runtime_sync_gpu(QdRuntimeHandle* rt, int gpu_slot) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaError_t e = cudaStreamSynchronize(rt->compute_streams[gpu_slot]);
    if (e != cudaSuccess) return (int)e;
    if (rt->moe_stream2[gpu_slot]) {
        e = cudaStreamSynchronize(rt->moe_stream2[gpu_slot]);
        if (e != cudaSuccess) return (int)e;
    }
    return (int)cudaStreamSynchronize(rt->dma_streams[gpu_slot]);
}

QdRuntimeHandle* qd_runtime_init(int num_gpus, const int* gpu_ids) {
    if (num_gpus <= 0 || num_gpus > 4 || !gpu_ids) return nullptr;
    QdRuntimeHandle* rt = (QdRuntimeHandle*)std::calloc(1, sizeof(QdRuntimeHandle));
    if (!rt) return nullptr;

    rt->num_gpus = num_gpus;
    for (int i = 0; i < num_gpus; ++i) {
        rt->gpu_ids[i] = gpu_ids[i];
        if (cudaSetDevice(gpu_ids[i]) != cudaSuccess) {
            qd_runtime_destroy(rt);
            return nullptr;
        }
        int prio_lo = 0, prio_hi = 0;
        cudaDeviceGetStreamPriorityRange(&prio_lo, &prio_hi);
        cudaStreamCreateWithFlags(&rt->compute_streams[i], cudaStreamNonBlocking);
        cudaStreamCreateWithFlags(&rt->moe_stream2[i], cudaStreamNonBlocking);
        cudaStreamCreateWithPriority(&rt->dma_streams[i], cudaStreamNonBlocking, prio_hi);
        cudaEventCreateWithFlags(&rt->dma_done[i][0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&rt->dma_done[i][1], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&rt->comp_done[i][0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&rt->comp_done[i][1], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&rt->mirror_done[i][0], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&rt->mirror_done[i][1], cudaEventDisableTiming);
        for (int r = 0; r < 8; ++r) {
            cudaEventCreateWithFlags(&rt->dma_ring_done[i][r], cudaEventDisableTiming);
        }
        cudaEventCreateWithFlags(&rt->pref_done[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&rt->moe_comp_done[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&rt->moe2_start[i], cudaEventDisableTiming);
        cudaEventCreateWithFlags(&rt->moe2_done[i], cudaEventDisableTiming);
        rt->moe_comp_recorded[i] = 0;
        cublasCreate(&rt->cublas[i]);
        cublasSetStream(rt->cublas[i], rt->compute_streams[i]);
        cublasSetMathMode(rt->cublas[i], CUBLAS_TENSOR_OP_MATH);
        cublasCreate(&rt->moe_cublas2[i]);
        cublasSetStream(rt->moe_cublas2[i], rt->moe_stream2[i]);
        cublasSetMathMode(rt->moe_cublas2[i], CUBLAS_TENSOR_OP_MATH);
    }

    // Per-GPU FP16 dequant & HMMA QSA/MoE scratch (64 MiB d_w_fp16 + 112 MiB d_x_fp16 -> Layer-Major M=2048 MoE!)
    rt->w_fp16_elems = 32ULL * 1024ULL * 1024ULL;
    rt->x_fp16_elems = 56ULL * 1024ULL * 1024ULL;
    for (int i = 0; i < num_gpus; ++i) {
        cudaSetDevice(gpu_ids[i]);
        cudaMalloc(&rt->d_w_fp16[i], rt->w_fp16_elems * sizeof(half));
        cudaMalloc(&rt->d_x_fp16[i], rt->x_fp16_elems * sizeof(half));
        // Warm up cuBLAS StridedBatched Tensor-Op FP16-output & FP32-output SASS modules once at init
        // so the very first pp512 / serve request never pays a ~70 ms lazy-load JIT stall!
        cudaMemsetAsync(rt->d_w_fp16[i], 0, 16384, rt->compute_streams[i]);
        cudaMemsetAsync(rt->d_x_fp16[i], 0, 16384, rt->compute_streams[i]);
        float alpha = 1.0f, beta = 0.0f;
        cublasGemmStridedBatchedEx(
            rt->cublas[i], CUBLAS_OP_T, CUBLAS_OP_N,
            16, 16, 16, &alpha,
            rt->d_x_fp16[i], CUDA_R_16F, 16, 256,
            rt->d_x_fp16[i] + 512, CUDA_R_16F, 16, 256,
            &beta,
            rt->d_w_fp16[i], CUDA_R_16F, 16, 256,
            2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
        cublasGemmStridedBatchedEx(
            rt->cublas[i], CUBLAS_OP_N, CUBLAS_OP_N,
            16, 16, 16, &alpha,
            rt->d_x_fp16[i], CUDA_R_16F, 16, 256,
            rt->d_w_fp16[i], CUDA_R_16F, 16, 256,
            &beta,
            (float*)(rt->d_x_fp16[i] + 1024), CUDA_R_32F, 16, 256,
            2, CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP
        );
    }

    // Per-GPU Split-K FlashDecoding (M<=8, up to 80 splits = exact 2x80 Volta SMs for 512K!) & GPU Argmax scratch
    for (int i = 0; i < num_gpus; ++i) {
        cudaSetDevice(gpu_ids[i]);
        cudaMalloc(&rt->d_attn_split_o[i],  8ULL * 24ULL * 80ULL * 256ULL * sizeof(float));
        cudaMalloc(&rt->d_attn_split_ml[i], 2ULL * 8ULL * 24ULL * 80ULL * sizeof(float));
        cudaMalloc(&rt->d_argmax_vals[i],   20480ULL * sizeof(float));
        cudaMalloc(&rt->d_argmax_idxs[i],   16384ULL * sizeof(uint32_t));
    }

    // Attempt P2P enable for dual-GPU
    rt->p2p_enabled = 0;
    if (num_gpus >= 2) {
        int c01 = 0, c10 = 0;
        cudaDeviceCanAccessPeer(&c01, gpu_ids[0], gpu_ids[1]);
        cudaDeviceCanAccessPeer(&c10, gpu_ids[1], gpu_ids[0]);
        if (c01 && c10) {
            cudaSetDevice(gpu_ids[0]);
            cudaError_t e0 = cudaDeviceEnablePeerAccess(gpu_ids[1], 0);
            cudaSetDevice(gpu_ids[1]);
            cudaError_t e1 = cudaDeviceEnablePeerAccess(gpu_ids[0], 0);
            if ((e0 == cudaSuccess || e0 == cudaErrorPeerAccessAlreadyEnabled) &&
                (e1 == cudaSuccess || e1 == cudaErrorPeerAccessAlreadyEnabled)) {
                rt->p2p_enabled = 1;
            }
            cudaGetLastError();
        }
    }

    // Do NOT pin main thread to 12 cores (24-core OpenMP CPU cold MoE inherits main thread's affinity mask!).
    // 44 MiB portable+mapped zero-copy pinned staging buffers for cross-QPI collectives!
    // 44 MiB x2 NUMA-Pinned Zero-Copy Staging Buffers for Dual-GPU Prefill/TP2/Handoff:
    //   - h_tp2_stage0 allocated & first-touched on GPU 0's local NUMA node (Socket 0 DDR3!)
    //   - h_tp2_stage1 allocated & first-touched on GPU 1's local NUMA node (Socket 1 DDR3!)
    // Eliminates single-socket DDR3 contention & guarantees deterministic 2x PCIe relay bandwidth (zero numactl needed!).
    rt->tp2_stage_floats = 11 * 1024 * 1024;
    {
        std::thread t0([rt]() {
            qd_pin_thread_to_gpu_numa(rt->gpu_ids[0]);
            cudaSetDevice(rt->gpu_ids[0]);
            cudaHostAlloc(&rt->h_tp2_stage0, rt->tp2_stage_floats * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
            if (rt->h_tp2_stage0) std::memset(rt->h_tp2_stage0, 0, rt->tp2_stage_floats * sizeof(float));
        });
        std::thread t1([rt]() {
            int g1 = (rt->num_gpus >= 2) ? rt->gpu_ids[1] : rt->gpu_ids[0];
            qd_pin_thread_to_gpu_numa(g1);
            cudaSetDevice(g1);
            cudaHostAlloc(&rt->h_tp2_stage1, rt->tp2_stage_floats * sizeof(float), cudaHostAllocPortable | cudaHostAllocMapped);
            if (rt->h_tp2_stage1) std::memset(rt->h_tp2_stage1, 0, rt->tp2_stage_floats * sizeof(float));
        });
        t0.join();
        t1.join();
    }

    // 32 MiB per-GPU NUMA-LOCAL pinned DMA buffer + 4 MiB small H2D ring (allocated on GPU i's NUMA node!)
    rt->cold_pin_bytes  = 32 * 1024 * 1024;
    rt->small_pin_bytes = 4 * 1024 * 1024;
    for (int i = 0; i < num_gpus; ++i) {
        std::thread alloc_th([rt, i]() {
            qd_pin_thread_to_gpu_numa(rt->gpu_ids[i]);
            cudaSetDevice(rt->gpu_ids[i]);
            cudaHostAlloc(&rt->h_cold_pin[i], rt->cold_pin_bytes, cudaHostAllocPortable);
            if (rt->h_cold_pin[i]) std::memset(rt->h_cold_pin[i], 0, rt->cold_pin_bytes);
            cudaHostAlloc(&rt->h_small_pin[i], rt->small_pin_bytes, cudaHostAllocPortable);
            if (rt->h_small_pin[i]) std::memset(rt->h_small_pin[i], 0, rt->small_pin_bytes);
        });
        alloc_th.join();
        rt->cold_pin_cursor[i] = 0;
        rt->small_pin_cursor[i] = 0;
    }
    return rt;
}

void qd_runtime_destroy(QdRuntimeHandle* rt) {
    if (!rt) return;
    if (rt->h_tp2_stage0) cudaFreeHost(rt->h_tp2_stage0);
    if (rt->h_tp2_stage1) cudaFreeHost(rt->h_tp2_stage1);
    for (int i = 0; i < rt->num_gpus; ++i) {
        if (rt->h_cold_pin[i]) cudaFreeHost(rt->h_cold_pin[i]);
        if (rt->h_small_pin[i]) cudaFreeHost(rt->h_small_pin[i]);
        cudaSetDevice(rt->gpu_ids[i]);
        if (rt->d_attn_split_o[i]) cudaFree(rt->d_attn_split_o[i]);
        if (rt->d_attn_split_ml[i]) cudaFree(rt->d_attn_split_ml[i]);
        if (rt->d_argmax_vals[i]) cudaFree(rt->d_argmax_vals[i]);
        if (rt->d_argmax_idxs[i]) cudaFree(rt->d_argmax_idxs[i]);
        if (rt->d_w_fp16[i]) cudaFree(rt->d_w_fp16[i]);
        if (rt->d_x_fp16[i]) cudaFree(rt->d_x_fp16[i]);
        if (rt->cublas[i]) cublasDestroy(rt->cublas[i]);
        if (rt->moe_cublas2[i]) cublasDestroy(rt->moe_cublas2[i]);
        if (rt->dma_done[i][0]) cudaEventDestroy(rt->dma_done[i][0]);
        if (rt->dma_done[i][1]) cudaEventDestroy(rt->dma_done[i][1]);
        if (rt->comp_done[i][0]) cudaEventDestroy(rt->comp_done[i][0]);
        if (rt->comp_done[i][1]) cudaEventDestroy(rt->comp_done[i][1]);
        if (rt->mirror_done[i][0]) cudaEventDestroy(rt->mirror_done[i][0]);
        if (rt->mirror_done[i][1]) cudaEventDestroy(rt->mirror_done[i][1]);
        for (int r = 0; r < 8; ++r) {
            if (rt->dma_ring_done[i][r]) cudaEventDestroy(rt->dma_ring_done[i][r]);
        }
        if (rt->pref_done[i]) cudaEventDestroy(rt->pref_done[i]);
        if (rt->moe_comp_done[i]) cudaEventDestroy(rt->moe_comp_done[i]);
        if (rt->moe2_start[i]) cudaEventDestroy(rt->moe2_start[i]);
        if (rt->moe2_done[i]) cudaEventDestroy(rt->moe2_done[i]);
        if (rt->compute_streams[i]) cudaStreamDestroy(rt->compute_streams[i]);
        if (rt->moe_stream2[i]) cudaStreamDestroy(rt->moe_stream2[i]);
        if (rt->dma_streams[i]) cudaStreamDestroy(rt->dma_streams[i]);
    }
    std::free(rt);
}

int qd_runtime_sync_all(QdRuntimeHandle* rt) {
    if (!rt) return -1;
    for (int i = 0; i < rt->num_gpus; ++i) {
        cudaSetDevice(rt->gpu_ids[i]);
        cudaError_t e = cudaStreamSynchronize(rt->compute_streams[i]);
        if (e != cudaSuccess) return (int)e;
        if (rt->moe_stream2[i]) {
            e = cudaStreamSynchronize(rt->moe_stream2[i]);
            if (e != cudaSuccess) return (int)e;
        }
        e = cudaStreamSynchronize(rt->dma_streams[i]);
        if (e != cudaSuccess) return (int)e;
    }
    return 0;
}

int qd_runtime_p2p_enabled(const QdRuntimeHandle* rt) {
    return rt ? rt->p2p_enabled : 0;
}

void* qd_malloc_gpu(QdRuntimeHandle* rt, int gpu_slot, size_t bytes) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return nullptr;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    void* ptr = nullptr;
    if (cudaMalloc(&ptr, bytes) != cudaSuccess) return nullptr;
    return ptr;
}

void qd_free_gpu(QdRuntimeHandle* rt, int gpu_slot, void* ptr) {
    if (!rt || !ptr || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaFree(ptr);
}

void* qd_malloc_pinned(size_t bytes) {
    void* ptr = nullptr;
    if (cudaHostAlloc(&ptr, bytes, cudaHostAllocPortable) != cudaSuccess) return nullptr;
    return ptr;
}

void qd_free_pinned(void* ptr) {
    if (ptr) cudaFreeHost(ptr);
}

int qd_memcpy_h2d(QdRuntimeHandle* rt, int gpu_slot, void* dst_gpu, const void* src_host, size_t bytes, int async_dma) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    if (async_dma) {
        return (int)cudaMemcpyAsync(dst_gpu, src_host, bytes, cudaMemcpyHostToDevice, rt->dma_streams[gpu_slot]);
    }
    // Zero-Stall Race-Free Pinned Ring for small H2D uploads (<= 1 MiB: emb_host, d_pos, d_tok_idx, d_tok_w)!
    size_t aligned = (bytes + 255ULL) & ~255ULL;
    if (bytes > 0 && aligned <= (rt->small_pin_bytes >> 2) && rt->h_small_pin[gpu_slot]) {
        if (rt->small_pin_cursor[gpu_slot] + aligned > rt->small_pin_bytes) {
            cudaStreamSynchronize(rt->compute_streams[gpu_slot]);
            rt->small_pin_cursor[gpu_slot] = 0;
        }
        uint8_t* p = rt->h_small_pin[gpu_slot] + rt->small_pin_cursor[gpu_slot];
        rt->small_pin_cursor[gpu_slot] += aligned;
        std::memcpy(p, src_host, bytes);
        return (int)cudaMemcpyAsync(dst_gpu, p, bytes, cudaMemcpyHostToDevice, rt->compute_streams[gpu_slot]);
    }
    cudaError_t e = cudaMemcpyAsync(dst_gpu, src_host, bytes, cudaMemcpyHostToDevice, rt->compute_streams[gpu_slot]);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(rt->compute_streams[gpu_slot]);
}

int qd_memcpy_h2d_nosync(QdRuntimeHandle* rt, int gpu_slot, void* dst_gpu, const void* src_host, size_t bytes) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    if (bytes == 0) return 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    return (int)cudaMemcpyAsync(dst_gpu, src_host, bytes, cudaMemcpyHostToDevice, rt->compute_streams[gpu_slot]);
}

int qd_memcpy_d2h(QdRuntimeHandle* rt, int gpu_slot, void* dst_host, const void* src_gpu, size_t bytes) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaError_t e = cudaMemcpyAsync(dst_host, src_gpu, bytes, cudaMemcpyDeviceToHost, rt->compute_streams[gpu_slot]);
    if (e != cudaSuccess) return (int)e;
    return (int)cudaStreamSynchronize(rt->compute_streams[gpu_slot]);
}

int qd_memcpy_d2h_nosync(QdRuntimeHandle* rt, int gpu_slot, void* dst_host, const void* src_gpu, size_t bytes) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    if (bytes == 0) return 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    return (int)cudaMemcpyAsync(dst_host, src_gpu, bytes, cudaMemcpyDeviceToHost, rt->compute_streams[gpu_slot]);
}

int qd_memcpy_d2d(QdRuntimeHandle* rt, int gpu_slot, void* dst_gpu, const void* src_gpu, size_t bytes) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    return (int)cudaMemcpyAsync(dst_gpu, src_gpu, bytes, cudaMemcpyDeviceToDevice, rt->compute_streams[gpu_slot]);
}

int qd_memset_gpu(QdRuntimeHandle* rt, int gpu_slot, void* dst_gpu, int value, size_t bytes) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    return (int)cudaMemsetAsync(dst_gpu, value, bytes, rt->compute_streams[gpu_slot]);
}

int qd_upload_cold_via_pinned(QdRuntimeHandle* rt, int gpu_slot, void* dst_gpu, const void* src_pageable, size_t bytes) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus || !dst_gpu || !src_pageable) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    size_t aligned = (bytes + 4095ULL) & ~4095ULL;
    if (aligned <= rt->cold_pin_bytes && rt->h_cold_pin[gpu_slot]) {
        if (rt->cold_pin_cursor[gpu_slot] + aligned > rt->cold_pin_bytes) {
            cudaStreamSynchronize(rt->compute_streams[gpu_slot]);
            rt->cold_pin_cursor[gpu_slot] = 0;
        }
        uint8_t* slot = rt->h_cold_pin[gpu_slot] + rt->cold_pin_cursor[gpu_slot];
        rt->cold_pin_cursor[gpu_slot] += aligned;
        std::memcpy(slot, src_pageable, bytes);
        return (int)cudaMemcpyAsync(dst_gpu, slot, bytes, cudaMemcpyHostToDevice, rt->compute_streams[gpu_slot]);
    }
    return (int)cudaMemcpyAsync(dst_gpu, src_pageable, bytes, cudaMemcpyHostToDevice, rt->compute_streams[gpu_slot]);
}

} // extern "C"

static void run_cold_pipeline_on_gpu(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const QdColdGpuScratch* sc,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* eids, const int32_t* offs, const int32_t* cnts, int num_jobs,
    int H, int FFN
) {
    if (num_jobs <= 0 || !sc) return;
    if (gpu_slot != 0) qd_pin_thread_to_gpu_numa(rt->gpu_ids[gpu_slot]);
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t dma_st  = rt->dma_streams[gpu_slot];
    cudaStream_t comp_st = rt->compute_streams[gpu_slot];

    uint8_t* pin_half[2] = {
        rt->h_cold_pin[gpu_slot],
        rt->h_cold_pin[gpu_slot] + (rt->cold_pin_bytes >> 1)
    };
    const size_t g_al = (gate_exp_bytes + 255ULL) & ~255ULL;
    const size_t u_al = (up_exp_bytes   + 255ULL) & ~255ULL;

    bool slot_in_use[2] = {false, false};
    for (int j = 0; j < num_jobs; ++j) {
        int slot = j & 1;
        int eid  = eids[j];
        int off  = offs[j];
        int cnt  = cnts[j];

        if (slot_in_use[slot]) {
            cudaEventSynchronize(rt->dma_done[gpu_slot][slot]);
            cudaStreamWaitEvent(dma_st, rt->comp_done[gpu_slot][slot], 0);
        }

        uint8_t* p_gate = pin_half[slot];
        uint8_t* p_up   = p_gate + g_al;
        uint8_t* p_down = p_up + u_al;
        std::memcpy(p_gate, gate_raw + (size_t)eid * gate_exp_bytes, gate_exp_bytes);
        std::memcpy(p_up,   up_raw   + (size_t)eid * up_exp_bytes,   up_exp_bytes);
        std::memcpy(p_down, down_raw + (size_t)eid * down_exp_bytes, down_exp_bytes);

        cudaMemcpyAsync(sc->d_cold_gate[slot], p_gate, gate_exp_bytes, cudaMemcpyHostToDevice, dma_st);
        cudaMemcpyAsync(sc->d_cold_up[slot],   p_up,   up_exp_bytes,   cudaMemcpyHostToDevice, dma_st);
        cudaMemcpyAsync(sc->d_cold_down[slot], p_down, down_exp_bytes, cudaMemcpyHostToDevice, dma_st);
        cudaEventRecord(rt->dma_done[gpu_slot][slot], dma_st);

        cudaStreamWaitEvent(comp_st, rt->dma_done[gpu_slot][slot], 0);

        const int32_t* idx_ptr = sc->d_tok_idx + off;
        const float*   w_ptr   = sc->d_tok_w   + off;
        qd_gather_rows_f32(rt, gpu_slot, sc->d_hidden, idx_ptr, sc->d_gather_x, cnt, H);
        qd_linear_forward(rt, gpu_slot, sc->d_cold_gate[slot], gate_dtype, sc->d_gather_x, sc->d_gate, cnt, FFN, H, 0);
        qd_linear_forward(rt, gpu_slot, sc->d_cold_up[slot],   up_dtype,   sc->d_gather_x, sc->d_up,   cnt, FFN, H, 0);
        qd_silu_mul_f32(rt, gpu_slot, sc->d_gate, sc->d_up, sc->d_act, cnt * FFN);
        qd_linear_forward(rt, gpu_slot, sc->d_cold_down[slot], down_dtype, sc->d_act, sc->d_down_out, cnt, H, FFN, 0);
        qd_scatter_add_weighted_f32(rt, gpu_slot, sc->d_down_out, idx_ptr, w_ptr, sc->d_accum, cnt, H);

        cudaEventRecord(rt->comp_done[gpu_slot][slot], comp_st);
        slot_in_use[slot] = true;
    }
}

extern "C" int qd_dispatch_cold_moe_dual_gpu(
    QdRuntimeHandle* rt,
    const QdColdGpuScratch* sc0,
    const QdColdGpuScratch* sc1,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const int32_t* g0_eids, const int32_t* g0_offs, const int32_t* g0_cnts, int g0_num,
    const int32_t* g1_eids, const int32_t* g1_offs, const int32_t* g1_cnts, int g1_num,
    int H, int FFN
) {
    if (!rt) return -1;
    if (rt->num_gpus >= 2 && sc1 && g1_num > 0 && g0_num > 0) {
        std::thread t1(
            run_cold_pipeline_on_gpu, rt, 1, sc1,
            gate_raw, up_raw, down_raw, gate_dtype, up_dtype, down_dtype,
            gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            g1_eids, g1_offs, g1_cnts, g1_num, H, FFN
        );
        run_cold_pipeline_on_gpu(
            rt, 0, sc0,
            gate_raw, up_raw, down_raw, gate_dtype, up_dtype, down_dtype,
            gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            g0_eids, g0_offs, g0_cnts, g0_num, H, FFN
        );
        t1.join();
    } else {
        if (g0_num > 0) {
            run_cold_pipeline_on_gpu(
                rt, 0, sc0,
                gate_raw, up_raw, down_raw, gate_dtype, up_dtype, down_dtype,
                gate_exp_bytes, up_exp_bytes, down_exp_bytes,
                g0_eids, g0_offs, g0_cnts, g0_num, H, FFN
            );
        }
        if (rt->num_gpus >= 2 && sc1 && g1_num > 0) {
            run_cold_pipeline_on_gpu(
                rt, 1, sc1,
                gate_raw, up_raw, down_raw, gate_dtype, up_dtype, down_dtype,
                gate_exp_bytes, up_exp_bytes, down_exp_bytes,
                g1_eids, g1_offs, g1_cnts, g1_num, H, FFN
            );
        }
    }
    return 0;
}

// INTERLEAVED Hot + Cold MoE Worker:
// Issues [Cold_j, Hot_batch] so dma_stream (21.2 GB/s) and compute_stream (Hot + Cold) overlap ~100%!
static void run_interleaved_moe_on_gpu(
    QdRuntimeHandle* rt,
    int gpu_slot,
    const QdColdGpuScratch* sc,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    int gate_dtype, int up_dtype, int down_dtype,
    size_t gate_exp_bytes, size_t up_exp_bytes, size_t down_exp_bytes,
    const QdHotJob* hot_jobs, int hot_num,
    const int32_t* ceids, const int32_t* coffs, const int32_t* ccnts, int cold_num,
    int H, int FFN
) {
    if (!sc || (hot_num <= 0 && cold_num <= 0)) return;
    if (gpu_slot != 0) qd_pin_thread_to_gpu_numa(rt->gpu_ids[gpu_slot]);
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t dma_st  = rt->dma_streams[gpu_slot];
    cudaStream_t comp_st = rt->compute_streams[gpu_slot];

    // Dual-Stream Concurrent Volta HMMA.884 Execution:
    // Stream 0 (compute_streams[g]) and Stream 1 (moe_stream2[g]) run 2 hot experts simultaneously on 80 SMs!
    bool used_s2 = false;
    cudaEventRecord(rt->moe2_start[gpu_slot], comp_st);
    cudaStreamWaitEvent(rt->moe_stream2[gpu_slot], rt->moe2_start[gpu_slot], 0);
    int hot_parity = 0;

    auto finish_s2 = [&]() {
        if (used_s2) {
            cudaEventRecord(rt->moe2_done[gpu_slot], rt->moe_stream2[gpu_slot]);
            cudaStreamWaitEvent(comp_st, rt->moe2_done[gpu_slot], 0);
            used_s2 = false;
        }
    };

    int s2_lim = (sc->max_rows > 0) ? (sc->max_rows >> 1) : 2048;
    auto run_one_hot = [&](const QdHotJob& hj) {
        if (hj.cnt >= 4 && hj.cnt <= s2_lim) {
            int s_idx = hot_parity++ & 1;
            if (s_idx == 1 && !used_s2) {
                cudaEventRecord(rt->moe2_start[gpu_slot], comp_st);
                cudaStreamWaitEvent(rt->moe_stream2[gpu_slot], rt->moe2_start[gpu_slot], 0);
            }
            if (qd_moe_run_expert_fused_hmma(
                    rt, gpu_slot, sc, hj.gate_ptr, hj.up_ptr, hj.down_ptr,
                    gate_dtype, up_dtype, down_dtype, hj.off, hj.cnt, H, FFN, s_idx) == 0) {
                if (s_idx == 1) used_s2 = true;
                return;
            }
        }
        // Fallback path uses full sc->d_up / full scratch -> sync Stream 1 first!
        finish_s2();
        const int32_t* idx_ptr = sc->d_tok_idx + hj.off;
        const float*   w_ptr   = sc->d_tok_w   + hj.off;
        qd_gather_rows_f32(rt, gpu_slot, sc->d_hidden, idx_ptr, sc->d_gather_x, hj.cnt, H);
        qd_linear_forward_ex(rt, gpu_slot, hj.gate_ptr, gate_dtype, sc->d_gather_x, sc->d_gate, hj.cnt, FFN, H, 1.0f, 0, 0);
        qd_linear_forward_ex(rt, gpu_slot, hj.up_ptr,   up_dtype,   sc->d_gather_x, sc->d_up,   hj.cnt, FFN, H, 1.0f, 0, 1);
        qd_silu_mul_f32(rt, gpu_slot, sc->d_gate, sc->d_up, sc->d_act, hj.cnt * FFN);
        qd_linear_forward_ex(rt, gpu_slot, hj.down_ptr, down_dtype, sc->d_act, sc->d_down_out, hj.cnt, H, FFN, 1.0f, 0, 0);
        qd_scatter_add_weighted_f32(rt, gpu_slot, sc->d_down_out, idx_ptr, w_ptr, sc->d_accum, hj.cnt, H);
    };

    if (cold_num <= 0) {
        // Two-pass order: run ALL dual-stream HMMA jobs (cnt >= 4) first with ZERO finish_s2() stalls,
        // then finish_s2() ONCE before the tiny cnt < 4 tail!
        for (int i = 0; i < hot_num; ++i) {
            if (hot_jobs[i].cnt >= 4 && hot_jobs[i].cnt <= s2_lim) run_one_hot(hot_jobs[i]);
        }
        finish_s2();
        for (int i = 0; i < hot_num; ++i) {
            if (hot_jobs[i].cnt < 4 || hot_jobs[i].cnt > s2_lim) run_one_hot(hot_jobs[i]);
        }
        return;
    }

    uint8_t* pin_half[2] = {
        rt->h_cold_pin[gpu_slot],
        rt->h_cold_pin[gpu_slot] + (rt->cold_pin_bytes >> 1)
    };
    const size_t g_al = (gate_exp_bytes + 255ULL) & ~255ULL;
    const size_t u_al = (up_exp_bytes   + 255ULL) & ~255ULL;

    auto start_dma = [&](int j, bool wait_prev_slot) {
        int slot = j & 1;
        int eid  = ceids[j];
        if (wait_prev_slot) {
            cudaEventSynchronize(rt->dma_done[gpu_slot][slot]);
            cudaStreamWaitEvent(dma_st, rt->comp_done[gpu_slot][slot], 0);
        }
        uint8_t* p_gate = pin_half[slot];
        uint8_t* p_up   = p_gate + g_al;
        uint8_t* p_down = p_up + u_al;
        std::memcpy(p_gate, gate_raw + (size_t)eid * gate_exp_bytes, gate_exp_bytes);
        std::memcpy(p_up,   up_raw   + (size_t)eid * up_exp_bytes,   up_exp_bytes);
        std::memcpy(p_down, down_raw + (size_t)eid * down_exp_bytes, down_exp_bytes);
        cudaMemcpyAsync(sc->d_cold_gate[slot], p_gate, gate_exp_bytes, cudaMemcpyHostToDevice, dma_st);
        cudaMemcpyAsync(sc->d_cold_up[slot],   p_up,   up_exp_bytes,   cudaMemcpyHostToDevice, dma_st);
        cudaMemcpyAsync(sc->d_cold_down[slot], p_down, down_exp_bytes, cudaMemcpyHostToDevice, dma_st);
        cudaEventRecord(rt->dma_done[gpu_slot][slot], dma_st);
    };

    // Start Cold #0 DMA immediately while compute_stream burns first hot batch!
    start_dma(0, false);

    int hot_idx = 0;
    int hot_per_cold = (hot_num + cold_num) / (cold_num + 1);
    if (hot_per_cold < 1 && hot_num > 0) hot_per_cold = 1;

    int warm_end = (hot_idx + hot_per_cold < hot_num) ? (hot_idx + hot_per_cold) : hot_num;
    while (hot_idx < warm_end) run_one_hot(hot_jobs[hot_idx++]);

    for (int j = 0; j < cold_num; ++j) {
        if (j + 1 < cold_num) {
            start_dma(j + 1, (j + 1) >= 2);
        }

        int slot = j & 1;
        cudaStreamWaitEvent(comp_st, rt->dma_done[gpu_slot][slot], 0);
        int cnt = ccnts[j];
        int off = coffs[j];
        if (cnt >= 4 && qd_moe_run_expert_fused_hmma(
                rt, gpu_slot, sc, sc->d_cold_gate[slot], sc->d_cold_up[slot], sc->d_cold_down[slot],
                gate_dtype, up_dtype, down_dtype, off, cnt, H, FFN, 0) == 0) {
            // Fused 7-launch HMMA.884 complete!
        } else {
            // Fallback writes sc->d_up (which aliases moe_stream2's upper d_gu_buf) -> sync Stream 1 first!
            finish_s2();
            const int32_t* idx_ptr = sc->d_tok_idx + off;
            const float*   w_ptr   = sc->d_tok_w   + off;
            qd_gather_rows_f32(rt, gpu_slot, sc->d_hidden, idx_ptr, sc->d_gather_x, cnt, H);
            qd_linear_forward_ex(rt, gpu_slot, sc->d_cold_gate[slot], gate_dtype, sc->d_gather_x, sc->d_gate, cnt, FFN, H, 1.0f, 0, 0);
            qd_linear_forward_ex(rt, gpu_slot, sc->d_cold_up[slot],   up_dtype,   sc->d_gather_x, sc->d_up,   cnt, FFN, H, 1.0f, 0, 1);
            qd_silu_mul_f32(rt, gpu_slot, sc->d_gate, sc->d_up, sc->d_act, cnt * FFN);
            qd_linear_forward_ex(rt, gpu_slot, sc->d_cold_down[slot], down_dtype, sc->d_act, sc->d_down_out, cnt, H, FFN, 1.0f, 0, 0);
            qd_scatter_add_weighted_f32(rt, gpu_slot, sc->d_down_out, idx_ptr, w_ptr, sc->d_accum, cnt, H);
        }
        cudaEventRecord(rt->comp_done[gpu_slot][slot], comp_st);

        int h_end = (hot_idx + hot_per_cold < hot_num) ? (hot_idx + hot_per_cold) : hot_num;
        while (hot_idx < h_end) run_one_hot(hot_jobs[hot_idx++]);
    }
    while (hot_idx < hot_num) run_one_hot(hot_jobs[hot_idx++]);
    finish_s2();
}

extern "C" int qd_dispatch_moe_interleaved_dual_gpu(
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
    const float* cpu_x_host, float* cpu_out_host,
    const int32_t* cpu_eids, const int32_t* cpu_offs, const int32_t* cpu_cnts,
    const int32_t* cpu_tok_idx, const float* cpu_tok_w, int cpu_num, int M,
    int H, int FFN
) {
    if (!rt) return -1;
    bool run1 = (rt->num_gpus >= 2 && sc1 && (g1_hot_num > 0 || g1_cold_num > 0));
    bool run0 = (sc0 && (g0_hot_num > 0 || g0_cold_num > 0));
    bool run_cpu = (cpu_num > 0 && cpu_x_host && cpu_out_host);

    // TRUE 3-Way Heterogeneous Execution: GPU 0 + GPU 1 + 24-Core AVX2 CPU in parallel!
    std::thread t_cpu;
    if (run_cpu) {
        t_cpu = std::thread(
            qd_cpu_moe_cold_f32,
            cpu_x_host, cpu_out_host,
            gate_raw, up_raw, down_raw, gate_dtype, up_dtype, down_dtype,
            gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            cpu_eids, cpu_offs, cpu_cnts, cpu_tok_idx, cpu_tok_w,
            cpu_num, M, H, FFN
        );
    }

    if (run0 && run1) {
        std::thread t1(
            run_interleaved_moe_on_gpu, rt, 1, sc1,
            gate_raw, up_raw, down_raw, gate_dtype, up_dtype, down_dtype,
            gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            g1_hot, g1_hot_num, g1_ceids, g1_coffs, g1_ccnts, g1_cold_num, H, FFN
        );
        run_interleaved_moe_on_gpu(
            rt, 0, sc0,
            gate_raw, up_raw, down_raw, gate_dtype, up_dtype, down_dtype,
            gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            g0_hot, g0_hot_num, g0_ceids, g0_coffs, g0_ccnts, g0_cold_num, H, FFN
        );
        t1.join();
    } else if (run0) {
        run_interleaved_moe_on_gpu(
            rt, 0, sc0,
            gate_raw, up_raw, down_raw, gate_dtype, up_dtype, down_dtype,
            gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            g0_hot, g0_hot_num, g0_ceids, g0_coffs, g0_ccnts, g0_cold_num, H, FFN
        );
    } else if (run1) {
        run_interleaved_moe_on_gpu(
            rt, 1, sc1,
            gate_raw, up_raw, down_raw, gate_dtype, up_dtype, down_dtype,
            gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            g1_hot, g1_hot_num, g1_ceids, g1_coffs, g1_ccnts, g1_cold_num, H, FFN
        );
    }

    if (t_cpu.joinable()) t_cpu.join();
    return 0;
}

// =========================================================================
// EXPLOIT #1: ZERO-WAIT BACKGROUND DUAL-PCIe COLD EXPERT LAYER PREFETCHER
// Streams ALL ~120 cold experts of Layer L into GPU 0 & GPU 1 HBM2 VRAM
// concurrently during GPU 0's 21.8 ms gr + gdn/qsa + shexp compute window!
// =========================================================================
struct QdPrefetchWorkerState {
    std::thread th[2];
    bool active[2] = {false, false};
    int32_t eids[2][128];
    int counts[2] = {0, 0};
};
static QdPrefetchWorkerState g_pref_state;

static void run_prefetch_cold_on_gpu(
    QdRuntimeHandle* rt,
    int gpu_slot,
    void* d_pref_gate,
    void* d_pref_up,
    void* d_pref_down,
    const uint8_t* gate_raw,
    const uint8_t* up_raw,
    const uint8_t* down_raw,
    size_t gate_eb, size_t up_eb, size_t down_eb,
    const int32_t* eids, int count
) {
    if (count <= 0) return;
    qd_pin_thread_to_gpu_numa(rt->gpu_ids[gpu_slot]);
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaStream_t dma_st = rt->dma_streams[gpu_slot];

    // Hardware-side wait: never overwrite d_pref_* until previous layer's MoE compute finished reading it!
    if (rt->moe_comp_recorded[gpu_slot]) {
        cudaStreamWaitEvent(dma_st, rt->moe_comp_done[gpu_slot], 0);
    }

    uint8_t* pin_half[2] = {
        rt->h_cold_pin[gpu_slot],
        rt->h_cold_pin[gpu_slot] + (rt->cold_pin_bytes >> 1)
    };
    const size_t g_al = (gate_eb + 255ULL) & ~255ULL;
    const size_t u_al = (up_eb   + 255ULL) & ~255ULL;

    for (int j = 0; j < count; ++j) {
        int slot = j & 1;
        int eid  = eids[j];
        if (j >= 2) {
            cudaEventSynchronize(rt->dma_done[gpu_slot][slot]);
        }
        uint8_t* p_gate = pin_half[slot];
        uint8_t* p_up   = p_gate + g_al;
        uint8_t* p_down = p_up + u_al;
        std::memcpy(p_gate, gate_raw + (size_t)eid * gate_eb, gate_eb);
        std::memcpy(p_up,   up_raw   + (size_t)eid * up_eb,   up_eb);
        std::memcpy(p_down, down_raw + (size_t)eid * down_eb, down_eb);

        cudaMemcpyAsync((uint8_t*)d_pref_gate + (size_t)j * gate_eb, p_gate, gate_eb, cudaMemcpyHostToDevice, dma_st);
        cudaMemcpyAsync((uint8_t*)d_pref_up   + (size_t)j * up_eb,   p_up,   up_eb,   cudaMemcpyHostToDevice, dma_st);
        cudaMemcpyAsync((uint8_t*)d_pref_down + (size_t)j * down_eb, p_down, down_eb, cudaMemcpyHostToDevice, dma_st);
        cudaEventRecord(rt->dma_done[gpu_slot][slot], dma_st);
    }
    cudaEventRecord(rt->pref_done[gpu_slot], dma_st);
}

extern "C" int qd_prefetch_cold_start(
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
) {
    if (!rt || !bufs) return -1;
    // Defensive join if previous prefetch wasn't awaited
    qd_prefetch_cold_wait(rt);

    int c0 = (g0_num > bufs->max_slots_per_gpu) ? bufs->max_slots_per_gpu : g0_num;
    if (c0 > 128) c0 = 128;
    int c1 = (rt->num_gpus >= 2 && g1_num > 0)
        ? ((g1_num > bufs->max_slots_per_gpu) ? bufs->max_slots_per_gpu : g1_num)
        : 0;
    if (c1 > 128) c1 = 128;

    g_pref_state.counts[0] = c0;
    g_pref_state.counts[1] = c1;
    if (c0 > 0 && g0_eids && bufs->d_gate[0]) {
        std::memcpy(g_pref_state.eids[0], g0_eids, (size_t)c0 * sizeof(int32_t));
        g_pref_state.active[0] = true;
        g_pref_state.th[0] = std::thread(
            run_prefetch_cold_on_gpu, rt, 0,
            bufs->d_gate[0], bufs->d_up[0], bufs->d_down[0],
            gate_raw, up_raw, down_raw, gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            g_pref_state.eids[0], c0
        );
    }
    if (c1 > 0 && g1_eids && bufs->d_gate[1]) {
        std::memcpy(g_pref_state.eids[1], g1_eids, (size_t)c1 * sizeof(int32_t));
        g_pref_state.active[1] = true;
        g_pref_state.th[1] = std::thread(
            run_prefetch_cold_on_gpu, rt, 1,
            bufs->d_gate[1], bufs->d_up[1], bufs->d_down[1],
            gate_raw, up_raw, down_raw, gate_exp_bytes, up_exp_bytes, down_exp_bytes,
            g_pref_state.eids[1], c1
        );
    }
    return 0;
}

extern "C" int qd_prefetch_cold_wait(QdRuntimeHandle* rt) {
    if (!rt) return -1;
    for (int g = 0; g < 2; ++g) {
        if (g_pref_state.active[g]) {
            if (g_pref_state.th[g].joinable()) g_pref_state.th[g].join();
            g_pref_state.active[g] = false;
            cudaSetDevice(rt->gpu_ids[g]);
            // Ensure compute_stream[g] waits on GPU for pref_done[g] (ZERO CPU stall if DMA still draining!)
            cudaStreamWaitEvent(rt->compute_streams[g], rt->pref_done[g], 0);
            // Also sync final pin_half DMA if overflow cold path might touch h_cold_pin immediately
            cudaEventSynchronize(rt->pref_done[g]);
        }
    }
    return 0;
}

extern "C" int qd_mark_moe_done(QdRuntimeHandle* rt) {
    if (!rt) return -1;
    for (int g = 0; g < rt->num_gpus && g < 2; ++g) {
        cudaSetDevice(rt->gpu_ids[g]);
        cudaEventRecord(rt->moe_comp_done[g], rt->compute_streams[g]);
        rt->moe_comp_recorded[g] = 1;
    }
    return 0;
}

// =========================================================================
// v16.0-B DUAL-GPU EVENT-DAG & SINGLE-GPU CUDA GRAPH CAPTURE / REPLAY
// =========================================================================
extern "C" int qd_graph_begin_capture(QdRuntimeHandle* rt, int gpu_slot) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    rt->capturing_graph = 1;
    rt->cap_seen_m10 = 0;
    rt->cap_seen_m00 = 0;
    cudaError_t e = cudaStreamBeginCapture(rt->compute_streams[gpu_slot], cudaStreamCaptureModeRelaxed);
    if (e != cudaSuccess) {
        rt->capturing_graph = 0;
    }
    return (int)e;
}

extern "C" int qd_graph_end_capture(QdRuntimeHandle* rt, int gpu_slot, void** out_exec) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus || !out_exec) return -1;
    *out_exec = nullptr;
    rt->capturing_graph = 0;
    rt->cap_seen_m10 = 0;
    rt->cap_seen_m00 = 0;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaGraph_t graph = nullptr;
    cudaError_t e = cudaStreamEndCapture(rt->compute_streams[gpu_slot], &graph);
    if (e != cudaSuccess || !graph) return (e != cudaSuccess) ? (int)e : -2;
    cudaGraphExec_t exec = nullptr;
    e = cudaGraphInstantiate(&exec, graph, nullptr, nullptr, 0);
    cudaGraphDestroy(graph);
    if (e != cudaSuccess || !exec) return (e != cudaSuccess) ? (int)e : -3;
    *out_exec = (void*)exec;
    return 0;
}

extern "C" int qd_graph_launch(QdRuntimeHandle* rt, int gpu_slot, void* graph_exec) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus || !graph_exec) return -1;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    return (int)cudaGraphLaunch((cudaGraphExec_t)graph_exec, rt->compute_streams[gpu_slot]);
}

extern "C" void qd_graph_destroy(QdRuntimeHandle* rt, int gpu_slot, void* graph_exec) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus || !graph_exec) return;
    cudaSetDevice(rt->gpu_ids[gpu_slot]);
    cudaGraphExecDestroy((cudaGraphExec_t)graph_exec);
}

extern "C" int qd_pin_current_thread_to_gpu(QdRuntimeHandle* rt, int gpu_slot) {
    if (!rt || gpu_slot < 0 || gpu_slot >= rt->num_gpus) return -1;
    qd_pin_thread_to_gpu_numa(rt->gpu_ids[gpu_slot]);
    return 0;
}
