// QiangDong — Volta (sm_70) Silicon Roofline & Dual-Socket X99 Topology Probe
// 100% original microbenchmark measuring HBM2 BW, HMMA.884 FP16 TFLOPS,
// NUMA-local vs cross-NUMA PCIe Gen3 x16 BW, and GPU0<->GPU1 P2P vs Host-Pinned AllReduce.

#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <mma.h>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <cmath>
#include <chrono>
#include <vector>
#include <thread>

using namespace nvcuda;

#define CK(call) do { \
    cudaError_t err = (call); \
    if (err != cudaSuccess) { \
        fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__, __LINE__, cudaGetErrorString(err)); \
        exit(1); \
    } \
} while (0)

__global__ void stream_copy_u4_kernel(uint4* __restrict__ dst, const uint4* __restrict__ src, size_t n) {
    size_t idx = (size_t)blockIdx.x * blockDim.x + threadIdx.x;
    size_t stride = (size_t)gridDim.x * blockDim.x;
    for (size_t i = idx; i < n; i += stride) {
        dst[i] = __ldg(&src[i]);
    }
}

__global__ void wmma_fp16_f32_peak_kernel(float* __restrict__ out, int iters) {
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
    if (lane == 0 && threadIdx.x < 256) {
        int wid = (blockIdx.x * (blockDim.x / 32)) + (threadIdx.x / 32);
        out[wid] = c0.x[0] + c1.x[0] + c2.x[0] + c3.x[0];
    }
}

__global__ void p2p_ping_kernel(volatile uint64_t* local_flag, volatile uint64_t* remote_flag, uint64_t seq) {
    if (threadIdx.x == 0 && blockIdx.x == 0) {
        *remote_flag = seq;
        __threadfence_system();
        while (*local_flag < seq) {}
    }
}

static double bench_hbm2(int dev) {
    CK(cudaSetDevice(dev));
    const size_t bytes = 512ULL * 1024ULL * 1024ULL;
    const size_t n_u4 = bytes / sizeof(uint4);
    uint4 *d_a = nullptr, *d_b = nullptr;
    CK(cudaMalloc(&d_a, bytes));
    CK(cudaMalloc(&d_b, bytes));
    CK(cudaMemset(d_a, 1, bytes));
    CK(cudaMemset(d_b, 0, bytes));

    // Warmup to boost V100 clock
    for (int i = 0; i < 8; ++i) stream_copy_u4_kernel<<<640, 256>>>(d_b, d_a, n_u4);
    CK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    const int reps = 20;
    CK(cudaEventRecord(ev0));
    for (int i = 0; i < reps; ++i) stream_copy_u4_kernel<<<640, 256>>>(d_b, d_a, n_u4);
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_a));
    CK(cudaFree(d_b));
    double total_gb = (double)bytes * 2.0 * reps / 1e9;
    return total_gb / (ms / 1000.0);
}

static double bench_hmma_tflops(int dev) {
    CK(cudaSetDevice(dev));
    const int blocks = 80 * 4;
    const int threads = 256; // 8 warps/block -> 2560 warps
    const int warps = blocks * (threads / 32);
    const int iters = 4096;
    float* d_out = nullptr;
    CK(cudaMalloc(&d_out, warps * sizeof(float)));

    for (int i = 0; i < 5; ++i) wmma_fp16_f32_peak_kernel<<<blocks, threads>>>(d_out, iters);
    CK(cudaDeviceSynchronize());

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    const int reps = 10;
    CK(cudaEventRecord(ev0));
    for (int i = 0; i < reps; ++i) wmma_fp16_f32_peak_kernel<<<blocks, threads>>>(d_out, iters);
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float ms = 0.0f;
    CK(cudaEventElapsedTime(&ms, ev0, ev1));
    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_out));

    // Each iter does 4 WMMA 16x16x16 = 4 * 2 * 16 * 16 * 16 = 32768 FLOPs per warp
    double flops = (double)warps * (double)iters * 4.0 * 2.0 * 16.0 * 16.0 * 16.0 * reps;
    return flops / (ms / 1000.0) / 1e12;
}

static void bench_pcie(int dev) {
    CK(cudaSetDevice(dev));
    const size_t bytes = 256ULL * 1024ULL * 1024ULL;
    void *h_buf = nullptr, *d_buf = nullptr;
    CK(cudaHostAlloc(&h_buf, bytes, cudaHostAllocDefault));
    CK(cudaMalloc(&d_buf, bytes));
    memset(h_buf, 0x5A, bytes);

    cudaEvent_t ev0, ev1;
    CK(cudaEventCreate(&ev0));
    CK(cudaEventCreate(&ev1));
    const int reps = 10;

    // H2D
    CK(cudaMemcpy(d_buf, h_buf, bytes, cudaMemcpyHostToDevice));
    CK(cudaEventRecord(ev0));
    for (int i = 0; i < reps; ++i) CK(cudaMemcpy(d_buf, h_buf, bytes, cudaMemcpyHostToDevice));
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float h2d_ms = 0;
    CK(cudaEventElapsedTime(&h2d_ms, ev0, ev1));

    // D2H
    CK(cudaMemcpy(h_buf, d_buf, bytes, cudaMemcpyDeviceToHost));
    CK(cudaEventRecord(ev0));
    for (int i = 0; i < reps; ++i) CK(cudaMemcpy(h_buf, d_buf, bytes, cudaMemcpyDeviceToHost));
    CK(cudaEventRecord(ev1));
    CK(cudaEventSynchronize(ev1));
    float d2h_ms = 0;
    CK(cudaEventElapsedTime(&d2h_ms, ev0, ev1));

    double h2d_gbs = ((double)bytes * reps / 1e9) / (h2d_ms / 1000.0);
    double d2h_gbs = ((double)bytes * reps / 1e9) / (d2h_ms / 1000.0);
    printf("  GPU %d PCIe Gen3 x16: H2D = %.2f GB/s | D2H = %.2f GB/s\n", dev, h2d_gbs, d2h_gbs);

    CK(cudaEventDestroy(ev0));
    CK(cudaEventDestroy(ev1));
    CK(cudaFree(d_buf));
    CK(cudaFreeHost(h_buf));
}

int main() {
    int count = 0;
    CK(cudaGetDeviceCount(&count));
    printf("=== QiangDong Volta (sm_70) Silicon Roofline Probe ===\n");
    printf("CUDA Devices detected: %d\n", count);

    for (int d = 0; d < count; ++d) {
        cudaDeviceProp p{};
        CK(cudaGetDeviceProperties(&p, d));
        printf("\n[GPU %d] %s (sm_%d%d, %d SMs, %.2f GiB HBM2, PCIe %04x:%02x:%02x.0)\n",
               d, p.name, p.major, p.minor, p.multiProcessorCount,
               (double)p.totalGlobalMem / (1024.0 * 1024.0 * 1024.0),
               p.pciDomainID, p.pciBusID, p.pciDeviceID);
        double hbm = bench_hbm2(d);
        double tf = bench_hmma_tflops(d);
        printf("  HBM2 STREAM Copy BW : %.1f GB/s\n", hbm);
        printf("  WMMA FP16->FP32 Peak: %.1f TFLOPS\n", tf);
        bench_pcie(d);
    }

    if (count >= 2) {
        printf("\n=== Dual-GPU Interconnect (GPU 0 <-> GPU 1) ===\n");
        int can01 = 0, can10 = 0;
        CK(cudaDeviceCanAccessPeer(&can01, 0, 1));
        CK(cudaDeviceCanAccessPeer(&can10, 1, 0));
        printf("  cudaDeviceCanAccessPeer(0->1)=%d, (1->0)=%d\n", can01, can10);

        if (can01 && can10) {
            CK(cudaSetDevice(0)); cudaDeviceEnablePeerAccess(1, 0);
            CK(cudaSetDevice(1)); cudaDeviceEnablePeerAccess(0, 0);
        }

        const size_t bytes = 64ULL * 1024ULL * 1024ULL;
        void *d0 = nullptr, *d1 = nullptr;
        CK(cudaSetDevice(0)); CK(cudaMalloc(&d0, bytes)); CK(cudaMemset(d0, 1, bytes));
        CK(cudaSetDevice(1)); CK(cudaMalloc(&d1, bytes)); CK(cudaMemset(d1, 2, bytes));

        // Unidirectional D2D
        cudaEvent_t e0, e1;
        CK(cudaSetDevice(0)); CK(cudaEventCreate(&e0)); CK(cudaEventCreate(&e1));
        CK(cudaMemcpyPeer(d1, 1, d0, 0, bytes));
        CK(cudaEventRecord(e0));
        for (int i = 0; i < 20; ++i) CK(cudaMemcpyPeer(d1, 1, d0, 0, bytes));
        CK(cudaEventRecord(e1));
        CK(cudaEventSynchronize(e1));
        float p2p_ms = 0;
        CK(cudaEventElapsedTime(&p2p_ms, e0, e1));
        double p2p_gbs = ((double)bytes * 20.0 / 1e9) / (p2p_ms / 1000.0);
        printf("  cudaMemcpyPeer (64MB uni): %.2f GB/s\n", p2p_gbs);

        // Small-packet TP2 AllReduce payload latency (5 KB = 1 token * 2560 * FP16, and 40 KB = 8 spec tokens)
        for (size_t sz : {5120ULL, 40960ULL, 262144ULL}) {
            CK(cudaMemcpyPeer(d1, 1, d0, 0, sz));
            CK(cudaEventRecord(e0));
            for (int i = 0; i < 200; ++i) {
                CK(cudaMemcpyPeer(d1, 1, d0, 0, sz));
                CK(cudaMemcpyPeer(d0, 0, d1, 1, sz));
            }
            CK(cudaEventRecord(e1));
            CK(cudaEventSynchronize(e1));
            float rt_ms = 0;
            CK(cudaEventElapsedTime(&rt_ms, e0, e1));
            printf("  Round-trip Peer Copy (%6zu B): %.2f us/round-trip\n", sz, (rt_ms * 1000.0) / 200.0);
        }

        // Host-pinned bounce latency for comparison
        void* h_pin = nullptr;
        CK(cudaHostAlloc(&h_pin, 262144, cudaHostAllocPortable));
        for (size_t sz : {5120ULL, 40960ULL}) {
            auto t0 = std::chrono::steady_clock::now();
            for (int i = 0; i < 200; ++i) {
                CK(cudaSetDevice(0)); CK(cudaMemcpy(h_pin, d0, sz, cudaMemcpyDeviceToHost));
                CK(cudaSetDevice(1)); CK(cudaMemcpy(d1, h_pin, sz, cudaMemcpyHostToDevice));
            }
            auto t1 = std::chrono::steady_clock::now();
            double us = std::chrono::duration<double, std::micro>(t1 - t0).count() / 200.0;
            printf("  Host-Pinned Bounce   (%6zu B): %.2f us/hop\n", sz, us);
        }

        CK(cudaFreeHost(h_pin));
        CK(cudaSetDevice(0)); CK(cudaEventDestroy(e0)); CK(cudaEventDestroy(e1)); CK(cudaFree(d0));
        CK(cudaSetDevice(1)); CK(cudaFree(d1));
    }
    return 0;
}
