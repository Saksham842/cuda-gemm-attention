#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <vector>

#define CUDA_CHECK(call)                                                       \
    do {                                                                       \
        cudaError_t err__ = (call);                                            \
        if (err__ != cudaSuccess) {                                            \
            std::fprintf(stderr, "CUDA error at %s:%d: %s\n", __FILE__,        \
                         __LINE__, cudaGetErrorString(err__));                 \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

#define CUBLAS_CHECK(call)                                                     \
    do {                                                                       \
        cublasStatus_t status__ = (call);                                      \
        if (status__ != CUBLAS_STATUS_SUCCESS) {                               \
            std::fprintf(stderr, "cuBLAS error at %s:%d: status=%d\n",         \
                         __FILE__, __LINE__, static_cast<int>(status__));      \
            std::exit(EXIT_FAILURE);                                           \
        }                                                                      \
    } while (0)

struct GpuTimer {
    cudaEvent_t start_evt{};
    cudaEvent_t stop_evt{};

    GpuTimer() {
        CUDA_CHECK(cudaEventCreate(&start_evt));
        CUDA_CHECK(cudaEventCreate(&stop_evt));
    }

    ~GpuTimer() {
        cudaEventDestroy(start_evt);
        cudaEventDestroy(stop_evt);
    }

    GpuTimer(const GpuTimer&) = delete;
    GpuTimer& operator=(const GpuTimer&) = delete;

    void start(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(start_evt, stream));
    }

    float stop(cudaStream_t stream = 0) {
        CUDA_CHECK(cudaEventRecord(stop_evt, stream));
        CUDA_CHECK(cudaEventSynchronize(stop_evt));
        float ms = 0.0f;
        CUDA_CHECK(cudaEventElapsedTime(&ms, start_evt, stop_evt));
        return ms;
    }
};

inline void fill_random(std::vector<float>& buf, float lo = -1.0f, float hi = 1.0f,
                        unsigned int seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (float& v : buf) {
        v = dist(rng);
    }
}

inline void fill_random_half(std::vector<half>& buf, float lo = -1.0f, float hi = 1.0f,
                             unsigned int seed = 42) {
    std::mt19937 rng(seed);
    std::uniform_real_distribution<float> dist(lo, hi);
    for (half& v : buf) {
        v = __float2half(dist(rng));
    }
}

// Compute row-major SGEMM reference via cuBLAS:
// C(M x N) = alpha * A(M x K) * B(K x N) + beta * C(M x N)
// cuBLAS is column-major, so C^T(N x M) = alpha * B^T(N x K) * A^T(K x M) + beta * C^T(N x M).
inline void cublas_sgemm_row_major(cublasHandle_t handle, int M, int N, int K,
                                   const float* d_A, const float* d_B, float* d_C,
                                   float alpha = 1.0f, float beta = 0.0f) {
    CUBLAS_CHECK(cublasSgemm(handle, CUBLAS_OP_N, CUBLAS_OP_N,
                             N, M, K,
                             &alpha,
                             d_B, N,
                             d_A, K,
                             &beta,
                             d_C, N));
}

template <typename LaunchFn>
inline float benchmark_kernel(LaunchFn&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) {
        fn();
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    GpuTimer timer;
    timer.start();
    for (int i = 0; i < iters; ++i) {
        fn();
        CUDA_CHECK(cudaGetLastError());
    }
    float total_ms = timer.stop();
    return total_ms / static_cast<float>(iters);
}

// NaN-safe verification against a reference buffer.
// Checks std::isnan() explicitly before computing max_abs_diff < tol.
inline bool verify_matrix(const std::vector<float>& ref,
                          const std::vector<float>& got,
                          float tol = 1e-2f) {
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "FAIL: Size mismatch (ref=%zu, got=%zu)\n",
                     ref.size(), got.size());
        return false;
    }

    float max_abs_diff = 0.0f;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isnan(ref[i]) || std::isnan(got[i])) {
            std::fprintf(stderr, "FAIL: NaN detected at index %zu (ref=%.6f, got=%.6f)\n",
                         i, ref[i], got[i]);
            return false;
        }
        float diff = std::fabs(ref[i] - got[i]);
        if (diff > max_abs_diff) {
            max_abs_diff = diff;
        }
    }

    if (max_abs_diff >= tol) {
        std::printf("FAIL (max_abs_diff=%.6f >= tol=%.6f)\n", max_abs_diff, tol);
        return false;
    }

    std::printf("PASS (max_abs_diff=%.6f < tol=%.6f)\n", max_abs_diff, tol);
    return true;
}

// Convenience wrapper used by later kernels with both abs and rel tolerances.
inline bool verify_matrices(const std::vector<float>& ref,
                            const std::vector<float>& got,
                            float abs_tol = 1e-2f,
                            float rel_tol = 1e-3f) {
    if (ref.size() != got.size()) {
        std::fprintf(stderr, "FAIL: Size mismatch (ref=%zu, got=%zu)\n",
                     ref.size(), got.size());
        return false;
    }
    float max_abs_err = 0.0f;
    float max_rel_err = 0.0f;
    size_t bad_count = 0;
    size_t nan_count = 0;
    for (size_t i = 0; i < ref.size(); ++i) {
        if (std::isnan(ref[i]) || std::isnan(got[i]) ||
            std::isinf(ref[i]) || std::isinf(got[i])) {
            if (nan_count < 5) {
                std::fprintf(stderr, "NaN/Inf at %zu: ref=%.6f got=%.6f\n",
                             i, ref[i], got[i]);
            }
            ++nan_count;
            continue;
        }
        float abs_err = std::fabs(ref[i] - got[i]);
        float rel_err = abs_err / (std::fabs(ref[i]) + 1e-6f);
        max_abs_err = std::fmax(max_abs_err, abs_err);
        max_rel_err = std::fmax(max_rel_err, rel_err);
        if (abs_err > abs_tol && rel_err > rel_tol) {
            if (bad_count < 5) {
                std::fprintf(stderr, "Mismatch at %zu: ref=%.6f got=%.6f abs_err=%.6f\n",
                             i, ref[i], got[i], abs_err);
            }
            ++bad_count;
        }
    }
    if (nan_count > 0 || bad_count > 0) {
        std::printf("FAIL (%zu NaN/Inf, %zu mismatches, max_abs=%.6f, max_rel=%.6f)\n",
                    nan_count, bad_count, max_abs_err, max_rel_err);
        return false;
    }
    std::printf("PASS (max_abs_err=%.6f, max_rel_err=%.6f)\n",
                max_abs_err, max_rel_err);
    return true;
}

inline double gemm_gflops(int M, int N, int K, float ms) {
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return flops / (static_cast<double>(ms) * 1e6);
}

inline void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));
    std::printf("GPU: %s (sm_%d%d, %d SMs, %.1f GB VRAM)\n",
                prop.name, prop.major, prop.minor,
                prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0));
}
