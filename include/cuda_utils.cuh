#pragma once

#include <cublas_v2.h>
#include <cuda_fp16.h>
#include <cuda_runtime.h>

#include <algorithm>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <random>
#include <string>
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

struct BenchmarkStats {
    float median_ms = 0.0f;
    float min_ms = 0.0f;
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

// Runs `warmup` warmup iterations, then records `iters` timed runs via cudaEventElapsedTime,
// sorts them, and returns {median_ms, min_ms}.
template <typename LaunchFn>
inline BenchmarkStats benchmark_kernel_stats(LaunchFn&& fn, int warmup = 5, int iters = 20) {
    for (int i = 0; i < warmup; ++i) {
        fn();
        CUDA_CHECK(cudaGetLastError());
    }
    CUDA_CHECK(cudaDeviceSynchronize());

    std::vector<float> times_ms(static_cast<size_t>(iters));
    GpuTimer timer;
    for (int i = 0; i < iters; ++i) {
        timer.start();
        fn();
        CUDA_CHECK(cudaGetLastError());
        times_ms[static_cast<size_t>(i)] = timer.stop();
    }

    std::sort(times_ms.begin(), times_ms.end());
    float median = (iters % 2 == 0)
                       ? 0.5f * (times_ms[iters / 2 - 1] + times_ms[iters / 2])
                       : times_ms[iters / 2];
    return {median, times_ms[0]};
}

template <typename LaunchFn>
inline float benchmark_kernel(LaunchFn&& fn, int warmup = 5, int iters = 20) {
    return benchmark_kernel_stats(static_cast<LaunchFn&&>(fn), warmup, iters).median_ms;
}

// NaN-safe verification against a named GPU reference buffer using combined
// absolute + relative tolerance: |got - ref| <= atol + rtol * |ref|,
// plus 5 side-by-side sample elements compared against host FP64 (double).
template <typename CpuFp64Fn>
inline bool verify_matrix_tol(const std::vector<float>& gpu_ref,
                              const std::vector<float>& got,
                              float atol,
                              float rtol,
                              const char* ref_name,
                              CpuFp64Fn&& cpu_fp64_fn) {
    if (gpu_ref.size() != got.size()) {
        std::fprintf(stderr, "FAIL (%s): Size mismatch (ref=%zu, got=%zu)\n",
                     ref_name, gpu_ref.size(), got.size());
        return false;
    }

    float max_abs_diff = 0.0f;
    float max_rel_diff = 0.0f;
    size_t fail_count = 0;
    size_t first_fail_idx = 0;
    float first_fail_limit = 0.0f;

    for (size_t i = 0; i < gpu_ref.size(); ++i) {
        if (std::isnan(gpu_ref[i]) || std::isnan(got[i]) ||
            std::isinf(gpu_ref[i]) || std::isinf(got[i])) {
            std::fprintf(stderr, "FAIL (%s): NaN/Inf detected at index %zu (gpu_ref=%.3e, got=%.3e)\n",
                         ref_name, i, gpu_ref[i], got[i]);
            return false;
        }
        float diff = std::fabs(gpu_ref[i] - got[i]);
        float rel = diff / (std::fabs(gpu_ref[i]) + 1e-12f);
        float limit = atol + rtol * std::fabs(gpu_ref[i]);
        if (diff > max_abs_diff) {
            max_abs_diff = diff;
        }
        if (rel > max_rel_diff) {
            max_rel_diff = rel;
        }
        if (diff > limit) {
            if (fail_count == 0) {
                first_fail_idx = i;
                first_fail_limit = limit;
            }
            ++fail_count;
        }
    }

    const size_t n_elems = got.size();
    const size_t sample_count = (n_elems < 5) ? n_elems : 5;
    std::printf("Sample elements vs %s & CPU FP64:\n", ref_name);
    for (size_t s = 0; s < sample_count; ++s) {
        const size_t idx = (s * (n_elems - 1)) / (sample_count > 1 ? sample_count - 1 : 1);
        const double cpu_fp64 = cpu_fp64_fn(idx);
        const double abs_diff = std::fabs(static_cast<double>(got[idx]) - static_cast<double>(gpu_ref[idx]));
        std::printf("  idx=%zu | kernel=%.6f | gpu_ref=%.6f | cpu_fp64=%.6f | abs_diff=%.3e\n",
                    idx, got[idx], gpu_ref[idx], cpu_fp64, abs_diff);
    }

    if (fail_count > 0) {
        std::printf("Verification: FAIL (%s, %zu elements failed; first idx=%zu got=%.6f ref=%.6f diff=%.3e > limit=%.3e; max_abs_diff=%.3e)\n",
                    ref_name, fail_count, first_fail_idx, got[first_fail_idx], gpu_ref[first_fail_idx],
                    std::fabs(gpu_ref[first_fail_idx] - got[first_fail_idx]), first_fail_limit, max_abs_diff);
        return false;
    }

    std::printf("Verification: PASS (%s, max_abs_diff=%.3e, max_rel_diff=%.3e, atol=%.1e, rtol=%.1e)\n",
                ref_name, max_abs_diff, max_rel_diff, atol, rtol);
    return true;
}

template <typename CpuFp64Fn>
inline bool verify_matrix(const std::vector<float>& gpu_ref,
                          const std::vector<float>& got,
                          float tol,
                          const char* ref_name,
                          CpuFp64Fn&& cpu_fp64_fn) {
    return verify_matrix_tol(gpu_ref, got, tol, 0.0f, ref_name,
                             static_cast<CpuFp64Fn&&>(cpu_fp64_fn));
}

inline double cpu_fp64_gemm_elem_mnk(const std::vector<float>& A, const std::vector<float>& B,
                                     int N, int K, size_t idx) {
    const int row = static_cast<int>(idx / static_cast<size_t>(N));
    const int col = static_cast<int>(idx % static_cast<size_t>(N));
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(A[static_cast<size_t>(row) * K + k]) *
               static_cast<double>(B[static_cast<size_t>(k) * N + col]);
    }
    return acc;
}

inline double cpu_fp64_gemm_half_elem_mnk(const std::vector<half>& A, const std::vector<half>& B,
                                          int N, int K, size_t idx) {
    const int row = static_cast<int>(idx / static_cast<size_t>(N));
    const int col = static_cast<int>(idx % static_cast<size_t>(N));
    double acc = 0.0;
    for (int k = 0; k < K; ++k) {
        acc += static_cast<double>(__half2float(A[static_cast<size_t>(row) * K + k])) *
               static_cast<double>(__half2float(B[static_cast<size_t>(k) * N + col]));
    }
    return acc;
}

inline double cpu_fp64_gemm_elem(const std::vector<float>& A, const std::vector<float>& B,
                                 int N, size_t idx) {
    const int row = static_cast<int>(idx / static_cast<size_t>(N));
    const int col = static_cast<int>(idx % static_cast<size_t>(N));
    double acc = 0.0;
    for (int k = 0; k < N; ++k) {
        acc += static_cast<double>(A[static_cast<size_t>(row) * N + k]) *
               static_cast<double>(B[static_cast<size_t>(k) * N + col]);
    }
    return acc;
}

inline double cpu_fp64_gemm_half_elem(const std::vector<half>& A, const std::vector<half>& B,
                                      int N, size_t idx) {
    const int row = static_cast<int>(idx / static_cast<size_t>(N));
    const int col = static_cast<int>(idx % static_cast<size_t>(N));
    double acc = 0.0;
    for (int k = 0; k < N; ++k) {
        acc += static_cast<double>(__half2float(A[static_cast<size_t>(row) * N + k])) *
               static_cast<double>(__half2float(B[static_cast<size_t>(k) * N + col]));
    }
    return acc;
}

inline double gemm_gflops(int M, int N, int K, float ms) {
    double flops = 2.0 * static_cast<double>(M) * static_cast<double>(N) * static_cast<double>(K);
    return flops / (static_cast<double>(ms) * 1e6);
}

inline bool parse_gemm_args(int argc, char** argv, int& M, int& N, int& K,
                            bool* corrupt_out = nullptr) {
    std::vector<int> dims;
    for (int i = 1; i < argc; ++i) {
        if (std::string(argv[i]) == "--corrupt") {
            if (corrupt_out) *corrupt_out = true;
        } else {
            char* endptr = nullptr;
            long val = std::strtol(argv[i], &endptr, 10);
            if (*argv[i] == '\0' || *endptr != '\0') {
                std::fprintf(stderr, "Error: Invalid argument '%s'. Usage: %s [N | M N K] [--corrupt]\n",
                             argv[i], argv[0]);
                return false;
            }
            dims.push_back(static_cast<int>(val));
        }
    }

    if (dims.empty()) {
        M = N = K = 4096;
    } else if (dims.size() == 1) {
        M = N = K = dims[0];
    } else if (dims.size() == 3) {
        M = dims[0];
        N = dims[1];
        K = dims[2];
    } else {
        std::fprintf(stderr, "Error: Expected 0, 1 (N), or 3 (M N K) dimensions, got %zu.\n",
                     dims.size());
        return false;
    }

    if (M <= 0 || N <= 0 || K <= 0) {
        std::fprintf(stderr, "Error: Matrix dimensions must be positive (got M=%d, N=%d, K=%d).\n",
                     M, N, K);
        return false;
    }
    return true;
}

inline void print_device_info() {
    int dev = 0;
    CUDA_CHECK(cudaGetDevice(&dev));
    cudaDeviceProp prop{};
    CUDA_CHECK(cudaGetDeviceProperties(&prop, dev));

    int sm_clock_khz = 0;
    int mem_clock_khz = 0;
    CUDA_CHECK(cudaDeviceGetAttribute(&sm_clock_khz, cudaDevAttrClockRate, dev));
    CUDA_CHECK(cudaDeviceGetAttribute(&mem_clock_khz, cudaDevAttrMemoryClockRate, dev));

    std::printf("GPU: %s (sm_%d%d, %d SMs, %.1f GB VRAM, SM clock: %.0f MHz, Mem clock: %.0f MHz)\n",
                prop.name, prop.major, prop.minor,
                prop.multiProcessorCount,
                static_cast<double>(prop.totalGlobalMem) / (1024.0 * 1024.0 * 1024.0),
                static_cast<double>(sm_clock_khz) / 1000.0,
                static_cast<double>(mem_clock_khz) / 1000.0);
}
