// Step 1: Naive SGEMM (Baseline)
// Computes C = alpha * (A * B) + beta * C on row-major N x N matrices.
//
// Why this is slow (and what Step 2 fixes):
//   - threadIdx.x maps to `row` and threadIdx.y maps to `col`.
//   - Consecutive threads in a warp (varying threadIdx.x) step down rows of A and C
//     with stride N instead of stride 1, causing uncoalesced global memory transactions.
//   - Every element of A and B is re-read from slow global DRAM (no shared-memory reuse).
//
// Supports `--corrupt` CLI flag to skip the final k iteration and verify FAIL detection.

#include "cuda_utils.cuh"

#include <cstdlib>
#include <cstring>
#include <vector>

__global__ void naive_sgemm_kernel(int N, float alpha,
                                   const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float beta,
                                   float* __restrict__ C,
                                   bool corrupt) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < N && col < N) {
        const int k_limit = corrupt ? (N - 1) : N;
        float acc = 0.0f;
        for (int k = 0; k < k_limit; ++k) {
            acc += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = alpha * acc + beta * C[row * N + col];
    }
}

int main(int argc, char** argv) {
    int N = 4096;
    bool corrupt = false;
    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--corrupt") == 0) {
            corrupt = true;
        } else {
            N = std::atoi(argv[i]);
        }
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    print_device_info();
    std::printf("[01_naive_sgemm] Matrix size: %d x %d%s\n",
                N, N, corrupt ? " (--corrupt ENABLED)" : "");

    const size_t num_elems = static_cast<size_t>(N) * N;
    const size_t bytes = num_elems * sizeof(float);

    std::vector<float> h_A(num_elems);
    std::vector<float> h_B(num_elems);
    std::vector<float> h_C(num_elems, 0.0f);
    std::vector<float> h_C_ref(num_elems, 0.0f);

    fill_random(h_A, -1.0f, 1.0f, 42);
    fill_random(h_B, -1.0f, 1.0f, 43);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_C_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes));
    CUDA_CHECK(cudaMalloc(&d_B, bytes));
    CUDA_CHECK(cudaMalloc(&d_C, bytes));
    CUDA_CHECK(cudaMalloc(&d_C_ref, bytes));

    CUDA_CHECK(cudaMemset(d_C, 0, bytes));
    CUDA_CHECK(cudaMemset(d_C_ref, 0, bytes));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));

    // 1. Verify correctness against cublasSgemm + CPU FP64 samples
    cublas_sgemm_row_major(handle, N, N, N, d_A, d_B, d_C_ref, alpha, beta);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, bytes, cudaMemcpyDeviceToHost));

    dim3 block(32, 32);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    naive_sgemm_kernel<<<grid, block>>>(N, alpha, d_A, d_B, beta, d_C, corrupt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    if (!verify_matrix(h_C_ref, h_C, 1e-2f, "cublasSgemm",
                       [&](size_t idx) { return cpu_fp64_gemm_elem(h_A, h_B, N, idx); })) {
        CUBLAS_CHECK(cublasDestroy(handle));
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaFree(d_C_ref));
        return EXIT_FAILURE;
    }

    // 2. Benchmark cublasSgemm (5 warmup + 20 timed runs, median & peak)
    BenchmarkStats ref_stats = benchmark_kernel_stats([&]() {
        cublas_sgemm_row_major(handle, N, N, N, d_A, d_B, d_C_ref, alpha, beta);
    }, 5, 20);

    // 3. Benchmark naive_sgemm (5 warmup + 20 timed runs, median)
    BenchmarkStats kern_stats = benchmark_kernel_stats([&]() {
        naive_sgemm_kernel<<<grid, block>>>(N, alpha, d_A, d_B, beta, d_C, corrupt);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double ref_med_gflops = gemm_gflops(N, N, N, ref_stats.median_ms);
    const double ref_peak_gflops = gemm_gflops(N, N, N, ref_stats.min_ms);
    const double kern_med_gflops = gemm_gflops(N, N, N, kern_stats.median_ms);
    const double pct_cublas = 100.0 * kern_med_gflops / ref_med_gflops;

    std::printf("cublasSgemm (median): %.3f ms | %.2f GFLOPS (peak: %.2f GFLOPS)\n",
                ref_stats.median_ms, ref_med_gflops, ref_peak_gflops);
    std::printf("naive_sgemm (median): %.3f ms | %.2f GFLOPS | %.2f%% of cuBLAS\n",
                kern_stats.median_ms, kern_med_gflops, pct_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_C_ref));
    return 0;
}
