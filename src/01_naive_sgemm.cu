// Step 1: Naive SGEMM (Baseline)
// Computes C(M x N) = alpha * A(M x K) * B(K x N) + beta * C(M x N) in row-major layout.
// Supports `--corrupt` CLI flag to skip the final k iteration and verify FAIL detection.

#include "cuda_utils.cuh"

#include <cstdlib>
#include <vector>

__global__ void naive_sgemm_kernel(int M, int N, int K, float alpha,
                                   const float* __restrict__ A,
                                   const float* __restrict__ B,
                                   float beta,
                                   float* __restrict__ C,
                                   bool corrupt) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    const int col = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        const int k_limit = (corrupt && K > 0) ? (K - 1) : K;
        float acc = 0.0f;
        for (int k = 0; k < k_limit; ++k) {
            acc += A[static_cast<size_t>(row) * K + k] * B[static_cast<size_t>(k) * N + col];
        }
        C[static_cast<size_t>(row) * N + col] =
            alpha * acc + beta * C[static_cast<size_t>(row) * N + col];
    }
}

int main(int argc, char** argv) {
    int M = 4096, N = 4096, K = 4096;
    bool corrupt = false;
    if (!parse_gemm_args(argc, argv, M, N, K, &corrupt)) {
        return EXIT_FAILURE;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    print_device_info();
    std::printf("[01_naive_sgemm] M=%d, N=%d, K=%d%s\n",
                M, N, K, corrupt ? " (--corrupt ENABLED)" : "");

    const size_t elems_A = static_cast<size_t>(M) * K;
    const size_t elems_B = static_cast<size_t>(K) * N;
    const size_t elems_C = static_cast<size_t>(M) * N;

    std::vector<float> h_A(elems_A), h_B(elems_B), h_C(elems_C, 0.0f), h_C_ref(elems_C, 0.0f);
    fill_random(h_A, -1.0f, 1.0f, 42);
    fill_random(h_B, -1.0f, 1.0f, 43);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_C_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, elems_A * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, elems_B * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, elems_C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_ref, elems_C * sizeof(float)));

    CUDA_CHECK(cudaMemset(d_C, 0, elems_C * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_C_ref, 0, elems_C * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), elems_A * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), elems_B * sizeof(float), cudaMemcpyHostToDevice));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));

    cublas_sgemm_row_major(handle, M, N, K, d_A, d_B, d_C_ref, alpha, beta);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, elems_C * sizeof(float), cudaMemcpyDeviceToHost));

    dim3 block(32, 32);
    dim3 grid((M + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    naive_sgemm_kernel<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C, corrupt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, elems_C * sizeof(float), cudaMemcpyDeviceToHost));

    if (!verify_matrix(h_C_ref, h_C, 1e-2f, "cublasSgemm",
                       [&](size_t idx) { return cpu_fp64_gemm_elem_mnk(h_A, h_B, N, K, idx); })) {
        CUBLAS_CHECK(cublasDestroy(handle));
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaFree(d_C_ref));
        return EXIT_FAILURE;
    }

    BenchmarkStats ref_stats = benchmark_kernel_stats([&]() {
        cublas_sgemm_row_major(handle, M, N, K, d_A, d_B, d_C_ref, alpha, beta);
    }, 5, 20);

    BenchmarkStats kern_stats = benchmark_kernel_stats([&]() {
        naive_sgemm_kernel<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C, corrupt);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double ref_med_gflops = gemm_gflops(M, N, K, ref_stats.median_ms);
    const double ref_peak_gflops = gemm_gflops(M, N, K, ref_stats.min_ms);
    const double kern_med_gflops = gemm_gflops(M, N, K, kern_stats.median_ms);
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
