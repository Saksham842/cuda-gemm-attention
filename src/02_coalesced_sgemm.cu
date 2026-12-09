// Step 2: Coalesced SGEMM
// Computes C = alpha * (A * B) + beta * C on row-major N x N matrices.
//
// Bottleneck fixed vs 01_naive_sgemm:
//   - Swaps threadIdx.x -> col and threadIdx.y -> row.
//   - Consecutive threads in a warp (varying threadIdx.x) now read adjacent columns
//     of B and write adjacent columns of C (stride 1 = coalesced 128-byte transactions),
//     while A[row * N + k] is broadcast across the warp.

#include "cuda_utils.cuh"

#include <cstdlib>
#include <vector>

__global__ void coalesced_sgemm_kernel(int N, float alpha,
                                       const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float beta,
                                       float* __restrict__ C) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < N && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < N; ++k) {
            acc += A[row * N + k] * B[k * N + col];
        }
        C[row * N + col] = alpha * acc + beta * C[row * N + col];
    }
}

int main(int argc, char** argv) {
    const int N = (argc > 1) ? std::atoi(argv[1]) : 4096;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    print_device_info();
    std::printf("[02_coalesced_sgemm] Matrix size: %d x %d\n", N, N);

    const size_t num_elems = static_cast<size_t>(N) * N;
    const size_t bytes = num_elems * sizeof(float);

    std::vector<float> h_A(num_elems);
    std::vector<float> h_B(num_elems);
    std::vector<float> h_C(num_elems, 0.0f);
    std::vector<float> h_C_ref(num_elems, 0.0f);

    fill_random(h_A, -1.0f, 1.0f, 101);
    fill_random(h_B, -1.0f, 1.0f, 202);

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

    // 1. Verify correctness against cuBLAS
    cublas_sgemm_row_major(handle, N, N, N, d_A, d_B, d_C_ref, alpha, beta);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, bytes, cudaMemcpyDeviceToHost));

    dim3 block(32, 32);
    dim3 grid((N + block.x - 1) / block.x, (N + block.y - 1) / block.y);

    coalesced_sgemm_kernel<<<grid, block>>>(N, alpha, d_A, d_B, beta, d_C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes, cudaMemcpyDeviceToHost));

    std::printf("Verification: ");
    if (!verify_matrix(h_C_ref, h_C, 1e-2f, "cublasSgemm")) {
        CUBLAS_CHECK(cublasDestroy(handle));
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaFree(d_C_ref));
        return EXIT_FAILURE;
    }

    // 2. Benchmark cuBLAS (5 warmup + 20 timed runs)
    float cublas_ms = benchmark_kernel([&]() {
        cublas_sgemm_row_major(handle, N, N, N, d_A, d_B, d_C_ref, alpha, beta);
    }, 5, 20);

    // 3. Benchmark coalesced_sgemm (5 warmup + 20 timed runs)
    float kernel_ms = benchmark_kernel([&]() {
        coalesced_sgemm_kernel<<<grid, block>>>(N, alpha, d_A, d_B, beta, d_C);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double cublas_gflops = gemm_gflops(N, N, N, cublas_ms);
    const double kernel_gflops = gemm_gflops(N, N, N, kernel_ms);
    const double pct_cublas = 100.0 * kernel_gflops / cublas_gflops;

    std::printf("cuBLAS:          %.3f ms | %.2f GFLOPS\n", cublas_ms, cublas_gflops);
    std::printf("coalesced_sgemm: %.3f ms | %.2f GFLOPS | %.2f%% of cuBLAS\n",
                kernel_ms, kernel_gflops, pct_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_C_ref));
    return 0;
}
