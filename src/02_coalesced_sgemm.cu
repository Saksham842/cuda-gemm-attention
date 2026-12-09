// Week 2a: Coalesced SGEMM
// Fixes global memory access order by mapping threadIdx.x -> col and threadIdx.y -> row.
// Consecutive threads in a warp now read consecutive columns of B and write consecutive
// columns of C (unit stride = 128-byte coalesced memory transactions), while A[row, k]
// is broadcast across the warp.

#include "cuda_utils.cuh"

#include <cstdlib>
#include <vector>

__global__ void coalesced_sgemm_kernel(int M, int N, int K,
                                       const float* __restrict__ A,
                                       const float* __restrict__ B,
                                       float* __restrict__ C) {
    const int col = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = blockIdx.y * blockDim.y + threadIdx.y;

    if (row < M && col < N) {
        float acc = 0.0f;
        for (int k = 0; k < K; ++k) {
            acc += A[row * K + k] * B[k * N + col];
        }
        C[row * N + col] = acc;
    }
}

int main(int argc, char** argv) {
    int M = (argc > 1) ? std::atoi(argv[1]) : 2048;
    int N = (argc > 2) ? std::atoi(argv[2]) : 2048;
    int K = (argc > 3) ? std::atoi(argv[3]) : 2048;

    print_device_info();
    std::printf("[02_coalesced_sgemm] M=%d, N=%d, K=%d\n", M, N, K);

    std::vector<float> h_A(static_cast<size_t>(M) * K);
    std::vector<float> h_B(static_cast<size_t>(K) * N);
    std::vector<float> h_C(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> h_ref(static_cast<size_t>(M) * N, 0.0f);

    fill_random(h_A, -1.0f, 1.0f, 101);
    fill_random(h_B, -1.0f, 1.0f, 202);

    float *d_A = nullptr, *d_B = nullptr, *d_C = nullptr, *d_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, h_A.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_B, h_B.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C, h_C.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, h_ref.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, h_C.size() * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ref, 0, h_ref.size() * sizeof(float)));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));

    float cublas_ms = benchmark_kernel([&]() {
        cublas_sgemm_row_major(handle, M, N, K, d_A, d_B, d_ref);
    });
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    dim3 block(32, 32);
    dim3 grid((N + block.x - 1) / block.x, (M + block.y - 1) / block.y);

    coalesced_sgemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));

    if (!verify_matrices(h_ref, h_C, 1e-2f, 1e-3f)) {
        return EXIT_FAILURE;
    }

    float kernel_ms = benchmark_kernel([&]() {
        coalesced_sgemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
    });

    double gflops = gemm_gflops(M, N, K, kernel_ms);
    double cublas_gflops = gemm_gflops(M, N, K, cublas_ms);
    double pct_cublas = 100.0 * gflops / cublas_gflops;

    std::printf("cuBLAS: %.3f ms (%.1f GFLOPS)\n", cublas_ms, cublas_gflops);
    std::printf("Kernel: %.3f ms (%.1f GFLOPS, %.2f%% of cuBLAS)\n",
                kernel_ms, gflops, pct_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_ref));
    return 0;
}
