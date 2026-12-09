// Week 2b: Shared-Memory Tiled SGEMM
// Loads TILE x TILE blocks of A and B into fast on-chip shared memory (__shared__)
// so each global load is reused TILE (32) times across the thread block,
// cutting global memory bandwidth demand by 32x.

#include "cuda_utils.cuh"

#include <cstdlib>
#include <vector>

constexpr int TILE = 32;

__global__ void smem_tiled_sgemm_kernel(int M, int N, int K,
                                        const float* __restrict__ A,
                                        const float* __restrict__ B,
                                        float* __restrict__ C) {
    __shared__ float As[TILE][TILE];
    __shared__ float Bs[TILE][TILE];

    const int tx = threadIdx.x;
    const int ty = threadIdx.y;
    const int row = blockIdx.y * TILE + ty;
    const int col = blockIdx.x * TILE + tx;

    float acc = 0.0f;
    const int num_tiles = (K + TILE - 1) / TILE;

    for (int t = 0; t < num_tiles; ++t) {
        const int a_col = t * TILE + tx;
        const int b_row = t * TILE + ty;

        As[ty][tx] = (row < M && a_col < K) ? A[row * K + a_col] : 0.0f;
        Bs[ty][tx] = (b_row < K && col < N) ? B[b_row * N + col] : 0.0f;
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < TILE; ++k) {
            acc += As[ty][k] * Bs[k][tx];
        }
        __syncthreads();
    }

    if (row < M && col < N) {
        C[row * N + col] = acc;
    }
}

int main(int argc, char** argv) {
    int M = (argc > 1) ? std::atoi(argv[1]) : 2048;
    int N = (argc > 2) ? std::atoi(argv[2]) : 2048;
    int K = (argc > 3) ? std::atoi(argv[3]) : 2048;

    print_device_info();
    std::printf("[03_smem_tiled_sgemm] M=%d, N=%d, K=%d\n", M, N, K);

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

    dim3 block(TILE, TILE);
    dim3 grid((N + TILE - 1) / TILE, (M + TILE - 1) / TILE);

    smem_tiled_sgemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));

    if (!verify_matrices(h_ref, h_C, 1e-2f, 1e-3f)) {
        return EXIT_FAILURE;
    }

    float kernel_ms = benchmark_kernel([&]() {
        smem_tiled_sgemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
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
