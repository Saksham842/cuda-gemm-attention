// Week 3a: 2D Register-Blocked SGEMM
// Each thread computes a TM x TN (8 x 8 = 64) micro-tile of C in registers
// using an outer-product formulation over shared-memory tiles (BM=128, BN=128, BK=8).
// As is stored transposed [BK][BM] in shared memory to eliminate bank conflicts
// when threads load their TM-element register fragments.

#include "cuda_utils.cuh"

#include <cstdlib>
#include <vector>

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;

__global__ void reg_blocked_sgemm_kernel(int M, int N, int K,
                                         const float* __restrict__ A,
                                         const float* __restrict__ B,
                                         float* __restrict__ C) {
    // 256 threads per block: (BM/TM) * (BN/TN) = 16 * 16 = 256
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    // Thread's micro-tile origin within the block
    const int thread_row = threadIdx.y * TM;
    const int thread_col = threadIdx.x * TN;

    float reg_C[TM][TN] = {{0.0f}};
    float reg_A[TM] = {0.0f};
    float reg_B[TN] = {0.0f};

    // Total elements in A-tile = BM * BK = 1024 -> 4 elements per thread (256 threads)
    // Total elements in B-tile = BK * BN = 1024 -> 4 elements per thread (256 threads)
    const int num_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < num_tiles; ++t) {
        const int k_base = t * BK;

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx_a = tid + i * 256;
            const int a_row_local = idx_a / BK;
            const int a_col_local = idx_a % BK;
            const int g_row = block_row + a_row_local;
            const int g_col = k_base + a_col_local;
            As[a_col_local][a_row_local] =
                (g_row < M && g_col < K) ? A[g_row * K + g_col] : 0.0f;

            const int idx_b = tid + i * 256;
            const int b_row_local = idx_b / BN;
            const int b_col_local = idx_b % BN;
            const int gb_row = k_base + b_row_local;
            const int gb_col = block_col + b_col_local;
            Bs[b_row_local][b_col_local] =
                (gb_row < K && gb_col < N) ? B[gb_row * N + gb_col] : 0.0f;
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                reg_A[m] = As[k][thread_row + m];
            }
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                reg_B[n] = Bs[k][thread_col + n];
            }
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    reg_C[m][n] += reg_A[m] * reg_B[n];
                }
            }
        }
        __syncthreads();
    }

    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const int g_row = block_row + thread_row + m;
        if (g_row < M) {
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                const int g_col = block_col + thread_col + n;
                if (g_col < N) {
                    C[g_row * N + g_col] = reg_C[m][n];
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    int M = (argc > 1) ? std::atoi(argv[1]) : 2048;
    int N = (argc > 2) ? std::atoi(argv[2]) : 2048;
    int K = (argc > 3) ? std::atoi(argv[3]) : 2048;

    print_device_info();
    std::printf("[04_reg_blocked] M=%d, N=%d, K=%d\n", M, N, K);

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

    dim3 block(BN / TN, BM / TM); // 16 x 16 = 256 threads
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    reg_blocked_sgemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));

    if (!verify_matrices(h_ref, h_C, 1e-2f, 1e-3f)) {
        return EXIT_FAILURE;
    }

    float kernel_ms = benchmark_kernel([&]() {
        reg_blocked_sgemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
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
