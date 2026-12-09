// Week 3b: FP16 Tensor Core GEMM via WMMA (nvcuda::wmma)
// Targets NVIDIA Tesla T4 (sm_75) Turing Tensor Cores (16x16x16 FP16->FP32 MMA).
// Block tile: BM=64, BN=64, BK=16 with 8 warps (256 threads, 4x2 warp grid).
// Each warp computes a 16x32 output sub-tile (1x2 WMMA 16x16 tiles).

#include "cuda_utils.cuh"

#include <mma.h>
#include <cstdlib>
#include <vector>

using namespace nvcuda;

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

constexpr int BM = 64;
constexpr int BN = 64;
constexpr int BK = 16;

// Padding of 8 halfs (16 bytes) preserves 16-byte alignment for wmma loads
// while avoiding shared-memory bank conflicts.
constexpr int AS_STRIDE = BK + 8;
constexpr int BS_STRIDE = BN + 8;

__global__ void wmma_fp16_gemm_kernel(int M, int N, int K,
                                      const half* __restrict__ A,
                                      const half* __restrict__ B,
                                      float* __restrict__ C) {
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int warp_id = tid >> 5;
    const int warp_m = warp_id >> 1; // 0..3
    const int warp_n = warp_id & 1;  // 0..1

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    __shared__ __align__(16) half As[BM][AS_STRIDE];
    __shared__ __align__(16) half Bs[BK][BS_STRIDE];

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> acc[2];
    wmma::fill_fragment(acc[0], 0.0f);
    wmma::fill_fragment(acc[1], 0.0f);

    const int num_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < num_tiles; ++t) {
        const int k_base = t * BK;

        // BM * BK = 64 * 16 = 1024 halfs -> 4 loads per thread (256 threads)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int r = idx / BK;
            const int c = idx % BK;
            const int g_r = block_row + r;
            const int g_c = k_base + c;
            As[r][c] = (g_r < M && g_c < K) ? A[g_r * K + g_c] : __float2half(0.0f);
        }

        // BK * BN = 16 * 64 = 1024 halfs -> 4 loads per thread (256 threads)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int r = idx / BN;
            const int c = idx % BN;
            const int g_r = k_base + r;
            const int g_c = block_col + c;
            Bs[r][c] = (g_r < K && g_c < N) ? B[g_r * N + g_c] : __float2half(0.0f);
        }
        __syncthreads();

        wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> a_frag;
        wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> b_frag[2];

        wmma::load_matrix_sync(a_frag, &As[warp_m * WMMA_M][0], AS_STRIDE);
        wmma::load_matrix_sync(b_frag[0], &Bs[0][warp_n * 32], BS_STRIDE);
        wmma::load_matrix_sync(b_frag[1], &Bs[0][warp_n * 32 + WMMA_N], BS_STRIDE);

        wmma::mma_sync(acc[0], a_frag, b_frag[0], acc[0]);
        wmma::mma_sync(acc[1], a_frag, b_frag[1], acc[1]);
        __syncthreads();
    }

    // Stage FP32 accumulator tile into shared memory for safe, bounds-checked global stores
    __shared__ __align__(16) float Cs[BM][BN + 4];
    wmma::store_matrix_sync(&Cs[warp_m * WMMA_M][warp_n * 32], acc[0], BN + 4, wmma::mem_row_major);
    wmma::store_matrix_sync(&Cs[warp_m * WMMA_M][warp_n * 32 + WMMA_N], acc[1], BN + 4, wmma::mem_row_major);
    __syncthreads();

    // BM * BN = 64 * 64 = 4096 floats -> 16 stores per thread (256 threads)
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = tid + i * 256;
        const int r = idx / BN;
        const int c = idx % BN;
        const int g_r = block_row + r;
        const int g_c = block_col + c;
        if (g_r < M && g_c < N) {
            C[g_r * N + g_c] = Cs[r][c];
        }
    }
}

static void cublas_fp16_gemm_row_major(cublasHandle_t handle, int M, int N, int K,
                                       const half* d_A, const half* d_B, float* d_C) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle,
                              CUBLAS_OP_N, CUBLAS_OP_N,
                              N, M, K,
                              &alpha,
                              d_B, CUDA_R_16F, N,
                              d_A, CUDA_R_16F, K,
                              &beta,
                              d_C, CUDA_R_32F, N,
                              CUBLAS_COMPUTE_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

int main(int argc, char** argv) {
    int M = (argc > 1) ? std::atoi(argv[1]) : 2048;
    int N = (argc > 2) ? std::atoi(argv[2]) : 2048;
    int K = (argc > 3) ? std::atoi(argv[3]) : 2048;

    print_device_info();
    std::printf("[05_wmma_fp16] M=%d, N=%d, K=%d\n", M, N, K);

    std::vector<half> h_A(static_cast<size_t>(M) * K);
    std::vector<half> h_B(static_cast<size_t>(K) * N);
    std::vector<float> h_C(static_cast<size_t>(M) * N, 0.0f);
    std::vector<float> h_ref(static_cast<size_t>(M) * N, 0.0f);

    fill_random_half(h_A, -1.0f, 1.0f, 101);
    fill_random_half(h_B, -1.0f, 1.0f, 202);

    half *d_A = nullptr, *d_B = nullptr;
    float *d_C = nullptr, *d_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, h_A.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, h_B.size() * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, h_C.size() * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_ref, h_ref.size() * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), h_A.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), h_B.size() * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_C, 0, h_C.size() * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_ref, 0, h_ref.size() * sizeof(float)));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));

    float cublas_ms = benchmark_kernel([&]() {
        cublas_fp16_gemm_row_major(handle, M, N, K, d_A, d_B, d_ref);
    });
    CUDA_CHECK(cudaMemcpy(h_ref.data(), d_ref, h_ref.size() * sizeof(float), cudaMemcpyDeviceToHost));

    dim3 block(256);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    wmma_fp16_gemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, h_C.size() * sizeof(float), cudaMemcpyDeviceToHost));

    if (!verify_matrices(h_ref, h_C, 5e-2f, 1e-2f)) {
        return EXIT_FAILURE;
    }

    float kernel_ms = benchmark_kernel([&]() {
        wmma_fp16_gemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
    });

    double gflops = gemm_gflops(M, N, K, kernel_ms);
    double cublas_gflops = gemm_gflops(M, N, K, cublas_ms);
    double pct_cublas = 100.0 * gflops / cublas_gflops;

    std::printf("cuBLAS (Tensor Core): %.3f ms (%.1f GFLOPS)\n", cublas_ms, cublas_gflops);
    std::printf("Kernel (WMMA FP16):   %.3f ms (%.1f GFLOPS, %.2f%% of cuBLAS)\n",
                kernel_ms, gflops, pct_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_ref));
    return 0;
}
