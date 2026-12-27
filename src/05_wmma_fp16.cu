// Step 5a: Basic Mixed-Precision FP16 Tensor Core GEMM via WMMA (nvcuda::wmma)
// Computes C(M x N) = A(M x K) * B(K x N) (FP16 inputs -> FP32 output) in row-major layout.

#include "cuda_utils.cuh"

#include <cuda_fp16.h>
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

constexpr int AS_STRIDE = BK + 8;
constexpr int BS_STRIDE = BN + 8;

__global__ void wmma_fp16_gemm_kernel(int M, int N, int K,
                                      const half* __restrict__ A,
                                      const half* __restrict__ B,
                                      float* __restrict__ C) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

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

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int r = idx / BK;
            const int c = idx % BK;
            const int g_r = block_row + r;
            const int g_c = k_base + c;
            As[r][c] = (g_r < M && g_c < K) ? A[static_cast<size_t>(g_r) * K + g_c] : __float2half(0.0f);
        }

        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int r = idx / BN;
            const int c = idx % BN;
            const int g_r = k_base + r;
            const int g_c = block_col + c;
            Bs[r][c] = (g_r < K && g_c < N) ? B[static_cast<size_t>(g_r) * N + g_c] : __float2half(0.0f);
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

    __shared__ __align__(16) float Cs[BM][BN + 4];
    wmma::store_matrix_sync(&Cs[warp_m * WMMA_M][warp_n * 32], acc[0], BN + 4, wmma::mem_row_major);
    wmma::store_matrix_sync(&Cs[warp_m * WMMA_M][warp_n * 32 + WMMA_N], acc[1], BN + 4, wmma::mem_row_major);
    __syncthreads();

    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = tid + i * 256;
        const int r = idx / BN;
        const int c = idx % BN;
        const int g_r = block_row + r;
        const int g_c = block_col + c;
        if (g_r < M && g_c < N) {
            C[static_cast<size_t>(g_r) * N + g_c] = Cs[r][c];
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
                              CUDA_R_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

int main(int argc, char** argv) {
    int M = 4096, N = 4096, K = 4096;
    if (!parse_gemm_args(argc, argv, M, N, K)) {
        return EXIT_FAILURE;
    }

    print_device_info();
    std::printf("[05_wmma_fp16] M=%d, N=%d, K=%d\n", M, N, K);

    const size_t elems_A = static_cast<size_t>(M) * K;
    const size_t elems_B = static_cast<size_t>(K) * N;
    const size_t elems_C = static_cast<size_t>(M) * N;

    std::vector<half> h_A(elems_A), h_B(elems_B);
    std::vector<float> h_C(elems_C, 0.0f), h_C_ref(elems_C, 0.0f);

    fill_random_half(h_A, -1.0f, 1.0f, 42);
    fill_random_half(h_B, -1.0f, 1.0f, 43);

    half *d_A = nullptr, *d_B = nullptr;
    float *d_C = nullptr, *d_C_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, elems_A * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_B, elems_B * sizeof(half)));
    CUDA_CHECK(cudaMalloc(&d_C, elems_C * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_C_ref, elems_C * sizeof(float)));

    CUDA_CHECK(cudaMemset(d_C, 0, elems_C * sizeof(float)));
    CUDA_CHECK(cudaMemset(d_C_ref, 0, elems_C * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), elems_A * sizeof(half), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), elems_B * sizeof(half), cudaMemcpyHostToDevice));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));

    cublas_fp16_gemm_row_major(handle, M, N, K, d_A, d_B, d_C_ref);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, elems_C * sizeof(float), cudaMemcpyDeviceToHost));

    dim3 block(256);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    wmma_fp16_gemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, elems_C * sizeof(float), cudaMemcpyDeviceToHost));

    if (!verify_matrix_tol(h_C_ref, h_C, 1e-2f, 1e-2f, "cublasGemmEx",
                           [&](size_t idx) { return cpu_fp64_gemm_half_elem_mnk(h_A, h_B, N, K, idx); })) {
        CUBLAS_CHECK(cublasDestroy(handle));
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaFree(d_C_ref));
        return EXIT_FAILURE;
    }

    BenchmarkStats ref_stats = benchmark_kernel_stats([&]() {
        cublas_fp16_gemm_row_major(handle, M, N, K, d_A, d_B, d_C_ref);
    }, 5, 20);

    BenchmarkStats kern_stats = benchmark_kernel_stats([&]() {
        wmma_fp16_gemm_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double ref_med_gflops = gemm_gflops(M, N, K, ref_stats.median_ms);
    const double ref_peak_gflops = gemm_gflops(M, N, K, ref_stats.min_ms);
    const double kern_med_gflops = gemm_gflops(M, N, K, kern_stats.median_ms);
    const double pct_cublas = 100.0 * kern_med_gflops / ref_med_gflops;

    std::printf("cublasGemmEx (median): %.3f ms | %.2f GFLOPS (peak: %.2f GFLOPS)\n",
                ref_stats.median_ms, ref_med_gflops, ref_peak_gflops);
    std::printf("wmma_fp16 (median):    %.3f ms | %.2f GFLOPS | %.2f%% of cuBLAS\n",
                kern_stats.median_ms, kern_med_gflops, pct_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_C_ref));
    return 0;
}
