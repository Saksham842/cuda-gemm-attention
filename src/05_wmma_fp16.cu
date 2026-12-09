// Step 5a: Basic Mixed-Precision FP16 Tensor Core GEMM via WMMA (nvcuda::wmma)
// Computes C = A * B (FP16 inputs A, B -> FP32 output C) on row-major N x N matrices.
//
// Why this breaks past the FP32 ceiling:
//   - On NVIDIA Tesla T4 (sm_75), standard FP32 CUDA cores peak at ~8.1 TFLOPS,
//     whereas Turing's 320 Tensor Cores peak at ~65 TFLOPS in FP16 mixed precision.
//   - nvcuda::wmma executes hardware 16 x 16 x 16 matrix multiply-accumulate across
//     an entire 32-thread warp in a single instruction.
//   - Block tile: BM=64, BN=64, BK=16 with 8 warps (256 threads, 4x2 warp grid).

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

// Padding of 8 halfs (16 bytes) preserves 16-byte alignment for wmma loads
// while avoiding shared-memory bank conflicts.
constexpr int AS_STRIDE = BK + 8;
constexpr int BS_STRIDE = BN + 8;

__global__ void wmma_fp16_gemm_kernel(int N,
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

    const int num_tiles = (N + BK - 1) / BK;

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
            As[r][c] = (g_r < N && g_c < N) ? A[g_r * N + g_c] : __float2half(0.0f);
        }

        // BK * BN = 16 * 64 = 1024 halfs -> 4 loads per thread (256 threads)
        #pragma unroll
        for (int i = 0; i < 4; ++i) {
            const int idx = tid + i * 256;
            const int r = idx / BN;
            const int c = idx % BN;
            const int g_r = k_base + r;
            const int g_c = block_col + c;
            Bs[r][c] = (g_r < N && g_c < N) ? B[g_r * N + g_c] : __float2half(0.0f);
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
        if (g_r < N && g_c < N) {
            C[g_r * N + g_c] = Cs[r][c];
        }
    }
}

static void cublas_fp16_gemm_row_major(cublasHandle_t handle, int N,
                                       const half* d_A, const half* d_B, float* d_C) {
    const float alpha = 1.0f;
    const float beta = 0.0f;
    CUBLAS_CHECK(cublasGemmEx(handle,
                              CUBLAS_OP_N, CUBLAS_OP_N,
                              N, N, N,
                              &alpha,
                              d_B, CUDA_R_16F, N,
                              d_A, CUDA_R_16F, N,
                              &beta,
                              d_C, CUDA_R_32F, N,
                              CUDA_R_32F,
                              CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

int main(int argc, char** argv) {
    const int N = (argc > 1) ? std::atoi(argv[1]) : 4096;

    print_device_info();
    std::printf("[05_wmma_fp16] Matrix size: %d x %d\n", N, N);

    const size_t num_elems = static_cast<size_t>(N) * N;
    const size_t bytes_half = num_elems * sizeof(half);
    const size_t bytes_float = num_elems * sizeof(float);

    std::vector<half> h_A(num_elems);
    std::vector<half> h_B(num_elems);
    std::vector<float> h_C(num_elems, 0.0f);
    std::vector<float> h_C_ref(num_elems, 0.0f);

    fill_random_half(h_A, -1.0f, 1.0f, 42);
    fill_random_half(h_B, -1.0f, 1.0f, 43);

    half *d_A = nullptr, *d_B = nullptr;
    float *d_C = nullptr, *d_C_ref = nullptr;
    CUDA_CHECK(cudaMalloc(&d_A, bytes_half));
    CUDA_CHECK(cudaMalloc(&d_B, bytes_half));
    CUDA_CHECK(cudaMalloc(&d_C, bytes_float));
    CUDA_CHECK(cudaMalloc(&d_C_ref, bytes_float));

    CUDA_CHECK(cudaMemset(d_C, 0, bytes_float));
    CUDA_CHECK(cudaMemset(d_C_ref, 0, bytes_float));

    CUDA_CHECK(cudaMemcpy(d_A, h_A.data(), bytes_half, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_B, h_B.data(), bytes_half, cudaMemcpyHostToDevice));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));

    // 1. Verify correctness against cublasGemmEx (Tensor Core)
    cublas_fp16_gemm_row_major(handle, N, d_A, d_B, d_C_ref);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C_ref.data(), d_C_ref, bytes_float, cudaMemcpyDeviceToHost));

    dim3 block(256);
    dim3 grid((N + BN - 1) / BN, (N + BM - 1) / BM);

    wmma_fp16_gemm_kernel<<<grid, block>>>(N, d_A, d_B, d_C);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_C.data(), d_C, bytes_float, cudaMemcpyDeviceToHost));

    if (!verify_matrix(h_C_ref, h_C, 5e-2f, "cublasGemmEx",
                       [&](size_t idx) { return cpu_fp64_gemm_half_elem(h_A, h_B, N, idx); })) {
        CUBLAS_CHECK(cublasDestroy(handle));
        CUDA_CHECK(cudaFree(d_A));
        CUDA_CHECK(cudaFree(d_B));
        CUDA_CHECK(cudaFree(d_C));
        CUDA_CHECK(cudaFree(d_C_ref));
        return EXIT_FAILURE;
    }

    // 2. Benchmark cublasGemmEx & wmma_fp16 (5 warmup + 20 timed runs, median & peak)
    BenchmarkStats ref_stats = benchmark_kernel_stats([&]() {
        cublas_fp16_gemm_row_major(handle, N, d_A, d_B, d_C_ref);
    }, 5, 20);

    BenchmarkStats kern_stats = benchmark_kernel_stats([&]() {
        wmma_fp16_gemm_kernel<<<grid, block>>>(N, d_A, d_B, d_C);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double ref_med_gflops = gemm_gflops(N, N, N, ref_stats.median_ms);
    const double ref_peak_gflops = gemm_gflops(N, N, N, ref_stats.min_ms);
    const double kern_med_gflops = gemm_gflops(N, N, N, kern_stats.median_ms);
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
