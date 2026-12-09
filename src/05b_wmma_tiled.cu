// Step 5b: Multi-Warp Double-Buffered FP16 Tensor Core GEMM (nvcuda::wmma)
// Computes C = A * B (FP16 inputs A, B -> FP32 output C) on row-major N x N matrices.
//
// Upgrades over 05_wmma_fp16 (Step 5a):
//   1. Larger block tile: BM=128, BN=128, BK=32 with 8 warps (256 threads, 4x2 warp grid).
//      Each warp computes a 32x64 sub-tile (2x4 = 8 WMMA 16x16x16 accumulators) for high
//      fragment reuse across registers.
//   2. 128-bit int4 vectorized global loads (with scalar fallback for non-multiples of 8)
//      and +8 half padding (As[2][BM][BK+8], Bs[2][BK][BN+8]) to avoid bank conflicts.
//   3. Software double-buffering (2 shared-memory stages) overlapping global prefetch of
//      tile t+1 with Tensor Core wmma::mma_sync math on tile t.

#include "cuda_utils.cuh"

#include <cuda_fp16.h>
#include <mma.h>
#include <cstdlib>
#include <vector>

using namespace nvcuda;

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 32;

constexpr int WARP_M_TILES = 2; // 2 * 16 = 32 rows per warp
constexpr int WARP_N_TILES = 4; // 4 * 16 = 64 cols per warp

constexpr int AS_STRIDE = BK + 8; // 40 halfs (multiple of 8 for 16B alignment)
constexpr int BS_STRIDE = BN + 8; // 136 halfs (multiple of 8 for 16B alignment)

__device__ __forceinline__ int4 load_tile_a_vec(int N, int block_row, int k_base,
                                                int r, int c, bool vec8_ok,
                                                const half* __restrict__ A) {
    const int g_r = block_row + r;
    const int g_c = k_base + c;
    if (vec8_ok && g_r < N && g_c + 7 < N) {
        return *reinterpret_cast<const int4*>(&A[static_cast<size_t>(g_r) * N + g_c]);
    }
    int4 out{};
    half* h_ptr = reinterpret_cast<half*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h_ptr[i] = (g_r < N && (g_c + i) < N)
                       ? A[static_cast<size_t>(g_r) * N + g_c + i]
                       : __float2half(0.0f);
    }
    return out;
}

__device__ __forceinline__ int4 load_tile_b_vec(int N, int k_base, int block_col,
                                                int r, int c, bool vec8_ok,
                                                const half* __restrict__ B) {
    const int g_r = k_base + r;
    const int g_c = block_col + c;
    if (vec8_ok && g_r < N && g_c + 7 < N) {
        return *reinterpret_cast<const int4*>(&B[static_cast<size_t>(g_r) * N + g_c]);
    }
    int4 out{};
    half* h_ptr = reinterpret_cast<half*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h_ptr[i] = (g_r < N && (g_c + i) < N)
                       ? B[static_cast<size_t>(g_r) * N + g_c + i]
                       : __float2half(0.0f);
    }
    return out;
}

__global__ void wmma_tiled_fp16_kernel(int N,
                                       const half* __restrict__ A,
                                       const half* __restrict__ B,
                                       float* __restrict__ C) {
    const int tid = threadIdx.x; // 0..255 (8 warps)
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id >> 1; // 0..3
    const int warp_n = warp_id & 1;  // 0..1

    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    __shared__ union {
        struct {
            __align__(16) half As[2][BM][AS_STRIDE];
            __align__(16) half Bs[2][BK][BS_STRIDE];
        } smem;
        __align__(16) float Cs[8][WMMA_M][WMMA_N + 4];
    } shared;

    wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float>
        acc[WARP_M_TILES][WARP_N_TILES];
    #pragma unroll
    for (int i = 0; i < WARP_M_TILES; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_N_TILES; ++j) {
            wmma::fill_fragment(acc[i][j], 0.0f);
        }
    }

    const bool vec8_ok = ((N & 7) == 0);
    const int num_tiles = (N + BK - 1) / BK;

    // Each thread loads 2 int4s (16 halfs) for A and 2 int4s (16 halfs) for B
    const int a_idx0 = tid;
    const int a_idx1 = tid + 256;
    const int a_r0 = a_idx0 >> 2, a_c0 = (a_idx0 & 3) << 3;
    const int a_r1 = a_idx1 >> 2, a_c1 = (a_idx1 & 3) << 3;

    const int b_idx0 = tid;
    const int b_idx1 = tid + 256;
    const int b_r0 = b_idx0 >> 4, b_c0 = (b_idx0 & 15) << 3;
    const int b_r1 = b_idx1 >> 4, b_c1 = (b_idx1 & 15) << 3;

    // Prologue: load tile 0 into stage 0
    if (num_tiles > 0) {
        *reinterpret_cast<int4*>(&shared.smem.As[0][a_r0][a_c0]) =
            load_tile_a_vec(N, block_row, 0, a_r0, a_c0, vec8_ok, A);
        *reinterpret_cast<int4*>(&shared.smem.As[0][a_r1][a_c1]) =
            load_tile_a_vec(N, block_row, 0, a_r1, a_c1, vec8_ok, A);

        *reinterpret_cast<int4*>(&shared.smem.Bs[0][b_r0][b_c0]) =
            load_tile_b_vec(N, 0, block_col, b_r0, b_c0, vec8_ok, B);
        *reinterpret_cast<int4*>(&shared.smem.Bs[0][b_r1][b_c1]) =
            load_tile_b_vec(N, 0, block_col, b_r1, b_c1, vec8_ok, B);
        __syncthreads();
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;

        int4 reg_a0{}, reg_a1{}, reg_b0{}, reg_b1{};
        if (t + 1 < num_tiles) {
            const int k_next = (t + 1) * BK;
            reg_a0 = load_tile_a_vec(N, block_row, k_next, a_r0, a_c0, vec8_ok, A);
            reg_a1 = load_tile_a_vec(N, block_row, k_next, a_r1, a_c1, vec8_ok, A);
            reg_b0 = load_tile_b_vec(N, k_next, block_col, b_r0, b_c0, vec8_ok, B);
            reg_b1 = load_tile_b_vec(N, k_next, block_col, b_r1, b_c1, vec8_ok, B);
        }

        // Compute BK / WMMA_K = 2 K-steps from current shared-memory stage
        #pragma unroll
        for (int kk = 0; kk < BK; kk += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major>
                a_frag[WARP_M_TILES];
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major>
                b_frag[WARP_N_TILES];

            #pragma unroll
            for (int i = 0; i < WARP_M_TILES; ++i) {
                wmma::load_matrix_sync(
                    a_frag[i],
                    &shared.smem.As[cur][warp_m * 32 + i * WMMA_M][kk],
                    AS_STRIDE);
            }
            #pragma unroll
            for (int j = 0; j < WARP_N_TILES; ++j) {
                wmma::load_matrix_sync(
                    b_frag[j],
                    &shared.smem.Bs[cur][kk][warp_n * 64 + j * WMMA_N],
                    BS_STRIDE);
            }

            #pragma unroll
            for (int i = 0; i < WARP_M_TILES; ++i) {
                #pragma unroll
                for (int j = 0; j < WARP_N_TILES; ++j) {
                    wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]);
                }
            }
        }

        if (t + 1 < num_tiles) {
            *reinterpret_cast<int4*>(&shared.smem.As[nxt][a_r0][a_c0]) = reg_a0;
            *reinterpret_cast<int4*>(&shared.smem.As[nxt][a_r1][a_c1]) = reg_a1;
            *reinterpret_cast<int4*>(&shared.smem.Bs[nxt][b_r0][b_c0]) = reg_b0;
            *reinterpret_cast<int4*>(&shared.smem.Bs[nxt][b_r1][b_c1]) = reg_b1;
            __syncthreads();
        }
    }

    __syncthreads();

    // Write back each warp's 2x4 WMMA fragments via per-warp shared staging
    const int warp_base_row = block_row + warp_m * 32;
    const int warp_base_col = block_col + warp_n * 64;

    #pragma unroll
    for (int i = 0; i < WARP_M_TILES; ++i) {
        #pragma unroll
        for (int j = 0; j < WARP_N_TILES; ++j) {
            wmma::store_matrix_sync(&shared.Cs[warp_id][0][0], acc[i][j],
                                    WMMA_N + 4, wmma::mem_row_major);
            __syncwarp();

            const int tile_row = warp_base_row + i * WMMA_M;
            const int tile_col = warp_base_col + j * WMMA_N;
            #pragma unroll
            for (int e = 0; e < 8; ++e) {
                const int idx = lane_id + e * 32;
                const int r = idx >> 4;
                const int c = idx & 15;
                const int g_r = tile_row + r;
                const int g_c = tile_col + c;
                if (g_r < N && g_c < N) {
                    C[static_cast<size_t>(g_r) * N + g_c] = shared.Cs[warp_id][r][c];
                }
            }
            __syncwarp();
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
    std::printf("[05b_wmma_tiled] Matrix size: %d x %d\n", N, N);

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

    wmma_tiled_fp16_kernel<<<grid, block>>>(N, d_A, d_B, d_C);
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

    // 2. Benchmark cublasGemmEx & wmma_tiled (5 warmup + 20 timed runs, median & peak)
    BenchmarkStats ref_stats = benchmark_kernel_stats([&]() {
        cublas_fp16_gemm_row_major(handle, N, d_A, d_B, d_C_ref);
    }, 5, 20);

    BenchmarkStats kern_stats = benchmark_kernel_stats([&]() {
        wmma_tiled_fp16_kernel<<<grid, block>>>(N, d_A, d_B, d_C);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double ref_med_gflops = gemm_gflops(N, N, N, ref_stats.median_ms);
    const double ref_peak_gflops = gemm_gflops(N, N, N, ref_stats.min_ms);
    const double kern_med_gflops = gemm_gflops(N, N, N, kern_stats.median_ms);
    const double pct_cublas = 100.0 * kern_med_gflops / ref_med_gflops;

    std::printf("cublasGemmEx (median):  %.3f ms | %.2f GFLOPS (peak: %.2f GFLOPS)\n",
                ref_stats.median_ms, ref_med_gflops, ref_peak_gflops);
    std::printf("wmma_tiled (median):    %.3f ms | %.2f GFLOPS | %.2f%% of cuBLAS\n",
                kern_stats.median_ms, kern_med_gflops, pct_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_C_ref));
    return 0;
}
