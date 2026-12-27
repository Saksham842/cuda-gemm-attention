// Step 5b: Multi-Warp Double-Buffered FP16 Tensor Core GEMM (nvcuda::wmma)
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

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 32;

constexpr int WARP_M_TILES = 2;
constexpr int WARP_N_TILES = 4;

constexpr int AS_STRIDE = BK + 8;
constexpr int BS_STRIDE = BN + 8;

__device__ __forceinline__ int4 load_tile_a_vec(int M, int K, int block_row, int k_base,
                                                int r, int c, bool vec8_a_ok,
                                                const half* __restrict__ A) {
    const int g_r = block_row + r;
    const int g_c = k_base + c;
    if (vec8_a_ok && g_r < M && g_c + 7 < K) {
        return *reinterpret_cast<const int4*>(&A[static_cast<size_t>(g_r) * K + g_c]);
    }
    int4 out{};
    half* h_ptr = reinterpret_cast<half*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h_ptr[i] = (g_r < M && (g_c + i) < K)
                       ? A[static_cast<size_t>(g_r) * K + g_c + i]
                       : __float2half(0.0f);
    }
    return out;
}

__device__ __forceinline__ int4 load_tile_b_vec(int N, int K, int k_base, int block_col,
                                                int r, int c, bool vec8_b_ok,
                                                const half* __restrict__ B) {
    const int g_r = k_base + r;
    const int g_c = block_col + c;
    if (vec8_b_ok && g_r < K && g_c + 7 < N) {
        return *reinterpret_cast<const int4*>(&B[static_cast<size_t>(g_r) * N + g_c]);
    }
    int4 out{};
    half* h_ptr = reinterpret_cast<half*>(&out);
    #pragma unroll
    for (int i = 0; i < 8; ++i) {
        h_ptr[i] = (g_r < K && (g_c + i) < N)
                       ? B[static_cast<size_t>(g_r) * N + g_c + i]
                       : __float2half(0.0f);
    }
    return out;
}

__global__ void wmma_tiled_fp16_kernel(int M, int N, int K,
                                       const half* __restrict__ A,
                                       const half* __restrict__ B,
                                       float* __restrict__ C) {
    const int tid = threadIdx.x;
    const int warp_id = tid >> 5;
    const int lane_id = tid & 31;
    const int warp_m = warp_id >> 1;
    const int warp_n = warp_id & 1;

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

    const bool vec8_a_ok = ((K & 7) == 0);
    const bool vec8_b_ok = ((N & 7) == 0);
    const int num_tiles = (K + BK - 1) / BK;

    const int a_idx0 = tid;
    const int a_idx1 = tid + 256;
    const int a_r0 = a_idx0 >> 2, a_c0 = (a_idx0 & 3) << 3;
    const int a_r1 = a_idx1 >> 2, a_c1 = (a_idx1 & 3) << 3;

    const int b_idx0 = tid;
    const int b_idx1 = tid + 256;
    const int b_r0 = b_idx0 >> 4, b_c0 = (b_idx0 & 15) << 3;
    const int b_r1 = b_idx1 >> 4, b_c1 = (b_idx1 & 15) << 3;

    if (num_tiles > 0) {
        *reinterpret_cast<int4*>(&shared.smem.As[0][a_r0][a_c0]) =
            load_tile_a_vec(M, K, block_row, 0, a_r0, a_c0, vec8_a_ok, A);
        *reinterpret_cast<int4*>(&shared.smem.As[0][a_r1][a_c1]) =
            load_tile_a_vec(M, K, block_row, 0, a_r1, a_c1, vec8_a_ok, A);

        *reinterpret_cast<int4*>(&shared.smem.Bs[0][b_r0][b_c0]) =
            load_tile_b_vec(N, K, 0, block_col, b_r0, b_c0, vec8_b_ok, B);
        *reinterpret_cast<int4*>(&shared.smem.Bs[0][b_r1][b_c1]) =
            load_tile_b_vec(N, K, 0, block_col, b_r1, b_c1, vec8_b_ok, B);
        __syncthreads();
    }

    for (int t = 0; t < num_tiles; ++t) {
        const int cur = t & 1;
        const int nxt = cur ^ 1;

        int4 reg_a0{}, reg_a1{}, reg_b0{}, reg_b1{};
        if (t + 1 < num_tiles) {
            const int k_next = (t + 1) * BK;
            reg_a0 = load_tile_a_vec(M, K, block_row, k_next, a_r0, a_c0, vec8_a_ok, A);
            reg_a1 = load_tile_a_vec(M, K, block_row, k_next, a_r1, a_c1, vec8_a_ok, A);
            reg_b0 = load_tile_b_vec(N, K, k_next, block_col, b_r0, b_c0, vec8_b_ok, B);
            reg_b1 = load_tile_b_vec(N, K, k_next, block_col, b_r1, b_c1, vec8_b_ok, B);
        }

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
                if (g_r < M && g_c < N) {
                    C[static_cast<size_t>(g_r) * N + g_c] = shared.Cs[warp_id][r][c];
                }
            }
            __syncwarp();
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
    std::printf("[05b_wmma_tiled] M=%d, N=%d, K=%d\n", M, N, K);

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

    wmma_tiled_fp16_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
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
        wmma_tiled_fp16_kernel<<<grid, block>>>(M, N, K, d_A, d_B, d_C);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double ref_med_gflops = gemm_gflops(M, N, K, ref_stats.median_ms);
    const double ref_peak_gflops = gemm_gflops(M, N, K, ref_stats.min_ms);
    const double kern_med_gflops = gemm_gflops(M, N, K, kern_stats.median_ms);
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
