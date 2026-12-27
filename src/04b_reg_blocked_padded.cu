// Step 4b: Bank-Conflict-Padded FP32 2D Register-Blocked SGEMM + float4 Loads
// Computes C(M x N) = alpha * A(M x K) * B(K x N) + beta * C(M x N) in row-major layout.

#include "cuda_utils.cuh"

#include <cstdlib>
#include <vector>

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;

__global__ void reg_blocked_padded_sgemm_kernel(int M, int N, int K, float alpha,
                                                const float* __restrict__ A,
                                                const float* __restrict__ B,
                                                float beta,
                                                float* __restrict__ C) {
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    __shared__ float As[BK][BM + 4];
    __shared__ float Bs[BK][BN + 4];

    const int thread_row = threadIdx.y * TM;
    const int thread_col = threadIdx.x * TN;

    float regC[TM][TN] = {{0.0f}};
    float regA[TM] = {0.0f};
    float regB[TN] = {0.0f};

    const int a_row = tid >> 1;
    const int a_col = (tid & 1) << 2;
    const int b_row = tid >> 5;
    const int b_col = (tid & 31) << 2;

    const bool vec4_a_ok = ((K & 3) == 0);
    const bool vec4_b_ok = ((N & 3) == 0);
    const int num_tiles = (K + BK - 1) / BK;

    for (int t = 0; t < num_tiles; ++t) {
        const int k_base = t * BK;

        const int g_a_row = block_row + a_row;
        const int g_a_col = k_base + a_col;
        if (vec4_a_ok && g_a_row < M && g_a_col + 3 < K) {
            const float4 tmp = *reinterpret_cast<const float4*>(&A[static_cast<size_t>(g_a_row) * K + g_a_col]);
            As[a_col + 0][a_row] = tmp.x;
            As[a_col + 1][a_row] = tmp.y;
            As[a_col + 2][a_row] = tmp.z;
            As[a_col + 3][a_row] = tmp.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                As[a_col + i][a_row] =
                    (g_a_row < M && (g_a_col + i) < K) ? A[static_cast<size_t>(g_a_row) * K + g_a_col + i] : 0.0f;
            }
        }

        const int g_b_row = k_base + b_row;
        const int g_b_col = block_col + b_col;
        if (vec4_b_ok && g_b_row < K && g_b_col + 3 < N) {
            *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
                *reinterpret_cast<const float4*>(&B[static_cast<size_t>(g_b_row) * N + g_b_col]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                Bs[b_row][b_col + i] =
                    (g_b_row < K && (g_b_col + i) < N) ? B[static_cast<size_t>(g_b_row) * N + g_b_col + i] : 0.0f;
            }
        }
        __syncthreads();

        #pragma unroll
        for (int k = 0; k < BK; ++k) {
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                regA[m] = As[k][thread_row + m];
            }
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                regB[n] = Bs[k][thread_col + n];
            }
            #pragma unroll
            for (int m = 0; m < TM; ++m) {
                #pragma unroll
                for (int n = 0; n < TN; ++n) {
                    regC[m][n] += regA[m] * regB[n];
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
                    C[static_cast<size_t>(g_row) * N + g_col] =
                        alpha * regC[m][n] + beta * C[static_cast<size_t>(g_row) * N + g_col];
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    int M = 4096, N = 4096, K = 4096;
    if (!parse_gemm_args(argc, argv, M, N, K)) {
        return EXIT_FAILURE;
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;

    print_device_info();
    std::printf("[04b_reg_blocked_padded] M=%d, N=%d, K=%d\n", M, N, K);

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

    dim3 block(BN / TN, BM / TM);
    dim3 grid((N + BN - 1) / BN, (M + BM - 1) / BM);

    reg_blocked_padded_sgemm_kernel<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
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
        reg_blocked_padded_sgemm_kernel<<<grid, block>>>(M, N, K, alpha, d_A, d_B, beta, d_C);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double ref_med_gflops = gemm_gflops(M, N, K, ref_stats.median_ms);
    const double ref_peak_gflops = gemm_gflops(M, N, K, ref_stats.min_ms);
    const double kern_med_gflops = gemm_gflops(M, N, K, kern_stats.median_ms);
    const double pct_cublas = 100.0 * kern_med_gflops / ref_med_gflops;

    std::printf("cublasSgemm (median):        %.3f ms | %.2f GFLOPS (peak: %.2f GFLOPS)\n",
                ref_stats.median_ms, ref_med_gflops, ref_peak_gflops);
    std::printf("reg_blocked_padded (median): %.3f ms | %.2f GFLOPS | %.2f%% of cuBLAS\n",
                kern_stats.median_ms, kern_med_gflops, pct_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_C_ref));
    return 0;
}
