// Step 4: FP32 2D Register-Blocked SGEMM + float4 Vector Loads
// Computes C = alpha * (A * B) + beta * C on row-major N x N matrices.
//
// Bottlenecks fixed vs 03_smem_tiled_sgemm:
//   1. Shared-memory bandwidth: Each thread computes an 8 x 8 (TM x TN) tile of C
//      in private registers (64 FMAs = 128 FLOPs per 16 shared-memory loads),
//      reducing shared-memory traffic per FLOP by 8x.
//   2. Occupancy: Uses 256 threads/block (16 x 16) instead of 1024, allowing
//      multiple blocks to reside concurrently per T4 SM to hide __syncthreads() latency.
//   3. Vectorized global loads: Uses 128-bit float4 loads when aligned, and stores
//      As transposed As[BK][BM] so inner-loop register loads are stride-1.

#include "cuda_utils.cuh"

#include <cstdlib>
#include <vector>

constexpr int BM = 128;
constexpr int BN = 128;
constexpr int BK = 8;
constexpr int TM = 8;
constexpr int TN = 8;

__global__ void reg_blocked_sgemm_kernel(int N, float alpha,
                                         const float* __restrict__ A,
                                         const float* __restrict__ B,
                                         float beta,
                                         float* __restrict__ C) {
    // 16 x 16 = 256 threads per block
    const int tid = threadIdx.y * blockDim.x + threadIdx.x;
    const int block_row = blockIdx.y * BM;
    const int block_col = blockIdx.x * BN;

    __shared__ float As[BK][BM];
    __shared__ float Bs[BK][BN];

    const int thread_row = threadIdx.y * TM;
    const int thread_col = threadIdx.x * TN;

    float regC[TM][TN] = {{0.0f}};
    float regA[TM] = {0.0f};
    float regB[TN] = {0.0f};

    // Indexing for 256 threads loading 1 float4 (4 floats) each:
    // A tile is BM x BK = 128 x 8 = 1024 floats (256 float4s)
    const int a_row = tid >> 1;        // 0..127
    const int a_col = (tid & 1) << 2;  // 0 or 4
    // B tile is BK x BN = 8 x 128 = 1024 floats (256 float4s)
    const int b_row = tid >> 5;        // 0..7
    const int b_col = (tid & 31) << 2; // 0, 4, ..., 124

    const bool vec4_ok = ((N & 3) == 0);
    const int num_tiles = (N + BK - 1) / BK;

    for (int t = 0; t < num_tiles; ++t) {
        const int k_base = t * BK;

        // Stage A tile into transposed As[BK][BM]
        const int g_a_row = block_row + a_row;
        const int g_a_col = k_base + a_col;
        if (vec4_ok && g_a_row < N && g_a_col + 3 < N) {
            const float4 tmp = *reinterpret_cast<const float4*>(&A[g_a_row * N + g_a_col]);
            As[a_col + 0][a_row] = tmp.x;
            As[a_col + 1][a_row] = tmp.y;
            As[a_col + 2][a_row] = tmp.z;
            As[a_col + 3][a_row] = tmp.w;
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                As[a_col + i][a_row] =
                    (g_a_row < N && (g_a_col + i) < N) ? A[g_a_row * N + g_a_col + i] : 0.0f;
            }
        }

        // Stage B tile into Bs[BK][BN]
        const int g_b_row = k_base + b_row;
        const int g_b_col = block_col + b_col;
        if (vec4_ok && g_b_row < N && g_b_col + 3 < N) {
            *reinterpret_cast<float4*>(&Bs[b_row][b_col]) =
                *reinterpret_cast<const float4*>(&B[g_b_row * N + g_b_col]);
        } else {
            #pragma unroll
            for (int i = 0; i < 4; ++i) {
                Bs[b_row][b_col + i] =
                    (g_b_row < N && (g_b_col + i) < N) ? B[g_b_row * N + g_b_col + i] : 0.0f;
            }
        }
        __syncthreads();

        // Outer-product accumulation in registers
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

    // Write back 8 x 8 register tile to global C
    #pragma unroll
    for (int m = 0; m < TM; ++m) {
        const int g_row = block_row + thread_row + m;
        if (g_row < N) {
            #pragma unroll
            for (int n = 0; n < TN; ++n) {
                const int g_col = block_col + thread_col + n;
                if (g_col < N) {
                    C[g_row * N + g_col] = alpha * regC[m][n] + beta * C[g_row * N + g_col];
                }
            }
        }
    }
}

int main(int argc, char** argv) {
    const int N = (argc > 1) ? std::atoi(argv[1]) : 4096;
    const float alpha = 1.0f;
    const float beta = 0.0f;

    print_device_info();
    std::printf("[04_reg_blocked] Matrix size: %d x %d\n", N, N);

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

    dim3 block(BN / TN, BM / TM); // 16 x 16 = 256 threads
    dim3 grid((N + BN - 1) / BN, (N + BM - 1) / BM);

    reg_blocked_sgemm_kernel<<<grid, block>>>(N, alpha, d_A, d_B, beta, d_C);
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

    // 3. Benchmark reg_blocked (5 warmup + 20 timed runs)
    float kernel_ms = benchmark_kernel([&]() {
        reg_blocked_sgemm_kernel<<<grid, block>>>(N, alpha, d_A, d_B, beta, d_C);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double cublas_gflops = gemm_gflops(N, N, N, cublas_ms);
    const double kernel_gflops = gemm_gflops(N, N, N, kernel_ms);
    const double pct_cublas = 100.0 * kernel_gflops / cublas_gflops;

    std::printf("cuBLAS:      %.3f ms | %.2f GFLOPS\n", cublas_ms, cublas_gflops);
    std::printf("reg_blocked: %.3f ms | %.2f GFLOPS | %.2f%% of cuBLAS\n",
                kernel_ms, kernel_gflops, pct_cublas);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_A));
    CUDA_CHECK(cudaFree(d_B));
    CUDA_CHECK(cudaFree(d_C));
    CUDA_CHECK(cudaFree(d_C_ref));
    return 0;
}
