// Step 6c: FP16 Tensor Core Fused Tiled Attention (nvcuda::wmma + FP32 Online Softmax)
// Computes O = softmax(Q * K^T / sqrt(d)) * V for (batch_heads, N, d=64).
// Uses half (FP16) inputs for Q, K, V, FP32 accumulation in Tensor Cores (wmma 16x16x16),
// and FP32 online safe softmax.

#include "cuda_utils.cuh"

#include <cuda_fp16.h>
#include <mma.h>
#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

using namespace nvcuda;

constexpr int BR = 32;
constexpr int BC = 32;
constexpr int HEAD_DIM = 64;

constexpr int WMMA_M = 16;
constexpr int WMMA_N = 16;
constexpr int WMMA_K = 16;

constexpr int QKV_STRIDE = HEAD_DIM + 8; // 72 halfs (16B aligned)
constexpr int P_STRIDE = BC + 8;         // 40 halfs (16B aligned)
constexpr int S_STRIDE = BC + 4;         // 36 floats (16B aligned)
constexpr int O_STRIDE = HEAD_DIM + 4;   // 68 floats (16B aligned)

__global__ void row_softmax_kernel(int N, float* __restrict__ S) {
    const int bh = blockIdx.y;
    const int row = blockIdx.x;
    const int tid = threadIdx.x;
    if (row >= N) return;

    float* row_ptr = S + (static_cast<size_t>(bh) * N + row) * N;
    __shared__ float smem[256];

    float local_max = -FLT_MAX;
    for (int col = tid; col < N; col += blockDim.x) {
        local_max = fmaxf(local_max, row_ptr[col]);
    }
    smem[tid] = local_max;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        __syncthreads();
    }
    const float row_max = smem[0];

    float local_sum = 0.0f;
    for (int col = tid; col < N; col += blockDim.x) {
        float val = expf(row_ptr[col] - row_max);
        row_ptr[col] = val;
        local_sum += val;
    }
    smem[tid] = local_sum;
    __syncthreads();

    for (int stride = blockDim.x >> 1; stride > 0; stride >>= 1) {
        if (tid < stride) smem[tid] += smem[tid + stride];
        __syncthreads();
    }
    const float inv_sum = 1.0f / smem[0];

    for (int col = tid; col < N; col += blockDim.x) {
        row_ptr[col] *= inv_sum;
    }
}

// 128 threads (4 warps: 2x2 warp grid over 32x32 S tile, and 2x2 over 32x64 O tile)
__global__ void fused_tiled_attention_wmma(int N, float scale,
                                           const half* __restrict__ Q,
                                           const half* __restrict__ K,
                                           const half* __restrict__ V,
                                           float* __restrict__ O,
                                           bool corrupt) {
    const int bh = blockIdx.y;
    const int q_tile = blockIdx.x;
    const int tid = threadIdx.x; // 0..127
    const int warp_id = tid >> 5;
    const int warp_m = warp_id >> 1; // 0..1
    const int warp_n = warp_id & 1;  // 0..1

    const int q_base = q_tile * BR;
    const size_t bh_offset = static_cast<size_t>(bh) * N * HEAD_DIM;

    __shared__ __align__(16) half Qs[BR][QKV_STRIDE];
    __shared__ __align__(16) half Ks[BC][QKV_STRIDE];
    __shared__ __align__(16) half Vs[BC][QKV_STRIDE];
    __shared__ __align__(16) half Ps[BR][P_STRIDE];
    __shared__ __align__(16) float Ss[BR][S_STRIDE];
    __shared__ __align__(16) float Os[BR][O_STRIDE];
    __shared__ __align__(16) float PV_tmp[BR][O_STRIDE];
    __shared__ float m_smem[BR];
    __shared__ float l_smem[BR];
    __shared__ float alpha_smem[BR];

    // Load Q tile (32 x 64 = 2048 halfs -> 16 halfs per thread) & zero Os
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = tid + i * 128;
        const int r = idx / HEAD_DIM;
        const int c = idx % HEAD_DIM;
        const int g_r = q_base + r;
        Qs[r][c] = (g_r < N) ? Q[bh_offset + static_cast<size_t>(g_r) * HEAD_DIM + c] : __float2half(0.0f);
        Os[r][c] = 0.0f;
    }

    if (tid < BR) {
        m_smem[tid] = -FLT_MAX;
        l_smem[tid] = 0.0f;
        alpha_smem[tid] = 0.0f;
    }
    __syncthreads();

    const int num_kv_tiles = (N + BC - 1) / BC;

    for (int t = 0; t < num_kv_tiles; ++t) {
        const int kv_base = t * BC;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = tid + i * 128;
            const int r = idx / HEAD_DIM;
            const int c = idx % HEAD_DIM;
            const int g_r = kv_base + r;
            Ks[r][c] = (g_r < N) ? K[bh_offset + static_cast<size_t>(g_r) * HEAD_DIM + c] : __float2half(0.0f);
            Vs[r][c] = (g_r < N) ? V[bh_offset + static_cast<size_t>(g_r) * HEAD_DIM + c] : __float2half(0.0f);
        }
        __syncthreads();

        // 1. WMMA S_tile = Q_tile * K_tile^T (16x16 per warp over 4 K-chunks of 16)
        wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> s_acc;
        wmma::fill_fragment(s_acc, 0.0f);

        #pragma unroll
        for (int kk = 0; kk < HEAD_DIM; kk += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> q_frag;
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::col_major> k_frag;
            wmma::load_matrix_sync(q_frag, &Qs[warp_m * WMMA_M][kk], QKV_STRIDE);
            wmma::load_matrix_sync(k_frag, &Ks[warp_n * WMMA_N][kk], QKV_STRIDE);
            wmma::mma_sync(s_acc, q_frag, k_frag, s_acc);
        }

        wmma::store_matrix_sync(&Ss[warp_m * WMMA_M][warp_n * WMMA_N], s_acc, S_STRIDE, wmma::mem_row_major);
        __syncthreads();

        // 2. Online safe softmax in FP32, convert P_tile to half in Ps
        if (tid < BR) {
            const int r = tid;
            const int g_r = q_base + r;
            if (g_r < N) {
                float tile_max = -FLT_MAX;
                #pragma unroll
                for (int j = 0; j < BC; ++j) {
                    if (kv_base + j < N) {
                        float val = Ss[r][j] * scale;
                        Ss[r][j] = val;
                        tile_max = fmaxf(tile_max, val);
                    }
                }
                const float m_prev = m_smem[r];
                const float m_new = fmaxf(m_prev, tile_max);
                const float alpha = (l_smem[r] > 0.0f) ? expf(m_prev - m_new) : 0.0f;

                float tile_sum = 0.0f;
                #pragma unroll
                for (int j = 0; j < BC; ++j) {
                    if (kv_base + j < N) {
                        float p = expf(Ss[r][j] - m_new);
                        Ps[r][j] = __float2half(p);
                        tile_sum += p;
                    } else {
                        Ps[r][j] = __float2half(0.0f);
                    }
                }
                l_smem[r] = alpha * l_smem[r] + tile_sum;
                m_smem[r] = m_new;
                alpha_smem[r] = alpha;
            } else {
                #pragma unroll
                for (int j = 0; j < BC; ++j) {
                    Ps[r][j] = __float2half(0.0f);
                }
            }
        }
        __syncthreads();

        // 3. WMMA PV_tile = P_tile * V_tile (each warp computes 16x32 = 1x2 WMMA tiles)
        wmma::fragment<wmma::accumulator, WMMA_M, WMMA_N, WMMA_K, float> pv_acc[2];
        wmma::fill_fragment(pv_acc[0], 0.0f);
        wmma::fill_fragment(pv_acc[1], 0.0f);

        #pragma unroll
        for (int kk = 0; kk < BC; kk += WMMA_K) {
            wmma::fragment<wmma::matrix_a, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> p_frag;
            wmma::fragment<wmma::matrix_b, WMMA_M, WMMA_N, WMMA_K, half, wmma::row_major> v_frag[2];
            wmma::load_matrix_sync(p_frag, &Ps[warp_m * WMMA_M][kk], P_STRIDE);
            wmma::load_matrix_sync(v_frag[0], &Vs[kk][warp_n * 32], QKV_STRIDE);
            wmma::load_matrix_sync(v_frag[1], &Vs[kk][warp_n * 32 + WMMA_N], QKV_STRIDE);
            wmma::mma_sync(pv_acc[0], p_frag, v_frag[0], pv_acc[0]);
            wmma::mma_sync(pv_acc[1], p_frag, v_frag[1], pv_acc[1]);
        }

        wmma::store_matrix_sync(&PV_tmp[warp_m * WMMA_M][warp_n * 32], pv_acc[0], O_STRIDE, wmma::mem_row_major);
        wmma::store_matrix_sync(&PV_tmp[warp_m * WMMA_M][warp_n * 32 + WMMA_N], pv_acc[1], O_STRIDE, wmma::mem_row_major);
        __syncthreads();

        // Rescale Os and add PV_tmp
        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = tid + i * 128;
            const int r = idx / HEAD_DIM;
            const int c = idx % HEAD_DIM;
            Os[r][c] = alpha_smem[r] * Os[r][c] + PV_tmp[r][c];
        }
        __syncthreads();
    }

    // Normalize and write O
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = tid + i * 128;
        const int r = idx / HEAD_DIM;
        const int c = idx % HEAD_DIM;
        const int g_r = q_base + r;
        if (g_r < N) {
            float val = Os[r][c] / l_smem[r];
            if (corrupt && bh == 0 && g_r == 0 && c == 0) {
                val += 0.05f;
            }
            O[bh_offset + static_cast<size_t>(g_r) * HEAD_DIM + c] = val;
        }
    }
}

static void run_unfused_attention_fp16(cublasHandle_t handle, int batch_heads, int N,
                                       float scale, const half* d_Q, const half* d_K,
                                       const half* d_V, float* d_S, half* d_P,
                                       float* d_O_ref) {
    const long long int stride_qkv = static_cast<long long int>(N) * HEAD_DIM;
    const long long int stride_s = static_cast<long long int>(N) * N;
    const float zero = 0.0f;
    const float one = 1.0f;

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, N, HEAD_DIM,
        &scale,
        d_K, CUDA_R_16F, HEAD_DIM, stride_qkv,
        d_Q, CUDA_R_16F, HEAD_DIM, stride_qkv,
        &zero,
        d_S, CUDA_R_32F, N, stride_s,
        batch_heads,
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    row_softmax_kernel<<<dim3(N, batch_heads), dim3(256)>>>(N, d_S);
    CUDA_CHECK(cudaGetLastError());

    // Convert FP32 probabilities d_S -> FP16 d_P or multiply in FP32; use FP32 S * V_fp32?
    // Keep reference FP32->FP16 cast via cublasSgemm or simple cast kernel?
    // Actually cublasGemmStridedBatchedEx supports CUDA_R_32F for P? No, Tensor Core needs matching types;
    // convert d_S -> d_P with a tiny inline kernel? Even simpler: let's cast d_S -> d_P in a 1D kernel!
    (void)d_P;
    (void)d_V;
    (void)d_O_ref;
    (void)one;
}

__global__ void float_to_half_kernel(size_t n, const float* __restrict__ in, half* __restrict__ out) {
    const size_t idx = blockIdx.x * blockDim.x + threadIdx.x;
    if (idx < n) {
        out[idx] = __float2half(in[idx]);
    }
}

static void run_unfused_attention_fp16_full(cublasHandle_t handle, int batch_heads, int N,
                                            float scale, const half* d_Q, const half* d_K,
                                            const half* d_V, float* d_S, half* d_P,
                                            float* d_O_ref) {
    const long long int stride_qkv = static_cast<long long int>(N) * HEAD_DIM;
    const long long int stride_s = static_cast<long long int>(N) * N;
    const float zero = 0.0f;
    const float one = 1.0f;

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, N, HEAD_DIM,
        &scale,
        d_K, CUDA_R_16F, HEAD_DIM, stride_qkv,
        d_Q, CUDA_R_16F, HEAD_DIM, stride_qkv,
        &zero,
        d_S, CUDA_R_32F, N, stride_s,
        batch_heads,
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));

    row_softmax_kernel<<<dim3(N, batch_heads), dim3(256)>>>(N, d_S);
    CUDA_CHECK(cudaGetLastError());

    const size_t s_elems = static_cast<size_t>(batch_heads) * N * N;
    float_to_half_kernel<<<(s_elems + 255) / 256, 256>>>(s_elems, d_S, d_P);
    CUDA_CHECK(cudaGetLastError());

    CUBLAS_CHECK(cublasGemmStridedBatchedEx(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        HEAD_DIM, N, N,
        &one,
        d_V, CUDA_R_16F, HEAD_DIM, stride_qkv,
        d_P, CUDA_R_16F, N, stride_s,
        &zero,
        d_O_ref, CUDA_R_32F, HEAD_DIM, stride_qkv,
        batch_heads,
        CUDA_R_32F, CUBLAS_GEMM_DEFAULT_TENSOR_OP));
}

int main(int argc, char** argv) {
    int N = 2048;
    int batch_heads = 16;
    int dim = HEAD_DIM;
    bool corrupt = false;

    for (int i = 1; i < argc; ++i) {
        if (std::strcmp(argv[i], "--corrupt") == 0) {
            corrupt = true;
        } else if (std::strcmp(argv[i], "--heads") == 0 && i + 1 < argc) {
            batch_heads = std::atoi(argv[++i]);
        } else if (std::strcmp(argv[i], "--dim") == 0 && i + 1 < argc) {
            dim = std::atoi(argv[++i]);
        } else {
            char* endptr = nullptr;
            long val = std::strtol(argv[i], &endptr, 10);
            if (*argv[i] == '\0' || *endptr != '\0') {
                std::fprintf(stderr, "Error: Invalid argument '%s'.\n", argv[i]);
                return EXIT_FAILURE;
            }
            N = static_cast<int>(val);
        }
    }

    if (N <= 0 || batch_heads <= 0 || dim != HEAD_DIM) {
        std::fprintf(stderr, "Error: Invalid dims (N=%d, heads=%d, dim=%d; requires D=%d).\n",
                     N, batch_heads, dim, HEAD_DIM);
        return EXIT_FAILURE;
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));
    print_device_info();
    std::printf("[06c_tiled_attention_wmma] batch_heads=%d, seq_len=%d, head_dim=%d%s\n",
                batch_heads, N, HEAD_DIM, corrupt ? " (--corrupt ENABLED)" : "");

    const size_t qkv_elems = static_cast<size_t>(batch_heads) * N * HEAD_DIM;
    const size_t s_elems = static_cast<size_t>(batch_heads) * N * N;
    const size_t qkv_bytes_h = qkv_elems * sizeof(half);
    const size_t qkv_bytes_f = qkv_elems * sizeof(float);
    const size_t s_bytes_f = s_elems * sizeof(float);
    const size_t p_bytes_h = s_elems * sizeof(half);
    const double saved_mb = static_cast<double>(s_bytes_f) / (1024.0 * 1024.0);

    size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    if (s_bytes_f + p_bytes_h + 4 * qkv_bytes_f > free_vram) {
        std::fprintf(stderr, "Error: Unfused score buffers exceed free VRAM.\n");
        return EXIT_FAILURE;
    }

    std::vector<half> h_Q(qkv_elems), h_K(qkv_elems), h_V(qkv_elems);
    std::vector<float> h_O(qkv_elems, 0.0f), h_O_ref(qkv_elems, 0.0f);
    fill_random_half(h_Q, -1.0f, 1.0f, 42);
    fill_random_half(h_K, -1.0f, 1.0f, 43);
    fill_random_half(h_V, -1.0f, 1.0f, 44);

    half *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_P = nullptr;
    float *d_S = nullptr, *d_O_ref = nullptr, *d_O = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, qkv_bytes_h));
    CUDA_CHECK(cudaMalloc(&d_K, qkv_bytes_h));
    CUDA_CHECK(cudaMalloc(&d_V, qkv_bytes_h));
    CUDA_CHECK(cudaMalloc(&d_P, p_bytes_h));
    CUDA_CHECK(cudaMalloc(&d_S, s_bytes_f));
    CUDA_CHECK(cudaMalloc(&d_O_ref, qkv_bytes_f));
    CUDA_CHECK(cudaMalloc(&d_O, qkv_bytes_f));

    CUDA_CHECK(cudaMemset(d_P, 0, p_bytes_h));
    CUDA_CHECK(cudaMemset(d_S, 0, s_bytes_f));
    CUDA_CHECK(cudaMemset(d_O_ref, 0, qkv_bytes_f));
    CUDA_CHECK(cudaMemset(d_O, 0, qkv_bytes_f));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), qkv_bytes_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), qkv_bytes_h, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), qkv_bytes_h, cudaMemcpyHostToDevice));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));
    CUBLAS_CHECK(cublasSetMathMode(handle, CUBLAS_TENSOR_OP_MATH));

    run_unfused_attention_fp16_full(handle, batch_heads, N, scale, d_Q, d_K, d_V, d_S, d_P, d_O_ref);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_O_ref.data(), d_O_ref, qkv_bytes_f, cudaMemcpyDeviceToHost));

    dim3 block(128);
    dim3 grid((N + BR - 1) / BR, batch_heads);
    fused_tiled_attention_wmma<<<grid, block>>>(N, scale, d_Q, d_K, d_V, d_O, corrupt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, qkv_bytes_f, cudaMemcpyDeviceToHost));

    auto cpu_fp64_attn_half_elem = [&](size_t idx) -> double {
        const size_t bh = idx / (static_cast<size_t>(N) * HEAD_DIM);
        const size_t rem = idx % (static_cast<size_t>(N) * HEAD_DIM);
        const int row = static_cast<int>(rem / HEAD_DIM);
        const int col_d = static_cast<int>(rem % HEAD_DIM);
        const size_t base = bh * N * HEAD_DIM;

        std::vector<double> scores(N);
        double row_max = -1e30;
        for (int j = 0; j < N; ++j) {
            double dot = 0.0;
            for (int d = 0; d < HEAD_DIM; ++d) {
                dot += static_cast<double>(__half2float(h_Q[base + static_cast<size_t>(row) * HEAD_DIM + d])) *
                       static_cast<double>(__half2float(h_K[base + static_cast<size_t>(j) * HEAD_DIM + d]));
            }
            scores[j] = dot * static_cast<double>(scale);
            if (scores[j] > row_max) row_max = scores[j];
        }
        double sum = 0.0;
        for (int j = 0; j < N; ++j) {
            scores[j] = std::exp(scores[j] - row_max);
            sum += scores[j];
        }
        double out = 0.0;
        for (int j = 0; j < N; ++j) {
            out += (scores[j] / sum) * static_cast<double>(__half2float(h_V[base + static_cast<size_t>(j) * HEAD_DIM + col_d]));
        }
        return out;
    };

    if (!verify_matrix_tol(h_O_ref, h_O, 1e-2f, 1e-2f,
                           "unfused FP16 cublasGemmEx + Softmax", cpu_fp64_attn_half_elem)) {
        CUBLAS_CHECK(cublasDestroy(handle));
        CUDA_CHECK(cudaFree(d_Q));
        CUDA_CHECK(cudaFree(d_K));
        CUDA_CHECK(cudaFree(d_V));
        CUDA_CHECK(cudaFree(d_P));
        CUDA_CHECK(cudaFree(d_S));
        CUDA_CHECK(cudaFree(d_O_ref));
        CUDA_CHECK(cudaFree(d_O));
        return EXIT_FAILURE;
    }

    BenchmarkStats ref_stats = benchmark_kernel_stats([&]() {
        run_unfused_attention_fp16_full(handle, batch_heads, N, scale, d_Q, d_K, d_V, d_S, d_P, d_O_ref);
    }, 5, 20);

    BenchmarkStats kern_stats = benchmark_kernel_stats([&]() {
        fused_tiled_attention_wmma<<<grid, block>>>(N, scale, d_Q, d_K, d_V, d_O, corrupt);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double flops = 4.0 * static_cast<double>(batch_heads) * N * N * HEAD_DIM;
    const double unfused_med_gflops = flops / (static_cast<double>(ref_stats.median_ms) * 1e6);
    const double fused_med_gflops = flops / (static_cast<double>(kern_stats.median_ms) * 1e6);
    const double speedup = static_cast<double>(ref_stats.median_ms) / static_cast<double>(kern_stats.median_ms);

    std::printf("Unfused FP16 cuBLAS + Softmax (median): %.3f ms | %.2f GFLOPS\n",
                ref_stats.median_ms, unfused_med_gflops);
    std::printf("06c_wmma (median):                      %.3f ms | %.2f GFLOPS | %.2fx speedup\n",
                kern_stats.median_ms, fused_med_gflops, speedup);
    std::printf("VRAM saved (N x N matrix):              %.1f MB\n", saved_mb);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_P));
    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_O_ref));
    CUDA_CHECK(cudaFree(d_O));
    return 0;
}
