// Step 6: Fused Tiled Attention (FlashAttention-style Forward Kernel)
// Computes O = softmax(Q * K^T / sqrt(d)) * V for (batch_heads, N, d).
// Scope: Forward pass only, fixed HEAD_DIM=64, Br=32, Bc=32, non-causal (no mask).
// CLI: ./build/06_tiled_attention [N] [--heads H] [--dim D] [--corrupt]

#include "cuda_utils.cuh"

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int BR = 32;
constexpr int BC = 32;
constexpr int HEAD_DIM = 64;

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
        if (tid < stride) {
            smem[tid] = fmaxf(smem[tid], smem[tid + stride]);
        }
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
        if (tid < stride) {
            smem[tid] += smem[tid + stride];
        }
        __syncthreads();
    }
    const float inv_sum = 1.0f / smem[0];

    for (int col = tid; col < N; col += blockDim.x) {
        row_ptr[col] *= inv_sum;
    }
}

__global__ void fused_tiled_attention(int N, float scale,
                                      const float* __restrict__ Q,
                                      const float* __restrict__ K,
                                      const float* __restrict__ V,
                                      float* __restrict__ O,
                                      bool corrupt) {
    const int bh = blockIdx.y;
    const int q_tile = blockIdx.x;
    const int tx = threadIdx.x;

    const int q_row = q_tile * BR + tx;
    const size_t bh_offset = static_cast<size_t>(bh) * N * HEAD_DIM;

    __shared__ float Ks[BC][HEAD_DIM];
    __shared__ float Vs[BC][HEAD_DIM];

    float q_reg[HEAD_DIM];
    float o_reg[HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) {
        q_reg[d] = (q_row < N) ? Q[bh_offset + static_cast<size_t>(q_row) * HEAD_DIM + d] : 0.0f;
        o_reg[d] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    const int num_kv_tiles = (N + BC - 1) / BC;

    for (int t = 0; t < num_kv_tiles; ++t) {
        const int kv_row = t * BC + tx;

        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            if (kv_row < N) {
                Ks[tx][d] = K[bh_offset + static_cast<size_t>(kv_row) * HEAD_DIM + d];
                Vs[tx][d] = V[bh_offset + static_cast<size_t>(kv_row) * HEAD_DIM + d];
            } else {
                Ks[tx][d] = 0.0f;
                Vs[tx][d] = 0.0f;
            }
        }
        __syncthreads();

        if (q_row < N) {
            float scores[BC];
            float tile_max = -FLT_MAX;

            #pragma unroll
            for (int j = 0; j < BC; ++j) {
                const int col = t * BC + j;
                if (col < N) {
                    float dot = 0.0f;
                    #pragma unroll
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        dot += q_reg[d] * Ks[j][d];
                    }
                    scores[j] = dot * scale;
                    tile_max = fmaxf(tile_max, scores[j]);
                } else {
                    scores[j] = -FLT_MAX;
                }
            }

            const float m_new = fmaxf(m_i, tile_max);
            const float alpha = (l_i > 0.0f) ? expf(m_i - m_new) : 0.0f;

            #pragma unroll
            for (int d = 0; d < HEAD_DIM; ++d) {
                o_reg[d] *= alpha;
            }

            float tile_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < BC; ++j) {
                const int col = t * BC + j;
                if (col < N) {
                    const float p = expf(scores[j] - m_new);
                    tile_sum += p;
                    #pragma unroll
                    for (int d = 0; d < HEAD_DIM; ++d) {
                        o_reg[d] += p * Vs[j][d];
                    }
                }
            }

            l_i = alpha * l_i + tile_sum;
            m_i = m_new;
        }
        __syncthreads();
    }

    if (q_row < N) {
        const float inv_l = 1.0f / l_i;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            float val = o_reg[d] * inv_l;
            if (corrupt && bh == 0 && q_row == 0 && d == 0) {
                val += 0.05f;
            }
            O[bh_offset + static_cast<size_t>(q_row) * HEAD_DIM + d] = val;
        }
    }
}

static void run_unfused_attention(cublasHandle_t handle, int batch_heads, int N,
                                  float scale, const float* d_Q, const float* d_K,
                                  const float* d_V, float* d_S, float* d_O_ref) {
    const long long int stride_qkv = static_cast<long long int>(N) * HEAD_DIM;
    const long long int stride_s = static_cast<long long int>(N) * N;
    const float zero = 0.0f;
    const float one = 1.0f;

    CUBLAS_CHECK(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_T, CUBLAS_OP_N,
        N, N, HEAD_DIM,
        &scale,
        d_K, HEAD_DIM, stride_qkv,
        d_Q, HEAD_DIM, stride_qkv,
        &zero,
        d_S, N, stride_s,
        batch_heads));

    dim3 sm_grid(N, batch_heads);
    dim3 sm_block(256);
    row_softmax_kernel<<<sm_grid, sm_block>>>(N, d_S);
    CUDA_CHECK(cudaGetLastError());

    CUBLAS_CHECK(cublasSgemmStridedBatched(
        handle, CUBLAS_OP_N, CUBLAS_OP_N,
        HEAD_DIM, N, N,
        &one,
        d_V, HEAD_DIM, stride_qkv,
        d_S, N, stride_s,
        &zero,
        d_O_ref, HEAD_DIM, stride_qkv,
        batch_heads));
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
                std::fprintf(stderr, "Error: Invalid argument '%s'. Usage: %s [N] [--heads H] [--dim D] [--corrupt]\n",
                             argv[i], argv[0]);
                return EXIT_FAILURE;
            }
            N = static_cast<int>(val);
        }
    }

    if (N <= 0 || batch_heads <= 0) {
        std::fprintf(stderr, "Error: seq_len N (%d) and batch_heads (%d) must be positive.\n",
                     N, batch_heads);
        return EXIT_FAILURE;
    }
    if (dim != HEAD_DIM) {
        std::fprintf(stderr, "Error: Unsupported head_dim=%d (06_tiled_attention only supports fixed D=%d).\n",
                     dim, HEAD_DIM);
        return EXIT_FAILURE;
    }

    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));

    print_device_info();
    std::printf("[06_tiled_attention] batch_heads=%d, seq_len=%d, head_dim=%d%s\n",
                batch_heads, N, HEAD_DIM, corrupt ? " (--corrupt ENABLED)" : "");

    const size_t qkv_elems = static_cast<size_t>(batch_heads) * N * HEAD_DIM;
    const size_t qkv_bytes = qkv_elems * sizeof(float);
    const size_t s_bytes = static_cast<size_t>(batch_heads) * N * N * sizeof(float);

    size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    const double s_mb = static_cast<double>(s_bytes) / (1024.0 * 1024.0);
    if (s_bytes + 4 * qkv_bytes > free_vram) {
        std::fprintf(stderr,
                     "Error: Unfused score buffer requires %.1f MB (%.2f GiB), exceeding free VRAM %.1f MB.\n",
                     s_mb, s_mb / 1024.0, static_cast<double>(free_vram) / (1024.0 * 1024.0));
        return EXIT_FAILURE;
    }

    std::vector<float> h_Q(qkv_elems), h_K(qkv_elems), h_V(qkv_elems);
    std::vector<float> h_O(qkv_elems, 0.0f), h_O_ref(qkv_elems, 0.0f);

    fill_random(h_Q, -1.0f, 1.0f, 42);
    fill_random(h_K, -1.0f, 1.0f, 43);
    fill_random(h_V, -1.0f, 1.0f, 44);

    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr;
    float *d_S = nullptr, *d_O_ref = nullptr, *d_O = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&d_K, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&d_V, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&d_S, s_bytes));
    CUDA_CHECK(cudaMalloc(&d_O_ref, qkv_bytes));
    CUDA_CHECK(cudaMalloc(&d_O, qkv_bytes));

    CUDA_CHECK(cudaMemset(d_S, 0, s_bytes));
    CUDA_CHECK(cudaMemset(d_O_ref, 0, qkv_bytes));
    CUDA_CHECK(cudaMemset(d_O, 0, qkv_bytes));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), qkv_bytes, cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), qkv_bytes, cudaMemcpyHostToDevice));

    cublasHandle_t handle{};
    CUBLAS_CHECK(cublasCreate(&handle));

    run_unfused_attention(handle, batch_heads, N, scale, d_Q, d_K, d_V, d_S, d_O_ref);
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_O_ref.data(), d_O_ref, qkv_bytes, cudaMemcpyDeviceToHost));

    dim3 block(BR);
    dim3 grid((N + BR - 1) / BR, batch_heads);

    fused_tiled_attention<<<grid, block>>>(N, scale, d_Q, d_K, d_V, d_O, corrupt);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, qkv_bytes, cudaMemcpyDeviceToHost));

    auto cpu_fp64_attn_elem = [&](size_t idx) -> double {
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
                dot += static_cast<double>(h_Q[base + static_cast<size_t>(row) * HEAD_DIM + d]) *
                       static_cast<double>(h_K[base + static_cast<size_t>(j) * HEAD_DIM + d]);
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
            out += (scores[j] / sum) * static_cast<double>(h_V[base + static_cast<size_t>(j) * HEAD_DIM + col_d]);
        }
        return out;
    };

    if (!verify_matrix_tol(h_O_ref, h_O, 1e-4f, 1e-3f,
                           "unfused batched cuBLAS + Softmax", cpu_fp64_attn_elem)) {
        CUBLAS_CHECK(cublasDestroy(handle));
        CUDA_CHECK(cudaFree(d_Q));
        CUDA_CHECK(cudaFree(d_K));
        CUDA_CHECK(cudaFree(d_V));
        CUDA_CHECK(cudaFree(d_S));
        CUDA_CHECK(cudaFree(d_O_ref));
        CUDA_CHECK(cudaFree(d_O));
        return EXIT_FAILURE;
    }

    BenchmarkStats ref_stats = benchmark_kernel_stats([&]() {
        run_unfused_attention(handle, batch_heads, N, scale, d_Q, d_K, d_V, d_S, d_O_ref);
    }, 5, 20);

    BenchmarkStats kern_stats = benchmark_kernel_stats([&]() {
        fused_tiled_attention<<<grid, block>>>(N, scale, d_Q, d_K, d_V, d_O, corrupt);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double flops = 4.0 * static_cast<double>(batch_heads) * N * N * HEAD_DIM;
    const double unfused_med_gflops = flops / (static_cast<double>(ref_stats.median_ms) * 1e6);
    const double unfused_peak_gflops = flops / (static_cast<double>(ref_stats.min_ms) * 1e6);
    const double fused_med_gflops = flops / (static_cast<double>(kern_stats.median_ms) * 1e6);
    const double speedup = static_cast<double>(ref_stats.median_ms) / static_cast<double>(kern_stats.median_ms);

    std::printf("Unfused cuBLAS + Softmax (median): %.3f ms | %.2f GFLOPS (peak: %.2f GFLOPS)\n",
                ref_stats.median_ms, unfused_med_gflops, unfused_peak_gflops);
    std::printf("Fused Tiled Attention (median):    %.3f ms | %.2f GFLOPS | %.2fx speedup\n",
                kern_stats.median_ms, fused_med_gflops, speedup);
    std::printf("VRAM saved (N x N matrix):         %.1f MB\n", s_mb);

    CUBLAS_CHECK(cublasDestroy(handle));
    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_S));
    CUDA_CHECK(cudaFree(d_O_ref));
    CUDA_CHECK(cudaFree(d_O));
    return 0;
}
