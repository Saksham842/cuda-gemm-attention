// Step 6b: Multi-Warp Register-Blocked Fused Tiled Attention (FP32)
// Computes O = softmax(Q * K^T / sqrt(d)) * V for (batch_heads, N, d=64).
// Replaces the 1-warp scalar loop in 06_tiled_attention with a 4-warp (128-thread)
// 2D register-blocked micro-kernel +4 padded shared memory to reduce bank conflicts.

#include "cuda_utils.cuh"

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <cstring>
#include <vector>

constexpr int BR = 32;
constexpr int BC = 32;
constexpr int HEAD_DIM = 64;
constexpr int PAD = 4;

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

// 128 threads/block: blockDim = (8, 16)
// Each thread computes 2x4 tile of S (QK^T) and 2x8 tile of O (PV).
__global__ void fused_tiled_attention_reg_blocked(int N, float scale,
                                                  const float* __restrict__ Q,
                                                  const float* __restrict__ K,
                                                  const float* __restrict__ V,
                                                  float* __restrict__ O,
                                                  bool corrupt) {
    const int bh = blockIdx.y;
    const int q_tile = blockIdx.x;
    const int tx = threadIdx.x; // 0..7
    const int ty = threadIdx.y; // 0..15
    const int tid = ty * blockDim.x + tx; // 0..127

    const int q_base = q_tile * BR;
    const size_t bh_offset = static_cast<size_t>(bh) * N * HEAD_DIM;

    __shared__ float Qs[BR][HEAD_DIM + PAD];
    __shared__ float Ks[BC][HEAD_DIM + PAD];
    __shared__ float Vs[BC][HEAD_DIM + PAD];
    __shared__ float Ss[BR][BC + PAD];
    __shared__ float m_smem[BR];
    __shared__ float l_smem[BR];
    __shared__ float alpha_smem[BR];

    // Load Q tile (32 x 64 = 2048 floats -> 16 floats per thread)
    #pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = tid + i * 128;
        const int r = idx / HEAD_DIM;
        const int c = idx % HEAD_DIM;
        const int g_r = q_base + r;
        Qs[r][c] = (g_r < N) ? Q[bh_offset + static_cast<size_t>(g_r) * HEAD_DIM + c] : 0.0f;
    }

    if (tid < BR) {
        m_smem[tid] = -FLT_MAX;
        l_smem[tid] = 0.0f;
        alpha_smem[tid] = 0.0f;
    }
    __syncthreads();

    float o_reg[2][8] = {{0.0f}};
    const int num_kv_tiles = (N + BC - 1) / BC;

    for (int t = 0; t < num_kv_tiles; ++t) {
        const int kv_base = t * BC;

        #pragma unroll
        for (int i = 0; i < 16; ++i) {
            const int idx = tid + i * 128;
            const int r = idx / HEAD_DIM;
            const int c = idx % HEAD_DIM;
            const int g_r = kv_base + r;
            Ks[r][c] = (g_r < N) ? K[bh_offset + static_cast<size_t>(g_r) * HEAD_DIM + c] : 0.0f;
            Vs[r][c] = (g_r < N) ? V[bh_offset + static_cast<size_t>(g_r) * HEAD_DIM + c] : 0.0f;
        }
        __syncthreads();

        // 1. Register-blocked S_tile = Q_tile * K_tile^T * scale
        float s_reg[2][4] = {{0.0f}};
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            float q_frag[2] = {Qs[ty * 2 + 0][d], Qs[ty * 2 + 1][d]};
            float k_frag[4] = {Ks[tx * 4 + 0][d], Ks[tx * 4 + 1][d],
                               Ks[tx * 4 + 2][d], Ks[tx * 4 + 3][d]};
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int n = 0; n < 4; ++n) {
                    s_reg[m][n] += q_frag[m] * k_frag[n];
                }
            }
        }

        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            #pragma unroll
            for (int n = 0; n < 4; ++n) {
                const int col = kv_base + tx * 4 + n;
                Ss[ty * 2 + m][tx * 4 + n] = (col < N) ? (s_reg[m][n] * scale) : -FLT_MAX;
            }
        }
        __syncthreads();

        // 2. Online safe softmax (first warp: 1 thread per query row)
        if (tid < BR) {
            const int r = tid;
            const int g_r = q_base + r;
            if (g_r < N) {
                float tile_max = -FLT_MAX;
                #pragma unroll
                for (int j = 0; j < BC; ++j) {
                    if (kv_base + j < N) {
                        tile_max = fmaxf(tile_max, Ss[r][j]);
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
                        Ss[r][j] = p;
                        tile_sum += p;
                    } else {
                        Ss[r][j] = 0.0f;
                    }
                }
                l_smem[r] = alpha * l_smem[r] + tile_sum;
                m_smem[r] = m_new;
                alpha_smem[r] = alpha;
            }
        }
        __syncthreads();

        // 3. Register-blocked O_acc = alpha * O_acc + P_tile * V_tile
        #pragma unroll
        for (int m = 0; m < 2; ++m) {
            const float a = alpha_smem[ty * 2 + m];
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                o_reg[m][d] *= a;
            }
        }

        #pragma unroll
        for (int j = 0; j < BC; ++j) {
            float p_frag[2] = {Ss[ty * 2 + 0][j], Ss[ty * 2 + 1][j]};
            float v_frag[8];
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                v_frag[d] = Vs[j][tx * 8 + d];
            }
            #pragma unroll
            for (int m = 0; m < 2; ++m) {
                #pragma unroll
                for (int d = 0; d < 8; ++d) {
                    o_reg[m][d] += p_frag[m] * v_frag[d];
                }
            }
        }
        __syncthreads();
    }

    // Normalize and write O
    #pragma unroll
    for (int m = 0; m < 2; ++m) {
        const int r = ty * 2 + m;
        const int g_r = q_base + r;
        if (g_r < N) {
            const float inv_l = 1.0f / l_smem[r];
            #pragma unroll
            for (int d = 0; d < 8; ++d) {
                const int g_d = tx * 8 + d;
                float val = o_reg[m][d] * inv_l;
                if (corrupt && bh == 0 && g_r == 0 && g_d == 0) {
                    val += 0.05f;
                }
                O[bh_offset + static_cast<size_t>(g_r) * HEAD_DIM + g_d] = val;
            }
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

    row_softmax_kernel<<<dim3(N, batch_heads), dim3(256)>>>(N, d_S);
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
    std::printf("[06b_tiled_attention_reg_blocked] batch_heads=%d, seq_len=%d, head_dim=%d%s\n",
                batch_heads, N, HEAD_DIM, corrupt ? " (--corrupt ENABLED)" : "");

    const size_t qkv_elems = static_cast<size_t>(batch_heads) * N * HEAD_DIM;
    const size_t qkv_bytes = qkv_elems * sizeof(float);
    const size_t s_bytes = static_cast<size_t>(batch_heads) * N * N * sizeof(float);
    const double s_mb = static_cast<double>(s_bytes) / (1024.0 * 1024.0);

    size_t free_vram = 0, total_vram = 0;
    CUDA_CHECK(cudaMemGetInfo(&free_vram, &total_vram));
    if (s_bytes + 4 * qkv_bytes > free_vram) {
        std::fprintf(stderr, "Error: Unfused score buffer (%.1f MB) exceeds free VRAM.\n", s_mb);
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

    dim3 block(8, 16);
    dim3 grid((N + BR - 1) / BR, batch_heads);
    fused_tiled_attention_reg_blocked<<<grid, block>>>(N, scale, d_Q, d_K, d_V, d_O, corrupt);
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
        fused_tiled_attention_reg_blocked<<<grid, block>>>(N, scale, d_Q, d_K, d_V, d_O, corrupt);
        CUDA_CHECK(cudaGetLastError());
    }, 5, 20);

    const double flops = 4.0 * static_cast<double>(batch_heads) * N * N * HEAD_DIM;
    const double unfused_med_gflops = flops / (static_cast<double>(ref_stats.median_ms) * 1e6);
    const double fused_med_gflops = flops / (static_cast<double>(kern_stats.median_ms) * 1e6);
    const double speedup = static_cast<double>(ref_stats.median_ms) / static_cast<double>(kern_stats.median_ms);

    std::printf("Unfused cuBLAS + Softmax (median): %.3f ms | %.2f GFLOPS\n",
                ref_stats.median_ms, unfused_med_gflops);
    std::printf("06b_reg_blocked (median):          %.3f ms | %.2f GFLOPS | %.2fx speedup\n",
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
