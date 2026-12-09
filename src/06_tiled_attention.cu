// Week 4: Fused Tiled Attention Kernel (FlashAttention-style Online Softmax)
// Computes O = softmax(Q * K^T / sqrt(D)) * V without materializing the N x N
// attention matrix in global memory.
// Layout: Q, K, V, O are (BH, N_seq, D) in row-major order, where BH = Batch * Heads.
// Uses online safe-softmax (running max m_i, running sum l_i) in FP32.

#include "cuda_utils.cuh"

#include <cfloat>
#include <cmath>
#include <cstdlib>
#include <vector>

constexpr int BR = 32; // Query rows per block (1 warp: 32 threads)
constexpr int BC = 32; // Key/Value rows per tile
constexpr int HEAD_DIM = 64;

__global__ void tiled_attention_kernel(int N_seq, float scale,
                                       const float* __restrict__ Q,
                                       const float* __restrict__ K,
                                       const float* __restrict__ V,
                                       float* __restrict__ O) {
    const int bh = blockIdx.y;
    const int q_tile = blockIdx.x;
    const int tx = threadIdx.x; // 0..BR-1 (one thread per query row)

    const int q_row = q_tile * BR + tx;
    const size_t bh_offset = static_cast<size_t>(bh) * N_seq * HEAD_DIM;

    __shared__ float Ks[BC][HEAD_DIM];
    __shared__ float Vs[BC][HEAD_DIM];

    // Load Q[q_row, :] into registers
    float q_reg[HEAD_DIM];
    float o_reg[HEAD_DIM];
    #pragma unroll
    for (int d = 0; d < HEAD_DIM; ++d) {
        q_reg[d] = (q_row < N_seq) ? Q[bh_offset + static_cast<size_t>(q_row) * HEAD_DIM + d] : 0.0f;
        o_reg[d] = 0.0f;
    }

    float m_i = -FLT_MAX;
    float l_i = 0.0f;

    const int num_kv_tiles = (N_seq + BC - 1) / BC;

    for (int t = 0; t < num_kv_tiles; ++t) {
        const int kv_row = t * BC + tx;

        // Each of the 32 threads loads 1 row (HEAD_DIM floats) of K and V into shared memory
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            if (kv_row < N_seq) {
                Ks[tx][d] = K[bh_offset + static_cast<size_t>(kv_row) * HEAD_DIM + d];
                Vs[tx][d] = V[bh_offset + static_cast<size_t>(kv_row) * HEAD_DIM + d];
            } else {
                Ks[tx][d] = 0.0f;
                Vs[tx][d] = 0.0f;
            }
        }
        __syncthreads();

        if (q_row < N_seq) {
            float scores[BC];
            float tile_max = -FLT_MAX;

            #pragma unroll
            for (int j = 0; j < BC; ++j) {
                const int col = t * BC + j;
                if (col < N_seq) {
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

            // Rescale previous accumulator before adding new tile contribution
            #pragma unroll
            for (int d = 0; d < HEAD_DIM; ++d) {
                o_reg[d] *= alpha;
            }

            float tile_sum = 0.0f;
            #pragma unroll
            for (int j = 0; j < BC; ++j) {
                const int col = t * BC + j;
                if (col < N_seq) {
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

    if (q_row < N_seq) {
        const float inv_l = 1.0f / l_i;
        #pragma unroll
        for (int d = 0; d < HEAD_DIM; ++d) {
            O[bh_offset + static_cast<size_t>(q_row) * HEAD_DIM + d] = o_reg[d] * inv_l;
        }
    }
}

// Reference CPU implementation for one or all heads to verify exactness
static void cpu_attention_reference(int BH, int N_seq, float scale,
                                    const std::vector<float>& Q,
                                    const std::vector<float>& K,
                                    const std::vector<float>& V,
                                    std::vector<float>& O_ref) {
    std::vector<float> scores(N_seq);
    for (int bh = 0; bh < BH; ++bh) {
        const size_t base = static_cast<size_t>(bh) * N_seq * HEAD_DIM;
        for (int i = 0; i < N_seq; ++i) {
            float row_max = -FLT_MAX;
            for (int j = 0; j < N_seq; ++j) {
                float dot = 0.0f;
                for (int d = 0; d < HEAD_DIM; ++d) {
                    dot += Q[base + i * HEAD_DIM + d] * K[base + j * HEAD_DIM + d];
                }
                scores[j] = dot * scale;
                row_max = std::fmax(row_max, scores[j]);
            }
            float row_sum = 0.0f;
            for (int j = 0; j < N_seq; ++j) {
                scores[j] = std::exp(scores[j] - row_max);
                row_sum += scores[j];
            }
            for (int d = 0; d < HEAD_DIM; ++d) {
                float acc = 0.0f;
                for (int j = 0; j < N_seq; ++j) {
                    acc += (scores[j] / row_sum) * V[base + j * HEAD_DIM + d];
                }
                O_ref[base + i * HEAD_DIM + d] = acc;
            }
        }
    }
}

int main(int argc, char** argv) {
    int BH = (argc > 1) ? std::atoi(argv[1]) : 16;     // Batch * Heads
    int N_seq = (argc > 2) ? std::atoi(argv[2]) : 1024; // Sequence length
    const float scale = 1.0f / std::sqrt(static_cast<float>(HEAD_DIM));

    print_device_info();
    std::printf("[06_tiled_attention] BH=%d, N_seq=%d, D=%d\n", BH, N_seq, HEAD_DIM);

    const size_t elems = static_cast<size_t>(BH) * N_seq * HEAD_DIM;
    std::vector<float> h_Q(elems), h_K(elems), h_V(elems), h_O(elems, 0.0f), h_ref(elems, 0.0f);

    fill_random(h_Q, -1.0f, 1.0f, 111);
    fill_random(h_K, -1.0f, 1.0f, 222);
    fill_random(h_V, -1.0f, 1.0f, 333);

    float *d_Q = nullptr, *d_K = nullptr, *d_V = nullptr, *d_O = nullptr;
    CUDA_CHECK(cudaMalloc(&d_Q, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_K, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_V, elems * sizeof(float)));
    CUDA_CHECK(cudaMalloc(&d_O, elems * sizeof(float)));

    CUDA_CHECK(cudaMemcpy(d_Q, h_Q.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_K, h_K.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemcpy(d_V, h_V.data(), elems * sizeof(float), cudaMemcpyHostToDevice));
    CUDA_CHECK(cudaMemset(d_O, 0, elems * sizeof(float)));

    dim3 block(BR);
    dim3 grid((N_seq + BR - 1) / BR, BH);

    tiled_attention_kernel<<<grid, block>>>(N_seq, scale, d_Q, d_K, d_V, d_O);
    CUDA_CHECK(cudaGetLastError());
    CUDA_CHECK(cudaDeviceSynchronize());
    CUDA_CHECK(cudaMemcpy(h_O.data(), d_O, elems * sizeof(float), cudaMemcpyDeviceToHost));

    // Verify first head (or full tensor for reasonable N_seq) on CPU
    int verify_bh = (N_seq <= 1024) ? BH : 1;
    std::vector<float> h_O_sub(h_O.begin(), h_O.begin() + static_cast<size_t>(verify_bh) * N_seq * HEAD_DIM);
    std::vector<float> h_ref_sub(static_cast<size_t>(verify_bh) * N_seq * HEAD_DIM);
    cpu_attention_reference(verify_bh, N_seq, scale, h_Q, h_K, h_V, h_ref_sub);

    if (!verify_matrices(h_ref_sub, h_O_sub, 1e-3f, 1e-3f)) {
        return EXIT_FAILURE;
    }

    float kernel_ms = benchmark_kernel([&]() {
        tiled_attention_kernel<<<grid, block>>>(N_seq, scale, d_Q, d_K, d_V, d_O);
    });

    // Attention FLOPs: 2 * BH * N^2 * D (QK^T) + 2 * BH * N^2 * D (PV) = 4 * BH * N^2 * D
    double flops = 4.0 * static_cast<double>(BH) * N_seq * N_seq * HEAD_DIM;
    double gflops = flops / (static_cast<double>(kernel_ms) * 1e6);
    double saved_mb = static_cast<double>(BH) * N_seq * N_seq * sizeof(float) / (1024.0 * 1024.0);

    std::printf("Kernel (Tiled Attention): %.3f ms (%.1f GFLOPS, %.1f MB N^2 matrix avoided)\n",
                kernel_ms, gflops, saved_mb);

    CUDA_CHECK(cudaFree(d_Q));
    CUDA_CHECK(cudaFree(d_K));
    CUDA_CHECK(cudaFree(d_V));
    CUDA_CHECK(cudaFree(d_O));
    return 0;
}
