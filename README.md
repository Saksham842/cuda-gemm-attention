# cuda-gemm-attention

A step-by-step, benchmarked CUDA C++ repository progressing from **Naive SGEMM** to **FP16 Tensor Core GEMM** and **Fused Tiled Attention** (FlashAttention-style), built for the **NVIDIA Tesla T4 (`sm_75`)** on Kaggle and Google Colab.

## Quick Start (Kaggle / Google Colab T4)

```bash
git clone https://github.com/Saksham842/cuda-gemm-attention.git
cd cuda-gemm-attention

# Build and run Week 1 (defaults to 4096 x 4096)
make 01_naive
./build/01_naive

# Or pass a custom matrix size N (e.g., 2048)
./build/01_naive 2048

# Build all kernels
make all
```

> See [WORKFLOW.md](WORKFLOW.md) for the step-by-step **Local / Kaggle T4 / Google Colab `ncu` Profiler** setup and screenshot checklist.

## 4-Week Roadmap (Plain-English Guide)

| Week | Kernel File | What It Does & What Bottleneck It Fixes |
| :--- | :--- | :--- |
| **Week 1** | `src/01_naive_sgemm.cu` | **Naive SGEMM (Baseline):** Each thread computes one output element `C[row, col]` by looping over `K`. `threadIdx.x` maps to `row`, so neighboring threads in a warp jump across memory by `N` floats at a time (uncoalesced DRAM reads/writes) and re-read global memory on every multiply-add. |
| **Week 2a** | `src/02_coalesced_sgemm.cu` | **Coalesced Global Memory:** Swaps `threadIdx.x` to `col` and `threadIdx.y` to `row`. Now all 32 threads in a warp read adjacent columns of `B` and write adjacent columns of `C` in a single 128-byte memory transaction. |
| **Week 2b** | `src/03_smem_tiled_sgemm.cu` | **Shared-Memory Tiling:** Loads `32x32` tiles of `A` and `B` into fast on-chip `__shared__` memory so each global memory load is reused 32 times across the thread block, cutting slow DRAM traffic by 32x. |
| **Week 3a** | `src/04_reg_blocked.cu` | **2D Register Blocking:** Each thread computes an `8x8` micro-tile of `C` in registers using an outer product over shared-memory tiles, maximizing arithmetic intensity and hiding shared-memory latency. |
| **Week 3b** | `src/05_wmma_fp16.cu` | **FP16 Tensor Cores (`wmma`):** Uses the T4's specialized `16x16x16` Tensor Core units (`nvcuda::wmma`) with FP16 inputs and FP32 accumulation to unlock up to 65 TFLOPS peak compute. |
| **Week 4** | `src/06_tiled_attention.cu` | **Fused Tiled Attention:** Computes `softmax(Q K^T / sqrt(d)) V` in a single fused kernel using online safe-softmax (`m_i`, `l_i`), avoiding ever writing the huge `N x N` attention matrix to global memory. |

## Week 1 Benchmark Results (NVIDIA T4, `4096 x 4096`)

| Step | Kernel | Size | Latency (ms) | GFLOPS | cuBLAS GFLOPS | % of cuBLAS |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| Week 1 | `01_naive_sgemm` | `4096x4096` | `2225.721` | `61.75` | `3873.09` | `1.59%` |

> **Why ~3.87 TFLOPS instead of the 8.1 TFLOPS spec-sheet peak?**
> The NVIDIA Tesla T4 is a passively cooled **70W TDP** card (585 MHz base clock, 1590 MHz boost clock). Under sustained dense FP32 matrix multiplication, it hits its 70W power limit and throttles the SM clock down from boost toward base, making ~3.5–4.0 TFLOPS the real-world sustained FP32 ceiling for cuBLAS on T4.

![Week 1 Baseline Benchmark on Kaggle T4](assets/01_baseline_benchmark.jpg)

## Roofline Plot

After logging verified runs to `results/benchmarks.csv`, generate the T4 Roofline chart (`8.1 TFLOPS` FP32 peak, `320 GB/s` bandwidth, ridge point `~25.3 FLOPs/byte`):

```bash
python scripts/plot_roofline.py
```

![NVIDIA Tesla T4 Roofline](assets/roofline.png)
