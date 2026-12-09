# cuda-gemm-attention

A step-by-step, benchmarked CUDA C++ progression from **Naive SGEMM** to **2D Register-Blocked SGEMM (87.58% of cuBLAS)**, **FP16 Tensor Core WMMA**, and **Fused Tiled Attention** (FlashAttention-style online softmax), verified against `cuBLAS` on an **NVIDIA Tesla T4 (`sm_75`)**.

## Target Hardware Specifications

| Spec | NVIDIA Tesla T4 (`sm_75`, Turing) |
| :--- | :--- |
| **Streaming Multiprocessors (SMs)** | 40 SMs (2,560 FP32 CUDA Cores, 320 Tensor Cores) |
| **Memory** | 16 GB GDDR6 (~14.6 GB usable), **320 GB/s** peak bandwidth |
| **FP32 Peak (Theoretical / Sustained)** | 8.1 TFLOPS / ~4.03 TFLOPS (70W TDP, 585 MHz base – 1590 MHz boost) |
| **FP16 Tensor Core Peak (cuBLAS)** | 65.0 TFLOPS theoretical / ~21.96 TFLOPS sustained (`4096 x 4096`) |
| **FP32 Ridge Point** | ~25.3 FLOPs/byte |

---

## GEMM Optimization Progression (`4096 x 4096` on Tesla T4)

| Step | Kernel | Latency (ms) | GFLOPS | cuBLAS GFLOPS | % of cuBLAS | Speedup vs. Naive | Key Bottleneck Fixed |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Week 1** | `01_naive_sgemm` | `2225.721` | `61.75` | `3873.09` | `1.59%` | `1.0x` | Baseline (`threadIdx.x -> row`, uncoalesced global reads/writes) |
| **Week 2a** | `02_coalesced_sgemm` | `239.580` | `573.67` | `3879.41` | `14.79%` | `9.3x` | Swapped `threadIdx.x -> col` for 128B coalesced warp transactions |
| **Week 2b** | `03_smem_tiled_sgemm` | `159.078` | `863.97` | `3706.93` | `23.31%` | `14.0x` | `32x32` `__shared__` tiling cuts global DRAM reads by 32x |
| **Week 3a** | `04_reg_blocked` | `38.940` | `3529.51` | `4030.04` | **`87.58%`** | **`57.2x`** | `BM=128, BN=128, BK=8`, `8x8` register micro-tile + `float4` loads + transposed `As` |
| **Week 3b** | `05_wmma_fp16` | `24.420` | `5628.13` | `21964.35` | `25.62%` | **`91.1x`** | `nvcuda::wmma` `16x16x16` FP16 Tensor Cores (FP32 accum); 1.4x faster than FP32 cuBLAS |

### Architectural Takeaways
- **Why `03_smem_tiled` topped out at ~864 GFLOPS (23.31%):** Each thread computes only 1 output element (2 shared-memory loads per 2 FLOPs), leaving math pipes stalled on shared memory, while `32x32 = 1024` threads/block hits the T4's per-SM thread limit (1 block/SM, no latency hiding across blocks).
- **Why `04_reg_blocked` jumped to 87.58% of cuBLAS:** Computing an `8x8` tile per thread in registers cuts shared-memory traffic per FLOP by 8x, and 256 threads/block enables multi-block SM occupancy.
- **Why `05_wmma_fp16` reached 25.62% of FP16 cuBLAS:** Tensor Cores accelerate math by ~5x, shifting the bottleneck back to memory feeding. Turing (`sm_75`) lacks Ampere's hardware `cp.async`, so hiding global-to-shared latency at 22 TFLOPS requires multi-warp software double-buffering and larger per-warp fragment reuse.
- **Why FP32 cuBLAS sustains ~3.87–4.03 TFLOPS (vs. 8.1 TFLOPS spec):** The T4 is a passively cooled 70W card; sustained dense FP32 math hits the 70W TDP limit and throttles clocks down from 1590 MHz boost toward 585 MHz base.

---

## Week 4: Fused Tiled Attention (`batch_heads = 16`, `N = 2048`, `d = 64`)

Compares a 3-step unfused baseline (`cublasSgemmStridedBatched` + `row_softmax_kernel` + `cublasSgemmStridedBatched` materializing `[16, 2048, 2048]` = **256 MB** in VRAM) against `fused_tiled_attention` (FlashAttention-style `Br=32, Bc=32` tiling with online softmax in registers).

| Implementation | Latency (ms) | Effective GFLOPS | Speedup | N x N VRAM Materialized |
| :--- | :--- | :--- | :--- | :--- |
| Unfused (`cuBLAS + Softmax`) | `TBD` | `TBD` | `1.0x` | `256.0 MB` |
| `06_tiled_attention` (Fused) | `TBD` | `TBD` | `TBD` | `0.0 MB` (Saved `256.0 MB`) |

---

## Quick Start (Kaggle / Google Colab T4)

```bash
git clone https://github.com/Saksham842/cuda-gemm-attention.git
cd cuda-gemm-attention

# Build all kernels targeting Tesla T4 (sm_75)
make all

# Run individual benchmarks
./build/01_naive 4096
./build/02_coalesced 4096
./build/03_smem_tiled 4096
./build/04_reg_blocked 4096
./build/05_wmma_fp16 4096
./build/06_tiled_attention 2048
```

Generate the Roofline chart locally from `results/benchmarks.csv`:
```bash
python scripts/plot_roofline.py
```

> See [WORKFLOW.md](WORKFLOW.md) for exact Kaggle and Google Colab (`ncu` profiler) notebook cells.

---

## Visual Proof & Roofline

### NVIDIA Tesla T4 Roofline Model
![NVIDIA Tesla T4 Roofline](assets/roofline.png)

### Kaggle T4 Verification & Benchmarks
![Week 1 Baseline Benchmark on Kaggle T4](assets/01_baseline_benchmark.jpg)
![Week 2 Coalesced & Shared-Memory Tiled Benchmark on Kaggle T4](assets/02_03_week2_benchmark.jpg)
![Week 3 Register-Blocked & WMMA FP16 Benchmark on Kaggle T4](assets/04_05_week3_benchmark.png)
![Week 4 Fused Tiled Attention Benchmark on Kaggle T4](assets/04_attention_benchmark.png)
