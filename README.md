# cuda-gemm-attention

**FP32 SGEMM progression from `61.75 GFLOPS` to `3,529.51 GFLOPS` (`57.2x` speedup, `87.58%` of FP32 cuBLAS), FP16 Tensor Core WMMA reaching `16,008.64 GFLOPS` (`76.62%` of FP16 cuBLAS, `2.84x` over basic WMMA), and Fused Tiled Attention eliminating `~1,024 MB` (`1.0 GB`) of intermediate $N \times N$ DRAM traffic** — built from scratch in CUDA C++ and verified against `cuBLAS` on an **NVIDIA Tesla T4 (`sm_75`)**.

---

## Target Hardware Specifications

| Spec | NVIDIA Tesla T4 (`sm_75`, Turing) |
| :--- | :--- |
| **Streaming Multiprocessors (SMs)** | 40 SMs (2,560 FP32 CUDA Cores, 320 Turing Tensor Cores) |
| **Memory** | 16 GB GDDR6 (~14.6 GB usable), **320 GB/s** peak bandwidth |
| **FP32 Peak (Theoretical / Sustained)** | 8.1 TFLOPS / ~4.03 TFLOPS (70W TDP, 585 MHz base – 1590 MHz boost) |
| **FP16 Tensor Core Peak (cuBLAS)** | 65.0 TFLOPS theoretical / ~21.96 TFLOPS sustained (`4096 x 4096`) |
| **FP32 Ridge Point** | ~25.3 FLOPs/byte |

---

## GEMM Benchmark Progression (`4096 x 4096` on Tesla T4)

### FP32 SGEMM (`61.75` -> `3,529.51 GFLOPS`, `57.2x` speedup)

| Step | Kernel | Latency (ms) | GFLOPS | cuBLAS GFLOPS | % of FP32 cuBLAS | Speedup vs. Naive |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1: Naive** | [`01_naive_sgemm.cu`](src/01_naive_sgemm.cu) | `2225.721` | `61.75` | `3873.09` | `1.59%` | `1.0x` |
| **Step 2: Coalesced** | [`02_coalesced_sgemm.cu`](src/02_coalesced_sgemm.cu) | `239.580` | `573.67` | `3879.41` | `14.79%` | `9.3x` |
| **Step 3: Shared-Memory Tiled** | [`03_smem_tiled_sgemm.cu`](src/03_smem_tiled_sgemm.cu) | `159.078` | `863.97` | `3706.93` | `23.31%` | `14.0x` |
| **Step 4: 2D Register-Blocked** | [`04_reg_blocked.cu`](src/04_reg_blocked.cu) | `38.940` | `3529.51` | `4030.04` | **`87.58%`** | **`57.2x`** |

### FP16 Tensor Core GEMM (`nvcuda::wmma`, FP32 Accumulation)

| Step | Kernel | Latency (ms) | GFLOPS | FP16 cuBLAS GFLOPS | % of FP16 cuBLAS |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 5a: Basic WMMA FP16** | [`05_wmma_fp16.cu`](src/05_wmma_fp16.cu) | `24.420` | `5628.13` | `21964.35` | `25.62%` |
| **Step 5b: Multi-Warp Double-Buffered WMMA FP16** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | `8.590` | `16008.64` | `20893.02` | **`76.62%`** |

---

## Step 6: Fused Tiled Attention (`batch_heads = 16`, `N = 2048`, `d = 64`)

| Step | Implementation | Latency (ms) | GFLOPS | % of Unfused cuBLAS | N x N Buffer / DRAM Traffic |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 6 (Baseline)** | Unfused (`cublasSgemmStridedBatched` + `row_softmax_kernel`) | `8.330` | `2062.43` | `100.00%` | `256.0 MB` buffer (~`1,024 MB` / `1.0 GB` DRAM traffic) |
| **Step 6: Fused Tiled Attention** | [`06_tiled_attention.cu`](src/06_tiled_attention.cu) (`fused_tiled_attention`) | `24.865` | `690.92` | `33.50%` | **`0.0 MB` (Eliminates 4 passes = ~`1,024 MB` traffic)** |

### Scope & Limitations
- **Forward pass only** (no backward pass / gradient computation).
- **Fixed tile & head dimensions:** `Br = 32`, `Bc = 32`, `d = 64`.
- **Includes $1/\sqrt{d}$ scaling** (`scale = 1.0f / sqrtf(64.0f)`).
- **Non-causal** (no causal/padding attention mask).

---

## Nsight Compute (`ncu`) Hardware Counters

> Captured on Google Colab Tesla T4 (`sm_75`, `2048 x 2048`, `585 MHz` locked profiler SM clock) using `--section SpeedOfLight --section MemoryWorkloadAnalysis`.

| Kernel | Elapsed Cycles | SM Throughput | L1/TEX Throughput | DRAM Throughput | Mem Pipes Busy | Achieved Occupancy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01_naive_sgemm_kernel` | `443.83M` | `6.05%` | `99.89%` | `2.96 GB/s (0.92%)` | `6.05%` | `—` |
| `coalesced_sgemm_kernel` | `31.41M` | `85.52%` | `85.99%` | `31.81 GB/s (9.95%)` | `85.52%` | `—` |
| `smem_tiled_sgemm_kernel` | `24.55M` | `75.30%` | `—` | `40.50 GB/s (12.67%)` | `75.30%` | `99.97%` (`31.99` warps/SM) |
| `reg_blocked_sgemm_kernel` | `5.74M` | `59.07%` | `—` | `20.66 GB/s (6.46%)` | **`18.07%`** | `47.41%` (`15.17` warps/SM, 2 blocks/SM) |

---

## Engineering Post-Mortem: Why Each Optimization Worked (and Where It Hit a Ceiling)

- **Step 1 -> Step 2 (`+9.3x` FP32 speedup, `61.75 -> 573.67 GFLOPS`):** In `01_naive`, `threadIdx.x` mapped to `row`, forcing 32 threads in a warp to stride `N` floats apart on `A` and `C`. `ncu` confirms `01_naive` saturated L1/TEX tag/wavefront units at **`99.89%`** while achieving only **`2.96 GB/s` (`0.92%`)** DRAM throughput and **`6.05%`** SM throughput (`443.83M` cycles). Swapping `threadIdx.x -> col` coalesces loads of `B` and stores of `C` into 128-byte warp transactions, dropping elapsed cycles 14.1x (`31.41M`) and lifting SM throughput to **`85.52%`** and DRAM throughput to **`31.81 GB/s` (`9.95%`)**.
- **Step 2 -> Step 3 (`+1.5x` FP32 speedup, `573.67 -> 863.97 GFLOPS`):** Staging `32x32` tiles in `__shared__` memory cuts global DRAM traffic by 32x, hitting **`99.97%` achieved occupancy** (`31.99` active warps/SM, 1 block of 1,024 threads/SM). However, each thread computes only 1 output (2 shared-memory loads per 2 FLOPs), causing **`Mem Pipes Busy` to hit `75.30%`** and stalling at `24.55M` cycles.
- **Step 4 (`04_reg_blocked`, `87.58%` of FP32 cuBLAS, `3,529.51 GFLOPS`):** Disproves the naive assumption that higher occupancy always wins. Because of `8x8 = 64` register accumulators per thread, achieved occupancy drops to **`47.41%`** (`15.17` active warps/SM, register-limited to 2 blocks of 256 threads/SM). Yet computing `8x8` outer products in registers cuts **`Mem Pipes Busy` from `75.30%` down to `18.07%`** and cuts DRAM throughput in half (`40.50 -> 20.66 GB/s`), reducing elapsed cycles by **4.28x** (`24.55M -> 5.74M` cycles). *(Note: T4's 70W TDP throttles sustained FP32 cuBLAS to ~3.87–4.03 TFLOPS vs. the 8.1 TFLOPS spec-sheet peak.)*
- **Step 5a -> Step 5b (`05_wmma_fp16` at `25.62%` -> `05b_wmma_tiled`):** Turing Tensor Cores (`nvcuda::wmma` `16x16x16`) accelerate math by ~5x, shifting the bottleneck back to memory feeding. Because Turing (`sm_75`) lacks Ampere's hardware `cp.async`, `05b_wmma_tiled.cu` scales up to `128x128x32` block tiles (`2x4 = 8` WMMA accumulators per warp), `int4` 128-bit vectorized loads with `+8` half padding, and 2-stage software double-buffering to overlap global loads with `wmma::mma_sync`.
- **Step 6 (`06_tiled_attention`, `~1,024 MB` DRAM traffic eliminated, `690.92` vs. `2062.43 GFLOPS`):** For `batch_heads = 16, N = 2048, d = 64` in FP32, the $N \times N$ score matrix is `256.0 MB`, and the unfused 3-step pipeline makes **4 passes** over it (~`1,024 MB` / `1.0 GB` total DRAM traffic: write $S$, read $S$, write $P$, read $P$). `fused_tiled_attention` passes verification (`max_abs_diff < 1e-2`) with zero $N \times N$ global writes. At `N = 2048`, transferring `~1,024 MB` at `320 GB/s` takes only ~3.2 ms, so `cuBLAS`'s register-blocked GEMM outpaces scalar SIMT inner loops + `expf()`. Production FlashAttention wins on wall-clock speed by pairing this exact tiling with Tensor Core `mma` tiles or operating at longer contexts ($N \ge 8192$).

---

## Build & Run (Kaggle / Google Colab T4)

```bash
git clone https://github.com/Saksham842/cuda-gemm-attention.git
cd cuda-gemm-attention

# Build all 7 kernels targeting NVIDIA Tesla T4 (-arch=sm_75)
make all

# Run & verify against cuBLAS (median of 20 timed runs)
./build/01_naive 4096
./build/02_coalesced 4096
./build/03_smem_tiled 4096
./build/04_reg_blocked 4096
./build/05_wmma_fp16 4096
./build/05b_wmma_tiled 4096
./build/06_tiled_attention 2048

# Edge-case verification on non-multiple-of-32 matrix size (N = 4090)
make test_edge

# Regenerate the Roofline plot locally
python scripts/plot_roofline.py
```

> See [WORKFLOW.md](WORKFLOW.md) for copy-paste Kaggle and Google Colab (`ncu` profiler) cells.

---

## Development Workflow & Tooling

AI coding assistants were used for benchmark harness boilerplate, CMake/Makefile scaffolding, and documentation formatting. All CUDA kernel designs, memory-layout calculations, Roofline hardware bounds, and benchmark/profiler numbers were reviewed, compiled, and verified against `cuBLAS` on real NVIDIA Tesla T4 (`sm_75`) hardware.

---

## Roofline Model & Kaggle Verification Screenshots

### GEMM Optimization Journey & Roofline Model
![CUDA Matrix Multiplication Optimization Progression on Tesla T4](assets/gemm_progression.png)
![NVIDIA Tesla T4 Roofline](assets/roofline.png)

### Kaggle T4 Outputs (All Kernels `PASS` vs. `cuBLAS`)
![Step 1 Baseline Benchmark on Kaggle T4](assets/01_baseline_benchmark.jpg)
![Step 2-3 Coalesced & Shared-Memory Tiled Benchmark on Kaggle T4](assets/02_03_week2_benchmark.jpg)
![Step 4-5a Register-Blocked & WMMA FP16 Benchmark on Kaggle T4](assets/04_05_week3_benchmark.png)
![Step 6 Fused Tiled Attention Benchmark on Kaggle T4](assets/04_attention_benchmark.png)
