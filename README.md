# cuda-gemm-attention

A step-by-step CUDA C++ project that speeds up matrix multiplication from a slow baseline to near-`cuBLAS` speed (**`50.9x` faster in FP32**, **`89.38%` of FP32 cuBLAS**; **`75.96%` of FP16 Tensor Core cuBLAS**), plus a **Fused Tiled Attention** kernel that eliminates **`~1,024 MB` (`1.0 GB`) of extra GPU memory traffic**. All kernels were built from scratch and verified on an **NVIDIA Tesla T4 (`sm_75`)**.

| Hardware Spec | NVIDIA Tesla T4 (`sm_75`, Turing) |
| :--- | :--- |
| **Compute Units** | 40 Streaming Multiprocessors (2,560 FP32 CUDA Cores, 320 Tensor Cores) |
| **Clocks & Memory** | 1590 MHz boost / 5001 MHz memory clock, 16 GB GDDR6 (**320 GB/s** bandwidth) |
| **Peak Compute** | 8.1 TFLOPS FP32 (~3.63 TFLOPS sustained cuBLAS at 70W power limit) / **65 TFLOPS** FP16/FP32 Tensor Core datasheet peak (~18.57 TFLOPS sustained cuBLAS) |

---

## Performance & Roofline Charts

![GEMM Progression](assets/gemm_progression.png)

![Empirical Roofline](assets/roofline.png)

---

## Verified Benchmark Results (NVIDIA Tesla T4, `sm_75`)

> **How we measured:** All runs ran back-to-back on a Tesla T4 (`1590 MHz` SM / `5001 MHz` memory clock).
> - **Averaging:** 20-run mean (`mean_20`) for `01`–`05a`, `04_edge`, and `06`; 20-run median (`median_20`) for `05b` and `05b_edge`.
> - **References & Error Limits:** Compared against `cublasSgemm` (`tol = 1.0e-02`) for FP32 GEMMs, `cublasGemmEx` (`CUDA_R_16F` inputs, `CUDA_R_32F` math, `tol = 5.0e-02`) for FP16 Tensor Cores, and an unfused 3-step `cuBLAS + Softmax` pipeline (`tol = 1.0e-02`) for Attention.

### 1. Matrix Multiplication (`4096 x 4096` & `4090 x 4090` Edge Cases)

| Step | Kernel | Size | Averaging | Time (ms) | GFLOPS | cuBLAS GFLOPS | % of cuBLAS | Max Error |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1: Naive** | [`01_naive_sgemm.cu`](src/01_naive_sgemm.cu) | `4096` | `mean_20` | `2219.628` | `61.92` | `4167.59` | `1.49%` | `0.000e+00` |
| **Step 2: Coalesced** | [`02_coalesced_sgemm.cu`](src/02_coalesced_sgemm.cu) | `4096` | `mean_20` | `261.728` | `525.12` | `3668.64` | `14.31%` | `0.000e+00` |
| **Step 3: Shared-Memory Tiled** | [`03_smem_tiled_sgemm.cu`](src/03_smem_tiled_sgemm.cu) | `4096` | `mean_20` | `171.336` | `802.16` | `3595.94` | `22.31%` | `0.000e+00` |
| **Step 4: Register-Blocked** | [`04_reg_blocked.cu`](src/04_reg_blocked.cu) | `4096` | `mean_20` | `43.647` | `3148.87` | `3523.09` | **`89.38%`** | `0.000e+00` |
| **Step 4b: Padded Reg-Blocked** | [`04b_reg_blocked_padded.cu`](src/04b_reg_blocked_padded.cu) | `4096` | `median_20` | `TBD` | `TBD` | `TBD` | `TBD` | `TBD` |
| **Step 4 (Edge)** | [`04_reg_blocked.cu`](src/04_reg_blocked.cu) | `4090` | `mean_20` | `47.477` | `2882.18` | `3551.11` | `81.16%` | `0.000e+00` |
| **Step 5a: Basic Tensor Core** | [`05_wmma_fp16.cu`](src/05_wmma_fp16.cu) | `4096` | `mean_20` | `26.927` | `5104.06` | `18371.17` | `27.78%` | `0.000e+00` |
| **Step 5b: Double-Buffered TC** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | `4096` | `median_20` | `9.745` | `14102.94` | `18567.25` | **`75.96%`** | `0.000e+00` |
| **Step 5b (Edge)** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | `4090` | `median_20` | `14.048` | `9740.26` | `15038.71` | `64.77%` | `1.450e-04` |

### 2. Fused Tiled Attention (`batch_heads = 16`, `N = 2048`, `d = 64`)

| Step | Implementation | Averaging | Time (ms) | GFLOPS | % of Unfused | Max Error | Extra GPU Memory Traffic |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | Unfused (`cuBLAS` + Softmax kernel) | `mean_20` | `9.814` | `1750.62` | `100.00%` | `0.000e+00` | `256.0 MB` grid (~`1,024 MB` across 4 reads/writes) |
| **Step 6: Fused** | [`06_tiled_attention.cu`](src/06_tiled_attention.cu) | `mean_20` | `25.378` | `676.97` | `38.67%` | `1.788e-07` | **`0.0 MB`** (Eliminates all ~`1,024 MB` of grid traffic) |

- **Scope & Why Unfused Is Faster Here:** Forward pass only, fixed tile sizes (`Br = 32, Bc = 32, d = 64`), includes $1/\sqrt{d}$ scaling, and non-causal (no attention mask). At `N = 2048`, moving `~1,024 MB` takes only ~3.2 ms on a 320 GB/s GPU, so `cuBLAS`'s tuned matrix math beats our simple 1-warp loop + `expf()`. Fused FlashAttention wins on speed when combined with Tensor Cores or longer sequences ($N \ge 8192$).
- **Next Re-Run (`TBD`):** All binaries now use `std::mt19937` uniform `[-1, 1]` inputs, 5-sample CPU `double` checks, and 20-run median + peak timing. Full `median_20` re-run numbers for Steps `01`–`06` and `04b` are `TBD`.

---

## What the GPU Profiler (`ncu`) Showed

> **Note:** Captured on Google Colab Tesla T4 (`2048 x 2048`) with the profiler locking the GPU clock at **`585 MHz`** (base clock) so we can compare kernel efficiency fairly.

### 1. Why Each FP32 Step Got Faster (`01` through `04`)

| Kernel | Cycles | Compute Busy | Cache Busy | Memory Speed | Memory Pipes Busy | Active Threads (Occupancy) | Shared Memory Conflicts (Load / Store) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01_naive_sgemm_kernel` | `443.83M` | `6.05%` | `99.89%` | `2.96 GB/s (0.92%)` | `6.05%` | `—` | `—` |
| `coalesced_sgemm_kernel` | `31.41M` | `85.52%` | `85.99%` | `31.81 GB/s (9.95%)` | `85.52%` | `—` | `—` |
| `smem_tiled_sgemm_kernel` | `24.55M` | `75.30%` | `—` | `40.50 GB/s (12.67%)` | `75.30%` | `99.97%` (`31.99` warps/SM) | `0 / 0` |
| `reg_blocked_sgemm_kernel` | `5.74M` | `59.07%` | `—` | `20.66 GB/s (6.46%)` | **`18.07%`** | `47.41%` (`15.17` warps/SM, 2 blocks/SM) | `33,554,432 / 2,097,152` |

- **Step 1 -> Step 2 (Fix reading order):** In `01_naive`, neighboring threads jumped across rows instead of reading side-by-side, jamming the L1 cache (`99.89%`) while starving the GPU (`2.96 GB/s`). Reading adjacent columns in `02_coalesced` cut runtime cycles **14.1x** (`443.83M -> 31.41M`).
- **Step 3 vs. Step 4 (Fewer active threads can still be 4.28x faster):** `03_smem_tiled` kept `99.97%` of threads active with zero shared-memory conflicts, but threads spent `75.30%` of their time waiting on shared memory (`Mem Pipes Busy`). `04_reg_blocked` kept an `8x8` patch in fast thread registers, cutting active threads to `47.41%` but dropping memory-pipe wait time to `18.07%`—running **4.28x** faster (`5.74M` cycles). Because `04` uses an unpadded `128`-wide tile, it still had `33.5M` load / `2.1M` store bank conflicts (threads hitting the same shared-memory bank at once), which Step `04b` fixes by adding `+4` padding.
- **Why cuBLAS tops out near ~3.6–4.0 TFLOPS instead of 8.1 TFLOPS:** The T4 is a passively cooled **70W** card, so heavy FP32 math hits the power limit and lowers the GPU clock from 1590 MHz toward 585 MHz.

### 2. Why Double-Buffered Tensor Cores (`05b`) Jumped 2.76x Over `05a`

> Stall numbers below are in **warps per issue-active cycle**.

| Kernel | Tensor Core Active Time | Data-Wait Stalls (`short_scoreboard`) | Instruction Queue Stalls (`mio_throttle`) | Plain-English Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| `05_wmma_fp16` (`05a`) | `16.94%` | `2.72` | `0.48` | Tensor Cores sit idle waiting on data loads |
| `05b_wmma_tiled` (`05b`) | **`49.13%`** (`2.90x`) | **`0.63`** (`4.3x` drop) | `2.55` | Prefetching the next tile while computing keeps Tensor Cores busy |

- Because the T4 (`sm_75`) lacks newer hardware async-copy instructions (`cp.async`), `05b_wmma_tiled` uses two shared-memory buffers (`double-buffering`) to load the next tile while the Tensor Cores multiply the current one. This nearly triples Tensor Core activity (`16.94% -> 49.13%`) and cuts data-wait stalls by **4.3x** (`2.72 -> 0.63` warps per issue-active cycle). The higher `mio_throttle` (`0.48 -> 2.55` warps per issue-active cycle) may come from `wmma::load_matrix_sync` instruction overhead compared to `cuBLAS`'s `ldmatrix` (`LDSM`) instructions (to be checked with `make sass`).

---

## Build & Run

```bash
git clone https://github.com/Saksham842/cuda-gemm-attention.git
cd cuda-gemm-attention

# Build all 8 kernels for NVIDIA Tesla T4 (-arch=sm_75)
make all

# Run & verify against cuBLAS + CPU double-precision samples
./build/01_naive 4096
./build/01_naive 2048 --corrupt   # Negative test: confirms FAIL check works
./build/02_coalesced 4096
./build/03_smem_tiled 4096
./build/04_reg_blocked 4096
./build/04b_reg_blocked_padded 4096
./build/05_wmma_fp16 4096
./build/05b_wmma_tiled 4096
./build/06_tiled_attention 2048

# Edge-case check (4090 x 4090) & Tensor Core SASS instruction check
make test_edge
make sass

# Regenerate charts locally & clean build files
python scripts/plot_roofline.py
make clean
```

> See [WORKFLOW.md](WORKFLOW.md) for copy-paste Kaggle and Google Colab (`ncu` profiler) notebook cells.

---

<details>
<summary>Raw Tesla T4 Verification & Nsight Compute Output</summary>

```text
=== Unified Tesla T4 Sweep (1590 MHz SM / 5001 MHz Mem) ===
[01_naive_sgemm]       N=4096 (mean_20):   2219.628 ms |    61.92 GFLOPS | cuBLAS:  4167.59 GFLOPS ( 1.49%) | PASS max_abs_diff=0.000e+00
[02_coalesced_sgemm]   N=4096 (mean_20):    261.728 ms |   525.12 GFLOPS | cuBLAS:  3668.64 GFLOPS (14.31%) | PASS max_abs_diff=0.000e+00
[03_smem_tiled_sgemm]  N=4096 (mean_20):    171.336 ms |   802.16 GFLOPS | cuBLAS:  3595.94 GFLOPS (22.31%) | PASS max_abs_diff=0.000e+00
[04_reg_blocked]       N=4096 (mean_20):     43.647 ms |  3148.87 GFLOPS | cuBLAS:  3523.09 GFLOPS (89.38%) | PASS max_abs_diff=0.000e+00
[04_reg_blocked]       N=4090 (mean_20):     47.477 ms |  2882.18 GFLOPS | cuBLAS:  3551.11 GFLOPS (81.16%) | PASS max_abs_diff=0.000e+00
[05a_wmma_fp16]        N=4096 (mean_20):     26.927 ms |  5104.06 GFLOPS | cuBLAS: 18371.17 GFLOPS (27.78%) | PASS max_abs_diff=0.000e+00
[05b_wmma_tiled]       N=4096 (median_20):    9.745 ms | 14102.94 GFLOPS | cuBLAS: 18567.25 GFLOPS (75.96%) | PASS max_abs_diff=0.000e+00
[05b_wmma_tiled]       N=4090 (median_20):   14.048 ms |  9740.26 GFLOPS | cuBLAS: 15038.71 GFLOPS (64.77%) | PASS max_abs_diff=1.450e-04
[06_tiled_attention]   N=2048 (mean_20):     25.378 ms |   676.97 GFLOPS | Unfused: 1750.62 GFLOPS (38.67%) | PASS max_abs_diff=1.788e-07 (256 MB saved)

=== Nsight Compute (Google Colab Tesla T4, 2048 x 2048, 585 MHz locked SM clock) ===
01_naive_sgemm_kernel:    443.83M cycles |  6.05% SM | 99.89% L1/TEX |  2.96 GB/s ( 0.92%) DRAM |  6.05% Mem Pipes Busy
coalesced_sgemm_kernel:    31.41M cycles | 85.52% SM | 85.99% L1/TEX | 31.81 GB/s ( 9.95%) DRAM | 85.52% Mem Pipes Busy
smem_tiled_sgemm_kernel:   24.55M cycles | 75.30% SM | 40.50 GB/s (12.67%) DRAM | 75.30% Mem Pipes Busy | 99.97% occupancy | 0 / 0 bank conflicts
reg_blocked_sgemm_kernel:   5.74M cycles | 59.07% SM | 20.66 GB/s ( 6.46%) DRAM | 18.07% Mem Pipes Busy | 47.41% occupancy | 33,554,432 ld / 2,097,152 st conflicts
05_wmma_fp16:              16.94% sm__pipe_tensor_cycles_active | 2.72 short_scoreboard | 0.48 mio_throttle
05b_wmma_tiled:            49.13% sm__pipe_tensor_cycles_active | 0.63 short_scoreboard | 2.55 mio_throttle
```

</details>

---

## Development Workflow & Tooling

AI coding assistants were used for benchmark boilerplate, Makefile setup, and formatting docs. All CUDA kernels, memory layouts, Roofline limits, and profiler numbers were reviewed, compiled, and verified against `cuBLAS` on real NVIDIA Tesla T4 (`sm_75`) hardware.
