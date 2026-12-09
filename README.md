# cuda-gemm-attention

Progressive CUDA C++ matrix multiplication (**`50.9x` FP32 speedup to `89.38%` of FP32 cuBLAS**; **`2.76x` FP16 Tensor Core speedup over basic WMMA to `75.96%` of FP16 cuBLAS**) and **Fused Tiled Attention** eliminating **`~1,024 MB` (`1.0 GB`) of intermediate $N \times N$ DRAM traffic** — built from scratch and verified against `cuBLAS` in a unified back-to-back sweep on an **NVIDIA Tesla T4 (`sm_75`)**.

| Hardware Spec | NVIDIA Tesla T4 (`sm_75`, Turing) |
| :--- | :--- |
| **Streaming Multiprocessors (SMs)** | 40 SMs (2,560 FP32 CUDA Cores, 320 Turing Tensor Cores) |
| **Clocks & Memory** | 1590 MHz SM boost / 5001 MHz memory clock, 16 GB GDDR6 (**320 GB/s** bandwidth) |
| **Compute Ceilings** | 8.1 TFLOPS FP32 peak (~3.63 TFLOPS sustained FP32 cuBLAS median at 70W TDP) / 32.5 TFLOPS FP16 TC (FP32 accum) / ~18.57 TFLOPS sustained FP16 TC cuBLAS |

---

## Performance Progression & Roofline Charts

![GEMM Progression](assets/gemm_progression.png)

![Empirical Roofline](assets/roofline.png)

---

## Verified Benchmark Tables (Unified Tesla T4 Sweep, `sm_75`)

> **Methodology:** All runs executed back-to-back on Tesla T4 (`1590 MHz` SM / `5001 MHz` memory clock).
> - **Aggregation:** 20-run mean (`mean_20`) for `01`–`05a`, `04_edge`, and `06`; 20-run median (`median_20`) for `05b` and `05b_edge`.
> - **Reference Libraries & Tolerances:** `cublasSgemm` (`tol = 1.0e-02`) for FP32 GEMMs (`01`–`04`); `cublasGemmEx` (`CUDA_R_16F` inputs, `CUDA_R_32F` accumulation, `tol = 5.0e-02`) for FP16 WMMA (`05a`–`05b`); and unfused batched `cublasSgemmStridedBatched` + `row_softmax_kernel` (`tol = 1.0e-02`) for Attention (`06`).

### 1. GEMM Progression (`4096 x 4096` & `4090 x 4090` Edge Cases)

| Step | Kernel | Size | Aggregation | Latency (ms) | GFLOPS | cuBLAS GFLOPS | % of cuBLAS | `max_abs_diff` |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1: Naive** | [`01_naive_sgemm.cu`](src/01_naive_sgemm.cu) | `4096` | `mean_20` | `2219.628` | `61.92` | `4167.59` | `1.49%` | `0.000e+00` |
| **Step 2: Coalesced** | [`02_coalesced_sgemm.cu`](src/02_coalesced_sgemm.cu) | `4096` | `mean_20` | `261.728` | `525.12` | `3668.64` | `14.31%` | `0.000e+00` |
| **Step 3: SMEM Tiled** | [`03_smem_tiled_sgemm.cu`](src/03_smem_tiled_sgemm.cu) | `4096` | `mean_20` | `171.336` | `802.16` | `3595.94` | `22.31%` | `0.000e+00` |
| **Step 4: 2D Reg-Blocked** | [`04_reg_blocked.cu`](src/04_reg_blocked.cu) | `4096` | `mean_20` | `43.647` | `3148.87` | `3523.09` | **`89.38%`** | `0.000e+00` |
| **Step 4 (Edge)** | [`04_reg_blocked.cu`](src/04_reg_blocked.cu) | `4090` | `mean_20` | `47.477` | `2882.18` | `3551.11` | `81.16%` | `0.000e+00` |
| **Step 5a: Basic WMMA** | [`05_wmma_fp16.cu`](src/05_wmma_fp16.cu) | `4096` | `mean_20` | `26.927` | `5104.06` | `18371.17` | `27.78%` | `0.000e+00` |
| **Step 5b: Tiled WMMA** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | `4096` | `median_20` | `9.745` | `14102.94` | `18567.25` | **`75.96%`** | `0.000e+00` |
| **Step 5b (Edge)** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | `4090` | `median_20` | `14.048` | `9740.26` | `15038.71` | `64.77%` | `1.450e-04` |

### 2. Fused Tiled Attention (`batch_heads = 16`, `N = 2048`, `d = 64`)

| Step | Implementation | Aggregation | Latency (ms) | GFLOPS | % of Unfused | `max_abs_diff` | N x N Buffer / DRAM Traffic |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | Unfused (`cublasSgemmStridedBatched` + `row_softmax_kernel`) | `mean_20` | `9.814` | `1750.62` | `100.00%` | `0.000e+00` | `256.0 MB` buffer (~`1,024 MB` 4-pass traffic) |
| **Step 6: Fused** | [`06_tiled_attention.cu`](src/06_tiled_attention.cu) (`fused_tiled_attention`) | `mean_20` | `25.378` | `676.97` | `38.67%` | `1.788e-07` | **`0.0 MB`** (Eliminates all 4 passes = ~`1,024 MB` traffic) |

- **Scope & Limitations:** Forward pass only; fixed tile & head dimensions (`Br = 32`, `Bc = 32`, `d = 64`); includes $1/\sqrt{d}$ scaling; non-causal (no attention mask). At `N = 2048`, `~1,024 MB` of GDDR6 traffic takes only ~3.2 ms at 320 GB/s, so register-blocked `cuBLAS` outpaces scalar 1-warp SIMT loops + `expf()`—whereas Tensor Core FlashAttention or longer contexts ($N \ge 8192$) win on both memory and wall-clock speed.

---

## Nsight Compute (`ncu`) Hardware Counters & Analysis

> **Profiler Caveat:** Captured on Google Colab Tesla T4 (`sm_75`, `2048 x 2048`) with the SM clock locked by `ncu` at **`585 MHz`** (base clock) for deterministic, relative architectural diagnostics rather than absolute wall-clock throughput.

### 1. FP32 SGEMM Counters (`01` through `04`)

| Kernel | Elapsed Cycles | SM Throughput | L1/TEX Throughput | DRAM Throughput | Mem Pipes Busy | Achieved Occupancy | Shared Mem Bank Conflicts (Load / Store) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01_naive_sgemm_kernel` | `443.83M` | `6.05%` | `99.89%` | `2.96 GB/s (0.92%)` | `6.05%` | `—` | `—` |
| `coalesced_sgemm_kernel` | `31.41M` | `85.52%` | `85.99%` | `31.81 GB/s (9.95%)` | `85.52%` | `—` | `—` |
| `smem_tiled_sgemm_kernel` | `24.55M` | `75.30%` | `—` | `40.50 GB/s (12.67%)` | `75.30%` | `99.97%` (`31.99` warps/SM) | `0 / 0` |
| `reg_blocked_sgemm_kernel` | `5.74M` | `59.07%` | `—` | `20.66 GB/s (6.46%)` | **`18.07%`** | `47.41%` (`15.17` warps/SM, 2 blocks/SM) | `33,554,432 / 2,097,152` |

- **L1/TEX Saturation in `01_naive` (`99.89%`) -> Coalescing in `02_coalesced`:** Mapping `threadIdx.x` to `row` forces warp threads to stride `N` floats apart, saturating L1/TEX tag/wavefront units at `99.89%` while starving DRAM (`2.96 GB/s`, `0.92%`). Swapping `threadIdx.x -> col` coalesces loads/stores into 128-byte transactions, cutting cycles 14.1x (`443.83M -> 31.41M`) and lifting SM throughput to `85.52%`.
- **Occupancy vs. Register Reuse & Bank Conflicts (`03_smem_tiled` vs. `04_reg_blocked`):** `03_smem_tiled` hits `99.97%` occupancy with `0 / 0` bank conflicts, yet stalls at `24.55M` cycles because `Mem Pipes Busy` hits `75.30%`. `04_reg_blocked` drops occupancy to `47.41%` (register-limited to 2 blocks/SM for `8x8` accumulators) and cuts `Mem Pipes Busy` to `18.07%` (`5.74M` cycles = **4.28x** faster). Notably, `04` still incurs `33,554,432` shared-memory load conflicts and `2,097,152` store conflicts due to unpadded `BM = 128` shared-memory strides (`As[BK][BM]`, `Bs[BK][BN]`)—adding `+4`/`+8` padding would eliminate those remaining bank conflicts.
- **T4 70W TDP Clock Throttling:** Because the Tesla T4 is a passively cooled 70W card (585 MHz base / 1590 MHz boost), sustained dense FP32 math hits the 70W power limit and throttles SM clocks, yielding ~3.52–4.17 TFLOPS sustained FP32 cuBLAS vs. the 8.1 TFLOPS spec-sheet peak.

### 2. FP16 Tensor Core Counters (`05a` vs. `05b`)

| Kernel | `sm__pipe_tensor_cycles_active` | `short_scoreboard` Stalls | `mio_throttle` Stalls | Key Architectural Takeaway |
| :--- | :--- | :--- | :--- | :--- |
| `05_wmma_fp16` (`05a`) | `16.94%` | `2.72` | `0.48` | Single-tile WMMA stalls on shared-memory / scoreboard latency |
| `05b_wmma_tiled` (`05b`) | **`49.13%`** (`2.90x`) | **`0.63`** (`4.3x` drop) | `2.55` | Double-buffering + `2x4` warp reuse hides latency; `mio_throttle` reflects `wmma::load_matrix_sync` vs. cuBLAS `ldmatrix` |

- Upgrading `05a -> 05b` (`128x128x32` block tiles, `2x4 = 8` WMMA accumulators/warp, `int4` loads with `+8` padding, and 2-stage software double-buffering because Turing `sm_75` lacks Ampere's `cp.async`) nearly triples Tensor Core active cycles (`16.94% -> 49.13%`) and cuts `short_scoreboard` stalls by `4.3x` (`2.72 -> 0.63`). The remaining gap to `cuBLAS` (`75.96%` vs. `100%`) is explained by `mio_throttle` (`0.48 -> 2.55`) from `wmma::load_matrix_sync` MIO instruction pressure compared to `cuBLAS`'s native `ldmatrix` instructions.

---

## Build & Run Instructions

```bash
git clone https://github.com/Saksham842/cuda-gemm-attention.git
cd cuda-gemm-attention

# Build all 7 kernels targeting NVIDIA Tesla T4 (-arch=sm_75)
make all

# Run & verify against cuBLAS
./build/01_naive 4096
./build/02_coalesced 4096
./build/03_smem_tiled 4096
./build/04_reg_blocked 4096
./build/05_wmma_fp16 4096
./build/05b_wmma_tiled 4096
./build/06_tiled_attention 2048

# Non-multiple-of-32 edge-case verification (N = 4090)
make test_edge

# Regenerate charts locally & clean binaries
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

AI coding assistants were used for benchmark harness boilerplate, Makefile scaffolding, and documentation formatting. All CUDA kernel designs, memory-layout calculations, Roofline bounds, and benchmark/profiler numbers were reviewed, compiled, and verified against `cuBLAS` on real NVIDIA Tesla T4 (`sm_75`) hardware.
