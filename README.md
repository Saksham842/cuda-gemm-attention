# cuda-gemm-attention

A step-by-step CUDA C++ project that speeds up matrix multiplication from a slow baseline to near-`cuBLAS` speed (**`55.5x` faster in FP32**, **`80.51%–93.04%` of FP32 cuBLAS** depending on baseline—sweep-peak vs. same-run median; **`76.66%` of FP16 Tensor Core cuBLAS**), plus a **Fused Tiled Attention** kernel that eliminates **`~1,024 MB` (`1.0 GB`) of extra GPU memory traffic**. All kernels were built from scratch and verified in a unified 20-run median sweep on an **NVIDIA Tesla T4 (`sm_75`)**.

| Hardware Spec | NVIDIA Tesla T4 (`sm_75`, Turing) |
| :--- | :--- |
| **Compute Units** | 40 Streaming Multiprocessors (2,560 FP32 CUDA Cores, 320 Tensor Cores) |
| **Clocks & Memory** | 1590 MHz SM boost / 5001 MHz memory clock, 16 GB GDDR6 (**320 GB/s** bandwidth) |
| **Peak Compute** | 8.1 TFLOPS FP32 (~3.71 TFLOPS sustained cuBLAS median / 4.27 TFLOPS sweep-peak at 70W power limit) / **65 TFLOPS** FP16/FP32 Tensor Core datasheet peak (~19.46 TFLOPS sustained cuBLAS median) |
| **Software / Driver** | CUDA Toolkit & Driver: `TBD` *(record exact `nvcc --version` & `nvidia-smi` driver from Kaggle)* |

---

## Performance & Roofline Charts

![GEMM Progression](assets/gemm_progression.png)

![Empirical Roofline](assets/roofline.png)

---

## Verified 20-Run Median Benchmark Tables (Tesla T4, `sm_75`)

> **How we measured & checked correctness:**
> - **Inputs & Timing:** Random `[-1, 1]` floats, 5 warmup runs + **20 timed runs (`median_20`)** at `1590 MHz` SM / `5001 MHz` memory clock. We report both `% of Same-Run Median Ref` and `% of Sweep-Peak Ref` (`4268.29 GFLOPS` FP32 / `3401.91 GFLOPS` at `4090`) to account for T4 70W power/heat throttling.
> - **Correctness Checks:** Every run checks for `NaN` first, compares every element against GPU `cuBLAS` (`cublasSgemm` `tol = 1e-2` for FP32; `cublasGemmEx` `CUDA_R_16F` -> `CUDA_R_32F` `tol = 5e-2` for FP16; unfused `cuBLAS + Softmax` `tol = 1e-2` for Attention), and prints 5 sample values against a CPU `double`-precision (`fp64`) calculation.
> - **Why `max_abs_diff = 0.000e+00` at `N = 4096` is real (FP32 and FP16):**
>   - **FP32 (`01`–`04b`):** Running `./build/01_naive 512 --corrupt` fails loudly (`max_abs_diff = 9.993e-01 >= tol 1.000e-02`, showing `kernel = -14.273718` vs. `gpu_ref = -14.132045` vs. `cpu_fp64 = -14.132047`). At `N = 4096`, samples show `kernel = 22.353989`, `gpu_ref = 22.353989`, and `cpu_fp64 = 22.354027` (~`3.8e-5` rounding drift vs. `double` math). Because Steps `01`–`04b` and `cublasSgemm` add numbers in the exact same `k = 0..4095` order using the same FP32 multiply-add hardware, they match bit-for-bit.
>   - **FP16 Tensor Cores (`05a`–`05b`):** Both `05_wmma_fp16` and `05b_wmma_tiled` match `cublasGemmEx` (`CUDA_R_16F` -> `CUDA_R_32F`) bit-for-bit at `N = 4096` (`0.000e+00`) because both execute Turing `HMMA.1688.F32` Tensor Core inner products over `16x16x16` blocks and accumulate in FP32 in the same `K`-order. Whenever reduction or boundary tiling differs (`05b` at `N = 4090` at `1.602e-04`, `N = 2048` at `1.526e-04`, or online softmax in `06` at `2.086e-07`), non-zero rounding differences appear immediately. Both `05a` and `05b` also include 5-sample CPU `double` checks in code.

### 1. Matrix Multiplication (`4096 x 4096` & `4090 x 4090` Edge Cases)

| Step | Kernel | Precision | Size | Median Time | Median GFLOPS | % of Same-Run Median Ref | % of Sweep-Peak Ref | Max Error (`abs_diff`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | [`01_naive_sgemm.cu`](src/01_naive_sgemm.cu) | FP32 | `4096 x 4096` | `2220.07 ms` | `61.91` | `1.47%` (`4219.55`) | `1.45%` (`4268.29`) | `0.000e+00` (`tol 1e-2`) |
| **2a** | [`02_coalesced_sgemm.cu`](src/02_coalesced_sgemm.cu) | FP32 | `4096 x 4096` | `241.34 ms` | `569.49` | `15.07%` (`3778.46`) | `13.34%` (`4268.29`) | `0.000e+00` (`tol 1e-2`) |
| **2b** | [`03_smem_tiled_sgemm.cu`](src/03_smem_tiled_sgemm.cu) | FP32 | `4096 x 4096` | `157.82 ms` | `870.84` | `23.50%` (`3706.01`) | `20.40%` (`4268.29`) | `0.000e+00` (`tol 1e-2`) |
| **3** | [`04_reg_blocked.cu`](src/04_reg_blocked.cu) | FP32 | `4096 x 4096` | `40.30 ms` | `3,410.10` | `92.08%` (`3703.58`) | `79.89%` (`4268.29`) | `0.000e+00` (`tol 1e-2`) |
| **3b** | [`04b_reg_blocked_padded.cu`](src/04b_reg_blocked_padded.cu) | FP32 | `4096 x 4096` | `40.00 ms` | `3,436.34` | **`93.04%`** (`3693.21`) | **`80.51%`** (`4268.29`) | `0.000e+00` (`tol 1e-2`) |
| **3b (edge)** | [`04b_reg_blocked_padded.cu`](src/04b_reg_blocked_padded.cu) | FP32 | `4090 x 4090` | `47.88 ms` | `2,858.11` | `84.85%` (`3368.58`) | `84.01%` (`3401.91`) | `0.000e+00` (`tol 1e-2`) |
| **4a** | [`05_wmma_fp16.cu`](src/05_wmma_fp16.cu) | FP16 (FP32 acc) | `4096 x 4096` | `25.15 ms` | `5,464.55` | `24.02%` (`22749.85`) | `—` | `0.000e+00` (`tol 5e-2`) |
| **4b** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | FP16 (FP32 acc) | `4096 x 4096` | `9.21 ms` | `14,919.97` | **`76.66%`** (`19463.13`) | `—` | `0.000e+00` (`tol 5e-2`) |
| **4b (edge)** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | FP16 (FP32 acc) | `4090 x 4090` | `14.03 ms` | `9,752.67` | `66.82%` (`14594.72`) | `—` | `1.602e-04` (`tol 5e-2`) |

### 2. Fused Tiled Attention (`batch_heads = 16`, `N = 2048`, `d = 64`)

| Step | Implementation | Precision | Dimensions | Median Time | Median GFLOPS | % of Unfused Ref | Max Error (`abs_diff`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **5 (ref)** | Unfused (`cuBLAS` + Softmax kernel) | FP32 | `16 x 2048 x 64` | `9.52 ms` | `1,803.98` | `100.0%` (`~1,024 MB` 4-pass traffic) | `Reference` |
| **5** | [`06_tiled_attention.cu`](src/06_tiled_attention.cu) | FP32 | `16 x 2048 x 64` | `24.81 ms` | `692.47` | `38.39%` (**`256 MB` buffer / `~1,024 MB` traffic saved**) | `2.086e-07` (`tol 1e-2`) |

- **Scope & Why Unfused Is Faster Here:** Forward pass only, fixed tile sizes (`Br = 32, Bc = 32, d = 64`), includes $1/\sqrt{d}$ scaling, and non-causal (no attention mask). At `N = 2048`, moving `~1,024 MB` takes only ~3.2 ms on a 320 GB/s GPU, so `cuBLAS`'s tuned matrix math beats our simple 1-warp loop + `expf()`. Fused FlashAttention wins on speed when paired with Tensor Cores or longer contexts ($N \ge 8192$).

---

## What the GPU Profiler (`ncu`) & SASS Disassembly Showed

> **Note:** Captured on Google Colab Tesla T4 (`2048 x 2048`) with `ncu` locking the SM clock at **`585 MHz`** (base clock) to compare relative hardware efficiency rather than `1590 MHz` boost throughput. Stall ratios are in **warps per issue-active cycle**.

| Kernel | Cycles | SM Busy | DRAM Speed | Mem Pipes Busy | Active Threads (Occupancy) | Shared Bank Conflicts (Ld / St) | Tensor Pipe Active | Stalls (`short_sb` / `mio` warps/cycle) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01_naive_sgemm` | `443.83M` | `6.05%` | `2.96 GB/s` | `6.05%` | `—` | `—` | `—` | `—` |
| `02_coalesced_sgemm` | `31.41M` | `85.52%` | `31.81 GB/s` | `85.52%` | `—` | `—` | `—` | `—` |
| `03_smem_tiled_sgemm` | `24.55M` | `75.30%` | `40.50 GB/s` | `75.30%` | `99.97%` | `0 / 0` | `—` | `—` |
| `04_reg_blocked` | `5.74M` | `59.07%` | `20.66 GB/s` | `18.07%` | `47.41%` | `33.55M / 2.10M` | `—` | `—` |
| `04b_reg_blocked_padded` | `5.78M` | `59.92%` | `20.36 GB/s` | `—` | `—` | **`33.55M / 0`** | `—` | `—` |
| `05_wmma_fp16` | `—` | `—` | `—` | `—` | `—` | `—` | `16.94%` | `2.72 / 0.48` |
| `05b_wmma_tiled` | `—` | `—` | `—` | `—` | `—` | `—` | **`49.13%`** | **`0.63 / 2.55`** |

- **Coalescing (`01 -> 02`):** Fixing memory reading order along `threadIdx.x` stops L1 cache saturation (`99.89% -> 85.99%`), lifts DRAM speed from `2.96` to `31.81 GB/s`, and cuts cycles **14.1x**.
- **Occupancy vs. Register Reuse (`03 -> 04`):** `03_smem_tiled` kept `99.97%` of threads active, but stalled on shared memory (`Mem Pipes Busy = 75.30%`). Keeping an `8x8` tile in registers in `04_reg_blocked` lowered active threads to `47.41%`, yet cut `Mem Pipes Busy` to `18.07%` and ran **4.28x** faster (`5.74M` cycles).
- **Padding Effect (`04 -> 04b`):** Adding `+4` padding (`As[BK][BM + 4]`, `Bs[BK][BN + 4]`) eliminated all **`2,097,152` shared-memory write conflicts (`2.10M -> 0`)** and nudged median speed from `40.304 ms` (`3,410.10 GFLOPS` / `92.08%`) to `39.996 ms` (`3,436.34 GFLOPS` / `93.04%` of same-run median cuBLAS; `80.51%` of sweep-peak cuBLAS). Read conflicts stayed at `33,554,432`, likely due to how 128-bit `float4` (`LDS.128`) vector loads are grouped and serviced across shared-memory banks (not yet isolated with per-instruction `ncu` counters).
- **Assembly Check (`cuobjdump -sass` on `05a` vs. `05b`):** Both `05_wmma_fp16` and `05b_wmma_tiled` compile `wmma::load_matrix_sync` directly to native Turing matrix-load (`LDSM.16.M88.2` / `LDSM.16.MT88.2`) and Tensor Core math (`HMMA.1688.F32`) instructions. Double-buffering nearly triples Tensor Core activity (`16.94% -> 49.13%`) and cuts data-wait stalls (`short_scoreboard`) **4.3x** (`2.72 -> 0.63` warps/cycle). The rise in instruction-queue stalls (`mio_throttle`: `0.48 -> 2.55` warps/cycle) is not from missing `LDSM` instructions—it happens because `05b` issues 4x more `LDSM` loads per warp (`12` `LDSM` instructions per `BK=32` tile to feed `8` `HMMA` blocks), shifting the bottleneck from memory wait time to how fast the instruction queue can dispatch them.

---

## Build & Run

```bash
git clone https://github.com/Saksham842/cuda-gemm-attention.git
cd cuda-gemm-attention

# Build all 8 kernels for NVIDIA Tesla T4 (-arch=sm_75)
make all

# Run & verify against cuBLAS + CPU FP64 samples (20-run median)
./build/01_naive 4096
./build/01_naive 512 --corrupt    # Negative test: confirms FAIL detection
./build/02_coalesced 4096
./build/03_smem_tiled 4096
./build/04_reg_blocked 4096
./build/04b_reg_blocked_padded 4096
./build/05_wmma_fp16 4096
./build/05b_wmma_tiled 4096
./build/06_tiled_attention 2048

# Edge-case check (4090 x 4090) & Tensor Core SASS check
make test_edge
make sass

# Regenerate charts locally & clean build files
python scripts/plot_roofline.py
make clean
```

> See [WORKFLOW.md](WORKFLOW.md) for copy-paste Kaggle and Google Colab (`ncu` / `cuobjdump`) notebook cells.

---

<details>
<summary>Raw Tesla T4 Verification & Nsight Compute Output</summary>

```text
=== Unified 20-Run Median Tesla T4 Sweep (1590 MHz SM / 5001 MHz Mem) ===
[01_naive_sgemm]         N=512 --corrupt: FAIL (cublasSgemm, max_abs_diff=9.993e-01 >= tol=1.000e-02) | kernel=-14.273718 gpu_ref=-14.132045 cpu_fp64=-14.132047
[01_naive_sgemm]         N=4096 (median_20): 2220.066 ms |    61.91 GFLOPS | cuBLAS:  4219.55 GFLOPS ( 1.47%) | PASS max_abs_diff=0.000e+00
[02_coalesced_sgemm]     N=4096 (median_20):  241.337 ms |   569.49 GFLOPS | cuBLAS:  3778.46 GFLOPS (15.07%) | PASS max_abs_diff=0.000e+00
[03_smem_tiled_sgemm]    N=4096 (median_20):  157.823 ms |   870.84 GFLOPS | cuBLAS:  3706.01 GFLOPS (23.50%) | PASS max_abs_diff=0.000e+00
[04_reg_blocked]         N=4096 (median_20):   40.304 ms |  3410.10 GFLOPS | cuBLAS:  3703.58 GFLOPS (92.08%) | PASS max_abs_diff=0.000e+00
[04b_reg_blocked_padded] N=4096 (median_20):   39.996 ms |  3436.34 GFLOPS | cuBLAS:  3693.21 GFLOPS (93.04%) | PASS max_abs_diff=0.000e+00
[04b_reg_blocked_padded] N=4090 (median_20):   47.876 ms |  2858.11 GFLOPS | cuBLAS:  3368.58 GFLOPS (84.85%) | PASS max_abs_diff=0.000e+00
[05a_wmma_fp16]          N=4096 (median_20):   25.151 ms |  5464.55 GFLOPS | cuBLAS: 22749.85 GFLOPS (24.02%) | PASS max_abs_diff=0.000e+00
[05b_wmma_tiled]         N=4096 (median_20):    9.212 ms | 14919.97 GFLOPS | cuBLAS: 19463.13 GFLOPS (76.66%) | PASS max_abs_diff=0.000e+00
[05b_wmma_tiled]         N=4090 (median_20):   14.031 ms |  9752.67 GFLOPS | cuBLAS: 14594.72 GFLOPS (66.82%) | PASS max_abs_diff=1.602e-04
[06_tiled_attention]     N=2048 (median_20):   24.810 ms |   692.47 GFLOPS | Unfused: 1803.98 GFLOPS (38.39%) | PASS max_abs_diff=2.086e-07 (256 MB saved)

=== Nsight Compute & SASS (Google Colab Tesla T4, 2048 x 2048, 585 MHz locked SM clock) ===
01_naive_sgemm_kernel:          443.83M cycles |  6.05% SM |  2.96 GB/s DRAM |  6.05% Mem Pipes Busy
coalesced_sgemm_kernel:          31.41M cycles | 85.52% SM | 31.81 GB/s DRAM | 85.52% Mem Pipes Busy
smem_tiled_sgemm_kernel:         24.55M cycles | 75.30% SM | 40.50 GB/s DRAM | 75.30% Mem Pipes Busy | 99.97% occupancy | 0 / 0 bank conflicts
reg_blocked_sgemm_kernel:         5.74M cycles | 59.07% SM | 20.66 GB/s DRAM | 18.07% Mem Pipes Busy | 47.41% occupancy | 33.55M ld / 2.10M st conflicts
reg_blocked_padded_sgemm_kernel:  5.78M cycles | 59.92% SM | 20.36 GB/s DRAM | 33.55M ld / 0 st conflicts
05_wmma_fp16:   16.94% Tensor Pipe Active | 2.72 short_scoreboard | 0.48 mio_throttle (LDSM.16.M88.2 / MT88.2 + HMMA.1688.F32)
05b_wmma_tiled: 49.13% Tensor Pipe Active | 0.63 short_scoreboard | 2.55 mio_throttle (LDSM.16.M88.2 / MT88.2 + HMMA.1688.F32)
```

</details>

---

## Development Workflow & Tooling

AI coding assistants were used for benchmark boilerplate, Makefile setup, and formatting docs. All CUDA kernels, memory layouts, Roofline limits, and profiler numbers were reviewed, compiled, and verified against `cuBLAS` on real NVIDIA Tesla T4 (`sm_75`) hardware.
