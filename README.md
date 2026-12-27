# cuda-gemm-attention

CUDA C++ matrix multiplication and fused attention kernels built from scratch and verified on an **NVIDIA Tesla T4 (`sm_75`)**.

> **Interactive Walkthrough:** [https://saksham842.github.io/cuda-gemm-attention/](https://saksham842.github.io/cuda-gemm-attention/) *(deployed from `web/` via GitHub Pages)*

- **FP32 SGEMM (`4096 x 4096`):** **`3,436.34 GFLOPS`** (`40.00 ms`, **`93.04%` of same-run median FP32 cuBLAS**; `55.5x` faster than the `61.91 GFLOPS` naive baseline).
- **FP16 Tensor Core GEMM (`4096 x 4096`):** **`14,919.97 GFLOPS`** (`9.21 ms`, **`76.66%` of FP16 Tensor Core cuBLAS**; `2.73x` faster than basic single-tile WMMA).
- **Fused Tiled Attention (`16 x 2048 x 64`):** Eliminates the `256 MB` score buffer (`~1,024 MB` of 4-pass GDDR6 traffic); upgrading from 1-warp scalar `06` (`24.85 ms`) to register-blocked `06b` (`15.66 ms`) and Tensor Core `06c_wmma` (`7.29 ms`, `2,355.72 GFLOPS`) delivers a **`3.41x` speedup**, reaching **`84%` of unfused FP16 `cuBLAS + Softmax` (`6.13 ms`)**.

![GEMM Progression](assets/gemm_progression.png)

---

## Hardware Specs (`sm_75`, Turing)

- **GPU:** NVIDIA Tesla T4 (`40` SMs, `2,560` FP32 CUDA Cores, `320` Tensor Cores).
- **Clocks & Memory:** `1590 MHz` SM boost / `5001 MHz` memory clock, `16 GB` GDDR6 (`320 GB/s` bandwidth).
- **Compute Ceilings:** `8.1 TFLOPS` FP32 datasheet peak (`~3.71 TFLOPS` sustained cuBLAS median / `4.27 TFLOPS` sweep-peak at `70W` TDP); `65 TFLOPS` FP16/FP32 Tensor Core datasheet peak (`~19.46 TFLOPS` sustained cuBLAS median).

---

## Verified Benchmark Results (20-Run Median)

### 1. Matrix Multiplication (`4096 x 4096` & `4090 x 4090` Edge Cases)

| Step | Kernel | Precision | Size | Median Time | Median GFLOPS | % Same-Run Median Ref | % Sweep-Peak Ref | Max Error (`abs_diff`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **1** | [`01_naive_sgemm.cu`](src/01_naive_sgemm.cu) | FP32 | `4096 x 4096` | `2220.07 ms` | `61.91` | `1.47%` (`4219.55`) | `1.45%` (`4268.29`) | `0.000e+00` |
| **2a** | [`02_coalesced_sgemm.cu`](src/02_coalesced_sgemm.cu) | FP32 | `4096 x 4096` | `241.34 ms` | `569.49` | `15.07%` (`3778.46`) | `13.34%` (`4268.29`) | `0.000e+00` |
| **2b** | [`03_smem_tiled_sgemm.cu`](src/03_smem_tiled_sgemm.cu) | FP32 | `4096 x 4096` | `157.82 ms` | `870.84` | `23.50%` (`3706.01`) | `20.40%` (`4268.29`) | `0.000e+00` |
| **3** | [`04_reg_blocked.cu`](src/04_reg_blocked.cu) | FP32 | `4096 x 4096` | `40.30 ms` | `3,410.10` | `92.08%` (`3703.58`) | `79.89%` (`4268.29`) | `0.000e+00` |
| **3b** | [`04b_reg_blocked_padded.cu`](src/04b_reg_blocked_padded.cu) | FP32 | `4096 x 4096` | `40.00 ms` | `3,436.34` | **`93.04%`** (`3693.21`) | **`80.51%`** (`4268.29`) | `0.000e+00` |
| **3b (edge)** | [`04b_reg_blocked_padded.cu`](src/04b_reg_blocked_padded.cu) | FP32 | `4090 x 4090` | `47.88 ms` | `2,858.11` | `84.85%` (`3368.58`) | `84.01%` (`3401.91`) | `0.000e+00` |
| **4a** | [`05_wmma_fp16.cu`](src/05_wmma_fp16.cu) | FP16 (FP32 acc) | `4096 x 4096` | `25.15 ms` | `5,464.55` | `24.02%` (`22749.85`) | `—` | `0.000e+00` |
| **4b** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | FP16 (FP32 acc) | `4096 x 4096` | `9.21 ms` | `14,919.97` | **`76.66%`** (`19463.13`) | `—` | `0.000e+00` |
| **4b (edge)** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | FP16 (FP32 acc) | `4090 x 4090` | `14.03 ms` | `9,752.67` | `66.82%` (`14594.72`) | `—` | `1.602e-04` |

- **Two cuBLAS Baselines:** Because the T4 hits its `70W` power limit under sustained dense FP32 math, `cuBLAS` throttles from `4,268.29 GFLOPS` (sweep-peak) down to `~3,693–3,778 GFLOPS` (same-run median). Against the sweep-peak reference, `04b_reg_blocked_padded` reaches **`80.51%`** (vs. **`93.04%`** against same-run median `cuBLAS`).

### 2. Fused Attention Progression (`heads = 16, N = 2048, D = 64`, `256 MB` VRAM Saved)

| Kernel | Precision | Median Time | Throughput | vs. `06` Baseline | vs. Unfused Ref | Verification (`atol + rtol * |ref|`) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| [`06_tiled_attention.cu`](src/06_tiled_attention.cu) | FP32 (1-warp scalar) | `24.85 ms` | `691.47 GFLOPS` | `1.00x` | `0.33x` (vs. `8.28 ms` FP32) | `PASS` (`1e-4 + 1e-3*|ref|`) |
| [`06b_tiled_attention_reg_blocked.cu`](src/06b_tiled_attention_reg_blocked.cu) | FP32 (reg-blocked) | `15.66 ms` | `1,096.91 GFLOPS` | `1.59x` | `0.53x` (vs. `8.37 ms` FP32) | `PASS` (`1e-4 + 1e-3*|ref|`) |
| [`06c_tiled_attention_wmma.cu`](src/06c_tiled_attention_wmma.cu) | FP16 Tensor Core | **`7.29 ms`** | **`2,355.72 GFLOPS`** | **`3.41x`** | **`0.84x`** (vs. `6.13 ms` FP16) | `PASS` (`1e-2 + 1e-2*|ref|`) |

- **`06c_wmma` reaches `84%` of unfused FP16 `cuBLAS + Softmax` (`7.29 ms` vs. `6.13 ms`)** while eliminating the `256 MB` score buffer (`~1,024 MB` of 4-pass GDDR6 traffic).

### 3. Attention Scaling (`heads = 4, D = 64`, `06_tiled_attention` FP32)

| Seq Len (`N`) | Unfused FP32 | `06_tiled_attention` | Speedup | VRAM Saved |
| :--- | :--- | :--- | :--- | :--- |
| `1024` | `0.453 ms` (`2,372 GFLOPS`) | `1.660 ms` (`647 GFLOPS`) | `0.27x` | `16 MB` |
| `2048` | `1.609 ms` (`2,670 GFLOPS`) | `7.557 ms` (`568 GFLOPS`) | `0.21x` | `64 MB` |
| `4096` | `8.258 ms` (`2,080 GFLOPS`) | `28.197 ms` (`609 GFLOPS`) | `0.29x` | `256 MB` |
| `8192` | `42.803 ms` (`1,605 GFLOPS`) | `99.544 ms` (`690 GFLOPS`) | `0.43x` | `1,024 MB` |

- **Scaling Observation:** As `N` grows from `2048 -> 8192`, unfused throughput drops `40%` (`2,670 -> 1,605 GFLOPS`) while fused attention climbs slightly (`568 -> 690 GFLOPS`), doubling its relative speed from `0.21x` to `0.43x`. Because both compute and $O(N^2)$ GDDR6 traffic scale with $N^2$, traffic volume alone does not explain the unfused slowdown—the exact root cause at `N = 8192` is untested (no `ncu` profile at `8192`).
- **Scope & Edge Cases:** Forward pass only, fixed tile sizes (`Br = 32, Bc = 32, d = 64`), includes $1/\sqrt{d}$ scaling, and non-causal. Non-square GEMMs (`1023x2049x513`, `256x4096x128`), sub-tile GEMMs (`17x31x19`, kept strictly as a correctness test since tiny shapes are launch-overhead dominated), unaligned attention (`N=2047, 96, 128`), `--corrupt` negative tests (`01`, `06`, `06b`, `06c`), and fail-fast `--dim 128` all passed on T4.

---

## Empirical Roofline Model

![Empirical Roofline](assets/roofline.png)

---

## Correctness & Verification

- **Inputs & Timing:** Random `[-1, 1]` floats (`std::mt19937`), `5` warmup runs + `20` timed runs (`median_20`).
- **GPU & CPU Checks:** Every binary zeroes output buffers with `cudaMemset`, checks for `NaN` first, compares every element against GPU `cuBLAS`, and prints `5` sample elements against a host FP64 (`double`) calculation:
  - **FP32 GEMMs (`01`–`04b`):** `tol = 1e-2` vs. `cublasSgemm`.
  - **FP16 Tensor Core GEMMs (`05a`–`05b`):** `atol = 1e-2, rtol = 1e-2` vs. `cublasGemmEx`.
  - **FP32 Attention (`06`, `06b`):** `atol = 1e-4, rtol = 1e-3` vs. unfused batched `cublasSgemmStridedBatched + Softmax`.
  - **FP16 Attention (`06c`):** `atol = 1e-2, rtol = 1e-2` vs. unfused batched `cublasGemmStridedBatchedEx + Softmax`.
- **Negative Test (`--corrupt`):** `./build/01_naive 512 --corrupt` skips the final `k` iteration and fails loudly (`max_abs_diff = 9.993e-01 >= tol 1.000e-02`, showing `kernel = -14.273718` vs. `gpu_ref = -14.132045` vs. `cpu_fp64 = -14.132047`).
- **Why `max_abs_diff = 0.000e+00` at `N = 4096`:**
  - At `N = 4096`, samples show `kernel = 22.353989`, `gpu_ref = 22.353989`, and `cpu_fp64 = 22.354027` (`~3.8e-5` drift vs. `double`).
  - **Inference:** Without split-K at `N = 4096`, `cublasSgemm` likely sums `k = 0..4095` in the same sequential FP32 FMA order as Steps `01`–`04b` (and `cublasGemmEx` likely executes the same `K`-order `HMMA.1688.F32` blocks as `05a`/`05b`), though we have not disassembled `cuBLAS` to confirm its internal reduction order.
  - Whenever reduction or boundary tiling differs (`N = 2048` at `1.526e-04`, `05b` at `4090` at `1.602e-04`, or online softmax in `06` at `2.086e-07`), non-zero rounding differences appear immediately.

---

## Profiler (`ncu`) & SASS Findings (`2048 x 2048`)

> Captured on Google Colab Tesla T4 with `ncu` locking the SM clock at **`585 MHz`** (base clock) to compare relative hardware efficiency rather than `1590 MHz` boost throughput. Stall ratios are in **warps per issue-active cycle**.

| Kernel | Cycles | SM Busy | DRAM Speed | Mem Pipes Busy | Active Threads | Shared Bank Conflicts (Ld / St) | Tensor Pipe Active | Stalls (`short_sb` / `mio` warps/cycle) |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01_naive_sgemm` | `443.83M` | `6.05%` | `2.96 GB/s` | `6.05%` | `—` | `—` | `—` | `—` |
| `02_coalesced_sgemm` | `31.41M` | `85.52%` | `31.81 GB/s` | `85.52%` | `—` | `—` | `—` | `—` |
| `03_smem_tiled_sgemm` | `24.55M` | `75.30%` | `40.50 GB/s` | `75.30%` | `99.97%` | `0 / 0` | `—` | `—` |
| `04_reg_blocked` | `5.74M` | `59.07%` | `20.66 GB/s` | `18.07%` | `47.41%` | `33.55M / 2.10M` | `—` | `—` |
| `04b_reg_blocked_padded` | `5.78M` | `59.92%` | `20.36 GB/s` | `—` | `—` | **`33.55M / 0`** | `—` | `—` |
| `05_wmma_fp16` | `—` | `—` | `—` | `—` | `—` | `—` | `16.94%` | `2.72 / 0.48` |
| `05b_wmma_tiled` | `—` | `—` | `—` | `—` | `—` | `—` | **`49.13%`** | **`0.63 / 2.55`** |

- **Step 1 -> Step 2 (`14.1x` fewer cycles):** Reading adjacent columns along `threadIdx.x` stops L1 cache saturation (`99.89% -> 85.99%`) and lifts DRAM speed from `2.96` to `31.81 GB/s`.
- **Step 3 vs. Step 4 (`4.28x` fewer cycles with half the occupancy):** `03_smem_tiled` kept `99.97%` of threads active but stalled on shared-memory loads (`Mem Pipes Busy = 75.30%`). `04_reg_blocked` dropped occupancy to `47.41%` to hold an `8x8` tile in registers, cutting `Mem Pipes Busy` to `18.07%`.
- **Step 4 -> Step 4b (`2.10M -> 0` store conflicts):** Adding `+4` row padding (`As[BK][BM + 4]`, `Bs[BK][BN + 4]`) eliminated all `2,097,152` shared-memory store conflicts and nudged speed from `40.304 ms` to `39.996 ms`. Read conflicts stayed at `33,554,432`, likely due to how 128-bit `float4` (`LDS.128`) loads are grouped across shared-memory banks (not yet isolated with per-instruction `ncu` counters).
- **Step 5a -> Step 5b (`cuobjdump -sass`):** Both `05_wmma_fp16` and `05b_wmma_tiled` emit native Turing `LDSM.16.M88.2` / `LDSM.16.MT88.2` and `HMMA.1688.F32` instructions. Double-buffering nearly triples Tensor Core activity (`16.94% -> 49.13%`) and cuts `short_scoreboard` stalls `4.3x` (`2.72 -> 0.63`), while higher `mio_throttle` (`0.48 -> 2.55`) reflects `05b` issuing 4x more `LDSM` loads per warp (`12` `LDSM` instructions per `BK=32` tile feeding `8` `HMMA` fragments).

---

## Build & Run

```bash
git clone https://github.com/Saksham842/cuda-gemm-attention.git
cd cuda-gemm-attention

make all                          # Build all 10 kernels for Tesla T4 (-arch=sm_75)
./build/01_naive 512 --corrupt    # Negative test: confirms FAIL detection
./build/04b_reg_blocked_padded 4096
./build/05b_wmma_tiled 4096
./build/06_tiled_attention 2048
./build/06b_tiled_attention_reg_blocked 2048
./build/06c_tiled_attention_wmma 2048
make test_edge                    # Non-square, sub-tile & unaligned edge checks
make sass                         # Inspect LDSM / HMMA SASS instructions
bash run_benchmarks.sh            # Full Kaggle/Colab T4 verification & scaling suite
python scripts/plot_roofline.py   # Regenerate charts locally
```

> See [WORKFLOW.md](WORKFLOW.md) for copy-paste Kaggle and Google Colab (`ncu` / `cuobjdump`) notebook cells.

---

## Interactive 4-Step Story Page (`web/`)

A static Vite + React + TypeScript + Tailwind CSS walkthrough (`GSAP` + `Framer Motion`) that presents the 4 optimization steps, `ncu` telemetry, morphing SVG charts, and CUDA code diffs—with every number synced directly from `results/*.csv`:

```bash
python scripts/sync_story_data.py # Sync results/*.csv -> web/src/data/storyData.ts
cd web && npm install && npm run build && npm run preview
```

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

- AI coding assistants were used for benchmark boilerplate, Makefile setup, and formatting docs.
- All CUDA kernels, memory layouts, Roofline limits, and profiler numbers were reviewed, compiled, and verified against `cuBLAS` on real NVIDIA Tesla T4 (`sm_75`) hardware.
