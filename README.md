# cuda-gemm-attention

Progressive CUDA C++ matrix multiplication (**`57.2x` FP32 speedup to `87.58%` of FP32 cuBLAS**; **`2.84x` FP16 Tensor Core speedup over basic WMMA to `76.62%` of FP16 cuBLAS**) and **Fused Tiled Attention** eliminating **`~1,024 MB` (`1.0 GB`) of intermediate $N \times N$ DRAM traffic** — built from scratch and verified against `cuBLAS` on an **NVIDIA Tesla T4 (`sm_75`)**.

| Hardware Spec | NVIDIA Tesla T4 (`sm_75`, Turing) |
| :--- | :--- |
| **Streaming Multiprocessors (SMs)** | 40 SMs (2,560 FP32 CUDA Cores, 320 Turing Tensor Cores) |
| **Clocks & Memory** | 1590 MHz SM boost / 5001 MHz memory clock, 16 GB GDDR6 (**320 GB/s** bandwidth) |
| **Compute Ceilings** | 8.1 TFLOPS FP32 peak (~4.03 TFLOPS sustained cuBLAS at 70W TDP) / ~20.89–21.96 TFLOPS FP16 TC cuBLAS |

---

## Performance Progression & Roofline Charts

![GEMM Progression](assets/gemm_progression.png)

![Empirical Roofline](assets/roofline.png)

---

## Verified Benchmark Tables (NVIDIA Tesla T4, `sm_75`)

### 1. GEMM Progression (`4096 x 4096`, FP32 & FP16 Tensor Core)

| Step | Kernel | Precision | Latency (ms) | GFLOPS | cuBLAS GFLOPS | % of cuBLAS | Speedup |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Step 1: Naive** | [`01_naive_sgemm.cu`](src/01_naive_sgemm.cu) | FP32 | `2225.721` | `61.75` | `3873.09` | `1.59%` | `1.0x` (FP32) |
| **Step 2: Coalesced** | [`02_coalesced_sgemm.cu`](src/02_coalesced_sgemm.cu) | FP32 | `239.580` | `573.67` | `3879.41` | `14.79%` | `9.3x` (FP32) |
| **Step 3: Shared-Memory Tiled** | [`03_smem_tiled_sgemm.cu`](src/03_smem_tiled_sgemm.cu) | FP32 | `159.078` | `863.97` | `3706.93` | `23.31%` | `14.0x` (FP32) |
| **Step 4: 2D Register-Blocked** | [`04_reg_blocked.cu`](src/04_reg_blocked.cu) | FP32 | `38.940` | `3529.51` | `4030.04` | **`87.58%`** | **`57.2x`** (FP32) |
| **Step 5a: Basic WMMA** | [`05_wmma_fp16.cu`](src/05_wmma_fp16.cu) | FP16 TC | `24.420` | `5628.13` | `21964.35` | `25.62%` | `1.0x` (TC) |
| **Step 5b: Double-Buffered WMMA** | [`05b_wmma_tiled.cu`](src/05b_wmma_tiled.cu) | FP16 TC | `8.590` | `16008.64` | `20893.02` | **`76.62%`** | **`2.84x`** (TC) |

- **Non-Multiple-of-32 Boundary Verification (`4090 x 4090`):** `make test_edge` runs `04_reg_blocked 4090` and `05b_wmma_tiled 4090` to verify bounds-checked scalar fallbacks on unaligned matrix dimensions.

### 2. Fused Tiled Attention (`batch_heads = 16`, `N = 2048`, `d = 64`)

| Step | Implementation | Latency (ms) | GFLOPS | % of Unfused cuBLAS | N x N Buffer / DRAM Traffic |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | Unfused (`cublasSgemmStridedBatched` + `row_softmax_kernel`) | `8.330` | `2062.43` | `100.00%` | `256.0 MB` buffer (~`1,024 MB` / `1.0 GB` across 4 passes) |
| **Step 6: Fused Tiled Attention** | [`06_tiled_attention.cu`](src/06_tiled_attention.cu) (`fused_tiled_attention`) | `24.865` | `690.92` | `33.50%` | **`0.0 MB`** (Eliminates all 4 passes = ~`1,024 MB` traffic) |

- **Scope & Limitations:** Forward pass only; fixed tile & head dimensions (`Br = 32`, `Bc = 32`, `d = 64`); includes $1/\sqrt{d}$ scaling; non-causal (no attention mask). At `N = 2048`, `~1,024 MB` of GDDR6 traffic takes only ~3.2 ms at 320 GB/s, so register-blocked `cuBLAS` outpaces scalar 1-warp SIMT loops + `expf()`—whereas Tensor Core FlashAttention or longer contexts ($N \ge 8192$) win on both memory and wall-clock speed.

---

## Nsight Compute (`ncu`) Hardware Counters & Analysis

> Captured on Google Colab Tesla T4 (`sm_75`, `2048 x 2048`, `585 MHz` locked profiler SM clock) using `--section SpeedOfLight --section MemoryWorkloadAnalysis`.

| Kernel | Elapsed Cycles | SM Throughput | L1/TEX Throughput | DRAM Throughput | Mem Pipes Busy | Achieved Occupancy |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| `01_naive_sgemm_kernel` | `443.83M` | `6.05%` | `99.89%` | `2.96 GB/s (0.92%)` | `6.05%` | `—` |
| `coalesced_sgemm_kernel` | `31.41M` | `85.52%` | `85.99%` | `31.81 GB/s (9.95%)` | `85.52%` | `—` |
| `smem_tiled_sgemm_kernel` | `24.55M` | `75.30%` | `—` | `40.50 GB/s (12.67%)` | `75.30%` | `99.97%` (`31.99` warps/SM) |
| `reg_blocked_sgemm_kernel` | `5.74M` | `59.07%` | `—` | `20.66 GB/s (6.46%)` | **`18.07%`** | `47.41%` (`15.17` warps/SM, 2 blocks/SM) |

- **L1/TEX Saturation in `01_naive` (`99.89%`) -> Coalescing in `02_coalesced`:** Mapping `threadIdx.x` to `row` forces warp threads to stride `N` floats apart, saturating L1/TEX tag/wavefront units at `99.89%` while starving DRAM (`2.96 GB/s`, `0.92%`) and SM pipes (`6.05%`). Swapping `threadIdx.x -> col` coalesces loads/stores into 128-byte transactions, cutting cycles 14.1x (`443.83M -> 31.41M`) and lifting SM throughput to `85.52%` and DRAM throughput to `31.81 GB/s`.
- **Occupancy vs. Register-Reuse Trade-Off (`03_smem_tiled` vs. `04_reg_blocked`):** `03_smem_tiled` hits `99.97%` achieved occupancy (1 block of 1,024 threads/SM), yet stalls at `24.55M` cycles because `Mem Pipes Busy` hits `75.30%` (2 shared-memory loads per FMA). `04_reg_blocked` drops occupancy to `47.41%` (register-limited to 2 blocks of 256 threads/SM for `8x8` accumulators), but cuts `Mem Pipes Busy` to `18.07%` and reduces elapsed cycles **4.28x** (`5.74M`) using `float4` vectorized global loads and transposed `As[BK][BM]` to avoid shared-memory bank conflicts.
- **T4 70W TDP Clock Throttling (`~4.03 TFLOPS` vs. `8.1 TFLOPS` Spec Peak):** The Tesla T4 is a passively cooled 70W TDP card (585 MHz base, 1590 MHz boost). Under sustained dense FP32 math, it hits the 70W power ceiling and throttles SM clocks down toward base, making ~3.87–4.03 TFLOPS the real-world sustained FP32 cuBLAS ceiling.
- **Tensor Core Memory-Feed Bottleneck (`05a` at `25.62%` -> `05b` at `76.62%`):** Turing Tensor Cores (`16x16x16`) accelerate math ~5x, making `05_wmma_fp16` memory-feed bound. Because Turing (`sm_75`) lacks Ampere's hardware `cp.async`, `05b_wmma_tiled` scales up to `128x128x32` block tiles (`2x4 = 8` WMMA accumulators per warp), `int4` 128-bit loads with `+8` half padding, and 2-stage software double-buffering to overlap global loads with `wmma::mma_sync`.

---

## Build & Run Instructions

```bash
git clone https://github.com/Saksham842/cuda-gemm-attention.git
cd cuda-gemm-attention

# Build all 7 kernels targeting NVIDIA Tesla T4 (-arch=sm_75)
make all

# Individual targets
make 01_naive
make 02_coalesced
make 03_smem_tiled
make 04_reg_blocked
make 05_wmma_fp16
make 05b_wmma_tiled
make 06_tiled_attention

# Run & verify against cuBLAS (median of 20 timed runs)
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
=== Step 1: 01_naive_sgemm (Kaggle Tesla T4, 4096 x 4096) ===
GPU: Tesla T4 (sm_75, 40 SMs, 14.6 GB VRAM)
[01_naive_sgemm] Matrix size: 4096 x 4096
Verification: PASS (max_abs_diff=0.000000 < tol=0.010000)
cuBLAS:      35.486 ms | 3873.09 GFLOPS
naive_sgemm: 2225.721 ms | 61.75 GFLOPS | 1.59% of cuBLAS

=== Step 2 & 3: 02_coalesced & 03_smem_tiled (Kaggle Tesla T4, 4096 x 4096) ===
[02_coalesced_sgemm] Matrix size: 4096 x 4096
Verification: PASS (max_abs_diff=0.000000 < tol=0.010000)
cuBLAS:          35.428 ms | 3879.41 GFLOPS
coalesced_sgemm: 239.580 ms | 573.67 GFLOPS | 14.79% of cuBLAS

[03_smem_tiled_sgemm] Matrix size: 4096 x 4096
Verification: PASS (max_abs_diff=0.000000 < tol=0.010000)
cuBLAS:            37.076 ms | 3706.93 GFLOPS
smem_tiled_sgemm:  159.078 ms | 863.97 GFLOPS | 23.31% of cuBLAS

=== Step 4 & 5a: 04_reg_blocked & 05_wmma_fp16 (Kaggle Tesla T4, 4096 x 4096) ===
[04_reg_blocked] Matrix size: 4096 x 4096
Verification: PASS (max_abs_diff=0.000000 < tol=0.010000)
cuBLAS:      34.104 ms | 4030.04 GFLOPS
reg_blocked: 38.940 ms | 3529.51 GFLOPS | 87.58% of cuBLAS

[05_wmma_fp16] Matrix size: 4096 x 4096
Verification: PASS (max_abs_diff=0.000000 < tol=0.050000)
cuBLAS (TC): 6.257 ms | 21964.35 GFLOPS
wmma_fp16:   24.420 ms | 5628.13 GFLOPS | 25.62% of cuBLAS

=== Step 6: 06_tiled_attention (Kaggle Tesla T4, BH=16, N=2048, d=64) ===
[06_tiled_attention] batch_heads=16, seq_len=2048, head_dim=64
Verification: PASS (max_abs_diff=0.000000 < tol=0.010000)
Unfused (cuBLAS + Softmax): 8.330 ms | 2062.43 GFLOPS
Fused Tiled Attention:      24.865 ms | 690.92 GFLOPS | 0.34x speedup
VRAM saved (N x N matrix):  256.0 MB

=== Nsight Compute (Google Colab Tesla T4, 2048 x 2048, 585 MHz SM clock) ===
01_naive_sgemm_kernel:    443.83M cycles |  6.05% SM | 99.89% L1/TEX |  2.96 GB/s ( 0.92%) DRAM |  6.05% Mem Pipes Busy
coalesced_sgemm_kernel:    31.41M cycles | 85.52% SM | 85.99% L1/TEX | 31.81 GB/s ( 9.95%) DRAM | 85.52% Mem Pipes Busy
smem_tiled_sgemm_kernel:   24.55M cycles | 75.30% SM | 40.50 GB/s (12.67%) DRAM | 75.30% Mem Pipes Busy | 99.97% occupancy (31.99 warps/SM)
reg_blocked_sgemm_kernel:   5.74M cycles | 59.07% SM | 20.66 GB/s ( 6.46%) DRAM | 18.07% Mem Pipes Busy | 47.41% occupancy (15.17 warps/SM, 2 blocks/SM)
```

</details>

---

## Development Workflow & Tooling

AI coding assistants were used for benchmark harness boilerplate, Makefile scaffolding, and documentation formatting. All CUDA kernel designs, memory-layout calculations, Roofline bounds, and benchmark/profiler numbers were reviewed, compiled, and verified against `cuBLAS` on real NVIDIA Tesla T4 (`sm_75`) hardware.
