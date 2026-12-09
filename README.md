# cuda-gemm-attention

**From `61.75 GFLOPS` to `3529.51 GFLOPS` in FP32 (`87.58%` of cuBLAS), `5628.13 GFLOPS` on FP16 Tensor Cores (`91.1x` over baseline), and `256.0 MB` of intermediate VRAM eliminated in Fused Tiled Attention** — built from scratch in CUDA C++ and verified against `cuBLAS` on an **NVIDIA Tesla T4 (`sm_75`)**.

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

| Step | Kernel | Latency (ms) | GFLOPS | cuBLAS GFLOPS | % of cuBLAS | Speedup vs. Naive |
| :--- | :--- | :--- | :--- | :--- | :--- | :--- |
| **Week 1** | [`01_naive_sgemm.cu`](src/01_naive_sgemm.cu) | `2225.721` | `61.75` | `3873.09` | `1.59%` | `1.0x` |
| **Week 2a** | [`02_coalesced_sgemm.cu`](src/02_coalesced_sgemm.cu) | `239.580` | `573.67` | `3879.41` | `14.79%` | `9.3x` |
| **Week 2b** | [`03_smem_tiled_sgemm.cu`](src/03_smem_tiled_sgemm.cu) | `159.078` | `863.97` | `3706.93` | `23.31%` | `14.0x` |
| **Week 3a** | [`04_reg_blocked.cu`](src/04_reg_blocked.cu) | `38.940` | `3529.51` | `4030.04` | **`87.58%`** | **`57.2x`** |
| **Week 3b** | [`05_wmma_fp16.cu`](src/05_wmma_fp16.cu) | `24.420` | `5628.13` | `21964.35` | `25.62%` | **`91.1x`** |

---

## Attention Benchmark (`batch_heads = 16`, `N = 2048`, `d = 64`)

| Step | Implementation | Latency (ms) | GFLOPS | % of Unfused cuBLAS | N x N VRAM Materialized |
| :--- | :--- | :--- | :--- | :--- | :--- |
| **Baseline** | Unfused (`cublasSgemmStridedBatched` + `row_softmax_kernel`) | `8.330` | `2062.43` | `100.00%` | `256.0 MB` |
| **Week 4** | [`06_tiled_attention.cu`](src/06_tiled_attention.cu) (`fused_tiled_attention`) | `24.865` | `690.92` | `33.50%` | **`0.0 MB` (Saved `256.0 MB`)** |

---

## Engineering Post-Mortem: Why Each Optimization Worked (and Where It Hit a Ceiling)

- **`01 -> 02` (+9.3x speedup, 61.75 -> 573.67 GFLOPS):** In `01_naive`, `threadIdx.x` mapped to `row`, forcing 32 threads in a warp to stride `N` floats apart on `A` and `C` (uncoalesced global memory transactions). Swapping `threadIdx.x -> col` aligns warp threads along contiguous memory addresses, coalescing loads of `B` and stores of `C` into 128-byte transactions.
- **`02 -> 03` (+1.5x speedup, 573.67 -> 863.97 GFLOPS):** Staging `32x32` tiles in `__shared__` memory cuts global DRAM traffic by 32x, but hits two ceilings: (1) each thread computes only 1 output (2 shared-memory loads per 2 FLOPs), stalling math pipes on shared memory, and (2) `32x32 = 1024` threads/block hits the T4's per-SM thread limit (1 block/SM, leaving no other block to hide `__syncthreads()` stalls).
- **`04_reg_blocked` (87.58% of FP32 cuBLAS, 3529.51 GFLOPS):** Each thread computes an `8x8` output tile in private registers (64 FMAs per 16 shared-memory loads, cutting shared-memory traffic per FLOP by 8x). Using 256 threads/block allows multi-block SM occupancy, `float4` vectorizes global loads, and storing `As` transposed (`As[BK][BM]`) eliminates bank conflicts during register loads. *(Note: T4's 70W TDP throttles sustained FP32 cuBLAS to ~3.87–4.03 TFLOPS vs. the 8.1 TFLOPS spec-sheet peak.)*
- **`05_wmma_fp16` (25.62% of FP16 Tensor Core cuBLAS, 5628.13 GFLOPS):** Turing Tensor Cores (`nvcuda::wmma` `16x16x16`) accelerate math by ~5x (1.4x faster than FP32 cuBLAS), shifting the bottleneck back to memory feeding. Because Turing (`sm_75`) lacks Ampere's hardware `cp.async`, reaching cuBLAS's ~22.0 TFLOPS requires multi-warp software double-buffering and larger per-warp fragment reuse.
- **`06_tiled_attention` (256.0 MB VRAM saved, 690.92 vs. 2062.43 GFLOPS):** `fused_tiled_attention` passes verification with `max_abs_diff = 0.000000` and eliminates the entire `256.0 MB` `[16, 2048, 2048]` score matrix via `Br=32, Bc=32` shared-memory tiling and online softmax (`m_i`, `l_i` in registers). At `N = 2048`, reading/writing 256 MB at 320 GB/s takes only ~1.6 ms, so `cuBLAS`'s register-blocked GEMM outpaces scalar SIMT inner loops + `expf()`. Production FlashAttention wins on wall-clock speed by pairing this exact tiling with Tensor Core `mma` tiles or operating at longer contexts ($N \ge 8192$).

---

## Build & Run (Kaggle / Google Colab T4)

```bash
git clone https://github.com/Saksham842/cuda-gemm-attention.git
cd cuda-gemm-attention

# Build all 6 kernels targeting NVIDIA Tesla T4 (-arch=sm_75)
make all

# Run & verify against cuBLAS
./build/01_naive 4096
./build/02_coalesced 4096
./build/03_smem_tiled 4096
./build/04_reg_blocked 4096
./build/05_wmma_fp16 4096
./build/06_tiled_attention 2048

# Regenerate the Roofline plot locally
python scripts/plot_roofline.py
```

> See [WORKFLOW.md](WORKFLOW.md) for copy-paste Kaggle and Google Colab (`ncu` profiler) cells.

---

## Roofline Model & Kaggle Verification Screenshots

### GEMM Optimization Journey & Roofline Model
![CUDA Matrix Multiplication Optimization Journey on Tesla T4](assets/gemm_optimization_journey.png)
![NVIDIA Tesla T4 Roofline](assets/roofline.png)

### Kaggle T4 Outputs (All Kernels `PASS` vs. `cuBLAS`)
![Week 1 Baseline Benchmark on Kaggle T4](assets/01_baseline_benchmark.jpg)
![Week 2 Coalesced & Shared-Memory Tiled Benchmark on Kaggle T4](assets/02_03_week2_benchmark.jpg)
![Week 3 Register-Blocked & WMMA FP16 Benchmark on Kaggle T4](assets/04_05_week3_benchmark.png)
![Week 4 Fused Tiled Attention Benchmark on Kaggle T4](assets/04_attention_benchmark.png)
