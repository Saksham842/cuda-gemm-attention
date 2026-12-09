# cuda-gemm-attention

Progressive CUDA kernel optimization from **Naive SGEMM** to **Tensor Core WMMA GEMM** and **Fused Tiled Attention** (FlashAttention-style online softmax), targeting the **NVIDIA Tesla T4 (`sm_75`)**.

## Repository Layout

```text
cuda-gemm-attention/
├── AGENTS.md                  # Rules so your coding agent never writes buggy GPU code
├── Makefile                   # One-command build shortcut for all kernels
├── README.md                  # Main showcase page (tables, explanations, screenshots)
├── include/
│   └── cuda_utils.cuh         # Shared helper code (timers, error checks, cuBLAS verifier)
├── src/
│   ├── 01_naive_sgemm.cu      # Week 1: Slow starting version (3 loops on GPU)
│   ├── 02_coalesced_sgemm.cu  # Week 2a: Fix memory reading order
│   ├── 03_smem_tiled_sgemm.cu # Week 2b: Use fast on-chip scratchpad memory
│   ├── 04_reg_blocked.cu      # Week 3a: Reuse numbers inside thread registers
│   ├── 05_wmma_fp16.cu        # Week 3b: Use the T4's special AI Tensor Cores
│   └── 06_tiled_attention.cu  # Week 4: Fused Transformer attention kernel
├── scripts/
│   └── plot_roofline.py       # Python script to draw your final performance graph
├── results/
│   └── benchmarks.csv         # Table of real ms, GFLOPS, and % of cuBLAS you measured
└── assets/                    # Screenshots (.png) you embed into README.md
```

## Quick Start (Tesla T4 / Linux / Colab)

1. **Build all kernels** (defaults to `ARCH=sm_75` for Tesla T4):
   ```bash
   make
   ```
   To target another GPU architecture (e.g., Ampere `sm_80` or Ada `sm_89`):
   ```bash
   make ARCH=sm_80
   ```

2. **Run and verify all kernels**:
   ```bash
   make run_all
   ```
   Or run a single kernel with custom dimensions:
   ```bash
   ./bin/04_reg_blocked 4096 4096 4096
   ./bin/06_tiled_attention 16 1024
   ```

3. **Record measurements & plot the Roofline**:
   Add your measured numbers to `results/benchmarks.csv` (`kernel,precision,shape,ms,gflops,pct_cublas,arithmetic_intensity`) and run:
   ```bash
   python scripts/plot_roofline.py
   ```

## Kernel Progression

| Kernel | Key Optimization | Memory Traffic / Notes |
| :--- | :--- | :--- |
| `01_naive_sgemm.cu` | Baseline 2D grid (`threadIdx.x -> row`) | Uncoalesced global loads/stores |
| `02_coalesced_sgemm.cu` | Swap `threadIdx.x -> col` | Coalesced 128B warp transactions on `B` & `C` |
| `03_smem_tiled_sgemm.cu` | `32x32` `__shared__` tiling | 32x reduction in global memory reads |
| `04_reg_blocked.cu` | `128x128x8` block, `8x8` thread registers | Outer-product reuse in registers + transposed `As` |
| `05_wmma_fp16.cu` | `nvcuda::wmma` `16x16x16` Tensor Cores | FP16 inputs, FP32 accumulation on T4 (`sm_75`) |
| `06_tiled_attention.cu` | Fused `QK^T` + online softmax + `PV` | Avoids materializing `N x N` attention matrix |

## Benchmark Results

> Populate `results/benchmarks.csv` after running `make run_all` on your target GPU, then update this table and run `python scripts/plot_roofline.py`.

![Tesla T4 Roofline](assets/roofline.png)
