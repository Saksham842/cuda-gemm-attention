# Project Instructions: cuda-gemm-attention

## Goal
Build a clean, step-by-step educational and benchmarked repository of CUDA C++ matrix multiplication (SGEMM -> FP16 Tensor Cores) and tiled FlashAttention-style kernels, targeting an NVIDIA Tesla T4 GPU (`sm_75`).

## Non-Negotiable Engineering Rules
1. **Target Architecture:** Always compile for NVIDIA T4 (`-arch=sm_75`) unless told otherwise.
2. **Always Initialize GPU Output Buffers:** `cudaMalloc` does NOT zero memory. Always run `cudaMemset(d_C, 0, bytes)` before launching a kernel so `0.0f * NaN` never corrupts results.
3. **NaN-Safe Verification:** Every kernel binary MUST compare its output against `cuBLAS` (`cublasSgemm`, `cublasGemmEx`, or unfused batched `cuBLAS` + Softmax) and print 5 sample elements against host FP64 (`double`). Check `std::isnan()` explicitly before comparing max error—never rely on `std::fmax` alone, which silently ignores `NaN`.
4. **Check Every Kernel Launch:** Place `CUDA_CHECK(cudaGetLastError());` immediately after every `<<<grid, block>>>` call so invalid launch configurations fail loudly.
5. **No Fake or Guessed Numbers:** Never invent benchmark timings, GFLOPS, CUDA/driver versions, or profiler percentages. Leave placeholders (`TBD`) until real runs from Kaggle or Colab are pasted in, and log verified runs to `results/benchmarks.csv`.
6. **Keep Code Self-Contained and Readable:** Each file in `src/` (`01_naive_sgemm.cu` through `06_tiled_attention.cu`, including `04b_reg_blocked_padded.cu` and `05b_wmma_tiled.cu`) must compile into its own standalone binary in `build/` via `make` and include short, plain-English comments explaining *what* bottleneck it fixes and *why*.

## Kaggle & Colab Workflow (Exact Cells)
- **Local Windows (`Intel Iris Xe`):** Do not install CUDA Toolkit locally. Edit code, `git push`, and run `python scripts/plot_roofline.py` locally.
- **Kaggle (`GPU T4 x2`, Internet ON):** Always use `Stop Session` when done.
  ```python
  !git pull
  !make all
  !./build/04b_reg_blocked_padded 4096
  !./build/05b_wmma_tiled 4096
  !make test_edge
  ```
- **Google Colab (`T4 GPU`, for `ncu` profiling & `make sass` only):** Use matrix size `2048` (note `ncu` locks the T4 SM clock at `585 MHz`) and exact kernel symbol names (e.g., `naive_sgemm_kernel`, `coalesced_sgemm_kernel`, `smem_tiled_sgemm_kernel`, `reg_blocked_sgemm_kernel`, `reg_blocked_padded_sgemm_kernel`, `wmma_fp16_gemm_kernel`, `wmma_tiled_fp16_kernel`). Disconnect runtime immediately after copying output.
  ```python
  !ncu --kernel-name <kernel_symbol> --launch-skip 3 --launch-count 1 \
       --section SpeedOfLight --section MemoryWorkloadAnalysis \
       ./build/<target> 2048
  ```
