# Project Instructions: cuda-gemm-attention

## Goal
Build a clean, step-by-step educational and benchmarked repository of CUDA C++ matrix multiplication (SGEMM -> FP16 Tensor Cores) and tiled FlashAttention-style kernels, targeting an NVIDIA T4 GPU (`sm_75`).

## Non-Negotiable Engineering Rules
1. **Target Architecture:** Always compile for NVIDIA T4 (`-arch=sm_75`) unless told otherwise.
2. **Always Initialize GPU Output Buffers:** `cudaMalloc` does NOT zero memory. Always run `cudaMemset(d_C, 0, bytes)` before launching a kernel so `0.0f * NaN` never corrupts results.
3. **NaN-Safe Verification:** Every kernel binary MUST compare its output against `cuBLAS` (or a CPU reference for attention). Check `std::isnan()` explicitly before comparing max error—never rely on `std::fmax` alone, which silently ignores `NaN`.
4. **Check Every Kernel Launch:** Place `CUDA_CHECK(cudaGetLastError());` immediately after every `<<<grid, block>>>` call so invalid launch configurations fail loudly.
5. **No Fake or Guessed Numbers:** Never invent benchmark timings, GFLOPS, or profiler percentages. Leave placeholders (`TBD`) until real runs from Kaggle or Colab are pasted in, and log verified runs to `results/benchmarks.csv`.
6. **Keep Code Self-Contained and Readable:** Each file in `src/` (`01_` through `06_`) must compile into its own standalone binary via `make` and include short, plain-English comments explaining *what* bottleneck it fixes and *why*.
