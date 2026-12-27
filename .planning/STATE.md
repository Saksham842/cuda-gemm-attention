# Project State

- **Active Milestone:** Close CUDA Benchmark, Correctness & Attention Performance Gaps
- **Current Phase:** Phases 1–4 implemented locally; Phase 5 `ncu` commands & `run_benchmarks.sh` staged for Kaggle/Colab T4
- **Target Architecture:** NVIDIA Tesla T4 (`sm_75`, 16 GiB VRAM, FP32 & FP16 only, no `bf16`)
- **Local Environment:** Windows 11 (`Intel Iris Xe`, no `nvcc` / NVIDIA GPU locally; `nvcc` compilation & T4 execution pending `bash run_benchmarks.sh` on Kaggle/Colab)
- **New/Updated Artifacts:**
  - `include/cuda_utils.cuh` (`verify_matrix_tol`, `parse_gemm_args`, `cpu_fp64_gemm_elem_mnk`)
  - `src/01`–`05b` (arbitrary `M N K`, non-square, sub-tile, FP16 `atol=1e-2, rtol=1e-2`)
  - `src/06_tiled_attention.cu` (`atol=1e-4, rtol=1e-3`, `--corrupt`, `--heads`, `--dim` fail-fast, `cudaMemGetInfo` OOM guard)
  - `src/06b_tiled_attention_reg_blocked.cu`, `src/06c_tiled_attention_wmma.cu`
  - `Makefile` (`06b`, `06c`, expanded `test_edge`)
  - `run_benchmarks.sh`, `results/attention_scaling.csv`, `results/attention_progression.csv`
