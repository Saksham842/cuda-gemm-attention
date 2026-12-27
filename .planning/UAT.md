# Milestone UAT: Close CUDA Benchmark, Correctness & Attention Performance Gaps

## Local Static Verification (Completed on Windows)
- `python -m py_compile scripts/plot_roofline.py`: **PASS**
- All 10 CUDA kernel sources (`01`–`06c`) + `include/cuda_utils.cuh` + `Makefile` targets present and aligned.
- `results/attention_scaling.csv` and `results/attention_progression.csv` initialized with headers only (zero fabricated numbers).
- `README.md` speculative `N >= 8192` claim removed; `heads = 16, N = 8192` (`4.0 GiB` buffer / `16.0 GiB` 4-pass traffic) documented.

## GPU Runtime UAT (Pending Tesla T4 Execution via `bash run_benchmarks.sh`)

| Test | Phase | Command on Kaggle/Colab T4 | Expected Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **T1** | Build | `make all` | All 10 binaries compile cleanly with `nvcc -O3 -std=c++17 -arch=sm_75` | `pending` |
| **T2** | Phase 1 | `./build/06_tiled_attention 2048` & `./build/06_tiled_attention 512 --heads 4 --corrupt` | `2048` prints `PASS (atol=1.0e-04, rtol=1.0e-03)`; `--corrupt` prints `FAIL` and exits non-zero | `pending` |
| **T3** | Phase 2 | `make test_edge` & `./build/06_tiled_attention 2048 --dim 128` | All non-square (`1023 2049 513`, `256 4096 128`), sub-tile (`17 31 19`), `4090`, and `2047`/`96`/`128` attention cases `PASS`; `--dim 128` fails fast with non-zero exit | `pending` |
| **T4** | Phase 3 | `./build/06_tiled_attention <N> --heads 4` for `N ∈ {1024, 2048, 4096, 8192}` | Median latencies recorded to `results/attention_scaling.csv` | `pending` |
| **T5** | Phase 4 | `./build/06b_tiled_attention_reg_blocked 2048` & `./build/06c_tiled_attention_wmma 2048` (+ `--corrupt`) | Both `PASS` tightened tolerances, fail on `--corrupt`, and record to `results/attention_progression.csv` | `pending` |
| **T6** | Phase 5 | `ncu` on `04b_reg_blocked_padded` and `06b_tiled_attention_reg_blocked` (Colab T4) | Shared-memory load/store bank-conflict counters recorded | `pending` |
