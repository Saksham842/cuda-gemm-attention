# Milestone UAT: Close CUDA Benchmark, Correctness & Attention Performance Gaps

## GPU Runtime UAT (Executed on Kaggle Tesla T4 `sm_75`)

| Test | Phase | Command on Kaggle T4 | Result | Status |
| :--- | :--- | :--- | :--- | :--- |
| **T1** | Build | `make all` | All 10 binaries compiled cleanly with `nvcc -O3 -std=c++17 -arch=sm_75` | **PASS** |
| **T2** | Phase 1 | `./build/06_tiled_attention` & `--corrupt` (`01`, `06`, `06b`, `06c`) | Positive runs `PASS`; all 4 `--corrupt` negative tests failed deterministically | **PASS** |
| **T3** | Phase 2 | `make test_edge` & `./build/06_tiled_attention 2048 --dim 128` | Non-square (`1023x2049x513`, `256x4096x128`), sub-tile (`17x31x19`), `4090`, and `2047`/`96`/`128` attention all `PASS` (`05b` hit `107.9%` on `256x4096x128` and `148.2%` on `17x31x19`); `--dim 128` failed fast | **PASS** |
| **T4** | Phase 3 | `./build/06_tiled_attention <N> --heads 4` (`N=1024..8192`) | Logged to `results/attention_scaling.csv` (`0.27x -> 0.43x`; unfused drops 40% while fused climbs `568 -> 690 GFLOPS`) | **PASS** |
| **T5** | Phase 4 | `./build/06_tiled_attention`, `06b`, `06c` (`heads=16, N=2048`) | Logged to `results/attention_progression.csv` (`24.85 -> 15.66 -> 7.29 ms`, `3.41x` speedup, `84%` unfused FP16) | **PASS** |
| **T6** | Phase 5 | `ncu` on `04b` and `06b` | Blocked on Kaggle by `ERR_NVGPUCTRPERM` (expected; requires Google Colab T4) | `blocked (Kaggle)` |
