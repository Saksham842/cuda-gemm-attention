# Phase 3 Plan: Fix the `N >= 8192` Scaling Claim

## Objective
Remove any speculative `N >= 8192` wall-clock claim from `README.md`, add a scaling benchmark script for `06_tiled_attention` vs. unfused `cuBLAS + Softmax` at `N in {1024, 2048, 4096, 8192}` (`heads = 4, D = 64`), document the `heads = 16, N = 8192` score buffer VRAM footprint vs. T4's 16 GiB VRAM, and log measured median timings to `results/attention_scaling.csv`.

## Scope & Files
- `src/06_tiled_attention.cu` (CLI support for `--heads 4` and `--csv` / parseable output)
- `scripts/bench_attention_scaling.py` (or `run_benchmarks.sh` for Kaggle/Colab T4)
- `results/attention_scaling.csv` (schema header ready for T4 measurements)
- `README.md`

## Tasks

### Task 3.1: Add `--heads` CLI Flag & VRAM Footprint Reporting to `06_tiled_attention.cu`
- Support `--heads <H>` (default `16`) alongside positional `N` (default `2048`).
- Print exact intermediate score-buffer bytes (`batch_heads * N * N * sizeof(float)`) and check available VRAM via `cudaMemGetInfo` before allocating `d_S` for the unfused baseline so an OOM condition is reported cleanly if `s_bytes` exceeds free VRAM.
- Note exact math for `heads = 16, N = 8192` in FP32: single score matrix = `16 * 8192 * 8192 * 4` = `4,294,967,296` bytes (`4.0 GiB` per `[16, 8192, 8192]` buffer; 4 passes = `16.0 GiB` of DRAM traffic, and multi-buffer pipelines / larger batch sizes quickly exceed T4's `14.6–16 GiB` VRAM).

### Task 3.2: Create Scaling Benchmark Runner (`run_benchmarks.sh` & `results/attention_scaling.csv`)
- Create `results/attention_scaling.csv` with header:
  `heads,seq_len,head_dim,unfused_ms,unfused_gflops,fused_ms,fused_gflops,speedup,score_buffer_mb,max_abs_diff`
- Add `run_benchmarks.sh` (executable on Kaggle/Colab T4) that builds `make all`, runs `06_tiled_attention` at `N in {1024, 2048, 4096, 8192}` with `--heads 4`, runs `make test_edge`, and writes verified median timings to `results/attention_scaling.csv`.

### Task 3.3: Remove Speculative `N >= 8192` Claim from `README.md`
- Replace the speculative expectation sentence in `README.md` with an explicit note that scaling across `N = 1024..8192` is tracked in `results/attention_scaling.csv` (`TBD` until run on Kaggle/Colab T4) and document the exact `heads = 16, N = 8192` (`4.0 GiB` buffer / `16.0 GiB` 4-pass traffic) footprint.

## Verification Criteria
- `README.md` contains zero unmeasured claims about `N >= 8192` winning.
- `run_benchmarks.sh` compiles cleanly and runs `./build/06_tiled_attention <N> --heads 4` for `1024, 2048, 4096, 8192` on T4.
- `results/attention_scaling.csv` is populated from real T4 runs (never fabricated).
