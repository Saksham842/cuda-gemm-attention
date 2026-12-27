# Roadmap: Close CUDA Benchmark, Correctness & Attention Performance Gaps

## Milestone Overview
Resolve 4 priority engineering gaps (plus optional Phase 5 bank-conflict isolation) in `cuda-gemm-attention` targeting NVIDIA Tesla T4 (`sm_75`, 16 GiB VRAM) without breaking existing passing tests or fabricating numbers.

## Phases

### Phase 1: Tighten Attention Verification & Negative Testing
**Directory:** `.planning/phases/01-tighten-attention-verification`
**Goal:** Replace loose `1e-2` FP32 absolute tolerance in `06_tiled_attention` with combined `atol + rtol * |b|` (`atol = 1e-4, rtol = 1e-3` for FP32; `atol = 1e-2, rtol = 1e-2` for FP16) against CPU FP64 / cuBLAS FP32 reference, and wire `--corrupt` negative testing into `06_tiled_attention`.
**Depends on:** None

### Phase 2: Widen Edge-Case & Shape Coverage
**Directory:** `.planning/phases/02-widen-edge-case-shape-coverage`
**Goal:** Support non-square (`M=1023, N=2049, K=513`, `M=256, N=4096, K=128`) and sub-tile (`M=17, N=31, K=19`) GEMM shapes plus non-tile-aligned attention shapes (`N=2047`, `N=96`, `N=128`, `D=64`), failing fast with descriptive errors and non-zero exit codes on unsupported shapes/alignments.
**Depends on:** Phase 1

### Phase 3: Fix the `N >= 8192` Scaling Claim
**Directory:** `.planning/phases/03-fix-attention-scaling-claim`
**Goal:** Remove speculative `N >= 8192` claims from `README.md`, add a scaling benchmark script for `06_tiled_attention` vs. unfused cuBLAS + Softmax at `N ∈ {1024, 2048, 4096, 8192}` with `heads = 4, D = 64`, log the `heads = 16, N = 8192` (~16 GiB) OOM footprint, and generate `run_benchmarks.sh` / `results/attention_scaling.csv`.
**Depends on:** Phase 2

### Phase 4: Optimize Fused Attention (Two Isolated Steps)
**Directory:** `.planning/phases/04-optimize-fused-attention`
**Goal:** Add `06b_tiled_attention_reg_blocked` (multi-warp register-blocked `Q*K^T` and `P*V`) and `06c_tiled_attention_wmma` (FP16 Tensor Core `wmma` `Q*K^T` and `P*V` with FP32 accumulation & FP32 online softmax), both verified with Phase 1 tolerances + `--corrupt` and benchmarked into `results/attention_progression.csv`.
**Depends on:** Phase 3

### Phase 5 (Optional): Bank-Conflict Isolation
**Directory:** `.planning/phases/05-bank-conflict-isolation`
**Goal:** Prepare `ncu` profiling commands for `04b_reg_blocked_padded` and `06b_tiled_attention_reg_blocked` to isolate remaining shared-memory load bank conflicts and document exact metrics without guessing.
**Depends on:** Phase 4

### Phase 6: Editorial 4-Step CUDA Optimization Story Page (Mubien-Inspired)
**Directory:** `.planning/phases/06-editorial-story-page`
**Goal:** Build a static Vite + React + TypeScript + Tailwind + GSAP/Framer Motion interactive walkthrough in `web/` driven strictly by `results/*.csv`, featuring `#0A0A0A`/`#F4F3EE`/`#FF2A00` editorial design, frame-by-frame animations, morphing SVG charts, and focused CUDA diffs.
**Depends on:** None (uses existing verified `results/benchmarks.csv`, with `TBD` placeholders for pending `attention_scaling.csv` / `attention_progression.csv` runs)
