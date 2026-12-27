# Phase 2 Plan: Widen Edge-Case & Shape Coverage

## Objective
Expand GEMM and attention shape support beyond square `4096`/`4090` and `N=2048` to cover non-square matrices, sub-tile matrices smaller than one threadblock, and non-tile-aligned sequence lengths—failing fast with descriptive errors on unsupported dimensions.

## Scope & Files
- `src/01_naive_sgemm.cu` through `src/05b_wmma_tiled.cu`
- `src/06_tiled_attention.cu`
- `Makefile` (`test_edge` target)

## Tasks

### Task 2.1: Support `M N K` CLI Arguments Across All GEMM Kernels (`01`–`05b`)
- Update CLI parsing in `01_naive_sgemm.cu`, `02_coalesced_sgemm.cu`, `03_smem_tiled_sgemm.cu`, `04_reg_blocked.cu`, `04b_reg_blocked_padded.cu`, `05_wmma_fp16.cu`, and `05b_wmma_tiled.cu` to accept:
  - No args: `M = N = K = 4096`
  - 1 arg (`N`): `M = N = K = argv[1]`
  - 3 args (`M N K`): `M = argv[1], N = argv[2], K = argv[3]` (preserving `--corrupt` flag handling).
- Validate `M > 0 && N > 0 && K > 0`; if invalid, print a clear error to `stderr` and `return EXIT_FAILURE`.
- Update kernel signatures and `cublas_sgemm_row_major` / `cublas_fp16_gemm_row_major` / `cpu_fp64_gemm_elem` to use `(M, N, K)` instead of assuming square `N x N`.
- Update vectorized load guards (`vec4_ok` in `04`/`04b`, `vec8_ok` in `05b`) to check `(N & 3) == 0 && (K & 3) == 0` (or `(N & 7) == 0 && (K & 7) == 0`) so non-multiple-of-4/8 `K` or `N` falls back cleanly to bounds-checked scalar loads.

### Task 2.2: Support Non-Tile-Aligned Attention Shapes & Fail-Fast Validation (`06_tiled_attention.cu`)
- Allow passing `N` (seq_len), `batch_heads` (optional `--heads <H>`, default `16`), and `D` (optional `--dim <D>`, default `64`).
- Fail fast with an explicit `stderr` message and `EXIT_FAILURE` if `N <= 0`, `batch_heads <= 0`, or `D != 64` (since `HEAD_DIM = 64` is compile-time fixed in `06_tiled_attention`).
- Verify `06_tiled_attention` handles non-tile-aligned `N` (`2047`, `96`, `128`, `17`) cleanly without out-of-bounds shared/global accesses or `NaN` in softmax (`l_i` guard).

### Task 2.3: Expand `make test_edge` in `Makefile`
- Update `test_edge` to run:
  - Non-square GEMMs: `1023 2049 513` and `256 4096 128` on `04b_reg_blocked_padded` and `05b_wmma_tiled`.
  - Sub-tile GEMMs: `17 31 19` on `04b_reg_blocked_padded` and `05b_wmma_tiled`.
  - Existing `4090` edge cases.
  - Non-tile-aligned attention: `2047`, `96`, `128` on `06_tiled_attention`.

## Verification Criteria
- `make test_edge` passes all non-square, sub-tile, `4090`, and non-tile-aligned attention cases.
- Invalid dimensions (e.g., `./build/06_tiled_attention 2048 --dim 128` or `M <= 0`) exit with non-zero status and print a clear diagnostic to `stderr`.
