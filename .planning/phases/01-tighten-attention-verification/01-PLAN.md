# Phase 1 Plan: Tighten Attention Verification & Negative Testing

## Objective
Replace the loose `1e-2` absolute tolerance in `06_tiled_attention` with a combined relative + absolute tolerance (`|a - b| <= atol + rtol * |b|`) and add `--corrupt` negative testing so deliberate single-element errors fail deterministically with a non-zero exit code.

## Scope & Files
- `include/cuda_utils.cuh`
- `src/06_tiled_attention.cu`
- `src/05_wmma_fp16.cu`, `src/05b_wmma_tiled.cu` (ensure FP16 tolerance `atol = 1e-2f, rtol = 1e-2f` is supported cleanly)

## Tasks

### Task 1.1: Add `verify_matrix_tol` (Combined `atol + rtol`) to `include/cuda_utils.cuh`
- Add `verify_matrix_tol(const std::vector<float>& gpu_ref, const std::vector<float>& got, float atol, float rtol, const char* ref_name, CpuFp64Fn&& cpu_fp64_fn)`:
  - Check `std::isnan(gpu_ref[i]) || std::isnan(got[i]) || std::isinf(gpu_ref[i]) || std::isinf(got[i])` first; fail immediately on any `NaN`/`Inf`.
  - Compute `float limit = atol + rtol * std::fabs(gpu_ref[i])` and `float diff = std::fabs(gpu_ref[i] - got[i])`.
  - Track `max_abs_diff`, `max_rel_diff`, and `fail_count` (`diff > limit`), printing the first failing index (`idx`, `got`, `gpu_ref`, `diff`, `limit`) if `fail_count > 0`.
  - Print 5 side-by-side sample elements (`idx`, `kernel`, `gpu_ref`, `cpu_fp64`, `abs_diff`).
  - Print `Verification: PASS` or `Verification: FAIL` and return `fail_count == 0`.
- Keep existing `verify_matrix` intact (or delegate) so `01`–`04b` continue passing without regression.

### Task 1.2: Wire `atol = 1e-4f, rtol = 1e-3f` and `--corrupt` into `src/06_tiled_attention.cu`
- Parse CLI args in `main()` to accept optional positional `N` (`2048` default), optional `batch_heads` (or `--heads <H>`), and `--corrupt` flag.
- Pass `bool corrupt` to `fused_tiled_attention` (or inject a deliberate single-element perturbation `O[0] += 0.05f` when `corrupt && bh == 0 && q_row == 0` after computing the row).
- Replace `verify_matrix(h_O_ref, h_O, 1e-2f, ...)` with `verify_matrix_tol(h_O_ref, h_O, 1e-4f, 1e-3f, "unfused batched cuBLAS + Softmax", cpu_fp64_attn_elem)`.
- Ensure `--corrupt` exits with `EXIT_FAILURE` (non-zero).

### Task 1.3: Update FP16 WMMA binaries (`05_wmma_fp16.cu`, `05b_wmma_tiled.cu`)
- Switch verification call to `verify_matrix_tol(h_C_ref, h_C, 1e-2f, 1e-2f, "cublasGemmEx", ...)`.

## Verification Criteria
- `./build/06_tiled_attention 2048` prints `Verification: PASS` with `atol=1e-4, rtol=1e-3`.
- `./build/06_tiled_attention 2048 --corrupt` prints `Verification: FAIL` and returns a non-zero exit code.
- All existing GEMM tests (`01`–`05b`) continue to pass.
