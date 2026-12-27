# Phase 5 Plan (Optional): Bank-Conflict Isolation

## Objective
Isolate the remaining `33,554,432` shared-memory load bank conflicts in `04b_reg_blocked_padded` (and inspect `06b_tiled_attention_reg_blocked`) using Nsight Compute (`ncu`) on Google Colab T4, documenting exact counter values and root cause in `README.md` without guessing.

## Scope & Files
- `WORKFLOW.md` / `run_benchmarks.sh` (Colab `ncu` command)
- `README.md`

## Tasks

### Task 5.1: Capture Per-Metric `ncu` Counters on `04b_reg_blocked_padded` & `06b`
- Run `ncu` on Google Colab T4 (`2048 x 2048`, `585 MHz` locked SM clock):
  ```bash
  ncu --kernel-name reg_blocked_padded_sgemm_kernel --launch-skip 3 --launch-count 1 \
      --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum,smsp__sass_l1tex_data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum \
      --section SourceCounters ./build/04b_reg_blocked_padded 2048
  ```
- Inspect which exact shared-memory load instruction (`As[k][thread_row + m]` vs. `Bs[k][thread_col + n]` vs. `LDS.128` vectorization) generates the `33,554,432` load conflicts.

### Task 5.2: Document Exact Findings in `README.md`
- Replace the cautious hypothesis in `README.md` with the exact `ncu` counter breakdown once measured on T4.

## Verification Criteria
- Exact `ncu` metric names and source-level attribution are recorded in `README.md` from real Colab output.
