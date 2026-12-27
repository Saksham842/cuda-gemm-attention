# Phase 4 Plan: Optimize Fused Attention (Two Isolated Steps)

## Objective
Create two isolated fused-attention variants (`06b_tiled_attention_reg_blocked` and `06c_tiled_attention_wmma`) without overwriting `06_tiled_attention.cu`, verify both against the Phase 1 tightened tolerances and `--corrupt`, and benchmark `06`, `06b`, `06c`, and unfused `cuBLAS + Softmax` into `results/attention_progression.csv`.

## Scope & Files
- `src/06b_tiled_attention_reg_blocked.cu` (new)
- `src/06c_tiled_attention_wmma.cu` (new)
- `Makefile` (add `06b_tiled_attention_reg_blocked` and `06c_tiled_attention_wmma` to `all`)
- `results/attention_progression.csv`
- `run_benchmarks.sh`

## Tasks

### Task 4.1: Implement `src/06b_tiled_attention_reg_blocked.cu` (FP32 Multi-Warp Register-Blocked)
- Tile geometry: `Br = 64` (or `32`), `Bc = 32`, `HEAD_DIM = 64`, `128` or `256` threads (multi-warp block) computing register-blocked `Q * K^T` and `P * V` micro-tiles in registers with `+4` padded shared memory (`Qs`, `Ks`, `Vs`) to avoid bank conflicts.
- Maintain online safe softmax (`m_i`, `l_i` in FP32 registers, rescaling `o_reg` by `expf(m_prev - m_new)`).
- Verify against unfused `cublasSgemmStridedBatched + Softmax` using `verify_matrix_tol(..., atol=1e-4f, rtol=1e-3f)` and host FP64 samples, plus `--corrupt` support.

### Task 4.2: Implement `src/06c_tiled_attention_wmma.cu` (FP16 Tensor Core `wmma` + FP32 Softmax)
- Inputs `Q, K, V` in `half` (`FP16`), output `O` in `float` (`FP32`), `HEAD_DIM = 64`.
- Compute `S_tile = Q_tile * K_tile^T` using `nvcuda::wmma` `16x16x16` fragments (`half` inputs -> `float` accumulator) into a small shared `S_smem[Br][Bc + 4]` buffer.
- Perform row-wise online safe softmax in `float` (`FP32`) over `S_smem`, convert `P_tile` to `half` in shared memory (`P_smem[Br][Bc + 8]`), and accumulate `O_acc += P_tile * V_tile` using `wmma::mma_sync` (`half` -> `float`).
- Rescale `O_acc` fragments by `alpha = expf(m_prev - m_new)` before adding each tile's `P * V` contribution, then normalize by `1.0f / l_i` at the end.
- Verify against unfused FP16-input / FP32-accumulate `cublasGemmEx + Softmax` using `verify_matrix_tol(..., atol=1e-2f, rtol=1e-2f)`, plus `--corrupt` support.

### Task 4.3: Update `Makefile`, `run_benchmarks.sh`, and `results/attention_progression.csv`
- Add `06b_tiled_attention_reg_blocked` and `06c_tiled_attention_wmma` targets to `Makefile` (`-arch=sm_75 -lcublas`) and `make all`.
- Create `results/attention_progression.csv` with header:
  `step,kernel,precision,batch_heads,seq_len,head_dim,median_ms,tflops,pct_unfused,vram_saved_mb,max_abs_diff`

## Verification Criteria
- Both `06b` and `06c` compile with `nvcc -arch=sm_75`, pass Phase 1 tolerances, and fail deterministically on `--corrupt`.
- `results/attention_progression.csv` records real T4 median latency, TFLOPS, and VRAM saved for `unfused`, `06`, `06b`, and `06c`.
