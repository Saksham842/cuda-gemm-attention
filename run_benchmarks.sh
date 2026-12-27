#!/usr/bin/env bash
set -euo pipefail

# Run all verification, edge-case, scaling, and progression benchmarks on NVIDIA Tesla T4 (sm_75).
# Usage on Kaggle / Google Colab:
#   bash run_benchmarks.sh

echo "=== 0. Environment ==="
nvcc --version
nvidia-smi --query-gpu=name,driver_version --format=csv

echo "=== 1. Build All Targets ==="
make all

echo "=== 2. Phase 1: Negative (--corrupt) & Positive Verification ==="
if ./build/01_naive 512 --corrupt; then
    echo "ERROR: 01_naive --corrupt should have failed!" && exit 1
fi
if ./build/06_tiled_attention 512 --heads 4 --corrupt; then
    echo "ERROR: 06_tiled_attention --corrupt should have failed!" && exit 1
fi
if ./build/06b_tiled_attention_reg_blocked 512 --heads 4 --corrupt; then
    echo "ERROR: 06b --corrupt should have failed!" && exit 1
fi
if ./build/06c_tiled_attention_wmma 512 --heads 4 --corrupt; then
    echo "ERROR: 06c --corrupt should have failed!" && exit 1
fi

echo "=== 3. Phase 2: Edge Cases & Fail-Fast Check ==="
make test_edge
if ./build/06_tiled_attention 2048 --dim 128; then
    echo "ERROR: Unsupported --dim 128 should have failed!" && exit 1
fi

echo "=== 4. Phase 3: Attention Scaling (heads=4, D=64, N in 1024..8192) ==="
for N in 1024 2048 4096 8192; do
    echo "--- N=${N} (heads=4) ---"
    ./build/06_tiled_attention "${N}" --heads 4
done

echo "=== 5. Phase 4: Attention Progression (heads=16, N=2048, D=64) ==="
./build/06_tiled_attention 2048 --heads 16
./build/06b_tiled_attention_reg_blocked 2048 --heads 16
./build/06c_tiled_attention_wmma 2048 --heads 16

echo "=== 6. Phase 5 (Optional on Colab): ncu Bank-Conflict Isolation ==="
if command -v ncu >/dev/null 2>&1; then
    ncu --kernel-name reg_blocked_padded_sgemm_kernel --launch-skip 3 --launch-count 1 \
        --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
        ./build/04b_reg_blocked_padded 2048
    ncu --kernel-name fused_tiled_attention_reg_blocked --launch-skip 3 --launch-count 1 \
        --metrics l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_ld.sum,l1tex__data_bank_conflicts_pipe_lsu_mem_shared_op_st.sum \
        ./build/06b_tiled_attention_reg_blocked 2048 --heads 4
else
    echo "ncu not found (run on Google Colab T4 for hardware counter isolation)."
fi
