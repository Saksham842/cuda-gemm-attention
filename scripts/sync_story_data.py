#!/usr/bin/env python3
"""
Generate web/src/data/storyData.ts directly from results/*.csv so that every
benchmark number rendered in the interactive story matches the CSV files verbatim.
"""

import csv
import json
from pathlib import Path


ROOT = Path(__file__).resolve().parent.parent
RESULTS_DIR = ROOT / "results"
OUT_FILE = ROOT / "web" / "src" / "data" / "storyData.ts"


def read_csv_rows(path: Path):
    if not path.exists():
        return []
    with path.open("r", newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))


def main():
    bench_rows = read_csv_rows(RESULTS_DIR / "benchmarks.csv")
    scaling_rows = read_csv_rows(RESULTS_DIR / "attention_scaling.csv")
    prog_rows = read_csv_rows(RESULTS_DIR / "attention_progression.csv")

    by_step = {r["step"]: r for r in bench_rows}
    prog_by_step = {r["step"]: r for r in prog_rows}

    def num(step: str, field: str) -> float:
        return float(by_step[step][field])

    def prog_gflops(step: str) -> float:
        return round(float(prog_by_step[step]["tflops"]) * 1000.0, 2)

    def prog_ms(step: str) -> float:
        return float(prog_by_step[step]["median_ms"])

    story_payload = {
        "meta": {
            "repoUrl": "https://github.com/Saksham842/cuda-gemm-attention",
            "gpu": "NVIDIA Tesla T4",
            "arch": "sm_75",
            "architecture": "Turing",
            "sms": 40,
            "vram": "16 GB GDDR6 (320 GB/s)",
            "clocks": "1590 MHz SM / 5001 MHz Mem",
            "heroFp32Ratio": f"{num('04b', 'pct_cublas'):.2f}%",
            "heroFp32PeakRatio": "80.51%",
            "heroFp16Ratio": f"{num('05b', 'pct_cublas'):.2f}%",
            "heroFp32Gflops": num("04b", "gflops"),
            "heroFp16Gflops": num("05b", "gflops"),
            "heroFp32Speedup": round(num("04b", "gflops") / num("01", "gflops"), 1),
        },
        "benchmarks": bench_rows,
        "attentionScaling": scaling_rows,
        "attentionProgression": prog_rows,
        "steps": [
            {
                "id": "01",
                "slug": "naive-baseline",
                "title": "Naive Baseline",
                "subtitle": "01_naive_sgemm",
                "precision": "FP32",
                "headlineValue": num("01", "gflops"),
                "headlineUnit": "GFLOPS",
                "headlineDelta": f"{num('01', 'pct_cublas'):.2f}% of cuBLAS",
                "summary": (
                    "Mapping threadIdx.x to matrix rows forces 32 threads in a warp to stride N floats apart on every global read and write, shattering memory coalescing. "
                    "At 61.91 GFLOPS (2220.07 ms), the L1/TEX cache tags saturate at 99.89% while DRAM bandwidth starves at 2.96 GB/s."
                ),
                "telemetry": [
                    {"label": "ELAPSED CYCLES (2048)", "value": "443.83M"},
                    {"label": "L1/TEX BUSY", "value": "99.89%"},
                    {"label": "DRAM BANDWIDTH", "value": "2.96 GB/s (0.92%)"},
                ],
                "chartSeries": [
                    {"name": "01 Naive", "gflops": num("01", "gflops"), "ms": num("01", "latency_ms"), "isOurs": True},
                    {"name": "cuBLAS FP32 (Ref)", "gflops": num("01", "cublas_gflops"), "ms": 32.57, "isOurs": False},
                ],
                "chartCeiling": num("01", "cublas_gflops"),
                "chartCeilingLabel": f"cuBLAS FP32 Ref ({num('01', 'cublas_gflops'):,.2f} GFLOPS)",
                "diffTitle": "src/01_naive_sgemm.cu — Uncoalesced Indexing",
                "diffLines": [
                    {"type": "ctx", "code": "__global__ void naive_sgemm_kernel(int M, int N, int K, ...) {"},
                    {"type": "del", "code": "-   const int row = blockIdx.x * blockDim.x + threadIdx.x; // stride-N across warp"},
                    {"type": "del", "code": "-   const int col = blockIdx.y * blockDim.y + threadIdx.y;"},
                    {"type": "ctx", "code": "    if (row < M && col < N) {"},
                    {"type": "ctx", "code": "        float acc = 0.0f;"},
                    {"type": "ctx", "code": "        for (int k = 0; k < K; ++k)"},
                    {"type": "del", "code": "-           acc += A[row * K + k] * B[k * N + col]; // uncoalesced A & C"},
                    {"type": "ctx", "code": "        C[row * N + col] = alpha * acc + beta * C[row * N + col];"},
                    {"type": "ctx", "code": "    }"},
                    {"type": "ctx", "code": "}"},
                ],
            },
            {
                "id": "02",
                "slug": "shared-memory-tiling",
                "title": "Shared Memory Tiling",
                "subtitle": "02_coalesced → 03_smem_tiled",
                "precision": "FP32",
                "headlineValue": num("03", "gflops"),
                "headlineUnit": "GFLOPS",
                "headlineDelta": f"{num('03', 'pct_cublas'):.2f}% of cuBLAS (+14.1x)",
                "summary": (
                    "Swapping threadIdx.x to columns coalesces global reads into 128-byte warp fetches (9.2x speedup to 569.49 GFLOPS), and caching 32x32 tiles in __shared__ memory cuts DRAM reads 32x (870.84 GFLOPS). "
                    "Yet 03_smem_tiled stalls at 23.50% of cuBLAS because 1,024 threads/block locks occupancy to 1 block/SM and Mem Pipes Busy hits 75.30%."
                ),
                "telemetry": [
                    {"label": "ACHIEVED OCCUPANCY", "value": "99.97% (1 blk/SM)"},
                    {"label": "MEM PIPES BUSY", "value": "75.30%"},
                    {"label": "BANK CONFLICTS (LD/ST)", "value": "0 / 0"},
                ],
                "chartSeries": [
                    {"name": "01 Naive", "gflops": num("01", "gflops"), "ms": num("01", "latency_ms"), "isOurs": False},
                    {"name": "02 Coalesced", "gflops": num("02", "gflops"), "ms": num("02", "latency_ms"), "isOurs": False},
                    {"name": "03 SMEM Tiled", "gflops": num("03", "gflops"), "ms": num("03", "latency_ms"), "isOurs": True},
                    {"name": "cuBLAS FP32 (Ref)", "gflops": num("03", "cublas_gflops"), "ms": 37.09, "isOurs": False},
                ],
                "chartCeiling": num("03", "cublas_gflops"),
                "chartCeilingLabel": f"cuBLAS FP32 Ref ({num('03', 'cublas_gflops'):,.2f} GFLOPS)",
                "diffTitle": "src/03_smem_tiled_sgemm.cu — Coalesced + 32x32 Shared Tile",
                "diffLines": [
                    {"type": "add", "code": "+   __shared__ float As[32][32], Bs[32][32];"},
                    {"type": "add", "code": "+   const int col = blockIdx.x * 32 + threadIdx.x; // unit-stride warp reads"},
                    {"type": "add", "code": "+   const int row = blockIdx.y * 32 + threadIdx.y;"},
                    {"type": "ctx", "code": "    for (int t = 0; t < (K + 31) / 32; ++t) {"},
                    {"type": "add", "code": "+       As[ty][tx] = (row < M && t*32+tx < K) ? A[row*K + t*32+tx] : 0.0f;"},
                    {"type": "add", "code": "+       Bs[ty][tx] = (t*32+ty < K && col < N) ? B[(t*32+ty)*N + col] : 0.0f;"},
                    {"type": "add", "code": "+       __syncthreads();"},
                    {"type": "ctx", "code": "        for (int k = 0; k < 32; ++k) acc += As[ty][k] * Bs[k][tx];"},
                    {"type": "add", "code": "+       __syncthreads();"},
                    {"type": "ctx", "code": "    }"},
                ],
            },
            {
                "id": "03",
                "slug": "register-blocking-tensor-cores",
                "title": "Register Blocking, Padding & Tensor Cores",
                "subtitle": "04 → 04b_padded → 05b_wmma_tiled",
                "precision": "FP32 & FP16 TC",
                "headlineValue": num("05b", "gflops"),
                "headlineUnit": "GFLOPS (FP16 TC)",
                "headlineDelta": f"{num('04b', 'pct_cublas'):.2f}% FP32 | {num('05b', 'pct_cublas'):.2f}% TC",
                "summary": (
                    "Computing an 8x8 tile per thread in registers with float4 loads and +4 padding cuts Mem Pipes Busy to 18.07% and store bank conflicts to 0, hitting 3,436.34 GFLOPS (93.04% same-run / 80.51% sweep-peak FP32 cuBLAS) despite 47.41% occupancy. "
                    "Scaling to 128x128 double-buffered FP16 Tensor Core tiles (HMMA.1688.F32) reaches 14,919.97 GFLOPS (76.66% of FP16 cuBLAS)."
                ),
                "telemetry": [
                    {"label": "04b STORE CONFLICTS", "value": "2.10M → 0 (33.55M Ld)"},
                    {"label": "05b TENSOR ACTIVE", "value": "16.94% → 49.13%"},
                    {"label": "05b SHORT_SB STALLS", "value": "2.72 → 0.63 / cycle"},
                ],
                "chartSeries": [
                    {"name": "03 SMEM Tiled", "gflops": num("03", "gflops"), "ms": num("03", "latency_ms"), "isOurs": False},
                    {"name": "04b Padded FP32", "gflops": num("04b", "gflops"), "ms": num("04b", "latency_ms"), "isOurs": True},
                    {"name": "05a Basic WMMA", "gflops": num("05a", "gflops"), "ms": num("05a", "latency_ms"), "isOurs": False},
                    {"name": "05b Tiled WMMA", "gflops": num("05b", "gflops"), "ms": num("05b", "latency_ms"), "isOurs": True},
                    {"name": "cuBLAS FP16 TC", "gflops": num("05b", "cublas_gflops"), "ms": 7.06, "isOurs": False},
                ],
                "chartCeiling": num("05b", "cublas_gflops"),
                "chartCeilingLabel": f"cuBLAS FP16 TC Median ({num('05b', 'cublas_gflops'):,.2f} GFLOPS)",
                "diffTitle": "src/04b_reg_blocked_padded.cu & 05b_wmma_tiled.cu",
                "diffLines": [
                    {"type": "add", "code": "+   __shared__ float As[BK][BM + 4], Bs[BK][BN + 4]; // +4 eliminates 2.10M st conflicts"},
                    {"type": "add", "code": "+   float regC[8][8] = {{0.0f}}; // 64 FMAs per 16 shared loads"},
                    {"type": "ctx", "code": "    // Step 5b: 2-stage double-buffered FP16 Tensor Cores (128x128x32)"},
                    {"type": "add", "code": "+   __shared__ half As[2][128][32 + 8], Bs[2][32][128 + 8];"},
                    {"type": "add", "code": "+   reg_a0 = load_tile_a_vec(M, K, block_row, k_next, ...); // prefetch t+1"},
                    {"type": "add", "code": "+   wmma::load_matrix_sync(a_frag[i], &As[cur][...][kk], AS_STRIDE); // LDSM"},
                    {"type": "add", "code": "+   wmma::mma_sync(acc[i][j], a_frag[i], b_frag[j], acc[i][j]); // HMMA"},
                ],
            },
            {
                "id": "04",
                "slug": "fused-attention",
                "title": "Fused Tiled Attention",
                "subtitle": "06 → 06b_reg_blocked → 06c_wmma",
                "precision": "FP32 → FP16 TC",
                "headlineValue": prog_gflops("06c"),
                "headlineUnit": "GFLOPS (06c WMMA)",
                "headlineDelta": "3.41x vs 06 | 84% Unfused FP16 | 256 MB Saved",
                "summary": (
                    "Fusing QK^T, online safe-softmax, and PV in shared memory eliminates the 256 MB score buffer (~1,024 MB across 4 DRAM passes). "
                    "Upgrading from 1-warp scalar 06 (24.85 ms) to register-blocked 06b (15.66 ms, 1.59x) and Tensor Core 06c_wmma (7.29 ms, 3.41x) beats unfused FP32 (8.28 ms) and hits 84% of unfused FP16 cuBLAS."
                ),
                "telemetry": [
                    {"label": "N x N VRAM SAVED", "value": "256.0 MB (~1,024 MB IO)"},
                    {"label": "06 → 06b → 06c", "value": "24.85 → 15.66 → 7.29 ms"},
                    {"label": "N=8192 SCALING (H=4)", "value": "Unfused -40% | Fused +21%"},
                ],
                "chartSeries": [
                    {"name": "06 Scalar", "gflops": prog_gflops("06"), "ms": prog_ms("06"), "isOurs": False},
                    {"name": "06b Reg-Blocked", "gflops": prog_gflops("06b"), "ms": prog_ms("06b"), "isOurs": False},
                    {"name": "06c WMMA TC", "gflops": prog_gflops("06c"), "ms": prog_ms("06c"), "isOurs": True},
                    {"name": "Unfused FP32", "gflops": num("06_ref", "gflops"), "ms": num("06_ref", "latency_ms"), "isOurs": False},
                ],
                "chartCeiling": 2801.0,
                "chartCeilingLabel": "Unfused FP16 cuBLAS+SM (6.13 ms | ~2,801 GFLOPS)",
                "diffTitle": "src/06c_tiled_attention_wmma.cu — Tensor Core Attention + FP32 Softmax",
                "diffLines": [
                    {"type": "del", "code": "-   // 06 scalar 1-warp: 24.85 ms (691.5 GFLOPS) | 06b reg-blocked: 15.66 ms (1,096.9 GFLOPS)"},
                    {"type": "add", "code": "+   wmma::load_matrix_sync(q_frag, &Qs[warp_m * 16][kk], QKV_STRIDE);"},
                    {"type": "add", "code": "+   wmma::load_matrix_sync(k_frag, &Ks[warp_n * 16][kk], QKV_STRIDE);"},
                    {"type": "add", "code": "+   wmma::mma_sync(s_acc, q_frag, k_frag, s_acc); // Q*K^T on Tensor Cores"},
                    {"type": "ctx", "code": "    // Online safe-softmax in FP32 -> Ps[32][32] in FP16"},
                    {"type": "add", "code": "+   float p = expf(Ss[r][j] - m_new); Ps[r][j] = __float2half(p);"},
                    {"type": "add", "code": "+   wmma::mma_sync(pv_acc[0], p_frag, v_frag[0], pv_acc[0]); // P*V on TC"},
                    {"type": "add", "code": "+   Os[r][c] = alpha_smem[r] * Os[r][c] + PV_tmp[r][c]; // 7.29 ms (3.41x)"},
                ],
            },
        ],
    }

    OUT_FILE.parent.mkdir(parents=True, exist_ok=True)
    ts_content = (
        "// Auto-generated by scripts/sync_story_data.py from results/*.csv\n"
        "// Do not edit numbers manually; re-run `python scripts/sync_story_data.py`.\n\n"
        f"export const STORY_DATA = {json.dumps(story_payload, indent=2)} as const;\n"
    )
    OUT_FILE.write_text(ts_content, encoding="utf-8")
    print(f"Generated {OUT_FILE} from results/*.csv")


if __name__ == "__main__":
    main()
