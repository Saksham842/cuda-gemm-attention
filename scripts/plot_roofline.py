#!/usr/bin/env python3
"""
Plot achieved GFLOPS from results/benchmarks.csv against the NVIDIA Tesla T4
Roofline Model (300 dpi) and save to assets/roofline.png:
  - 320 GB/s GDDR6 DRAM bandwidth
  - ~8.1 TFLOPS FP32 theoretical peak (ridge point ~25.3 FLOPs/byte)
  - ~4.03 TFLOPS sustained FP32 cuBLAS ceiling (70W TDP power-limited)
  - ~22.0 TFLOPS FP16 Tensor Core cuBLAS ceiling
"""

import argparse
import csv
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import numpy as np


T4_BW_GBS = 320.0               # 320 GB/s GDDR6
T4_FP32_THEORETICAL = 8100.0    # 8.1 TFLOPS spec-sheet FP32 peak
T4_FP32_SUSTAINED = 4030.04     # ~4.03 TFLOPS sustained cuBLAS FP32 on T4 (70W TDP)
T4_FP16_TC_CUBLAS = 21964.35    # ~22.0 TFLOPS sustained cuBLAS FP16 TC on T4
T4_RIDGE_POINT = T4_FP32_THEORETICAL / T4_BW_GBS  # ~25.3 FLOPs/byte


DISPLAY_LABELS = {
    "naive_sgemm": "Step 1: 01_naive_sgemm",
    "coalesced_sgemm": "Step 2: 02_coalesced_sgemm",
    "smem_tiled_sgemm": "Step 3: 03_smem_tiled_sgemm",
    "reg_blocked": "Step 4: 04_reg_blocked (87.6% cuBLAS)",
    "wmma_fp16": "Step 5a: 05_wmma_fp16",
    "wmma_tiled": "Step 5b: 05b_wmma_tiled",
    "fused_tiled_attention": "Step 6: 06_tiled_attention",
}


def estimate_arithmetic_intensity(size_str: str, kernel_name: str) -> float:
    nums = [int(x) for x in re.findall(r"\d+", size_str or "")]
    n = nums[0] if nums else 4096
    k_low = kernel_name.lower()
    if "wmma" in k_low or "fp16" in k_low or "attention" in k_low:
        return n / 4.0
    return n / 6.0


def load_benchmarks(csv_path: Path):
    rows = []
    if not csv_path.exists():
        print(f"Error: {csv_path} not found.", file=sys.stderr)
        return rows

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            step = (row.get("step") or "").strip()
            kernel = (row.get("kernel") or "").strip()
            if not kernel or kernel.startswith("#") or step.endswith("_ref"):
                continue
            try:
                latency_ms = float(row["latency_ms"])
                gflops = float(row["gflops"])
            except (KeyError, ValueError, TypeError):
                continue

            size_str = (row.get("size") or "").strip()
            ai = estimate_arithmetic_intensity(size_str, kernel)
            rows.append({
                "step": step,
                "kernel": DISPLAY_LABELS.get(kernel, kernel),
                "size": size_str,
                "latency_ms": latency_ms,
                "gflops": gflops,
                "ai": ai,
            })
    return rows


def plot_roofline(rows, out_path: Path):
    fig, ax = plt.subplots(figsize=(11, 6.5), dpi=300)

    ai_x = np.logspace(-1, 3.2, 600)
    mem_roof = T4_BW_GBS * ai_x

    fp16_roof = np.minimum(mem_roof, T4_FP16_TC_CUBLAS)
    fp32_theo_roof = np.minimum(mem_roof, T4_FP32_THEORETICAL)
    fp32_sust_roof = np.minimum(mem_roof, T4_FP32_SUSTAINED)

    ax.loglog(ai_x, fp16_roof, "--", color="#2563eb", linewidth=2.0,
              label="T4 FP16 Tensor Core cuBLAS (~22.0 TFLOPS)")
    ax.loglog(ai_x, fp32_theo_roof, "-", color="#0f172a", linewidth=2.2,
              label="T4 FP32 Theoretical Peak (8.1 TFLOPS, 320 GB/s)")
    ax.loglog(ai_x, fp32_sust_roof, "-.", color="#dc2626", linewidth=1.8,
              label="T4 FP32 Sustained cuBLAS (~4.03 TFLOPS, 70W TDP)")

    ax.axvline(T4_RIDGE_POINT, color="#64748b", linestyle=":", linewidth=1.2,
               label=f"FP32 Ridge Point (~{T4_RIDGE_POINT:.1f} FLOPs/byte)")

    # Custom label offsets so every point is crisp and non-overlapping
    offsets = [
        (10, -4),   # 01_naive_sgemm
        (10, -4),   # 02_coalesced_sgemm
        (10, -4),   # 03_smem_tiled_sgemm
        (-155, -14),# 04_reg_blocked
        (-110, 10), # 05_wmma_fp16
        (-130, -14),# 06_tiled_attention
    ]

    if rows:
        colors = plt.cm.tab10(np.linspace(0, 0.7, max(len(rows), 1)))
        for idx, r in enumerate(rows):
            ax.scatter(r["ai"], r["gflops"], s=110, color=colors[idx],
                       edgecolors="black", linewidth=0.9, zorder=5)
            ox, oy = offsets[idx] if idx < len(offsets) else (8, 6)
            label = f"{r['kernel']}\n({r['gflops']:.2f} GFLOPS)"
            ax.annotate(label, (r["ai"], r["gflops"]),
                        textcoords="offset points", xytext=(ox, oy),
                        fontsize=8.2, fontweight="medium",
                        arrowprops=dict(arrowstyle="-", color="#94a3b8", lw=0.7))

    ax.set_title("NVIDIA Tesla T4 (sm_75) Roofline Model — cuda-gemm-attention",
                 fontsize=13.5, fontweight="bold", pad=12)
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)", fontsize=11)
    ax.set_ylabel("Achieved Performance (GFLOPS)", fontsize=11)
    ax.set_xlim(0.2, 1800)
    ax.set_ylim(15, 45000)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, dpi=300)
    print(f"Saved roofline plot to {out_path}")


def main():
    parser = argparse.ArgumentParser(description="Plot T4 Roofline from benchmarks.csv")
    parser.add_argument("--csv", type=Path, default=Path("results/benchmarks.csv"))
    parser.add_argument("--out", type=Path, default=Path("assets/roofline.png"))
    args = parser.parse_args()

    rows = load_benchmarks(args.csv)
    plot_roofline(rows, args.out)


if __name__ == "__main__":
    main()
