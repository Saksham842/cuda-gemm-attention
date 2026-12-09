#!/usr/bin/env python3
"""
Plot achieved GFLOPS from results/benchmarks.csv against the NVIDIA Tesla T4
Roofline Model:
  - 320 GB/s GDDR6 DRAM bandwidth
  - ~8.1 TFLOPS FP32 theoretical peak (ridge point ~25.3 FLOPs/byte)
  - ~4.03 TFLOPS sustained FP32 cuBLAS ceiling (70W TDP power-limited)
  - ~22.0 TFLOPS FP16 Tensor Core cuBLAS ceiling
and save to assets/roofline.png.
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


def estimate_arithmetic_intensity(size_str: str, kernel_name: str) -> float:
    """
    Estimate arithmetic intensity (FLOPs / byte):
      - Square N x N FP32 GEMM: 2*N^3 / (3*N^2*4) = N / 6
      - Square N x N FP16->FP32 WMMA GEMM: 2*N^3 / (2*N^2*2 + N^2*4) = N / 4
      - Fused Tiled Attention (BH, N, d=64): 4*N^2*d / (4*N*d*4) = N / 4
    """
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
            kernel = (row.get("kernel") or "").strip()
            if not kernel or kernel.startswith("#"):
                continue
            try:
                latency_ms = float(row["latency_ms"])
                gflops = float(row["gflops"])
            except (KeyError, ValueError, TypeError):
                continue

            size_str = (row.get("size") or "").strip()
            ai = estimate_arithmetic_intensity(size_str, kernel)
            rows.append({
                "step": (row.get("step") or "").strip(),
                "kernel": kernel,
                "size": size_str,
                "latency_ms": latency_ms,
                "gflops": gflops,
                "pct_cublas": (row.get("pct_cublas") or "").strip(),
                "ai": ai,
            })
    return rows


def plot_roofline(rows, out_path: Path):
    fig, ax = plt.subplots(figsize=(10.5, 6.5), dpi=150)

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

    if rows:
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(rows), 1)))
        for idx, r in enumerate(rows):
            # Slight horizontal jitter if multiple 4096 FP32 GEMMs share identical AI
            x_val = r["ai"] * (1.0 + 0.03 * (idx - len(rows) / 2.0))
            ax.scatter(x_val, r["gflops"], s=100, color=colors[idx],
                       edgecolors="black", zorder=5)
            label = f"{r['kernel']} ({r['gflops']:.0f} GF/s)"
            offset_y = 8 if idx % 2 == 0 else -14
            ax.annotate(label, (x_val, r["gflops"]),
                        textcoords="offset points", xytext=(8, offset_y),
                        fontsize=8.5, fontweight="medium")
    else:
        ax.text(0.5, 0.25,
                "No measured rows in results/benchmarks.csv yet.",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=10, bbox=dict(boxstyle="round,pad=0.5", fc="#f8fafc", ec="#cbd5e1"))

    ax.set_title("NVIDIA Tesla T4 (sm_75) Roofline Model — cuda-gemm-attention",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)", fontsize=11)
    ax.set_ylabel("Achieved Performance (GFLOPS)", fontsize=11)
    ax.set_xlim(0.2, 1600)
    ax.set_ylim(10, 45000)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(loc="lower right", frameon=True, fontsize=8.5)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path)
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
