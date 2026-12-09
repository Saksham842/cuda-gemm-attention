#!/usr/bin/env python3
"""
Plot achieved GFLOPS from results/benchmarks.csv against the NVIDIA Tesla T4
Roofline Model (~8.1 TFLOPS FP32 peak, 320 GB/s memory bandwidth, ridge point
~25.3 FLOPs/byte) and save to assets/roofline.png.

Usage:
    python scripts/plot_roofline.py
    python scripts/plot_roofline.py --csv results/benchmarks.csv --out assets/roofline.png
"""

import argparse
import csv
from pathlib import Path
import re
import sys

import matplotlib.pyplot as plt
import numpy as np


# NVIDIA Tesla T4 (Turing sm_75) hardware ceilings
T4_BW_GBS = 320.0            # 320 GB/s GDDR6 memory bandwidth
T4_FP32_PEAK_GFLOPS = 8100.0 # ~8.1 TFLOPS FP32 peak
T4_RIDGE_POINT = T4_FP32_PEAK_GFLOPS / T4_BW_GBS  # ~25.3 FLOPs/byte


def estimate_arithmetic_intensity(size_str: str, kernel_name: str) -> float:
    """
    Estimate arithmetic intensity (FLOPs / byte) for square N x N GEMM:
      FLOPs = 2 * N^3
      FP32 bytes (read A, read B, write C) = 3 * N^2 * 4 = 12 * N^2
      => AI = N / 6
    For FP16 inputs + FP32 output (wmma):
      Bytes = 2 * N^2 * 2 + N^2 * 4 = 8 * N^2
      => AI = N / 4
    """
    nums = [int(x) for x in re.findall(r"\d+", size_str or "")]
    n = nums[0] if nums else 4096
    if "wmma" in kernel_name.lower() or "fp16" in kernel_name.lower():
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
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    ai_x = np.logspace(-1, 3.2, 500)
    mem_roof = T4_BW_GBS * ai_x
    fp32_roof = np.minimum(mem_roof, T4_FP32_PEAK_GFLOPS)

    ax.loglog(ai_x, fp32_roof, "-", color="#0f172a", linewidth=2.4,
              label=f"T4 FP32 Roofline ({T4_FP32_PEAK_GFLOPS/1000:.1f} TFLOPS, {T4_BW_GBS:.0f} GB/s)")

    # Mark the ridge point (~25.3 FLOPs/byte)
    ax.axvline(T4_RIDGE_POINT, color="#64748b", linestyle=":", linewidth=1.2,
               label=f"Ridge Point ({T4_RIDGE_POINT:.1f} FLOPs/byte)")
    ax.scatter([T4_RIDGE_POINT], [T4_FP32_PEAK_GFLOPS], color="#64748b", s=40, zorder=4)

    if rows:
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(rows), 1)))
        for idx, r in enumerate(rows):
            ax.scatter(r["ai"], r["gflops"], s=95, color=colors[idx],
                       edgecolors="black", zorder=5)
            label = f"{r['kernel']} ({r['gflops']:.1f} GFLOPS)"
            ax.annotate(label, (r["ai"], r["gflops"]),
                        textcoords="offset points", xytext=(8, 6),
                        fontsize=8.5, fontweight="medium")
    else:
        ax.text(0.5, 0.25,
                "No measured rows in results/benchmarks.csv yet.\n"
                "Run ./build/01_naive on a T4 GPU and log results to results/benchmarks.csv.",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=10, bbox=dict(boxstyle="round,pad=0.5", fc="#f8fafc", ec="#cbd5e1"))

    ax.set_title("NVIDIA Tesla T4 (sm_75) Roofline Model — cuda-gemm-attention",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Arithmetic Intensity (FLOPs / Byte)", fontsize=11)
    ax.set_ylabel("Achieved Performance (GFLOPS)", fontsize=11)
    ax.set_xlim(0.1, 1500)
    ax.set_ylim(1, 20000)
    ax.grid(True, which="both", linestyle="--", linewidth=0.5, alpha=0.5)
    ax.legend(loc="lower right", frameon=True)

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
