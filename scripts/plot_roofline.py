#!/usr/bin/env python3
"""
Draw a Roofline Model plot for NVIDIA Tesla T4 (sm_75) from results/benchmarks.csv
and save it to assets/roofline.png.

Usage:
    python scripts/plot_roofline.py
    python scripts/plot_roofline.py --csv results/benchmarks.csv --out assets/roofline.png
"""

import argparse
import csv
from pathlib import Path
import sys

import matplotlib.pyplot as plt
import numpy as np


# NVIDIA Tesla T4 (Turing sm_75) hardware ceilings
T4_BW_GBS = 320.0          # 320 GB/s GDDR6
T4_FP32_GFLOPS = 8100.0    # 8.1 TFLOPS FP32
T4_FP16_TC_GFLOPS = 65000.0  # 65.0 TFLOPS FP16 Tensor Core


def load_benchmarks(csv_path: Path):
    rows = []
    if not csv_path.exists():
        print(f"Error: {csv_path} not found.", file=sys.stderr)
        return rows

    with csv_path.open("r", newline="", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            if not row.get("kernel") or row["kernel"].startswith("#"):
                continue
            try:
                ms = float(row["ms"])
                gflops = float(row["gflops"])
                ai = float(row["arithmetic_intensity"])
            except (KeyError, ValueError, TypeError):
                continue
            rows.append({
                "kernel": row["kernel"],
                "precision": row.get("precision", "FP32"),
                "shape": row.get("shape", ""),
                "ms": ms,
                "gflops": gflops,
                "pct_cublas": row.get("pct_cublas", ""),
                "ai": ai,
            })
    return rows


def plot_roofline(rows, out_path: Path):
    fig, ax = plt.subplots(figsize=(10, 6), dpi=150)

    ai_x = np.logspace(-1, 3.2, 500)
    mem_roof = T4_BW_GBS * ai_x

    fp32_roof = np.minimum(mem_roof, T4_FP32_GFLOPS)
    fp16_roof = np.minimum(mem_roof, T4_FP16_TC_GFLOPS)

    ax.loglog(ai_x, fp16_roof, "--", color="#2563eb", linewidth=2.0,
              label=f"T4 FP16 Tensor Core Peak ({T4_FP16_TC_GFLOPS/1000:.1f} TFLOPS)")
    ax.loglog(ai_x, fp32_roof, "-", color="#0f172a", linewidth=2.2,
              label=f"T4 FP32 Peak ({T4_FP32_GFLOPS/1000:.1f} TFLOPS) & {T4_BW_GBS:.0f} GB/s")

    # Ridge points
    ridge_fp32 = T4_FP32_GFLOPS / T4_BW_GBS
    ridge_fp16 = T4_FP16_TC_GFLOPS / T4_BW_GBS
    ax.axvline(ridge_fp32, color="#94a3b8", linestyle=":", linewidth=1.0)
    ax.axvline(ridge_fp16, color="#93c5fd", linestyle=":", linewidth=1.0)

    if rows:
        colors = plt.cm.tab10(np.linspace(0, 1, max(len(rows), 1)))
        for idx, r in enumerate(rows):
            ax.scatter(r["ai"], r["gflops"], s=90, color=colors[idx],
                       edgecolors="black", zorder=5)
            label = f"{r['kernel']} ({r['gflops']:.0f} GF/s)"
            ax.annotate(label, (r["ai"], r["gflops"]),
                        textcoords="offset points", xytext=(8, 6),
                        fontsize=8.5, fontweight="medium")
    else:
        ax.text(0.5, 0.25,
                "No measured rows in results/benchmarks.csv yet.\n"
                "Run `make run_all` on a GPU and populate results/benchmarks.csv.",
                transform=ax.transAxes, ha="center", va="center",
                fontsize=10, bbox=dict(boxstyle="round,pad=0.5", fc="#f8fafc", ec="#cbd5e1"))

    ax.set_title("NVIDIA Tesla T4 Roofline Model — CUDA GEMM & Tiled Attention",
                 fontsize=13, fontweight="bold", pad=12)
    ax.set_xlabel("Arithmetic Intensity (FLOP / Byte)", fontsize=11)
    ax.set_ylabel("Performance (GFLOPS)", fontsize=11)
    ax.set_xlim(0.1, 1500)
    ax.set_ylim(10, 120000)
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
