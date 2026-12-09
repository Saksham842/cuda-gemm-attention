import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("assets", exist_ok=True)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0


def plot_gemm_progression():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(17.2, 6.7), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    kernels = [
        "01 Naive\n(FP32)",
        "02 Coalesced\n(FP32)",
        "03 SMEM Tiled\n(FP32)",
        "04 Reg Blocked\n(FP32)",
        "04b Padded\n(FP32)",
        "05a Basic WMMA\n(FP16 TC)",
        "05b Tiled WMMA\n(FP16 TC)",
    ]
    gflops = [61.91, 569.49, 870.84, 3410.10, 3436.34, 5464.55, 14919.97]
    latencies = [2220.066, 241.337, 157.823, 40.304, 39.996, 25.151, 9.212]
    pct_cublas = ["1.47%", "15.07%", "23.50%", "92.08%", "93.04%", "24.02% TC", "76.66% TC"]
    speedups = ["1.0x FP32", "9.2x FP32", "14.1x FP32", "55.1x FP32", "55.5x FP32", "1.0x TC", "2.73x TC"]
    colors = ["#94A3B8", "#60A5FA", "#3B82F6", "#1D4ED8", "#1E40AF", "#5EEAD4", "#0D9488"]
    x = np.arange(len(kernels))

    fp32_cublas_med = 3706.01
    fp32_cublas_peak = 4268.29
    fp32_cublas_lat = 37.09
    fp16_cublas_med = 19463.13
    fp16_cublas_lat = 7.06

    bars1 = ax1.bar(x, gflops, width=0.56, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax1.axhline(fp32_cublas_med, color="#DC2626", linestyle="--", linewidth=1.4, zorder=4)
    ax1.text(
        -0.38, fp32_cublas_med + 260, f"cuBLAS FP32 Median: {fp32_cublas_med:,.2f} GFLOPS (Peak: {fp32_cublas_peak:,.2f})",
        color="#DC2626", fontsize=8.4, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FECACA", lw=0.8), zorder=6,
    )

    ax1.axhline(fp16_cublas_med, color="#0F766E", linestyle=":", linewidth=1.5, zorder=4)
    ax1.text(
        -0.38, fp16_cublas_med + 420, f"cuBLAS FP16 Tensor Core Median: {fp16_cublas_med:,.2f} GFLOPS",
        color="#0F766E", fontsize=8.4, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#99F6E4", lw=0.8), zorder=6,
    )

    ax1.set_title("Compute Throughput (GFLOPS, Median of 20) — Higher is Better", fontsize=12.2, fontweight="bold", color="#0F172A", pad=14)
    ax1.set_ylabel("Throughput (GFLOPS)", fontsize=11, fontweight="bold", color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(kernels, fontsize=8.3, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 22400)
    ax1.grid(axis="y", linestyle=":", alpha=0.6, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for idx, (bar, gf, pct) in enumerate(zip(bars1, gflops, pct_cublas)):
        h = bar.get_height()
        if idx in (3, 4):
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h - 240,
                f"{gf:,.1f}\n({pct})", ha="center", va="top",
                fontsize=7.8, fontweight="bold", color="#FFFFFF", zorder=5,
            )
        else:
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 320,
                f"{gf:,.1f}\n({pct})", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#0F172A", zorder=5,
            )

    bars2 = ax2.bar(x, latencies, width=0.56, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax2.set_yscale("log")

    ax2.axhline(fp32_cublas_lat, color="#DC2626", linestyle="--", linewidth=1.4, zorder=4)
    ax2.text(
        1.0, fp32_cublas_lat, f"cuBLAS FP32: {fp32_cublas_lat:.1f} ms",
        color="#DC2626", fontsize=8.4, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#DC2626", lw=0.9), zorder=6,
    )

    ax2.axhline(fp16_cublas_lat, color="#0F766E", linestyle=":", linewidth=1.5, zorder=4)
    ax2.text(
        1.0, fp16_cublas_lat, f"cuBLAS FP16 TC: {fp16_cublas_lat:.1f} ms",
        color="#0F766E", fontsize=8.4, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#0F766E", lw=0.9), zorder=6,
    )

    ax2.set_title("Kernel Latency (ms, Log Scale, Median of 20) — Lower is Better", fontsize=12.2, fontweight="bold", color="#0F172A", pad=14)
    ax2.set_ylabel("Execution Time (ms)", fontsize=11, fontweight="bold", color="#334155")
    ax2.set_xticks(x)
    ax2.set_xticklabels(kernels, fontsize=8.3, fontweight="bold", color="#1E293B")
    ax2.set_ylim(4.0, 6200)
    ax2.grid(axis="y", which="major", linestyle=":", alpha=0.6, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for idx, (bar, lat, sp) in enumerate(zip(bars2, latencies, speedups)):
        h = bar.get_height()
        if idx in (5, 6):
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h * 0.85,
                f"{lat:,.1f} ms\n[{sp}]", ha="center", va="top",
                fontsize=7.8, fontweight="bold", color="#0F172A" if idx == 5 else "#FFFFFF", zorder=5,
            )
        else:
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h * 1.18,
                f"{lat:,.1f} ms\n[{sp}]", ha="center", va="bottom",
                fontsize=7.8, fontweight="bold", color="#0F172A", zorder=5,
            )

    fig.suptitle(
        "CUDA Matrix Multiplication Optimization Progression — Unified 20-Run Median Tesla T4 Sweep (4096 × 4096 × 4096)",
        fontsize=13.8, fontweight="bold", color="#0F172A", y=0.975,
    )
    fig.text(
        0.5, 0.012,
        "Hardware: Tesla T4 (sm_75, 40 SMs, 1590 MHz SM / 5001 MHz Mem, 320 GB/s GDDR6) | Verified vs cuBLAS + CPU FP64 (max_abs_diff = 0.000e+00)",
        ha="center", fontsize=9.0, color="#64748B",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    plt.savefig("assets/gemm_progression.png", dpi=300)
    plt.close()


def plot_roofline():
    fig, ax = plt.subplots(figsize=(12.4, 7.3), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    ai = np.logspace(0, 3.8, 600)
    bw = 320.0
    fp32_peak = 8100.0
    fp32_cublas_med = 3706.01
    fp32_cublas_peak = 4268.29
    fp16_tc_peak = 65000.0
    fp16_tc_cublas = 19463.13

    ax.loglog(ai, np.minimum(bw * ai, fp16_tc_peak), color="#99F6E4", linestyle=":", linewidth=1.6, label="FP16/FP32 TC Datasheet Peak (65.00 TFLOPS)")
    ax.loglog(ai, np.minimum(bw * ai, fp16_tc_cublas), color="#0D9488", linestyle="--", linewidth=1.9, label="FP16 TC Sustained (cuBLAS Median: 19.46 TFLOPS)")
    ax.loglog(ai, np.minimum(bw * ai, fp32_peak), color="#94A3B8", linestyle=":", linewidth=1.6, label="FP32 Theoretical Peak (8.10 TFLOPS)")
    ax.loglog(ai, np.minimum(bw * ai, fp32_cublas_peak), color="#FCA5A5", linestyle="--", linewidth=1.3, label="FP32 Sweep-Peak Observed (cuBLAS: 4.27 TFLOPS)")
    ax.loglog(ai, np.minimum(bw * ai, fp32_cublas_med), color="#1E293B", linestyle="-", linewidth=2.4, label="FP32 Sustained Roofline (cuBLAS Median: 3.71 TFLOPS | 320 GB/s)")

    ax.axvline(25.3, color="#CBD5E1", linestyle="-.", linewidth=1.2, zorder=1)
    ax.text(5.8, 42, "Memory-Bandwidth\nBound Region\n(320 GB/s)", fontsize=9.5, color="#64748B", ha="center", fontweight="bold")
    ax.text(85.0, 42, "Compute-Bound Region\n(T4 SM / Tensor Core Limited)", fontsize=9.5, color="#64748B", ha="center", fontweight="bold")

    points = [
        (682.7, 61.91, "01 Naive SGEMM\n(61.9 GFLOPS | 1.5%)", "#64748B", (-148, -4)),
        (682.7, 569.49, "02 Coalesced SGEMM\n(569.5 GFLOPS | 15.1%)", "#3B82F6", (18, -16)),
        (682.7, 870.84, "03 SMEM Tiled SGEMM\n(870.8 GFLOPS | 23.5%)", "#2563EB", (18, 12)),
        (682.7, 3410.10, "04 Reg-Blocked SGEMM\n(3,410.1 GFLOPS | 92.1% cuBLAS)", "#1D4ED8", (-215, -24)),
        (682.7, 3436.34, "04b Padded Reg-Blocked\n(3,436.3 GFLOPS | 93.0% cuBLAS)", "#1E40AF", (18, 10)),
        (1365.3, 5464.55, "05a Basic WMMA FP16\n(5,464.6 GFLOPS | 24.0% TC)", "#5EEAD4", (-195, -6)),
        (1365.3, 14919.97, "05b Double-Buffered WMMA\n(14,920.0 GFLOPS | 76.7% TC)", "#0D9488", (-220, 12)),
        (512.0, 692.47, "06 Fused Tiled Attention\n(692.5 GFLOPS | 256 MB Saved)", "#D97706", (-188, -12)),
        (15.5, 1803.98, "Unfused Attention (cuBLAS)\n(1,804.0 GFLOPS | ~1,024 MB Traffic)", "#DC2626", (-110, -42)),
    ]

    for px, py, label, col, offset in points:
        ax.scatter([px], [py], s=100, color=col, edgecolors="#0F172A", linewidth=1.1, zorder=5)
        ax.annotate(
            label, xy=(px, py), xytext=offset, textcoords="offset points",
            fontsize=8.2, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.30", fc="#F8FAFC", ec=col, lw=1.1, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.2, shrinkA=0, shrinkB=5),
            zorder=6,
        )

    ax.plot([682.7] * 5, [61.91, 569.49, 870.84, 3410.10, 3436.34], color="#2563EB", linestyle="-", linewidth=1.8, alpha=0.5, zorder=4)
    ax.plot([1365.3, 1365.3], [5464.55, 14919.97], color="#0D9488", linestyle="-", linewidth=1.8, alpha=0.6, zorder=4)

    ax.set_title("Empirical Roofline Model — Unified 20-Run Median Tesla T4 Sweep (sm_75)", fontsize=13.8, fontweight="bold", color="#0F172A", pad=14)
    ax.set_xlabel("Ideal Arithmetic Intensity (FLOPs / Byte)", fontsize=11, fontweight="bold", color="#334155")
    ax.set_ylabel("Achieved Performance (GFLOPS)", fontsize=11, fontweight="bold", color="#334155")
    ax.set_xlim(1.5, 5800)
    ax.set_ylim(25, 95000)
    ax.grid(True, which="both", linestyle=":", alpha=0.5, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.5)

    plt.tight_layout()
    plt.savefig("assets/roofline.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    plot_gemm_progression()
    plot_roofline()
    print("Generated assets/gemm_progression.png and assets/roofline.png")
