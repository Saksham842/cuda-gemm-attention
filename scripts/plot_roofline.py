import os
import numpy as np
import matplotlib.pyplot as plt

os.makedirs("assets", exist_ok=True)
plt.rcParams["font.sans-serif"] = "DejaVu Sans"
plt.rcParams["axes.edgecolor"] = "#CBD5E1"
plt.rcParams["axes.linewidth"] = 1.0


def plot_gemm_progression():
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(16.5, 6.6), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    kernels = [
        "01 Naive\n(FP32)",
        "02 Coalesced\n(FP32)",
        "03 SMEM Tiled\n(FP32)",
        "04 Reg Blocked\n(FP32)",
        "05a Basic WMMA\n(FP16 TC)",
        "05b Tiled WMMA\n(FP16 TC)",
    ]
    gflops = [61.92, 525.12, 802.16, 3148.87, 5104.06, 14102.94]
    latencies = [2219.628, 261.728, 171.336, 43.647, 26.927, 9.745]
    pct_cublas = ["1.49%", "14.31%", "22.31%", "89.38%", "27.78% TC", "75.96% TC"]
    speedups = ["1.0x FP32", "8.5x FP32", "13.0x FP32", "50.9x FP32", "1.0x TC", "2.76x TC"]
    colors = ["#94A3B8", "#60A5FA", "#3B82F6", "#1D4ED8", "#5EEAD4", "#0D9488"]
    x = np.arange(len(kernels))

    fp32_cublas_med = 3632.29
    fp32_cublas_lat = 37.84
    fp16_cublas_med = 18567.25
    fp16_cublas_lat = 7.40

    bars1 = ax1.bar(x, gflops, width=0.56, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax1.axhline(fp32_cublas_med, color="#DC2626", linestyle="--", linewidth=1.4, zorder=4)
    ax1.text(
        -0.35, fp32_cublas_med + 350, f"cuBLAS FP32 Median: {fp32_cublas_med:,.2f} GFLOPS",
        color="#DC2626", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FEF2F2", ec="#FECACA", lw=0.8), zorder=6,
    )

    ax1.axhline(fp16_cublas_med, color="#0F766E", linestyle=":", linewidth=1.5, zorder=4)
    ax1.text(
        -0.35, fp16_cublas_med + 450, f"cuBLAS FP16 Tensor Core Reference: {fp16_cublas_med:,.2f} GFLOPS",
        color="#0F766E", fontsize=8.8, fontweight="bold",
        bbox=dict(boxstyle="round,pad=0.22", fc="#F0FDFA", ec="#99F6E4", lw=0.8), zorder=6,
    )

    ax1.set_title("Compute Throughput (GFLOPS) — Higher is Better", fontsize=12.5, fontweight="bold", color="#0F172A", pad=14)
    ax1.set_ylabel("Throughput (GFLOPS)", fontsize=11, fontweight="bold", color="#334155")
    ax1.set_xticks(x)
    ax1.set_xticklabels(kernels, fontsize=8.8, fontweight="bold", color="#1E293B")
    ax1.set_ylim(0, 21800)
    ax1.grid(axis="y", linestyle=":", alpha=0.6, color="#CBD5E1", zorder=0)
    ax1.spines["top"].set_visible(False)
    ax1.spines["right"].set_visible(False)

    for idx, (bar, gf, pct) in enumerate(zip(bars1, gflops, pct_cublas)):
        h = bar.get_height()
        if idx == 3:
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h - 250,
                f"{gf:,.1f}\n({pct})", ha="center", va="top",
                fontsize=8.2, fontweight="bold", color="#FFFFFF", zorder=5,
            )
        else:
            ax1.text(
                bar.get_x() + bar.get_width() / 2, h + 320,
                f"{gf:,.1f}\n({pct})", ha="center", va="bottom",
                fontsize=8.2, fontweight="bold", color="#0F172A", zorder=5,
            )

    bars2 = ax2.bar(x, latencies, width=0.56, color=colors, edgecolor="#1E293B", linewidth=0.8, zorder=3)
    ax2.set_yscale("log")

    ax2.axhline(fp32_cublas_lat, color="#DC2626", linestyle="--", linewidth=1.4, zorder=4)
    ax2.text(
        0.85, fp32_cublas_lat, f"cuBLAS FP32: {fp32_cublas_lat:.1f} ms",
        color="#DC2626", fontsize=8.6, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#DC2626", lw=0.9), zorder=6,
    )

    ax2.axhline(fp16_cublas_lat, color="#0F766E", linestyle=":", linewidth=1.5, zorder=4)
    ax2.text(
        0.85, fp16_cublas_lat, f"cuBLAS FP16 TC: {fp16_cublas_lat:.1f} ms",
        color="#0F766E", fontsize=8.6, fontweight="bold", va="center",
        bbox=dict(boxstyle="round,pad=0.22", fc="#FFFFFF", ec="#0F766E", lw=0.9), zorder=6,
    )

    ax2.set_title("Kernel Latency (ms, Log Scale) — Lower is Better", fontsize=12.5, fontweight="bold", color="#0F172A", pad=14)
    ax2.set_ylabel("Execution Time (ms)", fontsize=11, fontweight="bold", color="#334155")
    ax2.set_xticks(x)
    ax2.set_xticklabels(kernels, fontsize=8.8, fontweight="bold", color="#1E293B")
    ax2.set_ylim(4.0, 6200)
    ax2.grid(axis="y", which="major", linestyle=":", alpha=0.6, color="#CBD5E1", zorder=0)
    ax2.spines["top"].set_visible(False)
    ax2.spines["right"].set_visible(False)

    for idx, (bar, lat, sp) in enumerate(zip(bars2, latencies, speedups)):
        h = bar.get_height()
        if idx in (4, 5):
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h * 0.85,
                f"{lat:,.1f} ms\n[{sp}]", ha="center", va="top",
                fontsize=8.1, fontweight="bold", color="#0F172A" if idx == 4 else "#FFFFFF", zorder=5,
            )
        else:
            ax2.text(
                bar.get_x() + bar.get_width() / 2, h * 1.18,
                f"{lat:,.1f} ms\n[{sp}]", ha="center", va="bottom",
                fontsize=8.1, fontweight="bold", color="#0F172A", zorder=5,
            )

    fig.suptitle(
        "CUDA Matrix Multiplication Optimization Progression — Unified Tesla T4 Sweep (4096 × 4096 × 4096)",
        fontsize=14.0, fontweight="bold", color="#0F172A", y=0.975,
    )
    fig.text(
        0.5, 0.012,
        "Hardware: Tesla T4 (sm_75, 40 SMs, 1590 MHz SM / 5001 MHz Mem, 320 GB/s GDDR6) | Verified vs cuBLAS (max_abs_diff = 0.000e+00)",
        ha="center", fontsize=9.2, color="#64748B",
    )

    plt.tight_layout(rect=[0, 0.04, 1, 0.93])
    plt.savefig("assets/gemm_progression.png", dpi=300)
    plt.close()


def plot_roofline():
    fig, ax = plt.subplots(figsize=(12.2, 7.2), dpi=300)
    fig.patch.set_facecolor("#FFFFFF")

    ai = np.logspace(0, 3.8, 600)
    bw = 320.0
    fp32_peak = 8100.0
    fp32_cublas = 3632.29
    fp16_tc_peak = 32500.0
    fp16_tc_cublas = 18567.25

    ax.loglog(ai, np.minimum(bw * ai, fp16_tc_peak), color="#99F6E4", linestyle=":", linewidth=1.6, label="FP16 TC Peak (FP32 Accumulate: 32.50 TFLOPS)")
    ax.loglog(ai, np.minimum(bw * ai, fp16_tc_cublas), color="#0D9488", linestyle="--", linewidth=1.9, label="FP16 TC Sustained (cuBLAS: 18.57 TFLOPS)")
    ax.loglog(ai, np.minimum(bw * ai, fp32_peak), color="#94A3B8", linestyle=":", linewidth=1.6, label="FP32 Theoretical Peak (8.10 TFLOPS)")
    ax.loglog(ai, np.minimum(bw * ai, fp32_cublas), color="#1E293B", linestyle="-", linewidth=2.4, label="FP32 Sustained Roofline (cuBLAS Median: 3.63 TFLOPS | 320 GB/s)")

    ax.axvline(25.3, color="#CBD5E1", linestyle="-.", linewidth=1.2, zorder=1)
    ax.text(5.8, 42, "Memory-Bandwidth\nBound Region\n(320 GB/s)", fontsize=9.5, color="#64748B", ha="center", fontweight="bold")
    ax.text(85.0, 42, "Compute-Bound Region\n(T4 SM / Tensor Core Limited)", fontsize=9.5, color="#64748B", ha="center", fontweight="bold")

    points = [
        (682.7, 61.92, "01 Naive SGEMM\n(61.9 GFLOPS | 1.5%)", "#64748B", (-148, -4)),
        (682.7, 525.12, "02 Coalesced SGEMM\n(525.1 GFLOPS | 14.3%)", "#3B82F6", (18, -16)),
        (682.7, 802.16, "03 SMEM Tiled SGEMM\n(802.2 GFLOPS | 22.3%)", "#2563EB", (18, 12)),
        (682.7, 3148.87, "04 Register-Blocked SGEMM\n(3,148.9 GFLOPS | 89.4% cuBLAS)", "#1D4ED8", (-208, -14)),
        (1365.3, 5104.06, "05a Basic WMMA FP16\n(5,104.1 GFLOPS | 27.8% TC)", "#5EEAD4", (-195, -6)),
        (1365.3, 14102.94, "05b Multi-Warp Double-Buffered WMMA\n(14,102.9 GFLOPS | 76.0% TC)", "#0D9488", (-238, 10)),
        (512.0, 676.97, "06 Fused Tiled Attention\n(677.0 GFLOPS | 256 MB Saved)", "#D97706", (-188, -12)),
        (15.5, 1750.62, "Unfused Attention (cuBLAS)\n(1,750.6 GFLOPS | ~1,024 MB Traffic)", "#DC2626", (-110, -42)),
    ]

    for px, py, label, col, offset in points:
        ax.scatter([px], [py], s=100, color=col, edgecolors="#0F172A", linewidth=1.1, zorder=5)
        ax.annotate(
            label, xy=(px, py), xytext=offset, textcoords="offset points",
            fontsize=8.5, fontweight="bold", color="#0F172A",
            bbox=dict(boxstyle="round,pad=0.32", fc="#F8FAFC", ec=col, lw=1.15, alpha=0.96),
            arrowprops=dict(arrowstyle="->", color=col, lw=1.2, shrinkA=0, shrinkB=5),
            zorder=6,
        )

    ax.plot([682.7] * 4, [61.92, 525.12, 802.16, 3148.87], color="#2563EB", linestyle="-", linewidth=1.8, alpha=0.5, zorder=4)
    ax.plot([1365.3, 1365.3], [5104.06, 14102.94], color="#0D9488", linestyle="-", linewidth=1.8, alpha=0.6, zorder=4)

    ax.set_title("Empirical Roofline Model — Unified NVIDIA Tesla T4 Sweep (sm_75)", fontsize=14, fontweight="bold", color="#0F172A", pad=14)
    ax.set_xlabel("Ideal Arithmetic Intensity (FLOPs / Byte)", fontsize=11, fontweight="bold", color="#334155")
    ax.set_ylabel("Achieved Performance (GFLOPS)", fontsize=11, fontweight="bold", color="#334155")
    ax.set_xlim(1.5, 5800)
    ax.set_ylim(25, 55000)
    ax.grid(True, which="both", linestyle=":", alpha=0.5, color="#CBD5E1")
    ax.spines["top"].set_visible(False)
    ax.spines["right"].set_visible(False)
    ax.legend(loc="upper left", frameon=True, facecolor="#FFFFFF", edgecolor="#CBD5E1", fontsize=8.8)

    plt.tight_layout()
    plt.savefig("assets/roofline.png", dpi=300)
    plt.close()


if __name__ == "__main__":
    plot_gemm_progression()
    plot_roofline()
    print("Generated assets/gemm_progression.png and assets/roofline.png")
