# Development, Benchmarking & Profiling Workflow

Quick-reference checklist for running `cuda-gemm-attention` across your three environments: **Local Laptop**, **Kaggle (T4 x2)**, and **Google Colab (T4 + `ncu`)**.

---

## 1. Where Each Task Runs

| Environment | Hardware | Use For |
| :--- | :--- | :--- |
| **Local Laptop** (Windows 11 + Intel Iris Xe) | No NVIDIA GPU | Edit code, commit & push to GitHub, run `python scripts/plot_roofline.py` locally. *(Do not install CUDA Toolkit on Windows—`.cu` files cannot run on Intel Iris Xe.)* |
| **Kaggle** (~30 hrs/week free) | `GPU T4 x2` (`sm_75`) | Daily compiling, correctness verification, and speed benchmarks (`ms`, `GFLOPS`, `% of cuBLAS`). |
| **Google Colab** (free T4) | `T4 GPU` (`sm_75`) | End-of-week `ncu` hardware profiling (Kaggle blocks `ncu`). Disconnect right after copying output. |

---

## 2. Local Laptop Loop

```powershell
git add .
git commit -m "week X: <short description>"
git push
```

After updating `results/benchmarks.csv` with verified runs:
```powershell
python scripts/plot_roofline.py
```

---

## 3. Kaggle Setup & Daily Run (`GPU T4 x2`)

1. One-time: **kaggle.com → Profile → Settings → Verify Phone Number**.
2. **Create → New Notebook** → Right sidebar **Session options**:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `ON`
3. Run these cells:

```python
# Cell 1: Confirm T4 GPU and nvcc compiler
!nvidia-smi
!nvcc --version
```

```python
# Cell 2: First-time clone, compile, and run Week 1
!git clone https://github.com/Saksham842/cuda-gemm-attention.git
%cd cuda-gemm-attention
!make 01_naive
!./build/01_naive 4096
```

```python
# Cell 3: Subsequent runs after pushing changes from laptop
!git pull
!make 01_naive
!./build/01_naive 4096
```

> **Habit:** Always click **Stop Session** (top-right power icon) when done so your ~30 weekly GPU hours do not drain while idle.

---

## 4. Google Colab Profiling (`ncu`)

Use Colab for ~5 minutes at the end of each week to capture hardware counters (`SpeedOfLight` & `MemoryWorkloadAnalysis`).

1. **colab.research.google.com → New Notebook**
2. **Runtime → Change runtime type → `T4 GPU` → Save**
3. Run Cell 1:

```python
!git clone https://github.com/Saksham842/cuda-gemm-attention.git
%cd cuda-gemm-attention
!make 01_naive
!ncu --version
```

4. Run Cell 2 (use `2048` instead of `4096` so `ncu` finishes in ~15 seconds):

```python
!ncu --kernel-name naive_sgemm_kernel --launch-skip 3 --launch-count 1 \
     --section SpeedOfLight --section MemoryWorkloadAnalysis \
     ./build/01_naive 2048
```

*(Optional)* Export `.ncu-rep` to inspect NVIDIA's built-in Roofline in Nsight Compute on Windows:
```python
!ncu -o baseline_profile --kernel-name naive_sgemm_kernel --launch-skip 3 --launch-count 1 \
     --section SpeedOfLight --section MemoryWorkloadAnalysis \
     ./build/01_naive 2048
```

> **Habit:** **Runtime → Disconnect and delete runtime** immediately after copying your numbers/screenshots.

---

## 5. Required Screenshots Checklist (`assets/`)

Save these 4 screenshots in `assets/` for `README.md`:

- [ ] `assets/01_baseline_benchmark.png` *(Kaggle)* — Cell 2 output showing `PASS` (`max_abs_diff < 1e-2`), cuBLAS vs. Naive SGEMM `ms`, `GFLOPS`, and `% of cuBLAS`.
- [ ] `assets/01_ncu_baseline.png` *(Colab)* — `ncu` terminal table showing `Memory Throughput (%)`, `Compute (SM) Throughput (%)`, and `Sectors/Req`.
- [ ] `assets/05_final_comparison.png` *(Kaggle, Weeks 3–4)* — Fastest GEMM (`04_reg_blocked` / `05_wmma_fp16`) and `06_tiled_attention` passing verification.
- [ ] `assets/roofline.png` *(Local)* — Generated via `python scripts/plot_roofline.py` after populating `results/benchmarks.csv`.
