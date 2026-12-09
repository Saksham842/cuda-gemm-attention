# Development, Benchmarking & Profiling Workflow

Quick-reference checklist for running `cuda-gemm-attention` across your three environments: **Local Laptop**, **Kaggle (T4 x2)**, and **Google Colab (T4 + `ncu`)**.

---

## 1. Where Each Task Runs

| Environment | Hardware | Use For |
| :--- | :--- | :--- |
| **Local Laptop** (Windows 11 + Intel Iris Xe) | No NVIDIA GPU | Edit code, commit & push to GitHub, run `python scripts/plot_roofline.py` locally. *(Do not install CUDA Toolkit on Windows—`.cu` files cannot run on Intel Iris Xe.)* |
| **Kaggle** (~30 hrs/week free) | `GPU T4 x2` (`sm_75`) | Compiling, correctness verification (`cuBLAS` + CPU FP64 samples), and median-of-20 speed benchmarks. |
| **Google Colab** (free T4) | `T4 GPU` (`sm_75`) | `ncu` hardware profiling (Kaggle blocks `ncu`) and `make sass` (`cuobjdump`). Disconnect right after copying output. |

---

## 2. Local Laptop Loop

```powershell
git add .
git commit -m "step X: <short description>"
git push
```

After updating `results/benchmarks.csv` with verified runs:
```powershell
python scripts/plot_roofline.py
```

---

## 3. Kaggle Setup & Run (`GPU T4 x2`)

1. One-time: **kaggle.com → Profile → Settings → Verify Phone Number**.
2. **Create → New Notebook** → Right sidebar **Session options**:
   - **Accelerator:** `GPU T4 x2`
   - **Internet:** `ON`
3. Run this single cell (handles both fresh sessions and existing clones):

```python
import os

if os.path.basename(os.getcwd()) != "cuda-gemm-attention":
    if not os.path.exists("cuda-gemm-attention"):
        !git clone https://github.com/Saksham842/cuda-gemm-attention.git
    os.chdir("cuda-gemm-attention")

!git pull
!make all
!./build/01_naive 4096
!./build/01_naive 2048 --corrupt
!./build/02_coalesced 4096
!./build/03_smem_tiled 4096
!./build/04_reg_blocked 4096
!./build/04b_reg_blocked_padded 4096
!./build/05_wmma_fp16 4096
!./build/05b_wmma_tiled 4096
!./build/06_tiled_attention 2048
!make test_edge
```

> **Habit:** Always click **Stop Session** (top-right power icon) when done so your ~30 weekly GPU hours do not drain while idle.

---

## 4. Google Colab Profiling (`ncu` & `cuobjdump`)

Use Colab for ~5 minutes to capture hardware counters (`SpeedOfLight`, `MemoryWorkloadAnalysis`) and SASS (`LDSM`/`HMMA`) instructions.

1. **colab.research.google.com → New Notebook**
2. **Runtime → Change runtime type → `T4 GPU` → Save**
3. Clone, build, and inspect SASS:

```python
!git clone https://github.com/Saksham842/cuda-gemm-attention.git
%cd cuda-gemm-attention
!make all
!make sass
!ncu --version
```

4. Profile kernels at `2048` (note `ncu` locks the T4 SM clock at `585 MHz`):

```python
!ncu --kernel-name naive_sgemm_kernel --launch-skip 3 --launch-count 1 \
     --section SpeedOfLight --section MemoryWorkloadAnalysis \
     ./build/01_naive 2048
```

> **Habit:** **Runtime → Disconnect and delete runtime** immediately after copying output.

---

## 5. Generated Assets (`assets/`)

- `assets/gemm_progression.png` *(Local)* — Generated via `python scripts/plot_roofline.py`.
- `assets/roofline.png` *(Local)* — Generated via `python scripts/plot_roofline.py`.
