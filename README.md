# BAV_sim — VBMC fitting workflow (local & SLURM/HPC)

Fits a Bayesian Audio-Visual (BAV) localization model using **VBMC** for approximate posterior inference.  
Designed for **parallel fits** across all participants and repeated runs via a **SLURM job array**.  
Resume-safe: completed runs are **skipped automatically** to avoid rework.

- Model/math details: see [`MODEL.md`](MODEL.md)
- Core runner (single fit): [`scripts/fit_entrypoint.py`](scripts/fit_entrypoint.py)
- SLURM array launcher (**covers both ρ values**): [`slurm/run_fit_array.sbatch`](slurm/run_fit_array.sbatch)
- YAML-driven submitter: [`scripts/submit_array.sh`](scripts/submit_array.sh)
- Simple config (subjects, repeats, ρ list, defaults): [`configs/fit_grid.yaml`](configs/fit_grid.yaml)

---

## 1) Requirements & data

- **Python:** 3.9+
- **Packages:** see `requirements.txt` (includes `pyvbmc`, `torch`, `numpy`, etc.)
- **Data:** `bav_data.mat` must be readable from compute nodes (e.g., on a shared filesystem).

> Many clusters install PyTorch via **conda** or **module systems**. If `pip install torch` fails, install it by your cluster’s recommended method and keep the rest from `requirements.txt`.

---

## 2) Environment setup

### Option A — `venv`

```bash
python -m venv .venv
source .venv/bin/activate
pip install -U pip
pip install -r requirements.txt
````

### Option B — `conda`

```bash
conda create -n bav_vbmc python=3.10 -y
conda activate bav_vbmc
pip install -r requirements.txt
# or: conda/mamba install pytorch per your cluster docs
```

---

## 3) Quick local smoke test (single fit)

Runs **one** VBMC fit for subject 0, seed 123. Choose `--rho-a 1` **or** `--rho-a 1.3333333333`.

```bash
python scripts/fit_entrypoint.py \
  --sbj 0 \
  --seed 123 \
  --run-idx 0 \
  --data-path bav_data.mat \
  --rho-a 1.3333333333 \
  --outdir results_test \
  --verbose
```

Outputs (example):

```
results_test/
  sbj_00/
    run_00/
      vp.npz
      metadata.json
      [error.txt]
```

> To test both ρ values locally, re-run once with `--rho-a 1` and a different `--outdir` (e.g., `results_test/rho_1`).

---

## 4) Run at scale on SLURM (HPC)

### Quick decision guide

* **Use Option A** (direct `sbatch`) when you already know the array size (e.g., default 600 tasks).
* **Use Option B** (YAML-driven submitter) to auto-derive array size from `configs/fit_grid.yaml`.

---

### Option A — Direct `sbatch` of the provided array script

Default grid: **15 subjects × 20 runs × 2 ρ values** (`1.0`, `1.3333333333`) → **600 tasks**.

```bash
# From repo root:
sbatch slurm/run_fit_array.sbatch
```

**Edit environment activation** inside `slurm/run_fit_array.sbatch` before submitting:

```bash
# --- Activate your environment (choose one and uncomment) ---
# source ~/.bashrc
# module purge; module load python/3.10
# source .venv/bin/activate
conda activate vbmc
# ------------------------------------------------------------
```

If your cluster uses modules, load them there. If you use a `venv`, uncomment `source .venv/bin/activate` and comment out the `conda` line.

**Useful overrides** (pass as env vars to `sbatch`):

```bash
# Example: submit to long partition, extend time, change outdir and data path
RHO_LIST="1.0,1.3333333333" \
DATA_PATH=/shared/project/bav_data.mat \
OUTDIR=/scratch/$USER/bav_results \
REPEATS=20 SUBJECTS=15 BASE_SEED=1729 \
PYTHON_BIN=python \
sbatch --partition=long --time=48:00:00 slurm/run_fit_array.sbatch
```

**About the `--array` size:** the script contains `#SBATCH --array=0-599` by default.
If you want to change the size on submit **without editing the file**, pass `--array`:

```bash
# Run only a slice (e.g., for testing the first 30 tasks):
sbatch --array=0-29 slurm/run_fit_array.sbatch
```

> The command-line `--array` overrides the directive inside the script.

---

### Option B — YAML-driven submission (`scripts/submit_array.sh`)

This helper reads `subjects`, `repeats_per_subject`, and `rho_list` from `configs/fit_grid.yaml`, computes **TOTAL = subjects × repeats × len(rho\_list)**, and calls `sbatch --array=0-(TOTAL-1)` for you.

```bash
# Reads configs/fit_grid.yaml and submits correctly-sized array:
bash scripts/submit_array.sh
```

You can pass additional `sbatch` flags:

```bash
bash scripts/submit_array.sh --partition=long --time=48:00:00
```

It also forwards a normalized `RHO_LIST` to the SLURM script. If `rho_list` is absent, it tries `rho_a` (count=1) or falls back to defaults.

---

## 5) How task mapping & seeding work

Let `K = len(RHO_LIST)`.

For each task `TASK_ID = SLURM_ARRAY_TASK_ID`:

* `SBJ  = TASK_ID // (REPEATS * K)` → subjects: `0..SUBJECTS-1`
* `REM  = TASK_ID %  (REPEATS * K)`
* `RUN  = REM // K` → run index: `0..REPEATS-1`
* `RIDX = REM %  K` → rho index: `0..K-1`
* `RHO_A = RHO_LIST[RIDX]`

**Unique seed per (sbj, run, ρ):**

```
SEED = BASE_SEED + 20000*RIDX + 1000*SBJ + RUN   (BASE_SEED default: 1729)
```

This ensures reproducible but distinct initializations across all tasks.

---

## 6) Resume-safe behavior (what gets skipped)

Both the Python entrypoint and the SLURM wrapper are **resume-safe**:

* A task **skips** if either:

  * `vp.npz` exists and has non-zero size, **or**
  * `metadata.json` exists with `"status": "ok"`.

To **force re-run** specific tasks:

```bash
# Force recomputation (ignores existing outputs) for the selected array slice:
FORCE_RERUN=1 sbatch --array=100-120 slurm/run_fit_array.sbatch
```

> For partial re-runs, target only the relevant range with `--array` to save cluster time.

---

## 7) Results & logs layout

Results are separated by **ρ**:

```
results/                      # or your OUTDIR
  rho_1.0/
    sbj_00/run_00/{vp.npz, metadata.json, [error.txt]}
    ...
  rho_1.3333333333/
    sbj_00/run_00/{...}
```

* `vp.npz` — serialized variational posterior from VBMC
* `metadata.json` — run metadata (bounds, x0, versions, seed, status)
* `error.txt` — error message if the fit failed

SLURM logs:

```
logs/slurm_<JOBID>_<TASKID>.out
```

---

## 8) Monitoring & basic accounting

Watch jobs:

```bash
squeue -u "$USER"
```

Tail logs:

```bash
tail -f logs/slurm_<JOBID>_<TASKID>.out
```

Cancel a job or slice:

```bash
scancel <JOBID>                 # whole array
scancel <JOBID>_<TASKID>        # single task (cluster-dependent)
```

Count completed runs (example):

```bash
# Count completed metadata.json with status ok:
grep -R --include="metadata.json" -l '"status": *"ok"' results | wc -l
```

---

## 9) Customizing the grid

Edit [`configs/fit_grid.yaml`](configs/fit_grid.yaml):

```yaml
subjects: [0,1,2,3,4,5,6,7,8,9,10,11,12,13,14]
repeats_per_subject: 20
rho_list: [1.0, 1.3333333333]   # both ρ values to run at scale
rho_a: 1.3333333333             # single-run convenience for local tests
data_path: ./bav_data.mat
outdir: ./results
base_seed: 1729
```

* **Option A (direct `sbatch`)**: you can still override at submit time via env vars:

  * `SUBJECTS`, `REPEATS`, `RHO_LIST`, `BASE_SEED`, `DATA_PATH`, `OUTDIR`, `PYTHON_BIN`
* **Option B (submitter)**: it **reads** the YAML and forwards `RHO_LIST` to SLURM.

---

## 10) Performance & stability

* The SLURM script sets:

  * `OMP_NUM_THREADS=1`, `MKL_NUM_THREADS=1`, `OPENBLAS_NUM_THREADS=1`, `NUMEXPR_NUM_THREADS=1`
* The Python entrypoint sets **Torch threads = 1**.
* If you request multi-core nodes, you may safely increase threads, but ensure you don’t oversubscribe shared nodes.

---

## 11) Troubleshooting

**PyTorch install issues**
Install via your cluster’s module system or conda channel. Verify within the job log:

```bash
python -c "import torch, numpy as np; print(torch.__version__); print(np.__version__)"
```

**Conda/venv activation not taking effect**
Edit the activation lines in `slurm/run_fit_array.sbatch`. If `conda: command not found`, use module or `source .venv/bin/activate`.

**Data not found**
Set `DATA_PATH` to a **shared path** visible to compute nodes:

```bash
DATA_PATH=/shared/datasets/bav_data.mat sbatch slurm/run_fit_array.sbatch
```

**Permission errors in `results/` or `logs/`**
Point `OUTDIR` to a writeable scratch and ensure `logs/` exists (the script creates it).

**Re-running a failed subset**
Use `--array` to target only those task IDs, add `FORCE_RERUN=1` if needed.

**Version differences in `pyvbmc` save**
`fit_entrypoint.py` handles both `vp.save(path)` and older signatures. You should still see a `vp.*` artifact.

---

## 12) Reproducibility & bounds (what the code does)

* Seeds Python, NumPy, Torch; deterministic x0 via seeded RNG.
* VBMC **hard bounds**: `(-inf, +inf)`; **plausible bounds** computed via hierarchical Gaussian logic.
* Initial `x0` sampled uniformly in `[PLB, PUB]`.
* See `scripts/fit_entrypoint.py::compute_bounds()` for details.

---

## 13) File map (key pieces)

* `scripts/fit_entrypoint.py` — one fit; resume-safe skip; writes artifacts + metadata
* `slurm/run_fit_array.sbatch` — SLURM array launcher (ρ-aware, resume-safe)
* `scripts/submit_array.sh` — reads YAML to derive `--array`, forwards `RHO_LIST`
* `configs/fit_grid.yaml` — subjects, repeats, `rho_list`, paths, base seed
* `bav_model.py` — wraps data access & joint log density
* `MODEL.md` — math and API documentation for the multi-level BAV model

---

## 14) Legacy single-run script

For minimal usage or quick tests:

```bash
python run_VBMC.py
```

For production runs, prefer `scripts/fit_entrypoint.py` + SLURM array.

---


