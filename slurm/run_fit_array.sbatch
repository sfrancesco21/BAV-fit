#!/bin/bash
# AI Summary: SLURM array launcher for parallel VBMC fits over subjects × repeats × rhos.
# Resume-safe: skips tasks with existing results (vp.npz or metadata.status=='ok') unless FORCE_RERUN=1; writes to results/rho_<ρ>/sbj_xx/run_yy/.

#SBATCH --job-name=bav_vbmc
#SBATCH --array=0-599
#SBATCH --cpus-per-task=1
#SBATCH --mem=8G
#SBATCH --time=24:00:00
#SBATCH --output=logs/slurm_%A_%a.out

# ===== User-editable defaults (override via environment) =====
REPEATS=${REPEATS:-20}
SUBJECTS=${SUBJECTS:-15}
BASE_SEED=${BASE_SEED:-1729}
RHO_LIST=${RHO_LIST:-1.0,1.3333333333}   # comma-separated list of ρ values
DATA_PATH=${DATA_PATH:-bav_data.mat}
OUTDIR=${OUTDIR:-results}
PYTHON_BIN=${PYTHON_BIN:-python}
# ============================================================

set -euo pipefail
mkdir -p logs "${OUTDIR}"

# Be nice to shared nodes (single-threaded numeric libs)
export OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1

# Parse RHO_LIST into bash array
IFS=',' read -r -a RHO_ARR <<< "${RHO_LIST}"
RHO_COUNT=${#RHO_ARR[@]}
if [[ "${RHO_COUNT}" -lt 1 ]]; then
  echo "[ERROR] RHO_LIST parsed to 0 elements; got '${RHO_LIST}'"
  exit 1
fi

TASK_ID=${SLURM_ARRAY_TASK_ID}
TOTAL=$((REPEATS * SUBJECTS * RHO_COUNT))
if [ "${TASK_ID}" -ge "${TOTAL}" ]; then
  echo "TASK_ID ${TASK_ID} >= TOTAL ${TOTAL}; exiting."
  exit 0
fi

# Mapping: subject-major, then run, then rho index
SBJ=$(( TASK_ID / (REPEATS * RHO_COUNT) ))
REM=$(( TASK_ID % (REPEATS * RHO_COUNT) ))
RUN=$(( REM / RHO_COUNT ))
RIDX=$(( REM % RHO_COUNT ))
RHO_A=${RHO_ARR[$RIDX]}

# Unique seed per (sbj, run, rho)
SEED=$(( BASE_SEED + 20000*RIDX + 1000*SBJ + RUN ))

OUTDIR_RHO="${OUTDIR}/rho_${RHO_A}"

echo "[INFO] Job ${SLURM_JOB_ID}-${TASK_ID}: SBJ=${SBJ}, RUN=${RUN}, RHO_IDX=${RIDX}, RHO_A=${RHO_A}, SEED=${SEED}"
echo "[INFO] Using: DATA_PATH='${DATA_PATH}', OUTDIR='${OUTDIR_RHO}'"

# Determine run directory and check for existing outputs (resume-safe)
SBJ_STR=$(printf "sbj_%02d" "${SBJ}")
RUN_STR=$(printf "run_%02d" "${RUN}")
RUN_DIR="${OUTDIR_RHO}/${SBJ_STR}/${RUN_STR}"
VP="${RUN_DIR}/vp.npz"
META="${RUN_DIR}/metadata.json"

if [[ "${FORCE_RERUN:-0}" != "1" ]]; then
  if [[ -s "${VP}" ]]; then
    echo "[INFO] Found existing ${VP}; skipping this task."
    exit 0
  fi
  if [[ -f "${META}" ]] && grep -q '"status": *"ok"' "${META}"; then
    echo "[INFO] Found completed ${META}; skipping this task."
    exit 0
  fi
fi

# --- Activate your environment (choose one and uncomment) ---
# source ~/.bashrc
# module purge; module load python/3.10
# source .venv/bin/activate
conda activate vbmc
# ------------------------------------------------------------

${PYTHON_BIN} -m scripts/fit_entrypoint.py \
  --sbj "${SBJ}" \
  --seed "${SEED}" \
  --run-idx "${RUN}" \
  --data-path "${DATA_PATH}" \
  --rho-a "${RHO_A}" \
  --outdir "${OUTDIR_RHO}"
