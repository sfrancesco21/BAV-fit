#!/usr/bin/env bash
# AI Summary: Helper to submit the SLURM array with --array sized from configs/fit_grid.yaml (subjects × repeats × rhos).
# Parses subjects, repeats_per_subject, and rho_list (if present). Falls back to 15×20×2 defaults. Forwards RHO_LIST to sbatch.

set -euo pipefail

CFG="configs/fit_grid.yaml"
SUBJ_N=15
REPEATS=20
RHO_COUNT=2
RHO_LIST_ENV="1.0,1.3333333333"

if [[ -f "$CFG" ]]; then
  # subjects count
  LINE_SUBJ=$(grep -E '^[[:space:]]*subjects:' "$CFG" || true)
  CONTENT_SUBJ=$(echo "$LINE_SUBJ" | sed -E 's/.*\[(.*)\].*/\1/' || true)
  if [[ -n "${CONTENT_SUBJ}" ]]; then
    SUBJ_N=$(echo "$CONTENT_SUBJ" | tr -d ' ' | tr ',' '\n' | grep -c . || true)
  fi

  # repeats
  REPEATS_RAW=$(grep -E '^[[:space:]]*repeats_per_subject:' "$CFG" | awk '{print $2}' || true)
  REPEATS=${REPEATS_RAW:-$REPEATS}

  # rho_list (optional)
  LINE_RHO=$(grep -E '^[[:space:]]*rho_list:' "$CFG" || true)
  CONTENT_RHO=$(echo "$LINE_RHO" | sed -E 's/.*\[(.*)\].*/\1/' || true)
  if [[ -n "${CONTENT_RHO}" ]]; then
    RHO_COUNT=$(echo "$CONTENT_RHO" | tr -d ' ' | tr ',' '\n' | grep -c . || true)
    # Forward as env var to sbatch
    RHO_LIST_ENV=$(echo "$CONTENT_RHO" | tr -d ' ')
  else
    # fallback: try legacy rho_a for completeness (count=1)
    LINE_RHOA=$(grep -E '^[[:space:]]*rho_a:' "$CFG" | awk '{print $2}' || true)
    if [[ -n "${LINE_RHOA}" ]]; then
      RHO_COUNT=1
      RHO_LIST_ENV="${LINE_RHOA}"
    fi
  fi
else
  echo "[WARN] $CFG not found; defaulting to 15 subjects × 20 repeats × 2 rhos (1.0,1.3333333333)."
fi

TOTAL=$(( SUBJ_N * REPEATS * RHO_COUNT ))
if [[ "$TOTAL" -le 0 ]]; then
  echo "[ERROR] Computed TOTAL=$TOTAL from SUBJ_N=$SUBJ_N, REPEATS=$REPEATS, RHO_COUNT=$RHO_COUNT"
  exit 1
fi

echo "[INFO] Submitting array 0-$((TOTAL-1)) (subjects=$SUBJ_N, repeats=$REPEATS, rhos=$RHO_COUNT, total=$TOTAL)"
# Forward RHO_LIST so the sbatch script knows which ρ values to iterate over.
RHO_LIST="${RHO_LIST_ENV}" sbatch --array=0-$((TOTAL-1)) slurm/run_fit_array.sbatch "$@"
