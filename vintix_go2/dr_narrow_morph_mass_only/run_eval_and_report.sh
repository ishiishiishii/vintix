#!/usr/bin/env bash
# After #40 train reaches 0004_epoch: Go1 mass+size eval (early-stop, mass_only mask).
# Do NOT launch until Issue #40 leaves needs-decision and training finishes.
set -euo pipefail
cd "$(dirname "$0")/.."
EXP="$(pwd)/dr_narrow_morph_mass_only"
MODEL="$EXP/models/dr_narrow_morph_mass_only_5epochs/dr_narrow_morph_mass_only_5epochs/0004_epoch"
LOG="$EXP/logs/eval_go1.log"
PY="${PY:-/opt/conda/bin/python}"
mkdir -p "$EXP/logs"

if [[ ! -d "$MODEL" ]]; then
  echo "ERROR: missing $MODEL" >&2
  exit 1
fi

rm -f "$EXP/STOP"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] eval_go1_pipeline (mass_only #40, early-stop) start" | tee -a "$LOG"
"$PY" -u "$EXP/eval_go1_pipeline.py" 2>&1 | tee -a "$LOG"
echo done > "$EXP/logs/EVAL_DONE"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] eval pipeline complete" | tee -a "$LOG"
