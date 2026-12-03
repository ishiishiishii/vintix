#!/usr/bin/env bash
# Collect noise-distillation AD for #31: 10 experts × 1M steps in one parallel run
# (1 expert per env). Experiment-local wrapper; does not modify common scripts.
set -euo pipefail
ROOT=/workspace/vintix_go2
EXP="$ROOT/go1_multiexpert_noise_ad"
OUT="$EXP/data/go1_multiexpert_300"
CFG="$EXP/configs/experts_300.json"
LOG="$EXP/logs/collect_multiexpert_300.log"
PY="${PY:-/opt/conda/bin/python}"
mkdir -p "$EXP/logs" "$OUT"
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# Resume: if all 10 trajectories already complete, finish.
done_n=0
for i in $(seq 0 9); do
  tag=$(printf '%04d' "$i")
  j="$OUT/trajectories_env_${tag}.json"
  if [[ -f "$j" ]]; then
    steps=$("$PY" -c "import json; print(json.load(open('$j')).get('total_transitions',0))")
    if [[ "${steps:-0}" -ge 1000000 ]]; then
      done_n=$((done_n + 1))
    fi
  fi
done
if [[ "$done_n" -eq 10 ]]; then
  date -Is > "$EXP/logs/COLLECT_300_DONE"
  log "already complete ($done_n/10); COLLECT_300_DONE"
  exit 0
fi

# Clean incomplete outputs so a fresh parallel run can rewrite.
if [[ "$done_n" -lt 10 ]]; then
  log "incomplete ($done_n/10); clearing $OUT for parallel recollect"
  rm -rf "$OUT"
  mkdir -p "$OUT"
fi

export PYTHONPATH="${PYTHONPATH:-}:$ROOT:$ROOT/scripts"
log "start parallel multi-expert AD collect → $OUT"
cd "$ROOT"
PATH="/opt/conda/bin:$PATH" "$PY" -u "$EXP/collect_multiexpert_parallel.py" \
  --experts_json "$CFG" \
  --output_dir "$OUT" \
  --target_steps_per_env 1000000 \
  2>&1 | tee -a "$LOG"

date -Is > "$EXP/logs/COLLECT_300_DONE"
log "COLLECT_300_DONE"
