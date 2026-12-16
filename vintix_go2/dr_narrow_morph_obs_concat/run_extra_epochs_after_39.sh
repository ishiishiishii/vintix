#!/usr/bin/env bash
# After #39 finishes: continue #30 obs-concat Vintix from 0004 (5ep) in +5 epoch steps,
# eval Go1 mass 1.0 each time, stop on 2 consecutive non-improvements (or 100%).
# Same Issue #30 — no new Issue.
set -euo pipefail
ROOT=/workspace/vintix_go2
EXP="$ROOT/dr_narrow_morph_obs_concat"
ABL="$ROOT/dr_narrow_morph_vec_ablation"
PY="${PY:-/opt/conda/bin/python}"
LOG="$EXP/logs/extra_epochs_after_39.out"
mkdir -p "$EXP/logs"

log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

# Wait until #39 pipeline is not running and no STOP-blocked incomplete run
# (prefer DONE marker or status done==total)
log "waiting for #39 to finish before #30 extra epochs"
while true; do
  if pgrep -f 'dr_narrow_morph_vec_ablation/run_pipeline.py' >/dev/null 2>&1; then
    sleep 120; continue
  fi
  if [[ -f "$ABL/status.json" ]]; then
    done_n=$("$PY" -c "import json;d=json.load(open('$ABL/status.json'));print(d.get('done',0))")
    total_n=$("$PY" -c "import json;d=json.load(open('$ABL/status.json'));print(d.get('total',95))")
    if [[ "$done_n" -lt "$total_n" ]]; then
      # #39 paused mid-way — do not steal; wait for resume+finish
      log "#39 incomplete done=$done_n/$total_n — sleeping (expect resume)"
      sleep 300
      continue
    fi
  fi
  break
done
log "#39 clear; starting #30 extra-epoch loop"
exec "$PY" -u "$EXP/run_extra_epochs_until_plateau.py" >>"$LOG" 2>&1
