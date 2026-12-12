#!/usr/bin/env bash
# Go1 ±1 cmd, default height/pose, sweep orientation termination (degrees).
# Baseline θ=10 already exists as Genesis/logs/go1-walking-cmdpm1 — reuse metrics, do not retrain.
set -euo pipefail
EXP=/workspace/vintix_go2/ppo_term_orient
PY="${PY:-/opt/conda/bin/python}"
LOCO=/workspace/Genesis/examples/locomotion
OUT="$EXP/logs/term_sweep.out"
mkdir -p "$EXP/logs" "$EXP/results"
log(){ echo "[$(date -Is)] $*" | tee -a "$OUT"; }

MAX_ITERS="${MAX_ITERS:-1000}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-1}"
ROBOT=go1
# degrees; 10 = baseline (skip train if log exists)
ANGLES=(${ANGLES:-25 45})

gpu_mem(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
busy_jobs(){
  pgrep -af 'examples/locomotion/train.py|scripts/train_with_history.py|dr_robots_multiseed_history/collect.py' || true
}
wait_gpu(){
  while true; do
    mem=$(gpu_mem || echo 99999)
    busy=$(busy_jobs)
    if [[ -z "$busy" ]] && [[ "${mem:-99999}" -lt 4000 ]]; then
      log "GPU free (mem=${mem} MiB)"; return 0
    fi
    log "waiting for GPU (mem=${mem} MiB)"; sleep 60
  done
}

train_one(){
  local deg="$1"
  local tag
  tag=$("$PY" -c "print(str(int($deg)) if float($deg)==int(float($deg)) else str($deg).replace('.','p'))")
  local exp_name="${ROBOT}-walking-cmdpm1-term${tag}"
  local marker="$EXP/logs/TERM_${exp_name}_DONE"
  if [[ -f "$marker" ]]; then
    log "skip $exp_name (marker)"; return 0
  fi
  wait_gpu
  log "=== train $exp_name roll=pitch=${deg}deg ±1 cmd ==="
  cd /workspace/Genesis
  "$PY" -u "$LOCO/train.py" \
    -e "$exp_name" \
    -r "$ROBOT" \
    -B "$NUM_ENVS" \
    --max_iterations "$MAX_ITERS" \
    --seed "$SEED" \
    --cmd_vx_range -1.0 1.0 \
    --cmd_vy_range -1.0 1.0 \
    --cmd_yaw_range -1.0 1.0 \
    --save_interval 100 \
    --save_one_based \
    --termination_roll_deg "$deg" \
    --termination_pitch_deg "$deg" \
    2>&1 | tee -a "$EXP/logs/train_${exp_name}.log"
  date -Is > "$marker"
  echo "robot=$ROBOT deg=$deg need_notion_report=1" > "$EXP/logs/MILESTONE_${exp_name}"
  log "milestone: $exp_name done — update Notion/REPORT"
}

log "term sweep armed robot=$ROBOT angles=${ANGLES[*]} max_iters=$MAX_ITERS"
for deg in "${ANGLES[@]}"; do
  train_one "$deg"
done
"$PY" -u "$EXP/summarize_term_sweep.py" 2>&1 | tee -a "$OUT"
date -Is > "$EXP/logs/TERM_SWEEP_GO1_DONE"
log "Go1 term sweep finished"
