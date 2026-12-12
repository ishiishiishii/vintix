#!/usr/bin/env bash
# Task 1 follow-up: apply θ=25° termination to remaining ±1 failed/weak robots
# (Mini Cheetah original ±1, B1 original ±1). Go1 already rescued by term25.
set -euo pipefail
EXP=/workspace/vintix_go2/ppo_term_orient
PY="${PY:-/opt/conda/bin/python}"
LOCO=/workspace/Genesis/examples/locomotion
OUT="$EXP/logs/term_failrobots.out"
mkdir -p "$EXP/logs" "$EXP/results"
log(){ echo "[$(date -Is)] $*" | tee -a "$OUT"; }

MAX_ITERS="${MAX_ITERS:-1000}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-1}"
DEG="${DEG:-25}"
# robot list: minicheetah (failed ±1), b1 (weak ±1; default term was already 20°)
ROBOTS=(${ROBOTS:-minicheetah b1})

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
  local robot="$1"
  local exp_name="${robot}-walking-cmdpm1-term${DEG}"
  local marker="$EXP/logs/TERM_${exp_name}_DONE"
  if [[ -f "$marker" ]]; then
    log "skip $exp_name"; return 0
  fi
  wait_gpu
  log "=== train $exp_name roll=pitch=${DEG}deg ±1 ==="
  cd /workspace/Genesis
  "$PY" -u "$LOCO/train.py" \
    -e "$exp_name" \
    -r "$robot" \
    -B "$NUM_ENVS" \
    --max_iterations "$MAX_ITERS" \
    --seed "$SEED" \
    --cmd_vx_range -1.0 1.0 \
    --cmd_vy_range -1.0 1.0 \
    --cmd_yaw_range -1.0 1.0 \
    --save_interval 100 \
    --save_one_based \
    --termination_roll_deg "$DEG" \
    --termination_pitch_deg "$DEG" \
    2>&1 | tee -a "$EXP/logs/train_${exp_name}.log"
  date -Is > "$marker"
  echo "robot=$robot deg=$DEG need_notion_report=1" > "$EXP/logs/MILESTONE_${exp_name}"
  log "milestone: $exp_name done"
}

log "failrobot term=${DEG} armed robots=${ROBOTS[*]}"
for r in "${ROBOTS[@]}"; do
  train_one "$r"
done
date -Is > "$EXP/logs/TERM_FAILROBOTS_DONE"
log "failrobot term sweep finished"
