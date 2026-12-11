#!/usr/bin/env bash
# #34 param search A (success-robot check): Go2 base_height_target × {0.90, 1.00, 1.10}.
# Same recipe as run_param_search_height.sh; separate so failure-robot ALL_DONE stays intact.
set -euo pipefail
EXP=/workspace/vintix_go2/ppo_cmd_range
PY="${PY:-/opt/conda/bin/python}"
LOCO=/workspace/Genesis/examples/locomotion
OUT="$EXP/logs/param_height_go2.out"
mkdir -p "$EXP/logs" "$EXP/results/param_height"
log(){ echo "[$(date -Is)] $*" | tee -a "$OUT"; }

MAX_ITERS="${MAX_ITERS:-1000}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-1}"
BASE=0.30
ROBOT=go2

gpu_mem(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
busy_jobs(){
  pgrep -af 'dr_robots_multiseed_history/collect.py|scripts/train_with_history.py|examples/locomotion/train.py' || true
}

wait_gpu(){
  while true; do
    mem=$(gpu_mem || echo 99999)
    busy=$(busy_jobs)
    if [[ -z "$busy" ]] && [[ "${mem:-99999}" -lt 4000 ]]; then
      log "GPU free (mem=${mem} MiB)"
      return 0
    fi
    log "waiting for GPU (mem=${mem} MiB)"
    sleep 60
  done
}

train_one(){
  local scale="$1"
  local h
  h=$("$PY" -c "print(round($BASE * $scale, 4))")
  local tag
  tag=$("$PY" -c "print(f'{float($scale):.2f}'.replace('.','p'))")
  local exp_name="${ROBOT}-walking-cmdpm1-h${tag}"
  local marker="$EXP/logs/PARAM_HEIGHT_${exp_name}_DONE"
  if [[ -f "$marker" ]]; then
    log "skip $exp_name"
    return 0
  fi
  log "=== train $ROBOT height=$h (scale=$scale, base=$BASE) exp=$exp_name ==="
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
    --base_height_target "$h" \
    2>&1 | tee -a "$EXP/logs/train_${exp_name}.log"
  "$PY" -u "$EXP/select_converged_ckpt.py" \
    --log_dir "/workspace/Genesis/logs/${exp_name}" \
    --out_json "$EXP/results/param_height/${exp_name}_converged.json" | tee -a "$OUT"
  date -Is > "$marker"
  echo "robot=$ROBOT scale=$scale height=$h need_notion_report=1" > "$EXP/logs/MILESTONE_PARAM_${exp_name}"
  log "milestone: $exp_name done — update Notion report now"
}

log "param height search (Go2 success-robot check) armed"
wait_gpu
for scale in 0.90 1.00 1.10; do
  train_one "$scale"
done
date -Is > "$EXP/logs/PARAM_HEIGHT_GO2_DONE"
log "height param search finished for go2"
