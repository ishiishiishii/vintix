#!/usr/bin/env bash
# Full #34 pipeline: wait for #11 STOP break → Go2 train+videos → other robots → (param search later).
set -euo pipefail
EXP=/workspace/vintix_go2/ppo_cmd_range
PY="${PY:-/opt/conda/bin/python}"
LOG="$EXP/logs/pipeline.out"
mkdir -p "$EXP/logs" "$EXP/figures/videos" "$EXP/results"
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

gpu_mem(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
collect_busy(){
  pgrep -af 'dr_robots_multiseed_history/collect.py|scripts/train_with_history.py' || true
}

log "pipeline armed (#34 ppo_cmd_range)"
# --- wait for #11 clean break ---
while true; do
  mem=$(gpu_mem || echo 99999)
  busy=$(collect_busy)
  if [[ -z "$busy" ]] && [[ "${mem:-99999}" -lt 4000 ]]; then
    log "GPU free (mem=${mem} MiB); start Go2"
    break
  fi
  if [[ -n "$busy" ]]; then flag=yes; else flag=no; fi
  log "waiting for #11 break (mem=${mem} MiB; collect_busy=${flag})"
  sleep 60
done

ROBOTS_GO2_FIRST=(go2)
ROBOTS_REST=(go1 minicheetah a1 aliengo b1 anymalb anymalc)

train_and_eval(){
  local robot="$1"
  local exp_name="${robot}-walking-cmdpm1"
  local log_dir="/workspace/Genesis/logs/${exp_name}"
  log "=== train $robot ==="
  bash "$EXP/run_train_robot.sh" "$robot" "$exp_name"
  if [[ ! -f "$log_dir/model_999.pt" ]]; then
    log "WARN: missing $log_dir/model_999.pt"
  fi
  log "select converged ckpt for $robot"
  "$PY" -u "$EXP/select_converged_ckpt.py" --log_dir "$log_dir" \
    --out_json "$EXP/results/${robot}_converged_ckpt.json" | tee -a "$LOG"
  local ckpt
  ckpt=$(python -c "import json; print(json.load(open('$EXP/results/${robot}_converged_ckpt.json'))['chosen'])")
  log "record videos robot=$robot ckpt=$ckpt"
  "$PY" -u "$EXP/record_eval_videos.py" \
    --robot "$robot" --model "$ckpt" \
    --out_dir "$EXP/figures/videos" --steps 500 \
    2>&1 | tee -a "$EXP/logs/videos_${robot}.log"
  date -Is > "$EXP/logs/EVAL_VIDEOS_${robot}_DONE"
  log "milestone done: $robot (train+videos). Notion update expected next tick / agent."
}

for r in "${ROBOTS_GO2_FIRST[@]}" "${ROBOTS_REST[@]}"; do
  if [[ -f "$EXP/logs/EVAL_VIDEOS_${r}_DONE" ]]; then
    log "skip $r (already EVAL_VIDEOS done)"
    continue
  fi
  train_and_eval "$r"
done

log "all listed robots finished train+videos"
date -Is > "$EXP/logs/PIPELINE_ROBOTS_DONE"
log "next phase (not auto-started here): per-robot parameter search (height/default pose). See EXPERIMENT.md"
echo "PARAM_SEARCH_PENDING" > "$EXP/logs/PARAM_SEARCH_PENDING"
