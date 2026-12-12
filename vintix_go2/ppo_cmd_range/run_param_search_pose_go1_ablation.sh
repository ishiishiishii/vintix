#!/usr/bin/env bash
# #34 pose factor ablation (Go1 ±1):
#   1) joints-only  = MorFiC joints, baseline height 0.32 / init z 0.42
#   2) height-only  = baseline joints, MorFiC height+init z 0.34
# Full MorFiC (joints+height) already done: go1-walking-cmdpm1-pose-morfic
set -euo pipefail
EXP=/workspace/vintix_go2/ppo_cmd_range
PY="${PY:-/opt/conda/bin/python}"
OUT="$EXP/logs/param_pose_go1_ablation.out"
mkdir -p "$EXP/logs" "$EXP/results/param_pose"
log(){ echo "[$(date -Is)] $*" | tee -a "$OUT"; }

MAX_ITERS="${MAX_ITERS:-1000}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-1}"
ROBOT=go1
JOINTS_MORFIC="$EXP/configs/go1_morfic_default_joints.json"
HEIGHT_ONLY_JSON="$EXP/configs/go1_baseline_joints_height034.json"

gpu_mem(){ nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits 2>/dev/null | head -1 | tr -d ' '; }
busy_jobs(){
  pgrep -af 'dr_robots_multiseed_history/collect.py|scripts/train_with_history.py|examples/locomotion/train.py|train_with_joint_override.py' || true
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

run_one(){
  local exp_name="$1"
  local joints_json="$2"
  local height_flags="$3"  # empty or "--override_base_height --override_base_init_z"
  local marker="$EXP/logs/PARAM_POSE_${exp_name}_DONE"
  if [[ -f "$marker" ]]; then
    log "skip $exp_name (already done)"
    return 0
  fi
  wait_gpu
  log "=== train $ROBOT exp=$exp_name json=$(basename "$joints_json") height_flags='$height_flags' ==="
  cd /workspace/Genesis
  # shellcheck disable=SC2086
  "$PY" -u "$EXP/scripts/train_with_joint_override.py" \
    --joints_json "$joints_json" \
    $height_flags \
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
    2>&1 | tee -a "$EXP/logs/train_${exp_name}.log"
  "$PY" -u "$EXP/select_converged_ckpt.py" \
    --log_dir "/workspace/Genesis/logs/${exp_name}" \
    --out_json "$EXP/results/param_pose/${exp_name}_converged.json" | tee -a "$OUT"
  date -Is > "$marker"
  echo "robot=$ROBOT ablation=$exp_name need_notion_report=1" > "$EXP/logs/MILESTONE_PARAM_${exp_name}"
  log "milestone: $exp_name done — update Notion report now"
}

log "param pose factor ablation (Go1) armed"
run_one "go1-walking-cmdpm1-pose-joints-only" "$JOINTS_MORFIC" ""
run_one "go1-walking-cmdpm1-pose-height-only" "$HEIGHT_ONLY_JSON" "--override_base_height --override_base_init_z"
date -Is > "$EXP/logs/PARAM_POSE_GO1_ABLATION_DONE"
log "pose factor ablation finished for go1"
