#!/usr/bin/env bash
# #34 param search B: Go1 default pose → MorFiC/public standing (1 contrast).
# ±1 cmd fixed; joints (+ MorFiC height/init z) from configs/go1_morfic_default_joints.json.
set -euo pipefail
EXP=/workspace/vintix_go2/ppo_cmd_range
PY="${PY:-/opt/conda/bin/python}"
OUT="$EXP/logs/param_pose_go1.out"
mkdir -p "$EXP/logs" "$EXP/results/param_pose"
log(){ echo "[$(date -Is)] $*" | tee -a "$OUT"; }

MAX_ITERS="${MAX_ITERS:-1000}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-1}"
ROBOT=go1
EXP_NAME="go1-walking-cmdpm1-pose-morfic"
MARKER="$EXP/logs/PARAM_POSE_${EXP_NAME}_DONE"
JOINTS_JSON="$EXP/configs/go1_morfic_default_joints.json"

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

log "param pose search (Go1 MorFiC standing) armed"
if [[ -f "$MARKER" ]]; then
  log "skip $EXP_NAME (already done)"
  date -Is > "$EXP/logs/PARAM_POSE_GO1_DONE"
  exit 0
fi
wait_gpu
log "=== train $ROBOT pose=morfic exp=$EXP_NAME ==="
cd /workspace/Genesis
"$PY" -u "$EXP/scripts/train_with_joint_override.py" \
  --joints_json "$JOINTS_JSON" \
  --override_base_height \
  --override_base_init_z \
  -e "$EXP_NAME" \
  -r "$ROBOT" \
  -B "$NUM_ENVS" \
  --max_iterations "$MAX_ITERS" \
  --seed "$SEED" \
  --cmd_vx_range -1.0 1.0 \
  --cmd_vy_range -1.0 1.0 \
  --cmd_yaw_range -1.0 1.0 \
  --save_interval 100 \
  --save_one_based \
  2>&1 | tee -a "$EXP/logs/train_${EXP_NAME}.log"
"$PY" -u "$EXP/select_converged_ckpt.py" \
  --log_dir "/workspace/Genesis/logs/${EXP_NAME}" \
  --out_json "$EXP/results/param_pose/${EXP_NAME}_converged.json" | tee -a "$OUT"
date -Is > "$MARKER"
date -Is > "$EXP/logs/PARAM_POSE_GO1_DONE"
echo "robot=$ROBOT pose=morfic need_notion_report=1" > "$EXP/logs/MILESTONE_PARAM_${EXP_NAME}"
log "milestone: $EXP_NAME done — update Notion report now"
log "pose param search finished for go1"
