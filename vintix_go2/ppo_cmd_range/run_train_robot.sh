#!/usr/bin/env bash
# Train one robot with ±1 m/s ±1 m/s ±1 rad/s commands, 1000 iters, 4096 envs.
set -euo pipefail
ROBOT="${1:?robot type e.g. go2}"
EXP_NAME="${2:-${ROBOT}-walking-cmdpm1}"
MAX_ITERS="${MAX_ITERS:-1000}"
NUM_ENVS="${NUM_ENVS:-4096}"
SEED="${SEED:-1}"
SAVE_INTERVAL="${SAVE_INTERVAL:-100}"
PY="${PY:-/opt/conda/bin/python}"
LOCO=/workspace/Genesis/examples/locomotion
LOG_ROOT=/workspace/Genesis/logs
EXP=/workspace/vintix_go2/ppo_cmd_range
mkdir -p "$EXP/logs" "$LOG_ROOT"
LOG="$EXP/logs/train_${EXP_NAME}.log"

echo "[$(date -Is)] train start robot=$ROBOT exp=$EXP_NAME max_iters=$MAX_ITERS B=$NUM_ENVS" | tee -a "$LOG"
cd /workspace/Genesis
# TensorBoard metrics remain under Genesis/logs/<exp_name>
"$PY" -u "$LOCO/train.py" \
  -e "$EXP_NAME" \
  -r "$ROBOT" \
  -B "$NUM_ENVS" \
  --max_iterations "$MAX_ITERS" \
  --seed "$SEED" \
  --cmd_vx_range -1.0 1.0 \
  --cmd_vy_range -1.0 1.0 \
  --cmd_yaw_range -1.0 1.0 \
  --save_interval "$SAVE_INTERVAL" \
  --save_one_based \
  2>&1 | tee -a "$LOG"
echo "[$(date -Is)] train finished robot=$ROBOT" | tee -a "$LOG"
date -Is > "$EXP/logs/TRAIN_${EXP_NAME}_DONE"
