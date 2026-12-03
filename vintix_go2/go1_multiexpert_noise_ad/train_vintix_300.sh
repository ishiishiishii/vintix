#!/usr/bin/env bash
# Train Vintix on multi-expert 300 AD data (same protocol as go1_data1M_5epochs).
# Run after COLLECT_300_DONE.
set -euo pipefail
ROOT=/workspace/vintix_go2
EXP="$ROOT/go1_multiexpert_noise_ad"
LOG="$EXP/logs/train_vintix_300.log"
NAME="go1_multiexpert_300_5epochs"
OUT="$EXP/models/${NAME}"
FINAL="$OUT/${NAME}/0004_epoch"
PY="${PY:-/opt/conda/bin/python}"
mkdir -p "$EXP/logs" "$EXP/models"
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

if [[ ! -f "$EXP/logs/COLLECT_300_DONE" ]]; then
  log "ERROR: COLLECT_300_DONE missing"
  exit 1
fi
if [[ -d "$FINAL" ]]; then
  log "skip already trained: $FINAL"
  exit 0
fi

export PYTHONPATH="${PYTHONPATH:-}:$ROOT:$ROOT/scripts"
export WANDB_MODE="${WANDB_MODE:-disabled}"
log "start Vintix train $NAME"
cd "$ROOT"
PATH="/opt/conda/bin:$PATH" "$PY" -u scripts/train_vintix.py \
  --data_dir "$EXP/data" \
  --dataset_config_paths "[\"go1_multiexpert_noise_ad/configs/go1_multiexpert_300_dataset.yaml\"]" \
  --context_len 2048 \
  --trajectory_sparsity 128 \
  --lr 0.0003 \
  --weight_decay 0.1 \
  --precision bf16 \
  --grad_accum_steps 8 \
  --warmup_ratio 0.005 \
  --batch_size 8 \
  --seed 5 \
  --epochs 5 \
  --save_every 1 \
  --stats_path "$EXP/stats.json" \
  --project Vintix_Go2 \
  --group go1_multiexpert_noise_ad \
  --name "$NAME" \
  --save_dir "$OUT" \
  2>&1 | tee -a "$LOG"
date -Is > "$EXP/logs/TRAIN_300_DONE"
log "TRAIN_300_DONE"
