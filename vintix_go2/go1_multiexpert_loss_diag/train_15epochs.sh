#!/usr/bin/env bash
# Re-train #31 multi-expert Vintix for 15 epochs with offline W&B loss logging.
set -euo pipefail
ROOT=/workspace/vintix_go2
SRC="$ROOT/go1_multiexpert_noise_ad"
EXP="$ROOT/go1_multiexpert_loss_diag"
LOG="$EXP/logs/train_15epochs.log"
NAME="go1_multiexpert_300_15epochs"
OUT="$EXP/models/${NAME}"
FINAL="$OUT/${NAME}/0014_epoch"
PY="${PY:-/opt/conda/bin/python}"
mkdir -p "$EXP/logs" "$EXP/models"
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

if [[ ! -d "$SRC/data/go1_multiexpert_300" ]] && [[ ! -d "$SRC/data" ]]; then
  log "ERROR: missing AD data under $SRC/data"
  exit 1
fi
if [[ -d "$FINAL" ]]; then
  log "skip already trained: $FINAL"
  exit 0
fi

export PYTHONPATH="${PYTHONPATH:-}:$ROOT:$ROOT/scripts"
# Force recoverable metrics (loss only goes to wandb).
if [[ -z "${WANDB_MODE:-}" ]]; then
  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    export WANDB_MODE=online
  else
    export WANDB_MODE=offline
  fi
fi
# Prefer offline dir under this experiment for discoverability.
export WANDB_DIR="${WANDB_DIR:-$EXP}"
mkdir -p "$WANDB_DIR"

log "WANDB_MODE=$WANDB_MODE WANDB_DIR=$WANDB_DIR"
log "start Vintix train $NAME (15 epochs, seed=5, same data as #31)"
cd "$ROOT"
PATH="/opt/conda/bin:$PATH" "$PY" -u scripts/train_vintix.py \
  --data_dir "$SRC/data" \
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
  --epochs 15 \
  --save_every 1 \
  --stats_path "$EXP/stats.json" \
  --project Vintix_Go2 \
  --group go1_multiexpert_loss_diag \
  --name "$NAME" \
  --save_dir "$OUT" \
  2>&1 | tee -a "$LOG"
date -Is > "$EXP/logs/TRAIN_15_DONE"
log "TRAIN_15_DONE — next: plot loss from wandb offline + eval mass 1.0 at epochs 5/10/15"
