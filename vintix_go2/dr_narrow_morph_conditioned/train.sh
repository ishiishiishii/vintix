#!/usr/bin/env bash
# Train morph-conditioned Vintix (#29). Same data/hparams as #21 + body_conditioning.
# Prefer /opt/conda/bin/python (pyrallis etc.). Do not start while #11 holds the GPU.
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
EXP="$ROOT/dr_narrow_morph_conditioned"
LOGDIR="$EXP/logs"
NAME="dr_narrow_morph_5epochs"
OUT="$EXP/models/${NAME}"
FINAL="$OUT/${NAME}/0004_epoch"
READY="$EXP/logs/seed5_done_ready_for_train.txt"
PY="${PY:-/opt/conda/bin/python}"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT:$ROOT/scripts"
export WANDB_MODE="${WANDB_MODE:-disabled}"
mkdir -p "$LOGDIR" "$EXP/models" "$EXP/configs"

if [[ ! -f "$EXP/configs/body_params.json" ]]; then
  echo "[build] body_params.json"
  "$PY" -u "$EXP/scripts/build_body_params.py"
fi

# Reuse #21 dataset builder (shared success 65 / data layout)
"$PY" -u "$ROOT/dr_narrow_vintix_bodyscale/build_dataset.py"

if [[ -d "$FINAL" ]]; then
  echo "[skip] already trained: $FINAL"
  exit 0
fi

if [[ ! -f "$READY" ]]; then
  echo "[refuse] missing $READY — wait until GPU is free / READY marker exists"
  exit 2
fi

echo "[train] $NAME -> $OUT (body_conditioning) py=$PY"
"$PY" -u scripts/train_vintix.py \
  --data_dir data \
  --dataset_config_paths "[\"dr_narrow_vintix_bodyscale/configs/dr_narrow_success_dataset.yaml\"]" \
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
  --group dr_narrow_morph \
  --name "$NAME" \
  --save_dir "$OUT" \
  --body_conditioning true \
  --body_params_path "$EXP/configs/body_params.json" \
  2>&1 | tee "$LOGDIR/train_${NAME}.log"
