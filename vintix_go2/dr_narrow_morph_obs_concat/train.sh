#!/usr/bin/env bash
# #30: morph via observation concat (no dedicated body encoder / prefix token).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
EXP="$ROOT/dr_narrow_morph_obs_concat"
LOGDIR="$EXP/logs"
NAME="dr_narrow_morph_obs_concat_5epochs"
OUT="$EXP/models/${NAME}"
FINAL="$OUT/${NAME}/0004_epoch"
READY="$EXP/logs/ready_for_train.txt"
PY="${PY:-/opt/conda/bin/python}"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT:$ROOT/scripts"
export WANDB_MODE="${WANDB_MODE:-disabled}"
mkdir -p "$LOGDIR" "$EXP/models" "$EXP/configs"

if [[ ! -f "$EXP/configs/body_params.json" ]]; then
  echo "missing body_params.json"; exit 1
fi

# Same success-65 dataset layout as #21/#29
"$PY" -u "$ROOT/dr_narrow_vintix_bodyscale/build_dataset.py"

if [[ -d "$FINAL" ]]; then
  echo "[skip] already trained: $FINAL"
  exit 0
fi

if [[ ! -f "$READY" ]]; then
  echo "[refuse] missing $READY"
  exit 2
fi

echo "[train] $NAME -> $OUT (obs_body_concat) py=$PY"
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
  --group dr_narrow_morph_obs_concat \
  --name "$NAME" \
  --save_dir "$OUT" \
  --obs_body_concat true \
  --body_params_path "$EXP/configs/body_params.json" \
  2>&1 | tee "$LOGDIR/train_${NAME}.log"
