#!/usr/bin/env bash
# #40: obs-body-concat with mass_only body mask (length dims fixed to train mean).
# Do NOT launch until Issue #40 leaves needs-decision (GPU estimate ~16 h train).
set -euo pipefail
cd "$(dirname "$0")/.."
ROOT="$(pwd)"
EXP="$ROOT/dr_narrow_morph_mass_only"
SRC30="$ROOT/dr_narrow_morph_obs_concat"
LOGDIR="$EXP/logs"
NAME="dr_narrow_morph_mass_only_5epochs"
OUT="$EXP/models/${NAME}"
FINAL="$OUT/${NAME}/0004_epoch"
BODY="$EXP/configs/body_params_mass_only.json"
STATS="$EXP/stats.json"
PY="${PY:-/opt/conda/bin/python}"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT:$ROOT/scripts"
# Prefer online if key present; otherwise offline. Never default to disabled.
if [[ -z "${WANDB_MODE:-}" ]]; then
  if [[ -n "${WANDB_API_KEY:-}" ]]; then
    export WANDB_MODE=online
  else
    export WANDB_MODE=offline
  fi
fi
mkdir -p "$LOGDIR" "$EXP/models" "$EXP/configs"

if [[ ! -f "$BODY" ]]; then
  echo "[refuse] missing $BODY — run scripts/build_mass_only_body_params.py first"
  exit 1
fi

# Reuse #30 stats (same obs layout; body dims still 8)
if [[ ! -f "$STATS" ]]; then
  if [[ -f "$SRC30/stats.json" ]]; then
    cp -a "$SRC30/stats.json" "$STATS"
    echo "[stats] copied from #30 -> $STATS"
  else
    echo "[refuse] missing stats.json"; exit 1
  fi
fi

# Same success-65 dataset layout as #21/#29/#30
"$PY" -u "$ROOT/dr_narrow_vintix_bodyscale/build_dataset.py"

if [[ -d "$FINAL" ]]; then
  echo "[skip] already trained: $FINAL"
  exit 0
fi

echo "[train] $NAME -> $OUT (obs_body_concat + mass_only mask) WANDB_MODE=$WANDB_MODE py=$PY"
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
  --stats_path "$STATS" \
  --project Vintix_Go2 \
  --group dr_narrow_morph_mass_only \
  --name "$NAME" \
  --save_dir "$OUT" \
  --obs_body_concat true \
  --body_params_path "$BODY" \
  2>&1 | tee "$LOGDIR/train_${NAME}.log"
