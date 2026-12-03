#!/usr/bin/env bash
# Train Go1 PPO experts seed02–10 to model_300.pt (max_iterations=301).
# seed01 = existing Genesis/logs/go1-walking/model_300.pt (not retrained).
set -euo pipefail
ROOT=/workspace
EXP=/workspace/vintix_go2/go1_multiexpert_noise_ad
LOG="$EXP/logs/train_experts_300.log"
PY="${PY:-/opt/conda/bin/python}"
TRAIN="$ROOT/Genesis/examples/locomotion/train.py"
mkdir -p "$EXP/logs"
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

log "start training Go1 experts seed02-10 (301 iter → model_300.pt)"
cd "$ROOT/Genesis"
for seed in $(seq 2 10); do
  tag=$(printf '%02d' "$seed")
  exp_name="go1-walking-seed${tag}"
  ckpt="$ROOT/Genesis/logs/${exp_name}/model_300.pt"
  if [[ -f "$ckpt" ]]; then
    log "skip seed${tag}: already have $ckpt"
    continue
  fi
  log "train seed${tag} → logs/${exp_name}"
  PATH="/opt/conda/bin:$PATH" "$PY" -u "$TRAIN" \
    -e "$exp_name" \
    -r go1 \
    --max_iterations 301 \
    --seed "$seed" \
    2>&1 | tee -a "$LOG"
  if [[ ! -f "$ckpt" ]]; then
    log "ERROR: missing $ckpt after train"
    exit 1
  fi
  log "ok seed${tag}"
done
date -Is > "$EXP/logs/EXPERTS_300_DONE"
log "all experts ready"
