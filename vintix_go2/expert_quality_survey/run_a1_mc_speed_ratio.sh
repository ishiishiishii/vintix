#!/usr/bin/env bash
# #32: A1 / Mini Cheetah speed-ratio via experiment-dir wrapper (no shared map edit).
set -euo pipefail
ROOT=/workspace
OUT_DIR="$ROOT/vintix_go2/expert_quality_survey/results"
LOG="$ROOT/vintix_go2/expert_quality_survey/logs/run_a1_mc_speed_ratio.out"
PY="$ROOT/vintix_go2/expert_quality_survey/eval_speed_ratio_a1_mc.py"
mkdir -p "$OUT_DIR" "$ROOT/vintix_go2/expert_quality_survey/logs"

run_one() {
  local robot="$1" model="$2"
  local out="$OUT_DIR/${robot}_speed_ratio.json"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start $robot model=$model"
  python "$PY" \
    --robot "$robot" \
    --model_path "$model" \
    --cmd_vx 0.5 \
    --num_envs 10 \
    --rollout_steps 1000 \
    --out_json "$out"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] done $robot -> $out"
}

{
  run_one a1 "$ROOT/Genesis/logs/a1-walking/model_350.pt"
  run_one minicheetah "$ROOT/Genesis/logs/minicheetah-walking/model_2990.pt"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] A1_MC_SPEED_RATIO_DONE"
} 2>&1 | tee "$LOG"
