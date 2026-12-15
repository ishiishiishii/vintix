#!/usr/bin/env bash
# #32: short expert-quality eval for robots supported by eval_expert_quality.py.
# A1 / Mini Cheetah are NOT in that script's robot map yet — skip with a note.
set -euo pipefail
ROOT=/workspace
OUT_DIR="$ROOT/vintix_go2/expert_quality_survey/results"
LOG="$ROOT/vintix_go2/expert_quality_survey/logs/run_existing4_speed_ratio.out"
mkdir -p "$OUT_DIR" "$ROOT/vintix_go2/expert_quality_survey/logs"

run_one() {
  local robot="$1" model="$2"
  local out="$OUT_DIR/${robot}_speed_ratio.json"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] start $robot model=$model"
  python "$ROOT/vintix_go2/robot_eval_expansion/eval_expert_quality.py" \
    --robot "$robot" \
    --model_path "$model" \
    --cmd_vx 0.5 \
    --num_envs 10 \
    --rollout_steps 1000 \
    --out_json "$out"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] done $robot -> $out"
}

{
  run_one go1 "$ROOT/Genesis/logs/go1-walking/model_2000.pt"
  run_one go2 "$ROOT/Genesis/logs/go2-walking/model_300.pt"
  echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] EXISTING4_PARTIAL_DONE (go1+go2). a1/minicheetah need script support + valid ckpt paths."
} 2>&1 | tee -a "$LOG"
