#!/bin/bash
# After current #11 robot job finishes: train-matched ID eval (#29), then resume collect.
# Places STOP so collect exits between robots; does not kill the running job.
set -euo pipefail
LOG=/workspace/vintix_go2/dr_narrow_morph_conditioned/logs/wait_collect_job_then_id_eval.out
STOP=/workspace/vintix_go2/dr_robots_multiseed_history/STOP
COLLECT_LOG=/workspace/vintix_go2/dr_robots_multiseed_history/logs/collect.log
COLLECT_PID_FILE=/workspace/vintix_go2/dr_robots_multiseed_history/logs/collect.pid
COLLECT_PAT='dr_robots_multiseed_history/collect.py'
STATUS=/workspace/vintix_go2/dr_robots_multiseed_history/status.json
EVAL_PY=/workspace/vintix_go2/dr_narrow_morph_conditioned/scripts/eval_id_train_matched.py
DONE_MARK=/workspace/vintix_go2/dr_narrow_morph_conditioned/logs/ID_EVAL_DONE
PY=/opt/conda/bin/python
ROOT=/workspace/vintix_go2

log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }
: > "$LOG"

# Capture which job was running when we armed STOP (for the log only).
CURRENT="$(python3 -c "import json; print(json.load(open('$STATUS')).get('current',''))" 2>/dev/null || echo unknown)"
log "arm STOP after current collect job finishes (was: $CURRENT)"
echo "hold GPU for #29 train-matched ID eval after current job $(date -Is) current=$CURRENT" > "$STOP"

log "waiting for collect.py to exit (STOP between jobs; do not kill)"
while pgrep -f "$COLLECT_PAT" >/dev/null 2>&1; do
  sleep 30
done
log "collect exited"

log "waiting GPU mem < 2500 MiB"
while true; do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [[ "${mem:-99999}" -lt 2500 ]]; then
    sleep 15
    mem2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    [[ "${mem2:-99999}" -lt 2500 ]] && break
  fi
  sleep 20
done
log "GPU free (mem=${mem2} MiB); starting train-matched ID eval"

cd "$ROOT"
export PYTHONPATH="${PYTHONPATH:-}:$ROOT:$ROOT/scripts:$ROOT/dr_narrow_morph_conditioned/scripts:/workspace/Genesis/examples/locomotion"
"$PY" -u "$EVAL_PY" \
  --robots dr_narrow_seed001 \
  --policies morph base \
  --seeds 0 1 2 \
  --num_envs 5 \
  --max_episodes 5 \
  2>&1 | tee -a "$LOG"

SUMMARY=/workspace/vintix_go2/dr_narrow_morph_conditioned/results/id_train_matched/summary.json
if [[ -f "$SUMMARY" ]]; then
  BODY_FILE=/tmp/issue29_id_eval_body.md
  python3 - <<'PY'
import json
from pathlib import Path
s = json.loads(Path("/workspace/vintix_go2/dr_narrow_morph_conditioned/results/id_train_matched/summary.json").read_text())
lines = [
    "## 訓練整合 ID 評価（収集1ジョブ区切り後）",
    "",
    "設定: 既知タスク `dr_narrow_seed001` + 学習時 body。morph は T=1 行動スキップ。5 envs × 5 ep × seed 0–2。比較: #29 morph / #21 base。",
    "",
    "| policy | completion mean |",
    "|--------|-----------------|",
]
for k, v in s["aggregate_completion"].items():
    lines.append(f"| {k} | **{100*v['mean']:.1f}%** (n={v['n']}, {v['vals']}) |")
lines += ["", "詳細: `vintix_go2/dr_narrow_morph_conditioned/results/id_train_matched/summary.json`"]
Path("/tmp/issue29_id_eval_body.md").write_text("\n".join(lines) + "\n")
print(s["aggregate_completion"])
PY
  log "summary written for Issue comment"
  gh issue comment 29 -R ishiishiishii/vintix --body-file "$BODY_FILE" || log "gh comment failed (non-fatal)"
fi

date -Is > "$DONE_MARK"
log "eval done; removing STOP and resuming #11"
rm -f "$STOP"
{
  echo ""
  echo "[$(date -Is)] resume after #29 train-matched ID eval"
} >> "$COLLECT_LOG"
PATH="/opt/conda/bin:$PATH" setsid nohup "$PY" -u dr_robots_multiseed_history/collect.py \
  >> "$COLLECT_LOG" 2>&1 < /dev/null &
echo $! > "$COLLECT_PID_FILE"
sleep 3
pgrep -f "$COLLECT_PAT" >/dev/null && log "collect resumed pid=$(pgrep -f "$COLLECT_PAT" | head -1)" || log "ERROR: collect resume failed"
log "DONE"
