#!/bin/bash
# After #29 train finishes: run Go1 eval, then resume #11 collect.
# Safe to start while train is still running (polls for 0004_epoch).
set -euo pipefail
LOG=/workspace/vintix_go2/dr_narrow_morph_conditioned/logs/wait_train_then_eval_resume.out
MODEL=/workspace/vintix_go2/dr_narrow_morph_conditioned/models/dr_narrow_morph_5epochs/dr_narrow_morph_5epochs/0004_epoch
TRAIN_PAT='scripts/train_vintix.py.*dr_narrow_morph'
EVAL=/workspace/vintix_go2/dr_narrow_morph_conditioned/run_eval_and_report.sh
STOP=/workspace/vintix_go2/dr_robots_multiseed_history/STOP
COLLECT_LOG=/workspace/vintix_go2/dr_robots_multiseed_history/logs/collect.log
COLLECT_PID_FILE=/workspace/vintix_go2/dr_robots_multiseed_history/logs/collect.pid
COLLECT_PAT='dr_robots_multiseed_history/collect.py'
PY=/opt/conda/bin/python
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }
: > "$LOG"
log "waiting for morph train checkpoint $MODEL"
while [[ ! -d "$MODEL" ]]; do
  sleep 60
done
log "checkpoint present; waiting train process to exit"
while pgrep -f "$TRAIN_PAT" >/dev/null 2>&1; do sleep 30; done
log "train exited; waiting GPU mem < 2500"
while true; do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [[ "${mem:-99999}" -lt 2500 ]]; then
    sleep 15
    mem2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    [[ "${mem2:-99999}" -lt 2500 ]] && break
  fi
  sleep 20
done
log "GPU free (mem=${mem2} MiB); starting eval"
# Keep #11 stopped during eval
if [[ ! -f "$STOP" ]]; then
  echo "autopilot: hold GPU for #29 Go1 eval $(date -Is)" > "$STOP"
fi
bash "$EVAL" 2>&1 | tee -a "$LOG"
log "eval done; removing STOP and resuming #11"
rm -f "$STOP"
{
  echo ""
  echo "[$(date -Is)] resume after #29 morph train+eval window"
} >> "$COLLECT_LOG"
cd /workspace/vintix_go2
PATH="/opt/conda/bin:$PATH" setsid nohup "$PY" -u dr_robots_multiseed_history/collect.py \
  >> "$COLLECT_LOG" 2>&1 < /dev/null &
echo $! > "$COLLECT_PID_FILE"
sleep 3
pgrep -f "$COLLECT_PAT" >/dev/null && log "collect resumed pid=$(pgrep -f "$COLLECT_PAT" | head -1)" || log "ERROR: collect resume failed"
log "DONE"
