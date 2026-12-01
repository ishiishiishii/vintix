#!/bin/bash
# After current #11 job: train #30 obs-concat morph, then resume collect.
set -euo pipefail
LOG=/workspace/vintix_go2/dr_narrow_morph_obs_concat/logs/wait_collect_job_then_train.out
STOP=/workspace/vintix_go2/dr_robots_multiseed_history/STOP
COLLECT_LOG=/workspace/vintix_go2/dr_robots_multiseed_history/logs/collect.log
COLLECT_PID_FILE=/workspace/vintix_go2/dr_robots_multiseed_history/logs/collect.pid
COLLECT_PAT='dr_robots_multiseed_history/collect.py'
STATUS=/workspace/vintix_go2/dr_robots_multiseed_history/status.json
READY=/workspace/vintix_go2/dr_narrow_morph_obs_concat/logs/ready_for_train.txt
TRAIN=/workspace/vintix_go2/dr_narrow_morph_obs_concat/train.sh
PY=/opt/conda/bin/python
ROOT=/workspace/vintix_go2
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }
: > "$LOG"
CURRENT="$(python3 -c "import json; print(json.load(open('$STATUS')).get('current',''))" 2>/dev/null || echo unknown)"
log "arm STOP after current collect job (was: $CURRENT) for #30 train"
echo "hold GPU for #30 obs-concat train after current job $(date -Is) current=$CURRENT" > "$STOP"
log "waiting for collect.py to exit"
while pgrep -f "$COLLECT_PAT" >/dev/null 2>&1; do sleep 30; done
log "collect exited; waiting GPU mem < 2500"
while true; do
  mem=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
  if [[ "${mem:-99999}" -lt 2500 ]]; then
    sleep 15
    mem2=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits | head -1 | tr -d ' ')
    [[ "${mem2:-99999}" -lt 2500 ]] && break
  fi
  sleep 20
done
date -Is > "$READY"
log "GPU free; starting #30 train"
cd "$ROOT"
bash "$TRAIN" 2>&1 | tee -a "$LOG"
log "train finished; resume #11"
rm -f "$STOP"
{
  echo ""
  echo "[$(date -Is)] resume after #30 obs-concat train"
} >> "$COLLECT_LOG"
PATH="/opt/conda/bin:$PATH" setsid nohup "$PY" -u dr_robots_multiseed_history/collect.py \
  >> "$COLLECT_LOG" 2>&1 < /dev/null &
echo $! > "$COLLECT_PID_FILE"
sleep 3
pgrep -f "$COLLECT_PAT" >/dev/null && log "collect resumed" || log "ERROR resume failed"
log "DONE"
