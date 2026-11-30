#!/bin/bash
# After current #11 robot job finishes (STOP already placed), free GPU and start #29.
set -euo pipefail
LOG=/workspace/vintix_go2/dr_narrow_morph_conditioned/logs/wait_current_job.out
READY=/workspace/vintix_go2/dr_narrow_morph_conditioned/logs/seed5_done_ready_for_train.txt
STOP=/workspace/vintix_go2/dr_robots_multiseed_history/STOP
COLLECT_LOG=/workspace/vintix_go2/dr_robots_multiseed_history/logs/collect.log
COLLECT_PID_FILE=/workspace/vintix_go2/dr_robots_multiseed_history/logs/collect.pid
COLLECT_PAT='dr_robots_multiseed_history/collect.py'
TRAIN=/workspace/vintix_go2/dr_narrow_morph_conditioned/train.sh
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }
: > "$LOG"
log "STOP present; waiting for collect.py to exit after current robot"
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
log "GPU free (mem=${mem2} MiB)"
{
  echo "READY_AT=$(date -Is)"
  echo "ISSUE=29"
  echo "TRIGGER=after_current_collect_job_not_seed5_100"
} > "$READY"
gh issue comment 29 -R ishiishiishii/vintix --body "現ジョブ完了で収集を区切りました（シード5の100待ちではない）。GPU 空き。#29 学習を開始します。" || true
if [[ -x "$TRAIN" ]]; then
  log "starting train.sh"
  cd /workspace/vintix_go2/dr_narrow_morph_conditioned
  bash "$TRAIN" 2>&1 | tee -a "$LOG"
  train_rc=${PIPESTATUS[0]}
  log "train.sh exit=$train_rc"
else
  log "ERROR: train.sh missing"
  exit 1
fi
# resume collect
log "removing STOP and resuming #11"
rm -f "$STOP"
{
  echo ""
  echo "[$(date -Is)] resume after #29 morph-conditioned train window"
} >> "$COLLECT_LOG"
cd /workspace/vintix_go2
PATH="/opt/conda/bin:$PATH" setsid nohup /opt/conda/bin/python -u dr_robots_multiseed_history/collect.py \
  >> "$COLLECT_LOG" 2>&1 < /dev/null &
echo $! > "$COLLECT_PID_FILE"
sleep 3
pgrep -f "$COLLECT_PAT" >/dev/null && log "collect resumed" || log "ERROR: collect resume failed"
log "DONE"
