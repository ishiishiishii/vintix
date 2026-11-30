#!/bin/bash
# After #11 seed5 completes: STOP collect (between jobs), free GPU, mark READY for #29 train.
set -euo pipefail
STATUS=/workspace/vintix_go2/dr_robots_multiseed_history/status.json
STOP=/workspace/vintix_go2/dr_robots_multiseed_history/STOP
READY=/workspace/vintix_go2/dr_narrow_morph_conditioned/logs/seed5_done_ready_for_train.txt
LOG=/workspace/vintix_go2/dr_narrow_morph_conditioned/logs/wait_seed5.out
COLLECT_PAT='dr_robots_multiseed_history/collect.py'
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }
: > "$LOG"
log "waiting for seed5 done==100"
while true; do
  done5=$(python3 -c "import json; print(json.load(open('$STATUS')).get('by_seed',{}).get('5',{}).get('done',0))" 2>/dev/null || echo 0)
  if [[ "$done5" -ge 100 ]]; then
    log "seed5 done=$done5"
    break
  fi
  sleep 120
done
log "placing STOP after current job"
printf 'seed5 done; free GPU for #29 morph-conditioned AD %s\n' "$(date -Is)" > "$STOP"
while pgrep -f "$COLLECT_PAT" >/dev/null 2>&1; do sleep 30; done
log "collect exited"
{
  echo "READY_AT=$(date -Is)"
  echo "ISSUE=29"
  echo "ACTION=start_dr_narrow_morph_conditioned_train"
  echo "NOTE=resume #11 collect after train/eval window"
} > "$READY"
log "wrote $READY — agent should start #29 training then resume collect"
gh issue comment 29 -R ishiishiishii/vintix --body "シード5完了。STOP で収集を区切り、GPU 空き。#29 学習開始可（マーカー: \`dr_narrow_morph_conditioned/logs/seed5_done_ready_for_train.txt\`）。" || true
