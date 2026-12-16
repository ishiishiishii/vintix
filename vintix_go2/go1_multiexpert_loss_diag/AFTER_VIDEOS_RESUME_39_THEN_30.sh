#!/usr/bin/env bash
# After mass demo videos finish: resume #39, then arm #30 extra-epoch waiter.
set -euo pipefail
EXP=/workspace/vintix_go2/go1_multiexpert_loss_diag
ABL=/workspace/vintix_go2/dr_narrow_morph_vec_ablation
MORPH=/workspace/vintix_go2/dr_narrow_morph_obs_concat
LOG="$EXP/logs/after_videos_resume.out"
mkdir -p "$EXP/logs"
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

log "wait for record_mass_demo_videos to finish"
while pgrep -f 'record_mass_demo_videos.py' >/dev/null 2>&1; do sleep 30; done
log "videos done"

# Resume #39
if [[ -f "$ABL/STOP" ]]; then
  rm -f "$ABL/STOP"
  log "removed STOP"
fi
if ! pgrep -f 'dr_narrow_morph_vec_ablation/run_pipeline.py' >/dev/null 2>&1; then
  log "restart #39 serial pipeline"
  setsid nohup /opt/conda/bin/python -u "$ABL/run_pipeline.py" \
    > "$ABL/logs/pipeline.out" 2>&1 < /dev/null &
  echo $! > "$ABL/logs/pipeline.pid"
  log "pipeline pid=$(cat "$ABL/logs/pipeline.pid")"
else
  log "#39 already running"
fi

# Arm #30 extra epochs after #39 completes
chmod +x "$MORPH/run_extra_epochs_after_39.sh"
setsid nohup bash "$MORPH/run_extra_epochs_after_39.sh" \
  > "$MORPH/logs/extra_epochs_after_39_nohup.out" 2>&1 < /dev/null &
echo $! > "$MORPH/logs/extra_epochs_after_39.pid"
log "armed #30 extra-epoch waiter pid=$(cat "$MORPH/logs/extra_epochs_after_39.pid")"
log "DONE orchestration"
