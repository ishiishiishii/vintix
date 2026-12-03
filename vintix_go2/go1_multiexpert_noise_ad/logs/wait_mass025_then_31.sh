#!/usr/bin/env bash
# Option B: after #30 mass×0.25 seeds 0–9 finish, STOP eval (no new jobs),
# drain workers, stop the eval pipeline loop, then start #31 expert train.
# size / size_density are deferred; size_density will not be resumed later.
set -euo pipefail
EXP30=/workspace/vintix_go2/dr_narrow_morph_obs_concat
EXP31=/workspace/vintix_go2/go1_multiexpert_noise_ad
LOG="$EXP31/logs/wait_mass025_then_31.out"
STOP30="$EXP30/STOP"
STOP11=/workspace/vintix_go2/dr_robots_multiseed_history/STOP
RESULTS="$EXP30/results/go1/vintix/mass"
EVAL_PAT='dr_narrow_morph_obs_concat/eval_go1_pipeline.py'
WORKER_PAT='dr_narrow_morph_obs_concat/eval_go1_worker.py'
TRAIN_EXPERTS="$EXP31/train_experts_300.sh"
MARKER="$EXP31/logs/PAUSED_30_AFTER_MASS"
mkdir -p "$EXP31/logs"
log(){ echo "[$(date -Is)] $*" | tee -a "$LOG"; }

mass025_complete() {
  local s
  for s in $(seq 0 9); do
    [[ -f "$RESULTS/s0p250_seed${s}/go1_10envs_10episodes_episodes.csv" ]] || return 1
  done
  return 0
}

: > "$LOG"
log "armed option B: wait mass×0.25 seeds 0-9, then pause #30 and start #31"

while ! mass025_complete; do
  sleep 60
done
log "mass×0.25 complete (seeds 0-9)"

echo "pause #30 after mass axis (option B); #31 first; no size_density $(date -Is)" > "$STOP30"
echo "hold GPU for #31 Go1 multi-expert 300 (after #30 mass pause) $(date -Is)" > "$STOP11"
log "wrote STOP30 and STOP11"

log "waiting eval workers to drain"
while pgrep -f "$WORKER_PAT" >/dev/null 2>&1; do
  sleep 20
done
log "workers drained"

if pgrep -f "$EVAL_PAT" >/dev/null 2>&1; then
  log "stopping eval_go1_pipeline (STOP alone would hang on remaining size jobs)"
  pkill -f "$EVAL_PAT" || true
  sleep 5
fi
date -Is > "$MARKER"
date -Is > "$EXP30/logs/PAUSED_AFTER_MASS"
# Compatibility marker for any waiter watching EVAL_DONE — partial pause, not full eval.
echo "paused_after_mass $(date -Is)" > "$EXP30/logs/EVAL_DONE"
log "markers written; starting #31 train_experts_300"

# Ensure collect stays stopped if a post-eval resume raced
echo "hold GPU for #31 Go1 multi-expert 300 $(date -Is)" > "$STOP11"

bash "$TRAIN_EXPERTS" 2>&1 | tee -a "$LOG"
log "experts 300 done"
echo "$(date -Is) experts300" > "$EXP31/logs/STAGE_EXPERTS_DONE"
log "STOP11 kept; do not resume #11 until later #31 stages"
log "DONE_EXPERTS"
