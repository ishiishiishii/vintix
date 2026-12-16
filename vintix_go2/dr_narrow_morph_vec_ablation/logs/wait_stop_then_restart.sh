#!/usr/bin/env bash
# Drain #39 after STOP, then restart with MAX_PARALLEL=1 (skips completed points).
# Note: kill -0 succeeds on zombies; treat Z state as exited.
set -euo pipefail
ROOT="/workspace/vintix_go2/dr_narrow_morph_vec_ablation"
OLD_PID_FILE="$ROOT/logs/pipeline.pid"
OUT="$ROOT/logs/restart_serial.out"
cd /workspace

is_alive() {
  local pid="$1"
  [[ -n "$pid" ]] || return 1
  [[ -d "/proc/$pid" ]] || return 1
  local state
  state="$(awk '{print $3}' "/proc/$pid/stat" 2>/dev/null || true)"
  [[ "$state" != "Z" ]]
}

old_pid="$(cat "$OLD_PID_FILE" 2>/dev/null || true)"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] waiting for old pipeline pid=${old_pid:-none}" | tee -a "$OUT"
if is_alive "${old_pid:-}"; then
  while is_alive "$old_pid"; do
    sleep 30
  done
fi
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] old pipeline exited; clearing STOP and restarting serial" | tee -a "$OUT"
rm -f "$ROOT/STOP"
setsid nohup python -u "$ROOT/run_pipeline.py" > "$ROOT/logs/pipeline.out" 2>&1 &
new_pid=$!
echo "$new_pid" > "$OLD_PID_FILE"
echo "[$(date -u +%Y-%m-%dT%H:%M:%SZ)] restarted pid=$new_pid MAX_PARALLEL=1" | tee -a "$OUT"
