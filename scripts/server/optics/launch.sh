#!/usr/bin/env bash
# =============================================================================
#  Optics plan -- one entry point, strictly serial, at most one instance.
#
#  Why a lock file and not `tmux has-session`
#  -----------------------------------------
#  `tmux has-session -t NAME` is a PREFIX match. A waiter checking for `optics`
#  also matches `optics_s3`, and a script checking for its own name matches
#  itself -- the deadlock this repo already hit once in run_baselines2.sh.
#  Padding names and using `-t '=name'` helps, but the only airtight guard is an
#  atomic mkdir, which also survives tmux sessions dying unexpectedly.
#
#  Launch:
#    bash scripts/server/optics/launch.sh            # full chain
#    bash scripts/server/optics/launch.sh quick      # fast S3 arms
#    bash scripts/server/optics/launch.sh s0s2      # diagnostics only
#
#  Monitor:
#    tmux attach -t optics ; tail -f experiments/optics/logs/chain.log
# =============================================================================
set -uo pipefail

ROOT="${ROOT:-/home/ds/realsr}"
cd "$ROOT" || exit 1

MODE="${1:-full}"
LOCK="$ROOT/experiments/optics/.chain.lock"
LOGD="$ROOT/experiments/optics/logs"
mkdir -p "$LOGD"

# atomic lock: mkdir fails if the directory already exists
if ! mkdir "$LOCK" 2>/dev/null; then
  PID=$(cat "$LOCK/pid" 2>/dev/null || echo "?")
  echo "a chain is already running (pid $PID)."
  echo "  if that is stale: rm -rf '$LOCK'"
  exit 0
fi
cleanup() { rm -rf "$LOCK"; }
trap cleanup EXIT INT TERM

echo $$ > "$LOCK/pid"
echo "chain started: mode=$MODE pid=$$ [$(date)]"

# kill only our own past sessions, by exact name
for S in optics_s0s2 optics_s3; do
  tmux has-session -t "=$S" 2>/dev/null && tmux kill-session -t "=$S"
done

run_stage() {
  local NAME="$1"; local CMD="$2"
  echo
  echo "#################### STAGE $NAME [$(date +%m-%d\ %H:%M:%S)] ####################"
  if ! eval "$CMD" 2>&1 | tee -a "$LOGD/chain_$NAME.log"; then
    echo "#################### STAGE $NAME FAILED ####################"
    return 1
  fi
  echo "#################### STAGE $NAME OK ####################"
}

case "$MODE" in
  s0s2)
    run_stage s0s2 "bash scripts/server/optics/run_s0_s2.sh"
    ;;
  quick)
    run_stage s0s2 "bash scripts/server/optics/run_s0_s2.sh" &&
    run_stage s3   "bash scripts/server/optics/run_s3_ablations.sh quick"
    ;;
  full|*)
    run_stage s0s2 "bash scripts/server/optics/run_s0_s2.sh" &&
    run_stage s3   "bash scripts/server/optics/run_s3_ablations.sh full"
    ;;
esac

RC=$?
echo
if [ $RC -eq 0 ]; then
  echo "chain complete. results: experiments/optics/"
  echo "  s0/ckpt_audit.json          which checkpoints rebuild exactly"
  echo "  s1/field_diagnostics.json   registration + edge degradation profile"
  echo "  s2/camera_calibration.json  fitted rung per camera"
  echo "  s3/*/eval_official/         per-arm official numbers"
else
  echo "chain stopped with status $RC -- see $LOGD/"
fi
exit $RC
