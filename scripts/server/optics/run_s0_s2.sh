#!/usr/bin/env bash
# =============================================================================
#  Optics plan -- S0/S1/S2: correctness, data diagnostics, calibration.
#
#  Everything in this script is CPU-only or runs in seconds on the GPU.  That is
#  deliberate: the docx plan puts "data diagnostics and software correctness
#  before any GPU consumption", and S0-S2 are exactly where a wrong premise is
#  cheapest to catch.  S3 (the training ablations) is a separate script.
#
#  Stages, each skippable and idempotent:
#    S0a  run the P0 regression tests       (model_factory, real raw_lr)
#    S0b  run the operator property tests   (adjoint, FD gradient, degenerate)
#    S0c  audit every checkpoint we intend to reuse under strict loading
#    S1   registration + masks + field diagnostics -> field_diagnostics.json
#    S2   D0->D3 calibration per camera -> camera_calibration.json
#
#  Launch:
#    tmux new -d -s optics_s0s2 'bash scripts/server/optics/run_s0_s2.sh'
#
#  Re-running is safe: every stage writes into its own directory and skips work
#  whose output already exists unless --force is passed.
# =============================================================================
set -uo pipefail

ROOT="${ROOT:-/home/ds/realsr}"
PY="${PY:-/home/ds/miniconda3/envs/harness-qwen/bin/python}"
DATA="${DATA:-$ROOT/data/RealSR(V3)}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$ROOT" || exit 1

# self-heal line endings: this file may have been edited on Windows
find scripts/server/optics -name '*.sh' -exec sed -i 's/\r$//' {} + 2>/dev/null

FORCE=0
[ "${1:-}" = "--force" ] && FORCE=1

LOG="$ROOT/experiments/optics/logs"
OUT="$ROOT/experiments/optics"
mkdir -p "$LOG" "$OUT/s0" "$OUT/s1" "$OUT/s2"

say() { echo; echo "==================== $*  [$(date +%m-%d\ %H:%M:%S)] ===================="; }
fail() { echo "!!! FAILED: $*"; exit 1; }

# -----------------------------------------------------------------------------
# S0a -- P0 correctness regression
# -----------------------------------------------------------------------------
say "S0a model_factory / raw_lr regression"
if ! "$PY" -m diffusion.test_p0_link 2>&1 | tee "$LOG/s0a_p0_link.log"; then
  fail "P0 regression tests did not pass; fix those before anything else"
fi

# -----------------------------------------------------------------------------
# S0b -- operator properties
# -----------------------------------------------------------------------------
say "S0b forward-operator properties"
if ! "$PY" -m diffusion.test_optics_operator 2>&1 | tee "$LOG/s0b_operator.log"; then
  fail "operator does not satisfy its own maths (adjoint / degenerate / FD gradient)"
fi

# -----------------------------------------------------------------------------
# S0c -- strict-load audit of the checkpoints we plan to reuse
# -----------------------------------------------------------------------------
# This is the check that would have caught the optical_cond bug before it cost
# a training run.  It walks every ckpt under experiments/ and reports which ones
# can be rebuilt exactly.
say "S0c strict-load audit of existing checkpoints"
if [ "$FORCE" = "1" ] || [ ! -f "$OUT/s0/ckpt_audit.json" ]; then
  "$PY" scripts/server/optics/audit_ckpts.py \
      --root "$ROOT/experiments" \
      --out "$OUT/s0/ckpt_audit.json" \
      --log "$LOG/s0c_audit.log" \
    || fail "checkpoint audit crashed"
else
  echo "  (exists, skip: $OUT/s0/ckpt_audit.json)"
fi

# -----------------------------------------------------------------------------
# S1 -- registration, reliability masks, field diagnostics
# -----------------------------------------------------------------------------
# Produces, per image pair:
#   shift (2,), quality (1,), m_geo / m_photo (H,W) packed as npz
# and the per-camera / per-spatial-bin summary used to decide whether a
# field-varying PSF has anything to explain at all.
say "S1 registration + masks"
if [ "$FORCE" = "1" ] || [ ! -f "$OUT/s1/field_diagnostics.json" ]; then
  "$PY" scripts/server/optics/build_diagnostics.py \
      --root "$ROOT" --data "$DATA" \
      --out "$OUT/s1" \
      --split train \
    || fail "S1 diagnostics failed"
else
  echo "  (exists, skip: $OUT/s1/field_diagnostics.json)"
fi

# -----------------------------------------------------------------------------
# S2 -- calibration ladder
# -----------------------------------------------------------------------------
# Reads the S1 outputs, fits D0..D3 per camera on train, selects on val, writes
# one json per camera plus a combined file the training script consumes.
say "S2 calibration ladder D0 -> D3"
if [ "$FORCE" = "1" ] || [ ! -f "$OUT/s2/camera_calibration.json" ]; then
  "$PY" scripts/server/optics/calibrate_optics.py \
      --diag-dir "$OUT/s1" \
      --out "$OUT/s2" \
      --cameras canon nikon \
    || fail "S2 calibration failed"
else
  echo "  (exists, skip: $OUT/s2/camera_calibration.json)"
fi

say "S0-S2 complete"
echo "  audit      : $OUT/s0/ckpt_audit.json"
echo "  diagnostics: $OUT/s1/field_diagnostics.json"
echo "  masks      : $OUT/s1/masks/"
echo "  calibration: $OUT/s2/camera_calibration.json"
echo
echo "NEXT: read $OUT/s2/camera_calibration.json"
echo "  - if rung == D0  -> the optics model explains nothing; go straight to C1"
echo "  - if rung == D1  -> field dependence did not pay off; do NOT keep D2/D3"
echo "  - if rung == D2/D3 -> use it for --calib in run_s3_ablations.sh"
echo "Then launch: tmux new -d -s optics_s3 'bash scripts/server/optics/run_s3_ablations.sh'"
