#!/usr/bin/env bash
# =============================================================================
#  Optics plan -- S3: the ablation matrix, run SERIALLY.
#
#  Matrix (docs/PLAN_OPTICS.md section 8), one free variable per arm:
#
#    R0  reproduce the frozen b64 baseline       -> must match the ledger
#    C1  prediction-independent registration     -> offline masks, no new params
#    C2  per-camera calibrated PSF (D1)          -> L_forward only
#    C3  C2 + lambda_phys single-factor scan     -> {0.02, 0.05, 0.10}
#    C4  C2 + calibrated DCP at inference        -> needs wd_dcp to accept --calib
#    C5  C1 + C3 + C4 combined                   -> only if each passed alone
#
#  Hard rules this script enforces rather than documents:
#    * serial: one training at a time, waiting for the GPU to drain
#    * identical data / split / seed / step budget across arms
#    * R0 is a GATE: if it does not reproduce the ledger, nothing else runs
#    * each arm records grad_ratio so lambda is chosen by measurement
#
#  Launch:
#    tmux new -d -s optics_s3 'bash scripts/server/optics/run_s3_ablations.sh'
#    tmux new -d -s optics_s3 'bash scripts/server/optics/run_s3_ablations.sh quick'
# =============================================================================
set -uo pipefail

ROOT="${ROOT:-/home/ds/realsr}"
PY="${PY:-/home/ds/miniconda3/envs/harness-qwen/bin/python}"
DATA="${DATA:-$ROOT/data/RealSR(V3)}"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$ROOT" || exit 1
find scripts/server/optics -name '*.sh' -exec sed -i 's/\r$//' {} + 2>/dev/null

MODE="${1:-full}"          # full | quick
LOG="$ROOT/experiments/optics/logs"
OUT="$ROOT/experiments/optics/s3"
CALIB="$ROOT/experiments/optics/s2"
mkdir -p "$LOG" "$OUT"

if [ "$MODE" = "quick" ]; then
  STEPS=1500; EVAL_EVERY=500
else
  STEPS=10000; EVAL_EVERY=1000
fi

# baseline recipe -- the frozen b64 delivery config, unchanged
# NOTE: the optimiser is `--optimizer muon`, not `--muon`.  There is no --muon
# flag, and argparse rejects the abbreviation as ambiguous because --muon-lr,
# --muon-momentum, --muon-ns-steps and --muon-aux-lr all share the prefix.
BASE_ARGS="--backbone unet --base 64 --mult 1,2,4,4 --native-lr 0 \
  --objective reg --residual 1 --lr-patch 64 --batch 128 \
  --lr 3e-4 --warmup 200 --dwt-loss --dwt-weight 8 --dwt-levels 2 --dwt-shift 4 \
  --optimizer muon --ema 0.999 --amp --num-workers 8 --steps $STEPS --eval-every $EVAL_EVERY"

# -----------------------------------------------------------------------------
# Preflight: every flag in BASE_ARGS must exist on the trainer.
# -----------------------------------------------------------------------------
# This exists because --muon silently did not: the recipe had never been
# executed end to end, so a typo sat in a gate that only fires after the GPU is
# already busy.  argvalidate fails before any allocation instead of 5 minutes in.
preflight() {
  local BAD
  BAD=$("$PY" - "$BASE_ARGS" <<'PYEOF'
import re, sys
args = sys.argv[1].split()
src = open("diffusion/train_pixel.py", encoding="utf-8").read()
defined = set(re.findall(r'p\.add_argument\("(--[a-z0-9-]+)"', src))
bad = [a for a in args if a.startswith("--") and a not in defined]
print(" ".join(bad))
PYEOF
)
  if [ -n "$BAD" ]; then
    echo "PREFLIGHT FAILED: these flags are not defined by train_pixel:"
    echo "  $BAD"
    echo "Aborting before touching the GPU."
    return 1
  fi
  echo "  preflight ok: all recipe flags exist"
  return 0
}
preflight || exit 1

say() { echo; echo "==================== $*  [$(date +%m-%d\ %H:%M:%S)] ===================="; }

# Minimum free MiB this arm needs before it may start.  Overridable because the
# 48G box is shared: another tenant's training holding 21G is not a reason to
# wait forever, it is a reason to check that what is left is enough.
NEED_MIB="${NEED_MIB:-26000}"

wait_gpu() {
  for _ in $(seq 1 240); do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( FREE >= NEED_MIB )) && return 0
    echo "  waiting for GPU: ${FREE} MiB free, need ${NEED_MIB}"; sleep 20
  done
  echo "  GPU still short after ~80 min (need ${NEED_MIB} MiB free); aborting"
  return 1
}

run_arm() {  # $1 = arm id, $2 = extra args (string)
  local ARM="$1"; local EXTRA="${2:-}"
  local D="$OUT/$ARM"
  if [ -f "$D/eval_official/eval.json" ]; then
    echo "  [$ARM] already evaluated, skip"; return 0
  fi
  say "S3 $ARM  ($MODE, $STEPS steps)"
  mkdir -p "$D"
  # resume from an existing ckpt rather than silently restarting from scratch
  local RESUME=""
  [ -f "$D/ckpt_last.pt" ] && RESUME="--resume $D/ckpt_last.pt"

  wait_gpu || return 1
  "$PY" -u -m diffusion.train_pixel \
      --data-root "$DATA" --out "$D" $BASE_ARGS $RESUME $EXTRA \
      > "$LOG/s3_${ARM}.log" 2>&1 || { echo "  [$ARM] TRAIN FAILED (see $LOG/s3_${ARM}.log)"; return 1; }

  local CKPT="$D/ckpt_best.pt"
  [ -f "$CKPT" ] || CKPT="$D/ckpt_last.pt"
  [ -f "$CKPT" ] || { echo "  [$ARM] no checkpoint produced"; return 1; }

  say "S3 $ARM eval (official 100 pairs)"
  "$PY" -u -m diffusion.eval_official \
      --ckpt "$CKPT" --data-root "$DATA" --out "$D/eval_official" \
      --tta --dcp 0 \
      > "$LOG/s3_${ARM}_eval.log" 2>&1 || { echo "  [$ARM] EVAL FAILED"; return 1; }

  if [ -f "$D/eval_official/eval.json" ]; then
    "$PY" - "$D/eval_official/eval.json" "$ARM" <<'PYEOF'
import json, sys
d = json.load(open(sys.argv[1]))
y = d.get("psnr_y", d.get("psnr-Y", float("nan")))
print(f"  [{sys.argv[2]}] PSNR-Y = {y}")
PYEOF
  fi
}

# -----------------------------------------------------------------------------
# Arm selection.  ARMS defaults to the full chain; override with e.g.
#   ARMS=R0,C1 bash scripts/server/optics/run_s3_ablations.sh full
# so the queue can be released one stage at a time instead of committing 21
# hours up front.  R0 is always run first because it is the gate.
# -----------------------------------------------------------------------------
ARMS="${ARMS:-R0,C1,C2,C3}"
want_arm() {
  case ",$ARMS," in *",$1,"*) return 0 ;; *) return 1 ;; esac
}

# -----------------------------------------------------------------------------
# GATE: R0 must reproduce the frozen baseline
# -----------------------------------------------------------------------------
# The gate needs a like-for-like ledger row, and the ledger has three for b64:
#
#   34.3096  raw, no DCP, no TTA     <- the only row with no post-processing
#   34.3800  +WD-DCP, single forward
#   34.4632  +WD-DCP +TTA
#
# Arms are evaluated with --tta (so they are comparable to each other and to the
# delivered champion), but there is NO ledger row for "TTA without DCP" -- that
# combination scores ~34.41 and comparing it against 34.3096 manufactures a
# 0.10 dB "drift" out of nothing.  The first real run failed exactly that way.
#
# So the gate scores R0 a second time with no post-processing at all and checks
# that against 34.3096.  The TTA eval stays as the arm-table reference.
say "GATE R0 -- baseline reproducibility"
run_arm "R0_baseline" "" || { echo "R0 failed to run; stopping."; exit 1; }

R0="$OUT/R0_baseline"
if [ ! -f "$R0/eval_official_notta/eval.json" ]; then
  say "GATE R0 -- no-post-processing eval (ledger-comparable)"
  "$PY" -u -m diffusion.eval_official \
      --ckpt "$( [ -f "$R0/ckpt_best.pt" ] && echo "$R0/ckpt_best.pt" || echo "$R0/ckpt_last.pt" )" \
      --data-root "$DATA" --out "$R0/eval_official_notta" \
      > "$LOG/s3_R0_notta.log" 2>&1 || echo "  no-TTA eval failed"
fi

if [ -f "$R0/eval_official_notta/eval.json" ]; then
  "$PY" - <<'PYEOF'
import json, sys
from pathlib import Path
p = Path("experiments/optics/s3/R0_baseline/eval_official_notta/eval.json")
d = json.loads(p.read_text())
y = d.get("psnr_y", d.get("psnr-Y", float("nan")))
if d.get("tta"):
    print("  eval.json claims tta=True; the gate requires the raw path"); sys.exit(1)
LEDGER = 34.3096
drift = abs(y - LEDGER)
print(f"\nR0 PSNR-Y {y:.4f} vs ledger {LEDGER:.4f} (raw, no DCP/TTA)  drift {drift:+.4f} dB")
tag = "PASS" if drift < 0.02 else "FAIL"
print(f"GATE {tag} (tolerance 0.02 dB)")
if tag == "FAIL":
    print("  The baseline does not reproduce. Do NOT run the physics arms --")
    print("  you would be attributing a recipe drift to the optics model.")
    print("  Sanity check first: does eval.json's tta flag match the ledger row")
    print("  you are comparing against?  base64 raw 34.3096 / +DCP 34.3800 /")
    print("  +DCP+TTA 34.4632 are three different rows.")
    sys.exit(1)
PYEOF
  [ $? -ne 0 ] && { echo "R0 gate failed; stopping."; exit 1; }
else
  echo "R0 produced no eval.json; stopping."; exit 1
fi

# -----------------------------------------------------------------------------
# C1: prediction-independent registration (offline masks only, no new params)
# -----------------------------------------------------------------------------
if want_arm C1; then
  say "S3 C1 -- reliability-weighted supervision"
  # Named for what it does, not what the plan called it: S1 writes m_geo as a
  # placeholder (all ones) because no flow estimator is available, so
  # m_geo*m_photo collapses to m_photo.  This arm measures PHOTOMETRIC
  # reliability weighting.  Registration weighting is untested here.
  run_arm "C1_masks" "--lam-geo 0.05 --mask-dir $ROOT/experiments/optics/s1/masks" || true
else
  echo "  C1 not selected (ARMS=$ARMS)"
fi

# -----------------------------------------------------------------------------
# C2/C3: calibrated forward consistency
# -----------------------------------------------------------------------------
if ! want_arm C2 && ! want_arm C3; then
  echo "  C2/C3 not selected (ARMS=$ARMS)"
elif [ -f "$CALIB/camera_calibration.json" ]; then
  for CAM in canon nikon; do
    want_arm C2 || break
    CF="$CALIB/calibration_${CAM}.json"
    [ -f "$CF" ] || continue
    RUNG=$("$PY" -c "import json;print(json.load(open('$CF'))['rung'])")
    if [ "$RUNG" = "D0" ]; then
      echo "  [$CAM] calibration is D0 (explains nothing) -- skipping C2/C3"
      continue
    fi
    say "S3 C2 -- $CAM PSF ($RUNG), forward consistency only"
    run_arm "C2_${CAM}" "--calib $CF --lam-phys 0.05 --mask-dir $ROOT/experiments/optics/s1/masks" || true
  done

  # lambda sweep, only for the camera whose calibration actually improved
  BEST_CAM=$(want_arm C3 && "$PY" -c "
import json
d=json.load(open('$CALIB/camera_calibration.json'))
s=d['summary']
ok=[c for c,v in s.items() if v['rung']!='D0']
print(sorted(ok, key=lambda c: s[c]['val_error'])[0] if ok else '')")
  if [ -n "$BEST_CAM" ]; then
    CF="$CALIB/calibration_${BEST_CAM}.json"
    for LAM in 0.02 0.10; do
      say "S3 C3 -- lambda_phys=$LAM ($BEST_CAM)"
      run_arm "C3_lam${LAM}" "--calib $CF --lam-phys $LAM --mask-dir $ROOT/experiments/optics/s1/masks" || true
    done
  fi
else
  echo "  no calibration file; C2/C3 skipped (run run_s0_s2.sh first)"
fi

# -----------------------------------------------------------------------------
# C4/C5 are gated on C2/C3 having shown a direction
# -----------------------------------------------------------------------------
say "S3 summary"
"$PY" - <<'PYEOF'
import json
from pathlib import Path

import numpy as np

rows = []
for d in sorted(Path("experiments/optics/s3").iterdir()):
    p = d / "eval_official" / "eval.json"
    if p.is_file():
        e = json.loads(p.read_text())
        per = e.get("per_image") or []
        rows.append((d.name,
                     e.get("psnr_y", e.get("psnr-Y", float("nan"))),
                     e.get("ssim_y", e.get("ssim-Y", float("nan"))),
                     [float(x.get("psnr_y", float("nan"))) for x in per],
                     [float(x.get("ssim_y", float("nan"))) for x in per]))

if not rows:
    print("no completed arms")
    raise SystemExit(0)

base = next((r for r in rows if r[0] == "R0_baseline"), None)
if base is None:
    print("WARNING: R0_baseline missing, deltas are meaningless")
    b_psnr, b_ssim = float("nan"), float("nan")
    b_per = b_sper = []
else:
    b_psnr, b_ssim, b_per, b_sper = base[1], base[2], base[3], base[4]

print(f"{'arm':16s} {'PSNR-Y':>9s} {'delta':>8s} {'95% CI':>20s} {'win':>6s} {'dSSIM':>9s}")
print(f"{'R0_baseline':16s} {b_psnr:9.4f} {0.0:+8.4f} {'-':>20s} {'-':>6s} {0.0:+9.4f}")
for n, y, s, per, sper in rows:
    if n == "R0_baseline":
        continue
    # Paired bootstrap on the per-image deltas.  A mean delta alone cannot
    # separate a real effect from noise at these magnitudes (0.01-0.05 dB), so
    # the interval and the win rate are the numbers that decide the arm.
    if len(per) == len(b_per) and per and b_per:
        d = np.asarray(per) - np.asarray(b_per)
        ds = np.asarray(sper) - np.asarray(b_sper)
        rng = np.random.default_rng(0)
        boot = np.array([rng.choice(d, len(d), replace=True).mean() for _ in range(4000)])
        lo, hi = np.percentile(boot, [2.5, 97.5])
        ci = f"[{lo:+.4f},{hi:+.4f}]"
        win = f"{(d > 0).mean():.0%}"
        dssim = f"{ds.mean():+.4f}"
        verdict = "SIG+" if lo > 0 else ("SIG-" if hi < 0 else "null")
        print(f"{n:16s} {y:9.4f} {y - b_psnr:+8.4f} {ci:>20s} {win:>6s} {dssim:>9s}  {verdict}")
    else:
        print(f"{n:16s} {y:9.4f} {y - b_psnr:+8.4f} {'(no per-image)':>20s}")

print("\nReading: SIG+ / SIG- means the 95% CI excludes zero; 'null' means it")
print("straddles it. +-0.05 dB is the pre-agreed tie band -- a SIG+ inside the")
print("band is still a tie unless the perceptual metrics move with it.")
PYEOF

echo
echo "C4 (calibrated DCP) and C5 (combination) are intentionally NOT automated here:"
echo "  the docx requires a single-factor arm to clear its threshold before it is"
echo "  combined, and that decision needs the numbers above. Read the table, then"
echo "  run those two by hand with the winning configuration."
