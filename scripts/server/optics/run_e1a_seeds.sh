#!/usr/bin/env bash
# =============================================================================
#  E1a: does the C1 gain survive a change of seed?
#
#  C1 (reliability-weighted supervision) is the only S3 arm that passed the
#  pre-agreed tie-band criterion: PSNR -0.0093 (null) with DISTS -0.0016,
#  MANIQA +0.0010 and NIQE -0.0403 all significantly better.  That was ONE run
#  at seed 42.
#
#  Why R0 has to be re-run at the same seeds
#  -----------------------------------------
#  Comparing C1@newseed against R0@42 confounds the arm with the seed.  If the
#  seed-to-seed spread of R0 alone is the size of the C1 effect, then C1 has not
#  been shown to do anything.  So each new seed runs BOTH arms and the gain is
#  computed as a paired difference within the seed.
#
#    seed 42    R0 done, C1 done        (from S3)
#    seed 2024  R0 + C1                 <- this script
#    seed 3407  R0 + C1                 <- this script
#
#  Every run is evaluated with --tta --dcp 0 AND --iqa, because the claim under
#  test is perceptual, not PSNR.
#
#  Launch:
#    tmux new -d -s e1a 'bash scripts/server/optics/run_e1a_seeds.sh'
# =============================================================================
set -uo pipefail

ROOT="${ROOT:-/home/ds/realsr}"
PY="${PY:-/home/ds/miniconda3/envs/harness-qwen/bin/python}"
DATA="${DATA:-$ROOT/data/RealSR(V3)}"
MASKS="$ROOT/experiments/optics/s1/masks"
export HF_ENDPOINT="${HF_ENDPOINT:-https://hf-mirror.com}"
export PYTORCH_ALLOC_CONF=expandable_segments:True
cd "$ROOT" || exit 1
find scripts/server/optics -name '*.sh' -exec sed -i 's/\r$//' {} + 2>/dev/null

SEEDS="${SEEDS:-2024 3407}"
LOG="$ROOT/experiments/optics/logs"
OUT="$ROOT/experiments/optics/e1a"
mkdir -p "$LOG" "$OUT"

STEPS="${STEPS:-10000}"

BASE_ARGS="--backbone unet --base 64 --mult 1,2,4,4 --native-lr 0 \
  --objective reg --residual 1 --lr-patch 64 --batch 128 \
  --lr 3e-4 --warmup 200 --dwt-loss --dwt-weight 8 --dwt-levels 2 --dwt-shift 4 \
  --optimizer muon --ema 0.999 --amp --num-workers 8 --steps $STEPS --eval-every 1000"

say() { echo; echo "==================== $*  [$(date +%m-%d\ %H:%M:%S)] ===================="; }

preflight() {
  local BAD
  BAD=$("$PY" - "$BASE_ARGS --seed" <<'PYEOF'
import re, sys
args = sys.argv[1].split()
src = open("diffusion/train_pixel.py", encoding="utf-8").read()
defined = set(re.findall(r'p\.add_argument\("(--[a-z0-9-]+)"', src))
print(" ".join(a for a in args if a.startswith("--") and a not in defined))
PYEOF
)
  [ -n "$BAD" ] && { echo "PREFLIGHT FAILED: unknown flags: $BAD"; return 1; }
  echo "  preflight ok"
  return 0
}
preflight || exit 1

[ -d "$MASKS" ] || { echo "mask dir missing: $MASKS (run S1 first)"; exit 1; }

NEED_MIB="${NEED_MIB:-26000}"
wait_gpu() {
  for _ in $(seq 1 240); do
    FREE=$(nvidia-smi --query-gpu=memory.free --format=csv,noheader,nounits | head -1)
    (( FREE >= NEED_MIB )) && return 0
    echo "  waiting for GPU: ${FREE} MiB free, need ${NEED_MIB}"; sleep 20
  done
  echo "  GPU still short after ~80 min; aborting"; return 1
}

run_one() {  # $1 = seed, $2 = arm tag (R0|C1), $3 = extra args
  local SEED="$1" ARM="$2" EXTRA="${3:-}"
  local NAME="${ARM}_seed${SEED}"
  local D="$OUT/$NAME"
  if [ -f "$D/eval/eval.json" ]; then
    echo "  [$NAME] already done, skip"; return 0
  fi
  say "E1a $NAME"
  mkdir -p "$D"
  local RESUME=""
  [ -f "$D/ckpt_last.pt" ] && RESUME="--resume $D/ckpt_last.pt"

  wait_gpu || return 1
  "$PY" -u -m diffusion.train_pixel \
      --data-root "$DATA" --out "$D" $BASE_ARGS --seed "$SEED" $RESUME $EXTRA \
      > "$LOG/e1a_${NAME}.log" 2>&1 \
    || { echo "  [$NAME] TRAIN FAILED (see $LOG/e1a_${NAME}.log)"; return 1; }

  local CK="$D/ckpt_best.pt"
  [ -f "$CK" ] || CK="$D/ckpt_last.pt"
  [ -f "$CK" ] || { echo "  [$NAME] no checkpoint"; return 1; }

  say "E1a $NAME eval (official 100 pairs + iqa)"
  "$PY" -u -m diffusion.eval_official \
      --ckpt "$CK" --data-root "$DATA" --out "$D/eval" \
      --tta --dcp 0 --iqa \
      > "$LOG/e1a_${NAME}_eval.log" 2>&1 \
    || { echo "  [$NAME] EVAL FAILED"; return 1; }
}

for S in $SEEDS; do
  run_one "$S" "R0" "" || echo "  R0 seed $S failed; continuing"
  run_one "$S" "C1" "--lam-geo 0.05 --mask-dir $MASKS" || echo "  C1 seed $S failed; continuing"
done

# -----------------------------------------------------------------------------
# Report: per-seed paired gain, and the seed-to-seed spread of R0 itself.
# -----------------------------------------------------------------------------
say "E1a summary"
"$PY" - <<'PYEOF'
import json
from pathlib import Path

import numpy as np

M = ["psnr_y", "ssim_y", "dists", "lpips", "maniqa", "musiq", "niqe"]
DIRS = {"42": ("../../s3/R0_baseline/eval_iqa", "../../s3/C1_masks/eval_iqa")}
base = Path("experiments/optics/e1a")
for d in sorted(base.iterdir()) if base.is_dir() else []:
    pass

def load(p):
    p = Path(p)
    if not p.is_file():
        return None
    d = json.loads(p.read_text())
    per = d.get("per_image") or []
    return {m: np.array([x[m] for x in per]) for m in M if per and m in per[0]}

rows = []
# seed 42 comes from the S3 directory layout
s3 = Path("experiments/optics/s3")
pairs = {"42": (s3 / "R0_baseline/eval_iqa/eval.json",
                s3 / "C1_masks/eval_iqa/eval.json")}
for s in ("2024", "3407"):
    pairs[s] = (base / f"R0_seed{s}/eval/eval.json",
                base / f"C1_seed{s}/eval/eval.json")

for seed, (pr, pc) in pairs.items():
    r, c = load(pr), load(pc)
    if r is None or c is None:
        print(f"seed {seed}: incomplete")
        continue
    rows.append((seed, r, c))

if not rows:
    print("no complete seed pairs")
    raise SystemExit(0)

print(f"{'seed':6s} {'R0 psnr':>9s} {'C1 psnr':>9s} {'dPSNR':>8s} "
      f"{'dDISTS':>9s} {'dMANIQA':>9s} {'dNIQE':>9s}")
for seed, r, c in rows:
    print(f"{seed:6s} {r['psnr_y'].mean():9.4f} {c['psnr_y'].mean():9.4f} "
          f"{(c['psnr_y'] - r['psnr_y']).mean():+8.4f} "
          f"{(c['dists'] - r['dists']).mean():+9.4f} "
          f"{(c['maniqa'] - r['maniqa']).mean():+9.4f} "
          f"{(c['niqe'] - r['niqe']).mean():+9.4f}")

# The number that decides whether C1 is real: the spread of R0 ACROSS seeds.
# If R0 itself moves by more than the C1 effect, one-seed comparisons are noise.
if len(rows) >= 2:
    for m, better in (("psnr_y", +1), ("dists", -1), ("maniqa", +1), ("niqe", -1)):
        vals = np.array([r[m].mean() for _s, r, _c in rows])
        gains = np.array([(c[m] - r[m]).mean() for _s, r, c in rows])
        print(f"\n  {m:8s} R0 across seeds: {vals.min():.4f}..{vals.max():.4f} "
              f"(spread {vals.max()-vals.min():.4f})")
        print(f"  {'':8s} C1 gain per seed: "
              + ", ".join(f"{g:+.4f}" for g in gains)
              + f"  -> mean {gains.mean():+.4f}")
        same = np.all(np.sign(gains) == np.sign(gains[0]))
        print(f"  {'':8s} sign consistent: {same}   "
              f"{'CONSISTENT' if same else 'NOT CONSISTENT across seeds'}")
PYEOF

echo
echo "Decision rule: C1 is reportable only if the perceptual gains keep their"
echo "sign across all seeds AND exceed the R0 seed-to-seed spread."
echo "Otherwise the single-seed S3 result was seed luck."
