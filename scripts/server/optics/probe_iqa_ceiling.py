"""What is the perceptual ceiling on this test set?

Why this exists
---------------
A plan that targets "MUSIQ +1~2" needs to know where MUSIQ tops out.  A
no-reference metric has no natural 100, and if the target sits above what the
ground truth itself scores, then reaching it does not mean the output looks
better -- it means the metric is being satisfied in a way the real image is not.

So this measures the GT HR images with the same scorers used on the model
output.  The gap between model and GT is the honest headroom; a target above the
GT row is a target that can only be met by gaming.

Usage:
    python scripts/server/optics/probe_iqa_ceiling.py --split Test
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from diffusion.data import build_index  # noqa: E402
from diffusion.iqa import IQAScorer  # noqa: E402


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--data", default="")
    ap.add_argument("--split", default="Test",
                    help="Test for the reported ceiling; Train also works for a "
                         "sanity check but is what the model was fitted on.")
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--out", default="experiments/optics/iqa_ceiling")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    data_root = args.data or str(Path(args.root) / "data" / "RealSR(V3)")
    items = []
    for cam in ("Canon", "Nikon"):
        items += build_index(data_root, cameras=(cam,), split=args.split, scale=args.scale)
    if not items:
        raise SystemExit(f"no pairs under {data_root} split={args.split}")
    print(f"{len(items)} pairs, split={args.split}", flush=True)

    from PIL import Image

    scorer = IQAScorer(args.device)
    print(f"metrics: {scorer.available()}", flush=True)

    acc: dict[str, list[float]] = defaultdict(list)
    for i, (_lr, hr, _sc) in enumerate(items, 1):
        with Image.open(hr) as im:
            a = np.asarray(im.convert("RGB"), dtype=np.uint8)
        for k, v in scorer.score(a, None).items():
            acc[k].append(float(v))
        if i % 25 == 0:
            print(f"  [{i}/{len(items)}]", flush=True)

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary = {k: {"mean": float(np.mean(v)), "std": float(np.std(v)), "n": len(v)}
               for k, v in acc.items()}
    (out / "ceiling.json").write_text(
        json.dumps({"split": args.split, "n": len(items), "gt": summary}, indent=2),
        encoding="utf-8")

    print(f"\n=== GT ceiling ({args.split}, n={len(items)}) ===")
    for k, v in sorted(summary.items()):
        print(f"  {k:8s} {v['mean']:9.4f}  (sd {v['std']:.4f})")
    print("\n  These are the numbers a model target must be compared against,")
    print("  not the model's own previous score.  A no-reference metric can")
    print("  reward a smoothed output above the original image, in which case")
    print("  'improving' it is not the same as getting closer to reality.")
    print(f"-> {out/'ceiling.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
