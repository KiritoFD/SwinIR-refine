#!/usr/bin/env python
"""S2: fit the D0->D3 optical ladder per camera, select on val.

Reads the S1 diagnostics (masks + shifts) and writes one calibration json per
camera plus a combined file consumed by `train_pixel.py --calib`.

The key design decision: fitting happens on **bicubic(LR_up) vs observed LR**,
not on network output.  Reprojection error therefore measures only "can A_phi
explain what the sensor recorded", which is the question the docx asks.  Mixing
network output in would make the operator as good as the network, and calibration
could not be run before training.

Split discipline is enforced by `SplitGuard`: train to fit, val to select, and a
Test path raises.

Usage:
    python scripts/server/optics/calibrate_optics.py \
        --diag-dir experiments/optics/s1 --out experiments/optics/s2 \
        --cameras canon nikon
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from diffusion.data import build_index  # noqa: E402
from diffusion.optics.calibration import (CalibrationResult, SplitGuard,  # noqa: E402
                                          calibrate, reprojection_error)
from diffusion.optics.field import FieldCoords, FieldModel  # noqa: E402
from diffusion.optics.operator import ForwardModel, GaussianPSF, SubpixelWarp  # noqa: E402


def _load_rgb(path: str) -> torch.Tensor:
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).float()[None] / 255.0


def _pair(lr_path: str, hr_path: str, scale: int, max_side: int = 512,
          device: str = "cpu"):
    """Load one pair, centre-cropped so calibration stays fast and comparable."""
    lr = _load_rgb(lr_path)
    hr = _load_rgb(hr_path)
    H = hr.shape[-2] // scale * scale
    W = hr.shape[-1] // scale * scale
    hr = hr[..., :H, :W]
    lr = lr[..., :H // scale, :W // scale]

    if max(H, W) > max_side:
        top = (H - max_side) // 2 // scale * scale
        left = (W - max_side) // 2 // scale * scale
        hr = hr[..., top:top + max_side, left:left + max_side]
        lr = lr[..., top // scale:(top + max_side) // scale,
                left // scale:(left + max_side) // scale]

    lr_up = F.interpolate(lr, size=hr.shape[-2:], mode="bicubic", align_corners=False).clamp(0, 1)
    # detach: observations must not carry a graph (see calibration._assert_detached)
    return (hr.detach().to(device), lr_up.detach().to(device), lr.detach().to(device))


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--data", default="")
    ap.add_argument("--diag-dir", default="",
                    help="S1 output dir. Only used for the correlation report; "
                         "fitting reads pairs from the dataset directly so that the "
                         "operator is never fitted to masks derived from itself.")
    ap.add_argument("--out", required=True)
    ap.add_argument("--cameras", nargs="+", default=["canon", "nikon"])
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--val-frac", type=float, default=0.15)
    ap.add_argument("--max-train", type=int, default=120, help="pairs used to FIT")
    ap.add_argument("--max-val", type=int, default=30, help="pairs used to SELECT")
    ap.add_argument("--steps", type=int, default=200)
    ap.add_argument("--device", default="cuda",
                    help="Calibration is tiny (peak ~10 MiB) but each 512x512 pair "
                         "costs ~140 ms on CPU vs ~15 ms on GPU, and the fit "
                         "re-evaluates EVERY pair at EVERY step. At 120 pairs x 200 "
                         "steps that is 56 min on CPU vs 1.4 min on GPU.")
    ap.add_argument("--version", default="v1")
    args = ap.parse_args()

    guard = SplitGuard(["train", "val"])
    data_root = args.data or str(Path(args.root) / "data" / "RealSR(V3)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    results: dict[str, CalibrationResult] = {}

    for cam in args.cameras:
        cam_title = cam.capitalize()
        # "Train", not "train": build_index splices the split name into the path
        # and the tree is Train/ Test/, so the lowercase form matches nothing and
        # every camera reports "no pairs" against a dataset that is present.
        items = build_index(data_root, cameras=(cam_title,), split="Train", scale=args.scale)
        if not items:
            raise SystemExit(
                f"no pairs for camera '{cam}': looked for "
                f"{data_root}/{cam_title}/Train/{args.scale}. "
                "Check --data; the split directory is capitalised.")
        guard.check_path(items[0][0])

        n_val = max(1, int(len(items) * args.val_frac))
        val_items = items[-n_val:]
        train_items = items[:max(1, len(items) - n_val)][:args.max_train]
        val_items = val_items[:args.max_val]

        print(f"\n=== {cam}: fit on {len(train_items)}, select on {len(val_items)} ===",
              flush=True)

        # A_phi maps HR -> LR, so calibrate() wants (hr, lr_OBSERVED).  `_pair`
        # returns (hr, lr_up, lr) and lr_up is at HR resolution; slicing [:2]
        # would hand reprojection_error a 512-wide "observation" against a
        # 256-wide prediction and die on a shape mismatch deep in the residual.
        # Take indices 0 and 2 explicitly.
        train_pairs = [_pair(a, b, args.scale, device=args.device) for a, b, _ in train_items]
        val_pairs = [_pair(a, b, args.scale, device=args.device) for a, b, _ in val_items]
        train_pairs = [(hr, lr) for hr, _lr_up, lr in train_pairs]
        val_pairs = [(hr, lr) for hr, _lr_up, lr in val_pairs]

        res = calibrate(train_pairs, val_pairs, version=f"{args.version}-{cam}",
                        camera=cam, steps=args.steps)
        results[cam] = res
        print(f"  rung={res.rung}  val_err={res.val_error:.6f}  "
              f"train_err={res.train_error:.6f}  sigma_r={res.psf_sigma_r:.4f}",
              flush=True)
        print(f"  {res.notes}", flush=True)
        res.save(out / f"calibration_{cam}.json")

    if not results:
        raise SystemExit("no camera could be calibrated")

    # combined file: what train_pixel --calib consumes
    combined = {
        "version": args.version,
        "scale": args.scale,
        "note": "One A_phi per camera. train_pixel --calib takes the file for the "
                "camera being trained; a single global operator would average two "
                "different optical chains.",
        "per_camera": {c: json.loads(json.dumps(r.__dict__, default=lambda o: None))
                       for c, r in results.items()},
        "summary": {c: {"rung": r.rung, "val_error": r.val_error,
                        "psf_sigma_r": r.psf_sigma_r, "psf_sigma_t": r.psf_sigma_t}
                    for c, r in results.items()},
    }
    (out / "camera_calibration.json").write_text(json.dumps(combined, indent=2),
                                                 encoding="utf-8")

    print("\n=== summary ===")
    for c, r in results.items():
        print(f"  {c:8s} rung={r.rung:3s} val_err={r.val_error:.6f} "
              f"sigma=({r.psf_sigma_r:.3f},{r.psf_sigma_t:.3f}) params={r.n_params}")

    # the decision the docx asks for, stated outright
    rungs = {r.rung for r in results.values()}
    print()
    if rungs == {"D0"}:
        print("VERDICT: the optics model explains nothing beyond resize.")
        print("         Skip C2/C3/C4 physics arms; go to C1 (registration) only.")
    elif "D2" not in rungs and "D3" not in rungs:
        print("VERDICT: field dependence did not pay off (stuck at D1).")
        print("         Use --calib with the D1 file; do NOT add D2/D3 on faith.")
    else:
        print("VERDICT: a field-varying model improved held-out reprojection.")
        print("         Use it for C2/C3; C4 (physics DCP) may now have a basis.")
    print(f"-> {out/'camera_calibration.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
