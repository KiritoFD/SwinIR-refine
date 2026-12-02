"""Does RealSR(V3) contain local parallax, or only a global shift?

Why this exists
---------------
The perceptual-SR plan proposes RoMa / MASt3R dense matching to obtain
per-region correspondence and occlusion masks.  That only means something if the
two cameras see the scene from different optical centres: without a baseline
there is no disparity field to estimate, and dense matching would be re-deriving
a constant.

RealSR was captured through a beam splitter with the two bodies sharing one
optical axis, so the prior expectation is "global shift, no parallax".  The S1
diagnostics are consistent with that (shift is a constant (+0.25,+0.25) and p90
equals the mean), but a global estimator cannot distinguish "no parallax" from
"parallax we did not model", because it averages over the frame by construction.

This script does the distinguishing experiment: estimate the shift separately on
a grid of tiles and compare the spread ACROSS tiles against the estimator's own
precision WITHIN a tile.  If the across-tile spread is at the noise level, there
is no disparity field to recover.

Usage:
    python scripts/server/optics/probe_parallax.py --n 40 --grid 3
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
from diffusion.optics.registration import estimate_shift  # noqa: E402


def _load_rgb(path: str) -> torch.Tensor:
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).float()[None] / 255.0


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="experiments/optics/parallax")
    ap.add_argument("--cameras", nargs="+", default=["canon", "nikon"])
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--n", type=int, default=40, help="pairs to probe")
    ap.add_argument("--grid", type=int, default=3, help="grid x grid tiles")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    data_root = args.data or str(Path(args.root) / "data" / "RealSR(V3)")
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)

    report: dict[str, dict] = {}

    for cam in args.cameras:
        title = cam.capitalize()
        items = build_index(data_root, cameras=(title,), split="Train", scale=args.scale)
        if not items:
            raise SystemExit(f"no pairs for {cam}: looked under {data_root}/{title}/Train")
        items = items[: args.n]

        per_tile: list[list[list[float]]] = []   # [pair][tile] -> [dy, dx]
        global_shift: list[list[float]] = []

        for lr_path, hr_path, _ in items:
            lr = _load_rgb(lr_path).to(dev)
            hr = _load_rgb(hr_path).to(dev)
            H = hr.shape[-2] // args.scale * args.scale
            W = hr.shape[-1] // args.scale * args.scale
            hr = hr[..., :H, :W]
            lr = lr[..., : H // args.scale, : W // args.scale]
            lr_up = F.interpolate(lr, size=(H, W), mode="bicubic",
                                  align_corners=False).clamp(0, 1)

            g = estimate_shift(lr_up, hr)
            global_shift.append([float(g[0, 0]), float(g[0, 1])])

            th, tw = H // args.grid, W // args.grid
            shifts = []
            for gy in range(args.grid):
                for gx in range(args.grid):
                    sl = (slice(None), slice(None),
                          slice(gy * th, (gy + 1) * th), slice(gx * tw, (gx + 1) * tw))
                    s = estimate_shift(lr_up[sl], hr[sl])
                    shifts.append([float(s[0, 0]), float(s[0, 1])])
            per_tile.append(shifts)

        arr = np.asarray(per_tile)                 # (n, grid^2, 2)
        glb = np.asarray(global_shift)             # (n, 2)

        # Within-tile precision: the estimator quantises to 0.25 px (iters=5 from
        # radius 4), so 0.25/2 is a floor on any meaningful spread.  Anything at
        # or below that cannot be distinguished from quantisation.
        tile_std = arr.std(axis=1)                 # (n, 2) spread across tiles
        global_std = glb.std(axis=0)               # (2,) spread across pairs

        # Systematic field dependence: regress tile shift on radius.  Parallax
        # grows with distance from the centre, so a real disparity field would
        # show a positive slope.
        r = np.zeros(args.grid * args.grid)
        for i in range(args.grid):
            for j in range(args.grid):
                cy = (i + 0.5) / args.grid * 2 - 1
                cx = (j + 0.5) / args.grid * 2 - 1
                r[i * args.grid + j] = np.hypot(cy, cx)
        mag = np.linalg.norm(arr, axis=2).mean(axis=0)     # (tiles,)
        slope = float(np.polyfit(r, mag, 1)[0]) if mag.std() > 1e-9 else 0.0

        # Per-pair radial slope, and how much it varies BETWEEN scenes.  This is
        # the test that separates the two things a radial pattern can mean:
        #   lens distortion -> a fixed property of the rig, identical every pair
        #   parallax        -> depends on scene depth, so it changes per pair
        per_pair_slope = []
        for k in range(arr.shape[0]):
            m = np.linalg.norm(arr[k], axis=1)
            per_pair_slope.append(float(np.polyfit(r, m, 1)[0]))
        pps = np.asarray(per_pair_slope)

        report[cam] = {
            "n_pairs": len(items),
            "grid": args.grid,
            "global_shift_mean": glb.mean(axis=0).tolist(),
            "global_shift_std_across_pairs": global_std.tolist(),
            "tile_shift_mean_abs": float(np.linalg.norm(arr, axis=2).mean()),
            "tile_std_across_tiles_mean": float(tile_std.mean()),
            "quantisation_floor": 0.125,
            "radial_slope": slope,
            "radial_slope_per_pair_mean": float(pps.mean()),
            "radial_slope_per_pair_std": float(pps.std()),
            "radial_slope_per_pair_snr": float(abs(pps.mean()) / max(pps.std(), 1e-9)),
            "per_tile_mean": arr.mean(axis=0).tolist(),
        }
        print(f"\n=== {cam} ({len(items)} pairs, {args.grid}x{args.grid} tiles) ===")
        print(f"  global shift        {glb.mean(axis=0)}  (std across pairs {global_std})")
        print(f"  mean |tile shift|   {report[cam]['tile_shift_mean_abs']:.4f} px")
        print(f"  spread across tiles {tile_std.mean():.4f} px   "
              f"(quantisation floor ~0.125)")
        print(f"  radial slope        {slope:+.4f} px per unit radius")
        print(f"  per-pair slope      {pps.mean():+.4f} +/- {pps.std():.4f}  "
              f"(snr {abs(pps.mean())/max(pps.std(),1e-9):.2f})")

    (out / "parallax.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== verdict ===")
    print("  NOTE: this script can only say whether the MEAN radial slope is")
    print("  non-zero.  It cannot decide whether a local field is worth modelling")
    print("  -- that is a model-selection question, and diag_geometry_e0.py answers")
    print("  it by comparing held-out residuals of constant / affine / local")
    print("  models.  Treat this file as a coarse first look only.")
    for cam, v in report.items():
        snr = v["radial_slope_per_pair_snr"]
        sl = v["radial_slope_per_pair_mean"]
        sd = v["radial_slope_per_pair_std"]
        n = max(v["n_pairs"], 1)
        # |mean|/sd is a STANDARDISED EFFECT SIZE, not a test of the mean.  The
        # test statistic is t = mean / (sd / sqrt(n)); an earlier version of this
        # file used |mean|/sd as if it were a significance test and concluded
        # "no radial field" from a value of 0.37 -- which was wrong, the t is
        # ~2.3 for that same data.  Reported both, correctly labelled.
        t = sl / max(sd / np.sqrt(n), 1e-12)
        if abs(t) >= 2.02:                      # t_{0.975} at df~40
            kind = "mean slope significantly non-zero (t >= 2.0)"
        else:
            kind = "mean slope not distinguishable from zero at this n"
        print(f"  {cam:8s} slope {sl:+.3f} +/- {sd:.3f}  "
              f"t {t:+.2f} (df~{n-1})  effect-size {snr:.2f}  -> {kind}")

    print("\n  Either way, ask what a dense matcher buys.  A fixed radial")
    print("  distortion is ~5 parameters per lens and is exactly what the D2/D3")
    print("  optics ladder already tried to identify -- and failed to (both")
    print("  cameras stopped at D1 with the field terms driven to zero).")
    print(f"-> {out/'parallax.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
