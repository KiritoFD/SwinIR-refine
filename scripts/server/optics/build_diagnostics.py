#!/usr/bin/env python
"""S1: registration, reliability masks, and field diagnostics.

Answers three questions before any GPU time is spent:

  1. How much residual misregistration is actually present, per camera and per
     spatial ring?  If it is uniformly ~0, the warp term has nothing to model and
     C1 is unnecessary.  If it is large at the edges, a global operator is
     structurally inadequate and the field model has a reason to exist.

  2. Where can we trust supervision?  Produces M_geo / M_photo per pair.

  3. Does the PSF need field dependence at all?  Compares the residual after
     registration in centre / mid / edge bins.

Outputs (all under --out):
    masks/<stem>.npz           m_geo, m_photo, m_detail  (float16, HR-ish)
    field_diagnostics.json     per-camera / per-bin summary
    shifts.json                per-pair estimated shift + registration quality

Deliberately image-level, not patch-level: a per-patch PSF cannot be identified
from 390 pairs, and pretending otherwise is how the "physics" becomes a free
network.  See docs/PLAN_OPTICS.md section 4.
"""

from __future__ import annotations

import argparse
import json
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[3]))

from diffusion.data import build_index  # noqa: E402
from diffusion.optics.field import spatial_bins  # noqa: E402
from diffusion.optics.registration import (detail_mask, estimate_shift,  # noqa: E402
                                           photo_mask, registration_quality)


def _load_rgb(path: str) -> torch.Tensor:
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.uint8)
    return torch.from_numpy(a.copy()).permute(2, 0, 1).float()[None] / 255.0


def _field_radius(h: int, w: int, device) -> np.ndarray:
    """Normalised radius of every pixel from the frame centre, (h,w)."""
    y = torch.linspace(-1, 1, h, device=device)
    x = torch.linspace(-1, 1, w, device=device)
    yy, xx = torch.meshgrid(y, x, indexing="ij")
    return torch.sqrt(xx * xx + yy * yy).clamp_max(1.5)


def _camera_of(path: str) -> str:
    p = path.lower()
    if "canon" in p:
        return "canon"
    if "nikon" in p:
        return "nikon"
    return "unknown"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", required=True)
    ap.add_argument("--split", default="Train",
                    help="Train or Val -- NEVER Test. Case-sensitive: build_index joins "
                         "this verbatim into the path and the tree uses Train/Test.")
    ap.add_argument("--cameras", nargs="+", default=["Canon", "Nikon"])
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--max-pairs", type=int, default=0, help="0 = all")
    ap.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    args = ap.parse_args()

    if "test" in args.split.lower():
        raise SystemExit("S1 must not touch the Test split (docx audit checklist)")

    data_root = args.data or str(Path(args.root) / "data" / "RealSR(V3)")
    items = []
    for cam in args.cameras:
        # build_index joins the camera name verbatim into the path, and the tree
        # is Canon/ Nikon/.  Passing "canon" yields "canon/Train/2", which does
        # not exist, so the run reports "no pairs" against a dataset that is
        # right there.  calibrate_optics.py already capitalises; this did not.
        title = cam.capitalize()
        pairs = build_index(data_root, cameras=(title,), split=args.split, scale=args.scale)
        if not pairs:
            raise SystemExit(
                f"no pairs for camera '{cam}' (looked for {data_root}/{title}/{args.split}/{args.scale}). "
                "Check --data and the split spelling (Train/Test are capitalised).")
        items.extend([(p, cam) for p in pairs])
    if args.max_pairs:
        items = items[:args.max_pairs]
    if not items:
        raise SystemExit(f"no pairs under {data_root} split={args.split}")
    print(f"{len(items)} pairs, split={args.split}, device={args.device}", flush=True)

    out = Path(args.out)
    (out / "masks").mkdir(parents=True, exist_ok=True)

    dev = torch.device(args.device)
    shifts: dict[str, list[float]] = {}
    per_cam: dict[str, list[dict]] = defaultdict(list)

    for i, ((lr_path, hr_path, _), cam) in enumerate(items, 1):
        lr = _load_rgb(lr_path).to(dev)
        hr = _load_rgb(hr_path).to(dev)
        # align sizes: HR must be exactly scale x LR
        H, W = hr.shape[-2] // args.scale * args.scale, hr.shape[-1] // args.scale * args.scale
        hr = hr[..., :H, :W]
        lr = lr[..., :H // args.scale, :W // args.scale]
        lr_up = F.interpolate(lr, size=(H, W), mode="bicubic", align_corners=False).clamp(0, 1)

        shift = estimate_shift(lr_up, hr)
        quality = registration_quality(lr_up, hr, shift)

        # NOTE: m_geo is a PLACEHOLDER (all ones).  geo_mask() needs a
        # forward/backward optical-flow pair, and this script has no flow
        # estimator.  It is not a silent omission: the S1 reading below shows the
        # shift is a constant (+0.25, +0.25) with tight quality, so a shift-based
        # geo mask would also be all ones.  Consequence for reporting: the C1 arm
        # is photometric-reliability weighting, NOT registration weighting --
        # m_geo * m_photo collapses to m_photo.  Do not claim otherwise.
        m_geo = torch.ones(1, 1, H, W, device=dev)
        m_photo = photo_mask(lr_up, hr)
        m_detail = detail_mask(lr_up)

        stem = Path(lr_path).stem
        np.savez_compressed(
            out / "masks" / f"{stem}.npz",
            m_geo=m_geo[0, 0].half().cpu().numpy(),
            m_photo=m_photo[0, 0].half().cpu().numpy(),
            m_detail=m_detail[0, 0].half().cpu().numpy(),
            shift=shift[0].float().cpu().numpy(),
        )
        shifts[stem] = [float(shift[0, 0]), float(shift[0, 1])]

        # spatial-bin residual: does the operator's error grow toward the edge?
        r = (lr_up - hr).abs().mean(1, keepdim=True)
        rad = _field_radius(H, W, dev)[None, None]
        bins = spatial_bins(rad.flatten()).view(1, 1, H, W)
        bin_err = [float(r[bins == b].mean()) if (bins == b).any() else float("nan")
                   for b in range(3)]
        per_cam[cam].append({
            "stem": stem,
            "shift": [float(shift[0, 0]), float(shift[0, 1])],
            "shift_mag": float(shift[0].norm()),
            "quality": float(quality[0]),
            "bin_err": bin_err,
            "photo_reject_frac": float(1.0 - m_photo.mean()),
        })

        if i % 25 == 0 or i == len(items):
            print(f"  [{i}/{len(items)}] {stem} shift=({shift[0,0]:+.2f},{shift[0,1]:+.2f}) "
                  f"q={quality[0]:.4f}", flush=True)

    def _agg(rows: list[dict]) -> dict:
        if not rows:
            return {}
        mags = np.array([r["shift_mag"] for r in rows])
        qs = np.array([r["quality"] for r in rows])
        be = np.array([r["bin_err"] for r in rows], dtype=float)
        return {
            "n": len(rows),
            "shift_mag_mean": float(mags.mean()),
            "shift_mag_p90": float(np.percentile(mags, 90)),
            "shift_mag_max": float(mags.max()),
            "quality_mean": float(qs.mean()),
            "quality_p10": float(np.percentile(qs, 10)),
            "bin_err_mean": [float(np.nanmean(be[:, b])) for b in range(3)],
            "photo_reject_frac": float(np.mean([r["photo_reject_frac"] for r in rows])),
        }

    diag = {
        "split": args.split,
        "scale": args.scale,
        "n_pairs": len(items),
        "per_camera": {c: _agg(v) for c, v in per_cam.items()},
        "overall": _agg([r for v in per_cam.values() for r in v]),
        "interpretation": {
            "bin_err": "mean |bicubic(LR_up) - HR| in centre / mid / edge. NOTE: a "
                       "DECREASING profile is the common case on RealSR -- the far "
                       "field of these crops is flatter, so the absolute residual is "
                       "lower there. Only compare the SHAPE across calibration rungs; "
                       "the absolute level conflates blur with content.",
            "quality": "post-registration |warp(HR) - LR_up|; lower is better",
            "shift_mag": "residual shift in HR px after best whole-patch alignment. "
                         "RealSR pairs are captured and cropped to be aligned, so a "
                         "small, tightly clustered value (e.g. ~0.25 px for every "
                         "pair) is expected and means the warp term has little to "
                         "model. A heavy tail means some pairs are genuinely off.",
        },
    }
    (out / "shifts.json").write_text(json.dumps(shifts, indent=2), encoding="utf-8")
    (out / "field_diagnostics.json").write_text(json.dumps(diag, indent=2), encoding="utf-8")

    print("\n=== diagnostics ===")
    for cam, a in diag["per_camera"].items():
        print(f"  {cam:8s} n={a['n']:4d}  shift={a['shift_mag_mean']:.3f}"
              f"(p90 {a['shift_mag_p90']:.3f})  q={a['quality_mean']:.4f}"
              f"  bin_err={['%.4f' % x for x in a['bin_err_mean']]}")

    ov = diag["overall"]
    print("\n=== reading ===")
    if ov["shift_mag_p90"] < 1.0:
        print(f"  registration: tight ({ov['shift_mag_mean']:.2f} px mean, "
              f"{ov['shift_mag_p90']:.2f} p90).")
        print("  -> These pairs are already well aligned. The warp term has almost")
        print("     nothing to model, so C1's value will come from the MASK (which")
        print("     pixels to trust), not from the shift correction. Do not expect")
        print("     a large gain from warp alone.")
    else:
        print(f"  registration: heavy tail ({ov['shift_mag_p90']:.2f} px p90).")
        print("  -> Genuine misregistration is present; the warp prior matters.")

    b = ov["bin_err_mean"]
    if b[2] < b[0]:
        print(f"  spatial: residual DECREASES toward the edge "
              f"({b[0]:.4f} centre -> {b[2]:.4f} edge).")
        print("  -> Normal on RealSR (flatter far field). Do not read this as")
        print("     'corners are sharper'; it is a content effect.")
    else:
        print(f"  spatial: residual RISES toward the edge "
              f"({b[0]:.4f} centre -> {b[2]:.4f} edge).")
        print("  -> A field-varying PSF has something to explain; C2 is worth running.")

    print(f"-> {out/'field_diagnostics.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
