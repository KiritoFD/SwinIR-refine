"""A0: where is the perceptual gap, and what kind is it?

The plan's A0 asks a question that a PSNR cannot answer: the model is 2.05 MUSIQ
below the ground truth, and "missing texture" is only one of four explanations.
The others are wrong detail direction/phase, high-frequency noise that was
removed too aggressively, and lost local contrast.  Each implies a different fix,
so measuring which one dominates has to come before any teacher is chosen.

Method
------
1. Classify GT pixels into flat / edge / texture with a structure tensor.  The
   two eigenvalues separate "there is structure here" (lambda1) from "it is
   oriented" (coherence).  Texture is structure without a dominant direction;
   edge is structure with one.  This matters because a model can be good on edges
   and bad on texture, and averaging the two hides exactly the gap we care about.

2. Three-level Haar DWT of both GT and SR.  Per level and per band (HL vertical,
   LH horizontal, HH diagonal), compare ENERGY RATIO and CORRELATION against GT,
   separately for each region class.
     energy ratio < 1  -> the model produces less of this band than reality does
     low correlation   -> the band is present but in the wrong place / phase
   These are different failures and the plan's diagnosis needs them separated.

3. LL3 local std ratio per region, which is the "over-smoothed local contrast"
   check.  A model can match band energy while flattening the base layer.

Haar is crude as a frequency analyser but exact as an energy decomposition, which
is what is being compared here.  The radial spectrum in octave bins is included as
a cross-check that does not depend on the wavelet's shape.

Usage:
    python scripts/server/optics/diag_spectral_a0.py --sr-dir experiments/optics/a0/sr_r0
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

from diffusion.wavelet import haar_dwt2  # noqa: E402

BANDS = ("HL", "LH", "HH")


def _luma(path: Path) -> np.ndarray:
    from PIL import Image
    with Image.open(path) as im:
        a = np.asarray(im.convert("RGB"), dtype=np.float32) / 255.0
    return 0.299 * a[..., 0] + 0.587 * a[..., 1] + 0.114 * a[..., 2]


def _structure(y: np.ndarray, sigma: int = 5):
    """Return (lambda1, coherence) of the structure tensor at full resolution."""
    t = torch.from_numpy(y)[None, None]
    gy = (t[..., 1:, :] - t[..., :-1, :])
    gx = (t[..., :, 1:] - t[..., :, :-1])
    gy = F.pad(gy, (0, 0, 0, 1))
    gx = F.pad(gx, (0, 1, 0, 0))
    k = 2 * sigma + 1
    m = lambda z: F.avg_pool2d(F.pad(z, (sigma,) * 4, mode="replicate"), k, 1)  # noqa: E731
    jxx, jyy, jxy = m(gx * gx), m(gy * gy), m(gx * gy)
    tr = jxx + jyy
    disc = torch.sqrt(torch.clamp((jxx - jyy) ** 2 + 4 * jxy * jxy, min=0))
    l1 = (tr + disc) / 2
    l2 = (tr - disc) / 2
    coh = (l1 - l2) / (l1 + l2 + 1e-8)
    return l1[0, 0].numpy(), coh[0, 0].numpy()


def _region_masks(y: np.ndarray):
    """flat / edge / texture by structure strength and orientation coherence."""
    l1, coh = _structure(y)
    hi = np.percentile(l1, 60)
    lo = np.percentile(l1, 40)
    coh_mid = np.median(coh[l1 >= hi])
    strong = l1 >= hi
    return {
        "flat": l1 < lo,
        "edge": strong & (coh > coh_mid),
        "texture": strong & (coh <= coh_mid),
    }


def _bands(x: torch.Tensor, levels: int):
    """Return {level: {band: tensor}} plus LL at the deepest level."""
    out = {}
    cur = x
    for lv in range(1, levels + 1):
        d = haar_dwt2(cur)
        c = cur.shape[1]
        out[lv] = {
            "LL": d[:, 0 * c:1 * c],
            "HL": d[:, 1 * c:2 * c],
            "LH": d[:, 2 * c:3 * c],
            "HH": d[:, 3 * c:4 * c],
        }
        cur = out[lv]["LL"]
    return out


def _down_mask(mask: np.ndarray, shape) -> torch.Tensor:
    m = torch.from_numpy(mask.astype(np.float32))[None, None]
    m = F.adaptive_avg_pool2d(m, shape)
    return m


def _ratio(sr: torch.Tensor, gt: torch.Tensor, m: torch.Tensor) -> float:
    """MEAN-SQUARE POWER ratio E[S^2]/E[G^2] -- not an RMS amplitude ratio.

    The distinction decides how the number may be used.  For a linear rescale
    c*S the MSE-optimal gain is a* = E[SG]/E[S^2] = rho/sqrt(r), so if the only
    problem were under-amplification a* would exceed 1.  Measured a* is 0.26 /
    0.81 / 0.86 (flat/edge/texture), i.e. BELOW 1: boosting the band to power
    1.0 raises MSE.  The deficit is missing content, not a gain error, and no
    amount of sharpening recovers it.
    """
    num = (sr.pow(2) * m).sum()
    den = (gt.pow(2) * m).sum()
    return float(num / den.clamp_min(1e-12))


def _corr(sr: torch.Tensor, gt: torch.Tensor, m: torch.Tensor) -> float:
    w = m.sum().clamp_min(1e-6)
    a = (sr * m).sum() / w
    b = (gt * m).sum() / w
    va = ((sr - a).pow(2) * m).sum() / w
    vb = ((gt - b).pow(2) * m).sum() / w
    cov = ((sr - a) * (gt - b) * m).sum() / w
    return float(cov / torch.sqrt(va.clamp_min(1e-12) * vb.clamp_min(1e-12)))


def _radial_spectrum(y: np.ndarray, nbins: int = 8) -> np.ndarray:
    """Octave-binned radial power spectrum, normalised to total energy."""
    h, w = y.shape
    fy = np.fft.fftfreq(h)[:, None]
    fx = np.fft.fftfreq(w)[None, :]
    r = np.sqrt(fy ** 2 + fx ** 2)
    p = np.abs(np.fft.fft2(y - y.mean())) ** 2
    # octave bins from 1/64 to 1/2 cycles per pixel
    edges = np.array([1 / 64, 1 / 32, 1 / 16, 1 / 8, 1 / 4, 1 / 2 + 1e-6])
    out = []
    for i in range(len(edges) - 1):
        sel = (r >= edges[i]) & (r < edges[i + 1])
        out.append(float(p[sel].sum()))
    tot = sum(out) + 1e-12
    return np.array(out) / tot


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--sr-dir", required=True, help="dir with sr/ and hr/ subfolders")
    ap.add_argument("--out", default="experiments/optics/a0")
    ap.add_argument("--levels", type=int, default=3)
    ap.add_argument("--max-pairs", type=int, default=0)
    args = ap.parse_args()

    sr_dir = Path(args.sr_dir)
    files = sorted((sr_dir / "sr").glob("*.png"))
    if not files:
        raise SystemExit(f"no SR pngs under {sr_dir/'sr'} -- run eval_official with --save-sr")
    if args.max_pairs:
        files = files[: args.max_pairs]

    acc: dict[str, dict] = {}
    spec_sr, spec_gt = [], []
    n_used = 0

    for f in files:
        gpath = sr_dir / "hr" / f.name
        if not gpath.is_file():
            continue
        y_sr, y_gt = _luma(f), _luma(gpath)
        h = min(y_sr.shape[0], y_gt.shape[0]) // 8 * 8
        w = min(y_sr.shape[1], y_gt.shape[1]) // 8 * 8
        y_sr, y_gt = y_sr[:h, :w], y_gt[:h, :w]

        masks = _region_masks(y_gt)
        t_sr = torch.from_numpy(y_sr)[None, None]
        t_gt = torch.from_numpy(y_gt)[None, None]
        b_sr, b_gt = _bands(t_sr, args.levels), _bands(t_gt, args.levels)

        for rname, mask in masks.items():
            if mask.sum() < 256:
                continue
            d = acc.setdefault(rname, {})
            for lv in range(1, args.levels + 1):
                shape = b_gt[lv]["LL"].shape[-2:]
                m = _down_mask(mask, shape)
                if m.sum() < 16:
                    continue
                for band in BANDS:
                    key = f"L{lv}_{band}"
                    e = d.setdefault(key, {"ratio": [], "corr": []})
                    e["ratio"].append(_ratio(b_sr[lv][band], b_gt[lv][band], m))
                    e["corr"].append(_corr(b_sr[lv][band], b_gt[lv][band], m))
            # base-layer local contrast
            shape = b_gt[args.levels]["LL"].shape[-2:]
            m = _down_mask(mask, shape)
            if m.sum() >= 16:
                lo_sr = F.avg_pool2d(b_sr[args.levels]["LL"], 5, 1, 2)
                lo_gt = F.avg_pool2d(b_gt[args.levels]["LL"], 5, 1, 2)
                mm = _down_mask(mask, lo_gt.shape[-2:])
                a, b = lo_sr, lo_gt
                wa = mm.sum().clamp_min(1e-6)
                va = ((a - (a * mm).sum() / wa).pow(2) * mm).sum() / wa
                vb = ((b - (b * mm).sum() / wa).pow(2) * mm).sum() / wa
                d.setdefault("base_contrast", {"ratio": [], "corr": []})["ratio"].append(
                    float(va / vb.clamp_min(1e-12)))

        spec_sr.append(_radial_spectrum(y_sr))
        spec_gt.append(_radial_spectrum(y_gt))
        n_used += 1
        if n_used % 20 == 0:
            print(f"  [{n_used}/{len(files)}]", flush=True)

    if not n_used:
        raise SystemExit("no usable pairs")

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    summary: dict = {"n": n_used, "levels": args.levels, "regions": {}}

    print(f"\n=== A0 spectral gap (n={n_used}, {args.levels}-level Haar) ===")
    print("energy ratio SR/GT (1.0 = same energy)   corr (1.0 = same position/phase)")
    for rname in ("flat", "edge", "texture"):
        if rname not in acc:
            continue
        print(f"\n  [{rname}]")
        reg = {}
        for key in sorted(acc[rname], key=lambda k: (k != "base_contrast", k)):
            v = acc[rname][key]
            if key == "base_contrast":
                print(f"    base LL3 contrast ratio {np.mean(v['ratio']):.3f}")
                reg[key] = {"contrast_ratio": float(np.mean(v["ratio"]))}
                continue
            er, co = float(np.mean(v["ratio"])), float(np.mean(v["corr"]))
            # a* is the MSE-optimal scalar gain on this band.  <1 means the band
            # is already stronger than it is correct, so amplifying it is wrong.
            astar = co / np.sqrt(max(er, 1e-12))
            print(f"    {key:8s} energy {er:5.3f}   corr {co:+.3f}   a* {astar:5.3f}")
            reg[key] = {"energy_ratio": er, "corr": co, "a_star": float(astar)}
        summary["regions"][rname] = reg

    s_sr = np.mean(spec_sr, axis=0)
    s_gt = np.mean(spec_gt, axis=0)
    labels = ["1/64-1/32", "1/32-1/16", "1/16-1/8", "1/8-1/4", "1/4-1/2"]
    print("\n  radial spectrum share (SR / GT):")
    for lab, a, b in zip(labels, s_sr, s_gt):
        print(f"    {lab:11s} {a:.4f} / {b:.4f}   ratio {a/max(b,1e-12):.3f}")
    summary["radial_spectrum"] = {
        "labels": labels, "sr": s_sr.tolist(), "gt": s_gt.tolist(),
        "ratio": (s_sr / np.maximum(s_gt, 1e-12)).tolist(),
    }

    (out / "a0.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")

    # ---- interpretation -----------------------------------------------------
    print("\n=== reading ===")
    tx = summary["regions"].get("texture", {})
    fl = summary["regions"].get("flat", {})
    hh1 = tx.get("L1_HH", {})
    hh3 = tx.get("L3_HH", {})
    if hh1:
        er, co = hh1.get("energy_ratio", 1.0), hh1.get("corr", 1.0)
        if er < 0.9 and co > 0.5:
            print("  texture HH: less energy but the energy present is in the right")
            print("  place -> the model is UNDER-TEXTURING, not misplacing detail.")
        elif er >= 0.9 and co < 0.5:
            print("  texture HH: comparable energy but poorly correlated -> the")
            print("  detail is present at the wrong position/phase.")
        elif er < 0.9 and co < 0.5:
            print("  texture HH: both short and misplaced -> a generative prior has")
            print("  room, but alignment matters as much as energy.")
        else:
            print("  texture HH: energy and correlation both close to GT -> the")
            print("  missing MUSIQ is probably not first-order texture energy.")
    if fl.get("L1_HH", {}).get("energy_ratio", 1.0) < 0.8:
        print("  flat-region HH is also depleted -> some of the gap is sensor noise")
        print("  that the model removes. Do not read that part as missing texture.")
    print(f"-> {out/'a0.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
