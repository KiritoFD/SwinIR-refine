"""E0: is there a local geometric residual worth modelling?

Why this exists
---------------
RealSR (Cai et al., ICCV 2019) is captured by changing the FOCAL LENGTH of one
DSLR, not by a beam splitter -- that is ImagePairs (Joze et al., CVPRW 2020).
A zoom change moves the effective optical centre and changes the distortion
profile, so a residual field after their progressive alignment is physically
expected.  A "no parallax by construction" argument therefore does NOT apply, and
an earlier version of probe_parallax.py drew the wrong conclusion from a wrong
statistic: |mean slope| / (scatter across scenes) is a standardised effect size,
not a test of the mean.  The correct statistic is t = mean / (sd/sqrt(n)).

This script asks the question properly, in the order the answer requires:

  step 1  validate the estimator on synthetic sub-pixel shifts.  Any claim about
          a 0.2 px effect is worthless if the tool cannot recover a known 0.2 px.

  step 2  compare three models of the tile-shift field on HELD-OUT tiles:
            M0  constant translation          2 params
            M1  affine (translation+linear)   6 params  <- zoom/rotation
            M2  local (interpolated from neighbours)  <- free-form residual
          A local model is only justified if it beats affine on tiles it did not
          see, by more than the estimator's own noise.

Step 2 is the model-selection test.  Comparing the spread across tiles (as the
first version did) cannot distinguish a smooth physical field from per-tile
noise, because both raise the spread.

Usage:
    python scripts/server/optics/diag_geometry_e0.py --n 40 --grid 4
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


def _shift_image(x: torch.Tensor, dy: float, dx: float) -> torch.Tensor:
    """Sub-pixel translate by (dy, dx) pixels, border-replicated."""
    h, w = x.shape[-2:]
    theta = torch.zeros(1, 2, 3, device=x.device, dtype=x.dtype)
    theta[0, 0, 0] = theta[0, 1, 1] = 1.0
    theta[0, 0, 2] = dx * 2.0 / max(w - 1, 1)
    theta[0, 1, 2] = dy * 2.0 / max(h - 1, 1)
    grid = F.affine_grid(theta, x.shape, align_corners=True)
    return F.grid_sample(x, grid, mode="bilinear", padding_mode="border",
                         align_corners=True)


def step1_estimator_accuracy(pairs, n_img: int, dev, iters: int = 5) -> dict:
    """Recover known sub-pixel shifts; report bias and RMSE per magnitude.

    This runs FIRST because every later claim is bounded by it.  With the default
    iters=5 the pattern search steps 4 -> 2 -> 1 -> 0.5 -> 0.25, so the estimator
    quantises to 0.25 px; a true 0.2 px shift comes back as 0.25.  Reporting a
    local residual of ~0.2 px with this tool would be reporting the tool's own
    resolution, so the achieved resolution is measured and printed explicitly.
    """
    mags = [0.1, 0.2, 0.3, 0.4, 0.5]
    errs: dict[float, list[float]] = {m: [] for m in mags}
    vec_errs: dict[float, list[float]] = {m: [] for m in mags}

    for hr_path in pairs[:n_img]:
        hr = _load_rgb(hr_path).to(dev)
        # crop to a tile-sized patch so the test matches how the tool is used
        h, w = hr.shape[-2:]
        th, tw = min(256, h), min(256, w)
        hr = hr[..., (h - th) // 2:(h - th) // 2 + th, (w - tw) // 2:(w - tw) // 2 + tw]
        for m in mags:
            for ang in (0.0, np.pi / 4, np.pi / 2, 3 * np.pi / 4):
                dy, dx = m * np.sin(ang), m * np.cos(ang)
                shifted = _shift_image(hr, dy, dx)
                s = estimate_shift(shifted, hr, iters=iters)
                # Convention, verified pointwise on a real image: the returned
                # vector is the translation APPLIED to produce the first
                # argument, with component 0 = x and component 1 = y.  So
                # estimate_shift(shift(hr, d), hr) == d, not -d.  Two earlier
                # versions of this test got the sign and the component order
                # wrong and reported large errors on a working estimator.
                errs[m].append(float(abs(np.hypot(float(s[0, 0]), float(s[0, 1])) - m)))
                vec_errs[m].append(float(np.hypot(float(s[0, 0]) - dx,
                                                  float(s[0, 1]) - dy)))

    out = {}
    for m in mags:
        out[str(m)] = {
            "mag_rmse": float(np.sqrt(np.mean(np.square(errs[m])))),
            "vec_rmse": float(np.sqrt(np.mean(np.square(vec_errs[m])))),
            "n": len(errs[m]),
        }
    return out


def _spearman(a: np.ndarray, b: np.ndarray) -> float:
    ra = np.argsort(np.argsort(a)).astype(np.float64)
    rb = np.argsort(np.argsort(b)).astype(np.float64)
    if ra.std() < 1e-12 or rb.std() < 1e-12:
        return 0.0
    return float(np.corrcoef(ra, rb)[0, 1])


def _tile_centers(grid: int) -> np.ndarray:
    c = []
    for i in range(grid):
        for j in range(grid):
            c.append([(i + 0.5) / grid * 2 - 1, (j + 0.5) / grid * 2 - 1])
    return np.asarray(c)                      # (T, 2) in [-1,1]


def _fit_affine(centers: np.ndarray, shifts: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Least-squares affine [1, u, v] -> (dy, dx), fitted on `train` tiles."""
    A = np.stack([np.ones(len(train)), centers[train, 0], centers[train, 1]], 1)
    coef, *_ = np.linalg.lstsq(A, shifts[train], rcond=None)
    B = np.stack([np.ones(len(centers)), centers[:, 0], centers[:, 1]], 1)
    return B @ coef


def _fit_local(centers: np.ndarray, shifts: np.ndarray, train: np.ndarray) -> np.ndarray:
    """Inverse-distance interpolation from `train` tiles to every tile."""
    out = np.zeros_like(shifts)
    for k in range(len(centers)):
        d = np.linalg.norm(centers[train] - centers[k], axis=1)
        w = 1.0 / np.maximum(d, 1e-6) ** 2
        w = w / w.sum()
        out[k] = (shifts[train] * w[:, None]).sum(0)
    return out


def step2_model_comparison(items, grid: int, dev, iters: int = 5) -> dict:
    """Leave-one-tile-out comparison of constant / affine / local models."""
    centers = _tile_centers(grid)
    T = len(centers)
    res = {"M0": [], "M1": [], "M2": []}
    slopes = []
    tiles_log = []          # per pair: (T,2) shifts and (T,) texture

    for lr_path, hr_path, sc in items:
        lr = _load_rgb(lr_path).to(dev)
        hr = _load_rgb(hr_path).to(dev)
        H = hr.shape[-2] // sc * sc
        W = hr.shape[-1] // sc * sc
        hr = hr[..., :H, :W]
        lr = lr[..., : H // sc, : W // sc]
        lr_up = F.interpolate(lr, size=(H, W), mode="bicubic",
                              align_corners=False).clamp(0, 1)

        th, tw = H // grid, W // grid
        shifts = np.zeros((T, 2), dtype=np.float64)
        for i in range(grid):
            for j in range(grid):
                sl = (slice(None), slice(None),
                      slice(i * th, (i + 1) * th), slice(j * tw, (j + 1) * tw))
                s = estimate_shift(lr_up[sl], hr[sl], iters=iters)
                shifts[i * grid + j] = [float(s[0, 0]), float(s[0, 1])]

        mag = np.linalg.norm(shifts, axis=1)
        slopes.append(float(np.polyfit(np.linalg.norm(centers, axis=1), mag, 1)[0]))

        # Texture per tile: std of a high-pass.  The shift estimator is only
        # unbiased where there is structure to lock onto, so a patchy residual
        # field and a texture-dependent estimator bias look identical unless
        # texture is measured alongside it.
        g = lr_up.mean(1, keepdim=True)
        hp = g - F.avg_pool2d(g, 9, 1, 4)
        tex = np.zeros(T)
        for i in range(grid):
            for j in range(grid):
                tex[i * grid + j] = float(hp[..., i * th:(i + 1) * th,
                                             j * tw:(j + 1) * tw].std())
        tiles_log.append({"shifts": shifts.copy(), "texture": tex})

        for hold in range(T):
            train = np.array([k for k in range(T) if k != hold])
            pred0 = np.repeat(shifts[train].mean(0)[None], T, 0)
            pred1 = _fit_affine(centers, shifts, train)
            pred2 = _fit_local(centers, shifts, train)
            for tag, pred in (("M0", pred0), ("M1", pred1), ("M2", pred2)):
                res[tag].append(float(np.linalg.norm(pred[hold] - shifts[hold])))

    out = {}
    for tag, v in res.items():
        v = np.asarray(v)
        out[tag] = {"median_holdout_err_px": float(np.median(v)),
                    "mean_holdout_err_px": float(v.mean())}
    sl = np.asarray(slopes)
    # Texture confound: does the deviation from the global shift grow where the
    # patch is flat?  If yes, the "local field" is the estimator losing lock,
    # not geometry.
    dev, tex = [], []
    for rec in tiles_log:
        m = rec["shifts"].mean(0)
        dev.extend(np.linalg.norm(rec["shifts"] - m, axis=1).tolist())
        tex.extend(rec["texture"].tolist())
    dev, tex = np.asarray(dev), np.asarray(tex)
    out["texture_confound"] = {
        "pearson_r": float(np.corrcoef(dev, tex)[0, 1]) if dev.std() > 1e-12 else 0.0,
        "spearman_rho": float(_spearman(dev, tex)),
        "deviation_mean_px": float(dev.mean()),
        "deviation_p90_px": float(np.percentile(dev, 90)),
    }
    out["radial_slope"] = {
        "mean": float(sl.mean()), "sd": float(sl.std()),
        "t": float(sl.mean() / max(sl.std(), 1e-12) * np.sqrt(len(sl))),
        "n": int(len(sl)),
    }
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default=".")
    ap.add_argument("--data", default="")
    ap.add_argument("--out", default="experiments/optics/e0")
    ap.add_argument("--cameras", nargs="+", default=["canon", "nikon"])
    ap.add_argument("--scale", type=int, default=2)
    ap.add_argument("--n", type=int, default=40)
    ap.add_argument("--n-synth", type=int, default=6)
    ap.add_argument("--grid", type=int, default=4)
    ap.add_argument("--iters", type=int, default=5,
                    help="pattern-search halvings; resolution is 4/2**iters px "
                         "(5 -> 0.25 px, 8 -> 0.031 px)")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()

    data_root = args.data or str(Path(args.root) / "data" / "RealSR(V3)")
    dev = torch.device(args.device if torch.cuda.is_available() else "cpu")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    report: dict = {"grid": args.grid, "n_pairs": args.n}

    for cam in args.cameras:
        title = cam.capitalize()
        items = build_index(data_root, cameras=(title,), split="Train", scale=args.scale)
        if not items:
            raise SystemExit(f"no pairs for {cam}")
        items = items[: args.n]

        print(f"\n=== {cam}: step 1, estimator accuracy on synthetic shifts ===")
        hr_paths = [hr for _lr, hr, _sc in items]
        acc = step1_estimator_accuracy(hr_paths, args.n_synth, dev, iters=args.iters)
        for m, v in acc.items():
            print(f"  true {m} px -> magnitude RMSE {v['mag_rmse']:.4f}, "
                  f"vector RMSE {v['vec_rmse']:.4f}  (n={v['n']})")

        print(f"=== {cam}: step 2, held-out model comparison ({args.grid}x{args.grid}) ===")
        mc = step2_model_comparison(items, args.grid, dev, iters=args.iters)
        for tag, label in (("M0", "constant translation"), ("M1", "affine"),
                           ("M2", "local (IDW neighbours)")):
            print(f"  {tag} {label:24s} median holdout err "
                  f"{mc[tag]['median_holdout_err_px']:.4f} px")
        tc = mc["texture_confound"]
        print(f"  deviation from global shift: mean {tc['deviation_mean_px']:.4f} px, "
              f"p90 {tc['deviation_p90_px']:.4f} px")
        print(f"  vs tile texture: pearson r {tc['pearson_r']:+.3f}, "
              f"spearman rho {tc['spearman_rho']:+.3f}")
        rs = mc["radial_slope"]
        print(f"  radial slope mean {rs['mean']:+.4f}  sd {rs['sd']:.4f}  "
              f"t {rs['t']:+.2f} (n={rs['n']})")

        report[cam] = {"estimator": acc, "models": mc}

    (out / "e0.json").write_text(json.dumps(report, indent=2), encoding="utf-8")

    print("\n=== reading ===")
    for cam, r in report.items():
        if not isinstance(r, dict) or "models" not in r:
            continue                      # skip the scalar metadata keys
        noise = r["estimator"]["0.2"]["vec_rmse"]
        e0v = r["models"]["M0"]["median_holdout_err_px"]
        e1 = r["models"]["M1"]["median_holdout_err_px"]
        e2 = r["models"]["M2"]["median_holdout_err_px"]
        tc = r["models"]["texture_confound"]
        print(f"  {cam}: estimator vector RMSE at 0.2 px = {noise:.4f}")
        print(f"        constant {e0v:.4f} | affine {e1:.4f} | local {e2:.4f} px")
        print(f"        deviation from global shift {tc['deviation_mean_px']:.4f} px "
              f"= {tc['deviation_mean_px']/max(noise,1e-9):.1f}x the noise floor")
        print(f"        texture correlation r={tc['pearson_r']:+.3f}")
        # Three-way reading, because two of the three cases are not "geometry".
        if tc["deviation_mean_px"] < 2 * noise:
            print("        -> no spatial structure beyond the estimator noise.")
        elif abs(tc["pearson_r"]) > 0.4:
            print("        -> structure is CONFOUNDED with texture; the estimator")
            print("           loses lock on flat patches. This is not evidence of a")
            print("           geometric field. Needs a texture-controlled estimator.")
        else:
            print("        -> structure is real and NOT texture-driven. Local")
            print("           geometry is worth modelling (E0 positive).")
    print(f"-> {out/'e0.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
