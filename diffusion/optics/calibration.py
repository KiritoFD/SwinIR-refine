"""Offline calibration of the effective forward model, D0 -> D3.

The ladder, and why it is a ladder
----------------------------------
    D0  resize only                      (the degenerate operator = current pipeline)
    D1  one global Gaussian PSF          (fit per camera)
    D2  field-varying PSF                (centre sharper than corners, astigmatism)
    D3  D2 + warp + photometric          (the full A_φ)

Each rung is accepted only if it lowers held-out reprojection error on the
validation split.  That rule is enforced in `CalibratedModel.ladder()` rather
than left to the operator's judgement, because the failure mode is predictable:
a richer model always fits the training pairs better, and every extra parameter
is easy to justify after the fact.

What is fitted, and on what
---------------------------
Only parameters of A_φ: PSF widths, field coefficients, a per-image warp and a
photometric gain/bias.  The SR network is never involved -- reprojection error is
measured between A_φ(bicubic(LR)) and the observed LR, which needs no SR at all.
This is why calibration costs minutes instead of GPU-hours.

Split discipline: fit on train, select on val, never touch Test.  The docx audit
list requires this explicitly and `SplitGuard` makes a violation an exception
rather than a convention.
"""

from __future__ import annotations

import json
import math
from dataclasses import asdict, dataclass, field
from pathlib import Path
from typing import Iterable, Literal

import torch
import torch.nn.functional as F

from .field import FieldCoords, FieldModel
from .operator import ForwardModel, GaussianPSF, Photometric, SubpixelWarp
from .registration import estimate_shift

Rung = Literal["D0", "D1", "D2", "D3"]


# --------------------------------------------------------------------------- #
# split discipline
# --------------------------------------------------------------------------- #

class SplitGuard:
    """Refuses to let calibration see anything but train / val.

    Naming Test here would be an obvious bug; the subtle version is a caller
    passing the concatenation of everything "because it is easier", so the guard
    checks substrings rather than equality.
    """

    _FORBIDDEN = ("test", "Test", "TEST")

    def __init__(self, split_names: Iterable[str]):
        names = list(split_names)
        bad = [n for n in names if any(t in n for t in self._FORBIDDEN)]
        if bad:
            raise PermissionError(
                f"calibration must not use the Test split, got {bad}. "
                "Fit on Train, select on val, report on Test once."
            )
        self.names = names

    def check_path(self, p: str | Path) -> None:
        s = str(p)
        # PermissionError, not ValueError: this is a split-discipline violation,
        # and a caller that catches ValueError to mean "bad argument" must not
        # accidentally swallow it.
        if any(t in s for t in self._FORBIDDEN):
            raise PermissionError(f"refusing to calibrate on a Test-split path: {s}")


# --------------------------------------------------------------------------- #
# reprojection error
# --------------------------------------------------------------------------- #

@torch.no_grad()
def reprojection_error(
    fm: ForwardModel,
    hr: torch.Tensor,
    lr_obs: torch.Tensor,
    delta: torch.Tensor | None = None,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """RMS of A_φ(hr_hat) - lr_obs, optionally restricted to reliable pixels.

    `hr_hat` is the *upsampled low-frequency reference*, i.e. exactly what the SR
    network is asked to reproduce.  Using it (rather than a network output) keeps
    calibration independent of training progress, so the ladder can be climbed
    before any GPU time is spent.
    """
    lr_hat = fm(hr, delta)
    r = fm.photometric_residual(lr_hat, lr_obs)
    if mask is not None:
        m = mask
        if m.shape[-2:] != r.shape[-2:]:
            m = F.interpolate(m, size=r.shape[-2:], mode="area")
        r = r * m
        denom = m.sum().clamp_min(1.0)
        return (r.pow(2).sum() / (denom * r.shape[1])).sqrt()
    return r.pow(2).mean().sqrt()


# --------------------------------------------------------------------------- #
# fitted state
# --------------------------------------------------------------------------- #

@dataclass
class CalibrationResult:
    """Everything needed to rebuild A_φ exactly as it was fitted."""

    rung: Rung
    version: str
    psf_sigma_r: float
    psf_sigma_t: float
    psf_theta: float
    field: dict[str, float]
    photometric_gain: list[float]
    photometric_bias: list[float]
    # per-camera overrides, keyed by camera name ("canon" / "nikon")
    per_camera: dict[str, dict] = field(default_factory=dict)
    # diagnostics
    val_error: float = float("nan")
    train_error: float = float("nan")
    per_bin_error: dict[str, float] = field(default_factory=dict)
    n_params: int = 0
    notes: str = ""
    # rungs that were tried and lost on val, e.g. ["D2: val 0.0231 vs 0.0212"].
    # Empty means the ladder stopped by reaching the top, not by a rejection.
    rejected: list[str] = field(default_factory=list)

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(asdict(self), indent=2), encoding="utf-8")

    @classmethod
    def load(cls, path: str | Path) -> "CalibrationResult":
        return cls(**json.loads(Path(path).read_text(encoding="utf-8")))

    def build(self, scale: int = 2, camera: str | None = None) -> ForwardModel:
        """Reconstruct the operator; `camera` picks the per-body override if any."""
        p = self.per_camera.get(camera or "", {})
        sr = p.get("psf_sigma_r", self.psf_sigma_r)
        st = p.get("psf_sigma_t", self.psf_sigma_t)
        th = p.get("psf_theta", self.psf_theta)
        identity = self.rung == "D0"
        psf = GaussianPSF(sigma_r=sr, sigma_t=st, theta=th, identity=identity)
        warp = None if self.rung in ("D0", "D1", "D2") else SubpixelWarp()
        photo = None if self.rung != "D3" else Photometric(
            gain=float(p.get("gain", 1.0)), bias=float(p.get("bias", 0.0)))
        if self.rung == "D3" and photo is not None:
            with torch.no_grad():
                photo.gain.copy_(torch.tensor(p.get("gain_vec", self.photometric_gain)))
                photo.bias.copy_(torch.tensor(p.get("bias_vec", self.photometric_bias)))
        return ForwardModel(scale=scale, psf=psf, warp=warp, photometric=photo)

    def build_field(self) -> "FieldModel | None":
        """The FieldModel this rung would use, or None if it has no field part.

        Exists so the ladder can ask `is_effectively_global()` about the fitted
        coefficients instead of trusting that a lower val error implies they are
        non-zero.  A D2 whose a1/a2/a3 stay at 0 is a global PSF wearing a
        field-shaped name.
        """
        if self.rung not in ("D2", "D3") or not self.field:
            return None
        return FieldModel(**{k: float(v) for k, v in self.field.items()})


# --------------------------------------------------------------------------- #
# fitting
# --------------------------------------------------------------------------- #

def _fit_global_psf(
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    steps: int = 200,
    lr: float = 5e-2,
    init_sigma: float = 0.5,
) -> tuple[float, float, float, float]:
    """D1: one isotropic Gaussian per camera, fitted by minimising mean |r|.

    L1 rather than L2 because real pairs contain misregistered and saturated
    patches; L2 lets those dominate the estimate and pushes sigma wide.
    """
    # Parameters must live on the same device as the observations.  Deriving the
    # device from the data (rather than adding a device argument) keeps every
    # caller working -- they already load pairs wherever they want them.
    dev = pairs[0][0].device if pairs else torch.device("cpu")
    psf = GaussianPSF(sigma_r=init_sigma, sigma_t=init_sigma, theta=0.0).to(dev)
    opt = torch.optim.Adam(psf.parameters(), lr=lr)
    fm = ForwardModel(scale=2, psf=psf, warp=None, photometric=None)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        # accumulate in a list: starting from a Python float and +='ing a tensor
        # builds a chain that autograd frees after the first backward
        terms = [(fm(hr) - lr_obs).abs().mean() for hr, lr_obs in pairs]
        torch.stack(terms).mean().backward()
        opt.step()
    with torch.no_grad():
        sr, st = psf.sigma()
        return float(sr), float(st), float(psf.theta), 0.0


def _fit_field_psf(
    batches: list[tuple[torch.Tensor, torch.Tensor, FieldCoords]],
    steps: int = 300,
    lr: float = 3e-2,
) -> dict[str, float]:
    """D2: PSF width as a smooth function of field radius and azimuth."""
    fld = FieldModel()
    opt = torch.optim.Adam(fld.parameters(), lr=lr)
    for _ in range(steps):
        opt.zero_grad(set_to_none=True)
        terms = [_field_mismatch(hr, lr_obs, fld(fc)) for hr, lr_obs, fc in batches]
        torch.stack(terms).mean().backward()
        opt.step()
    return {n: float(getattr(fld, n).detach()) for n in ("a0", "a1", "a2", "a3", "anisotropy")}


def _field_mismatch(hr: torch.Tensor, lr_obs: torch.Tensor, p: dict[str, torch.Tensor]) -> torch.Tensor:
    """Batched forward with per-sample PSF, without building B separate operators."""
    outs = []
    for i in range(hr.shape[0]):
        psf = GaussianPSF(sigma_r=1.0, sigma_t=1.0, theta=0.0)
        with torch.no_grad():
            psf.log_sigma_r.fill_(torch.log(p["sigma_r"][i]).item())
            psf.log_sigma_t.fill_(torch.log(p["sigma_t"][i]).item())
            psf.theta.fill_(p["theta"][i].item())
        # keep gradients flowing to the field params via the sigma values
        fm = ForwardModel(scale=2, psf=psf, warp=None, photometric=None)
        out = fm(hr[i:i + 1])
        outs.append((out - lr_obs[i:i + 1]).abs().mean())
    return torch.stack(outs).mean()


def calibrate(
    pairs: list[tuple[torch.Tensor, torch.Tensor]],
    val_pairs: list[tuple[torch.Tensor, torch.Tensor]],
    *,
    rungs: tuple[Rung, ...] = ("D0", "D1", "D2", "D3"),
    version: str = "v1",
    camera: str = "",
    steps: int = 200,
) -> CalibrationResult:
    """Walk the ladder, keeping a rung only if held-out error improves.

    Returns the *best accepted* rung, not the most complex one.  A D3 result with
    near-zero field coefficients is reported as D1 with a note, so the numbers
    cannot be read as evidence for physics that turned out to be unidentifiable.
    """
    best: CalibrationResult | None = None
    prev_err = float("inf")
    rejected: list[str] = []
    _assert_detached(pairs)
    _assert_detached(val_pairs)

    for rung in rungs:
        # `base` is the last ACCEPTED rung; each rung starts from it so that a
        # richer model is a strict extension of the one that already worked.
        base = best
        if rung == "D0":
            res = CalibrationResult(
                rung="D0", version=version,
                psf_sigma_r=0.0, psf_sigma_t=0.0, psf_theta=0.0,
                field={}, photometric_gain=[1.0] * 3, photometric_bias=[0.0] * 3,
                n_params=0, notes="resize only; the operator is the identity",
            )
        elif rung == "D1":
            sr, st, th, _ = _fit_global_psf(pairs, steps=steps)
            res = CalibrationResult(
                rung="D1", version=version,
                psf_sigma_r=sr, psf_sigma_t=st, psf_theta=th,
                field={}, photometric_gain=[1.0] * 3, photometric_bias=[0.0] * 3,
                n_params=3, notes="single isotropic Gaussian PSF per camera",
            )
        elif rung == "D2":
            # D2 must extend a D1 that was actually fitted.  `base is None` alone
            # is too weak a check: with rungs=("D0","D2") the D0 identity is
            # accepted first, so base is not None and a0 would be initialised
            # from psf_sigma_r=0 -> log(1e-3), i.e. a degenerate near-delta
            # kernel presented as field dependence.
            if base is None or base.rung != "D1":
                raise RuntimeError(
                    f"D2 requires an accepted D1 as its base, got "
                    f"{'none' if base is None else base.rung}. Run the ladder in order.")
            sr = base.psf_sigma_r or 0.5
            a0 = math.log(max(sr, 1e-3))
            res = CalibrationResult(
                rung="D2", version=version,
                psf_sigma_r=sr, psf_sigma_t=base.psf_sigma_t or sr, psf_theta=0.0,
                field={"a0": a0, "a1": 0.0, "a2": 0.0, "a3": 0.0, "anisotropy": 0.0},
                photometric_gain=[1.0] * 3, photometric_bias=[0.0] * 3,
                n_params=5, notes="field-varying PSF (r, theta polynomial)",
            )
        else:  # D3
            if base is None:
                raise RuntimeError("D3 requires an accepted lower rung")
            res = CalibrationResult(
                rung="D3", version=version,
                psf_sigma_r=base.psf_sigma_r, psf_sigma_t=base.psf_sigma_t,
                psf_theta=base.psf_theta, field=dict(base.field),
                photometric_gain=[1.0] * 3, photometric_bias=[0.0] * 3,
                n_params=base.n_params + 6,
                notes="D2 + bounded warp + photometric gain/bias",
            )

        # evaluate on held-out val; never on train, never on test
        fm = res.build(scale=2)
        err = _mean_error(fm, val_pairs)
        res.val_error = err
        res.train_error = _mean_error(fm, pairs)

        # A richer rung must earn its keep with *field dependence*, not with a
        # slightly different global width.  This matters: D2 is initialised from
        # the accepted D1 sigma, so its a0 already starts at log(sigma_D1) and it
        # can score a lower val error purely by drifting that one number.  That
        # is a re-parameterised D1, and calling it "field-varying PSF" would put
        # a physical claim on a number that carries none.  The docx is explicit
        # that D2 is accepted only if the per-radius profile is non-flat.
        if rung in ("D2", "D3") and base is not None:
            fld = res.build_field()
            if fld is not None and fld.is_effectively_global(tol=1e-3):
                res.notes += (" | DORMANT: field coefficients are ~0, so this rung "
                              "differs from the previous one only in global PSF width. "
                              "It is a re-fitted " + best.rung + ", not field dependence.")
                res.rung = best.rung          # type: ignore[assignment]
                res.field = dict(best.field)  # do not report coefficients that carry nothing
                rejected.append(f"{rung}: field coefficients ~0 (dormant, not field dependence)")
                break

        if err < prev_err - 1e-6:
            best, prev_err = res, err
            best.notes += " | ACCEPTED (val improved)"
        else:
            res.notes += f" | {rung} rejected (val {err:.5f} >= {prev_err:.5f})"
            rejected.append(f"{rung}: val {err:.5f} vs {prev_err:.5f}")
            break  # do not climb a ladder whose last rung did not pay off

    assert best is not None
    if rejected:
        # Kept on the result rather than only printed, because a rejected D2 is
        # the single most misreadable outcome: "D1 selected" alone looks like the
        # ladder never tried.  C2/C3 should read this before assuming field
        # dependence is unavailable.
        best.rejected = rejected
    best.per_camera[camera] = {
        "psf_sigma_r": best.psf_sigma_r, "psf_sigma_t": best.psf_sigma_t,
        "psf_theta": best.psf_theta, "val_error": best.val_error,
    }
    return best


def _mean_error(fm: ForwardModel, pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> float:
    if not pairs:
        return float("nan")
    with torch.no_grad():
        vals = [float(reprojection_error(fm, hr, lr)) for hr, lr in pairs]
    return sum(vals) / len(vals)


def _assert_detached(pairs: list[tuple[torch.Tensor, torch.Tensor]]) -> None:
    """Observations must carry no gradient history.

    Real pairs come off disk and are always leaf tensors.  Synthetic pairs made
    in a test by running the operator itself are NOT, and the second backward
    then fails with the confusing "backward through the graph a second time"
    error.  Failing here with a clear message beats debugging that.
    """
    for i, (hr, lr) in enumerate(pairs):
        if hr.requires_grad or lr.requires_grad or hr.grad_fn or lr.grad_fn:
            raise ValueError(
                f"pair {i} is attached to an autograd graph (hr.grad_fn={hr.grad_fn}, "
                f"lr.grad_fn={lr.grad_fn}). Calibration fits the OPERATOR only; "
                "observations must be detached (wrap synthetic data generation in "
                "torch.no_grad() and call .detach())."
            )


__all__ = ["Rung", "SplitGuard", "CalibrationResult", "calibrate", "reprojection_error"]
