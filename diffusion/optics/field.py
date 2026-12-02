"""Smooth interpolation of optical parameters over the sensor field.

Why this is a separate module
-----------------------------
A single global PSF is the D₁ baseline.  Real lenses are sharper in the centre
and astigmatic toward the corners, so D₂ conditions on the field radius r and the
azimuth θ.  The temptation is to fit one kernel per patch and let the network
sort it out; with 390 pairs that simply memorises noise.

What is implemented instead: a *low-order* polynomial in (r, θ) whose
coefficients are shared across the whole image.  Two or three coefficients can be
identified from a few thousand patches; a per-patch kernel cannot.

Unidentifiability guard
-----------------------
Radius and PSF width trade off against the warp: a patch that is blurred can be
explained either by a wider kernel or by a small shift.  `FieldModel` therefore
never estimates anything itself -- it *interpolates* coefficients that
`calibration.py` estimated under an explicit constraint (warp bounded to ±0.5 HR
px, PSF width bounded to a physically plausible range).  Keeping estimation and
representation apart is what makes the resulting field auditable.
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import torch


@dataclass
class FieldCoords:
    """Normalised sensor coordinates, in [-1, 1], where 0 is the optical centre.

    `radius` is the Euclidean distance from the centre (0 at centre, ~1 at
    corner); `cos_t` / `sin_t` give the azimuth.  These are the same three
    quantities `data.py` puts into the `optics` tensor, so a calibration fitted
    here applies directly to what the network sees at training time.
    """

    radius: torch.Tensor       # (B,)
    cos_t: torch.Tensor        # (B,)
    sin_t: torch.Tensor        # (B,)

    @classmethod
    def from_uv(cls, u: torch.Tensor, v: torch.Tensor) -> "FieldCoords":
        r = torch.sqrt(u * u + v * v).clamp_min(1e-6)
        return cls(radius=r, cos_t=u / r, sin_t=v / r)

    @classmethod
    def from_patch(cls, top: int, left: int, h: int, w: int,
                   full_h: int, full_w: int) -> "FieldCoords":
        """Field coordinates of a patch centre, using FULL-FRAME coordinates.

        The docx audit checklist calls this out: a crop-local radius is not a
        field radius.  A patch in the corner of the frame must get r≈1 even if it
        is the centre of its own crop.
        """
        cy = (top + h / 2.0) / max(full_h, 1) * 2.0 - 1.0
        cx = (left + w / 2.0) / max(full_w, 1) * 2.0 - 1.0
        u = torch.tensor([cx], dtype=torch.float32)
        v = torch.tensor([cy], dtype=torch.float32)
        return cls.from_uv(u, v)


class FieldModel(torch.nn.Module):
    """Interpolate PSF log-widths over the field with a low-order polynomial.

    sigma(r) = exp(a0 + a1*r + a2*r^2)                radial part
    aniso(r,θ) = a3 * r * cos(2θ)                     astigmatism (2nd harmonic)

    The cos(2θ) term is the lowest-order azimuthal dependence a rotationally
    symmetric lens can have; cos(θ) would break inversion symmetry, which no
    centred optical system exhibits.  With a1=a2=a3=0 this collapses to the
    global D₁ kernel, so the field model is a strict generalisation -- it can
    always represent "one PSF everywhere", which is what makes the D₁→D₂
    comparison meaningful.
    """

    def __init__(self, a0: float = math.log(0.6), a1: float = 0.0,
                 a2: float = 0.0, a3: float = 0.0, anisotropy: float = 0.0):
        super().__init__()
        self.a0 = torch.nn.Parameter(torch.tensor(float(a0)))
        self.a1 = torch.nn.Parameter(torch.tensor(float(a1)))
        self.a2 = torch.nn.Parameter(torch.tensor(float(a2)))
        self.a3 = torch.nn.Parameter(torch.tensor(float(a3)))
        self.anisotropy = torch.nn.Parameter(torch.tensor(float(anisotropy)))

    def forward(self, field: FieldCoords) -> dict[str, torch.Tensor]:
        """Return per-sample sigma_r, sigma_t and theta for the PSF builder."""
        r, ct, st = field.radius, field.cos_t, field.sin_t
        log_s = self.a0 + self.a1 * r + self.a2 * r * r
        # radial width grows toward the corners; tangential width grows less
        # (lenses are typically better corrected in the sagittal direction)
        cos2t = ct * ct - st * st
        log_sr = log_s + self.a3 * r * cos2t
        log_st = log_sr - torch.tanh(self.anisotropy) * r
        theta = torch.atan2(st, ct)          # azimuth sets the kernel orientation
        return {"sigma_r": torch.exp(log_sr), "sigma_t": torch.exp(log_st), "theta": theta}

    def is_effectively_global(self, tol: float = 1e-4) -> bool:
        """True when the field dependence has been driven to ~0 (i.e. this is D₁).

        Calibration uses this to decide whether the extra field parameters earned
        their keep: if val error is unchanged and this returns True, D₂ must be
        rejected rather than kept with near-zero coefficients that merely make the
        model look more sophisticated.
        """
        with torch.no_grad():
            return all(float(getattr(self, n).abs()) < tol for n in ("a1", "a2", "a3", "anisotropy"))


def spatial_bins(radius: torch.Tensor, edges: tuple[float, ...] = (0.0, 0.35, 0.7, 1.5)) -> torch.Tensor:
    """Bucket samples into centre / mid-ring / edge, per the docx reporting split.

    Returns a long tensor of bin indices. Report results per bin so that a PSF
    improvement that only shows up in the centre is visible as such, instead of
    being averaged into a single number that looks like a uniform win.
    """
    out = torch.zeros_like(radius, dtype=torch.long)
    for i in range(1, len(edges)):
        out = out + (radius >= edges[i]).long()
    return out.clamp_max(len(edges) - 1)


__all__ = ["FieldCoords", "FieldModel", "spatial_bins"]
