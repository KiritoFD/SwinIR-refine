"""Prediction-independent registration and the three reliability masks.

The problem this replaces
-------------------------
`physics_loss.bounded_align_target(pred, hr)` searched nine whole-patch shifts
and picked the one minimising |pred - shift(hr)|.  That makes the *target* a
function of the *prediction*: as the network changes, so does the ground truth it
is scored against.  Loss goes down and structure still drifts.  It is a
self-consistent way to look improved.

What replaces it
----------------
Registration is estimated once, from the observations only (LR-upsampled vs HR),
cached to disk, and read back as fixed data.  Nothing in the training loop is
allowed to re-estimate it.  The docx plan calls this "offline, prediction-
independent flow + mask", and it is the single change in the plan that has the
least risk and the most obvious diagnostic effect.

Three masks, kept separate on purpose
-------------------------------------
M_geo    can these two pixels be trusted as the same scene point?
M_photo  is the local exposure / colour explicable?
M_detail can the LR even carry the high frequency being supervised?

Collapsing them into one "confidence" is the mistake the plan warns about: a
saturated highlight and an occluded edge deserve different treatment, and a
single scalar cannot express that.
"""

from __future__ import annotations

from dataclasses import dataclass

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# Masks
# --------------------------------------------------------------------------- #

@dataclass
class Reliability:
    """Per-pixel masks in HR resolution, all in [0, 1]."""

    m_geo: torch.Tensor
    m_photo: torch.Tensor
    m_detail: torch.Tensor

    @property
    def supervise(self) -> torch.Tensor:
        """Where the geometric + photometric losses may be evaluated."""
        return self.m_geo * self.m_photo

    def to(self, device) -> "Reliability":
        return Reliability(self.m_geo.to(device), self.m_photo.to(device),
                           self.m_detail.to(device))


def geo_mask(flow_fwd: torch.Tensor, flow_bwd: torch.Tensor,
             max_shift: float = 2.0, tol: float = 0.5) -> torch.Tensor:
    """Forward-backward consistency of an estimated flow pair.

    A pixel is geometrically trustworthy when warping it forward and back
    returns approximately to where it started.  Occlusions and aperture-ambiguous
    edges fail this; genuinely registered texture passes.

    `flow_fwd` / `flow_bwd` are (B,2,H,W) displacements in HR pixels.
    """
    # back-warp the backward flow to the forward-warped location
    base = _identity_grid(flow_fwd)
    sample_at = base + _to_norm(flow_fwd, flow_fwd)
    bwd_here = F.grid_sample(flow_bwd, sample_at, mode="bilinear",
                             align_corners=True, padding_mode="border")
    err = (flow_fwd + bwd_here).pow(2).sum(1).sqrt()
    mag_ok = (flow_fwd.pow(2).sum(1).sqrt() <= max_shift).float()
    return torch.exp(-(err / tol) ** 2) * mag_ok


def _to_norm(flow: torch.Tensor, like: torch.Tensor) -> torch.Tensor:
    """Convert pixel displacements to normalised grid units for grid_sample."""
    h, w = like.shape[-2:]
    scale = torch.tensor([2.0 / max(w - 1, 1), 2.0 / max(h - 1, 1)],
                         device=flow.device, dtype=flow.dtype)
    return flow.permute(0, 2, 3, 1) * scale


def _identity_grid(x: torch.Tensor) -> torch.Tensor:
    b, _, h, w = x.shape
    ys = torch.linspace(-1, 1, h, device=x.device, dtype=x.dtype)
    xs = torch.linspace(-1, 1, w, device=x.device, dtype=x.dtype)
    gy, gx = torch.meshgrid(ys, xs, indexing="ij")
    return torch.stack([gx, gy], dim=-1)[None].expand(b, -1, -1, -1)


def photo_mask(lr_up: torch.Tensor, hr: torch.Tensor,
               sat_lo: float = 0.02, sat_hi: float = 0.98,
               grad_floor: float = 0.01) -> torch.Tensor:
    """Reject saturated and flat regions where exposure cannot be identified.

    A clipped pixel carries no gradient about the photometric gain, and a flat
    region carries no gradient about anything.  Both would otherwise contribute
    a constant to the loss and a zero to the Jacobian, which biases the fit.
    """
    sat = ((hr < sat_lo) | (hr > sat_hi)).float().mean(1, keepdim=True)
    m_sat = 1.0 - sat
    gx = hr[:, :, :, 1:] - hr[:, :, :, :-1]
    gy = hr[:, :, 1:, :] - hr[:, :, :-1, :]
    gx = F.pad(gx, (0, 1, 0, 0))
    gy = F.pad(gy, (0, 0, 0, 1))
    grad = (gx.abs() + gy.abs()).mean(1, keepdim=True)
    m_grad = (grad / max(grad_floor, 1e-6)).clamp(0, 1)
    return (m_sat * m_grad).clamp(0, 1)


def detail_mask(lr_up: torch.Tensor, stop: float = 0.5) -> torch.Tensor:
    """Where the LR actually carries detail: high local variance in LR.

    Used to gate optional generation strength γ (P2), never to gate fidelity
    losses.  A region with no LR detail has nothing to be consistent with, so
    "enhancing" it is pure hallucination.
    """
    # avg_pool2d(4,4) floors H/4 and W/4, so on an odd frame the upsampled mask
    # comes back 1-3 px short.  That is what made 28 of 406 cached masks have
    # m_detail 2 px smaller than m_geo/m_photo, which then broke np.stack in the
    # loader.  Pad to a multiple of 4 and crop back so the shape is preserved.
    h, w = lr_up.shape[-2:]
    pad_h, pad_w = (-h) % 4, (-w) % 4
    x = F.pad(lr_up, (0, pad_w, 0, pad_h), mode="replicate") if (pad_h or pad_w) else lr_up
    mu = F.avg_pool2d(x, 4, 4)
    var = F.avg_pool2d(x * x, 4, 4) - mu * mu
    std = var.clamp_min(0).sqrt().mean(1, keepdim=True)
    out = (std / max(stop, 1e-6)).clamp(0, 1).repeat_interleave(4, 2).repeat_interleave(4, 3)
    return out[..., :h, :w]


# --------------------------------------------------------------------------- #
# Registration
# --------------------------------------------------------------------------- #

def estimate_shift(lr_up: torch.Tensor, hr: torch.Tensor,
                   radius: int = 4, iters: int = 5) -> torch.Tensor:
    """Whole-patch sub-pixel shift of `hr` onto `lr_up` by local search.

    Deliberately tiny: a coarse integer search over ±radius, then sub-pixel
    refinements via the same pattern search with a doubling step.  It is not a
    flow estimator and does not try to be.  It exists to provide (a) the warp
    prior δ and (b) a diagnostic of how much residual misregistration the pair
    actually has.

    `iters` counts halvings from `radius`, so iters=5 starting at 4 reaches
    4 -> 2 -> 1 -> 0.5 -> 0.25, i.e. quarter-pixel precision.  Three halvings
    (the first version) stopped at 1 px and systematically under-estimated the
    tangential component.

    Returns (B, 2) shifts in HR pixels.
    """
    b = lr_up.shape[0]
    dev, dt = lr_up.device, lr_up.dtype
    shift = torch.zeros(b, 2, device=dev, dtype=dt)

    def score(s: torch.Tensor) -> torch.Tensor:
        theta = torch.zeros(b, 2, 3, device=dev, dtype=dt)
        theta[:, 0, 0] = theta[:, 1, 1] = 1.0
        theta[:, 0, 2] = s[:, 0] * 2.0 / max(hr.shape[-1] - 1, 1)
        theta[:, 1, 2] = s[:, 1] * 2.0 / max(hr.shape[-2] - 1, 1)
        grid = F.affine_grid(theta, hr.shape, align_corners=True)
        warped = F.grid_sample(hr, grid, mode="bilinear", padding_mode="border",
                               align_corners=True)
        return -(warped - lr_up).abs().mean(dim=(1, 2, 3))

    best = score(shift)
    step = float(radius)
    for _ in range(iters):
        for dx, dy in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            cand = shift + torch.tensor([dx * step, dy * step], device=dev, dtype=dt)
            s = score(cand)
            better = s > best
            best = torch.where(better, s, best)
            shift = torch.where(better[:, None], cand, shift)
        step /= 2.0
    return shift


def registration_quality(lr_up: torch.Tensor, hr: torch.Tensor, shift: torch.Tensor) -> torch.Tensor:
    """Per-image reduction of |warp(hr) - lr_up| after registration.

    This is the number that decides whether an image pair is usable at all.
    Reported per camera and per spatial bin in the S1 diagnostics.
    """
    b = hr.shape[0]
    theta = torch.zeros(b, 2, 3, device=hr.device, dtype=hr.dtype)
    theta[:, 0, 0] = theta[:, 1, 1] = 1.0
    theta[:, 0, 2] = shift[:, 0] * 2.0 / max(hr.shape[-1] - 1, 1)
    theta[:, 1, 2] = shift[:, 1] * 2.0 / max(hr.shape[-2] - 1, 1)
    grid = F.affine_grid(theta, hr.shape, align_corners=True)
    warped = F.grid_sample(hr, grid, mode="bilinear", padding_mode="border",
                           align_corners=True)
    return (warped - lr_up).abs().mean(dim=(1, 2, 3))


__all__ = [
    "Reliability", "geo_mask", "photo_mask", "detail_mask",
    "estimate_shift", "registration_quality",
]
