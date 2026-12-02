"""Physics-informed supervision: forward consistency, photometric, geometric.

    L_total = L_pixel + 8·L_HaarHF_shift + λ_photo·L_photo + λ_geo·L_geo + λ_phys·L_forward

The order of that line is the whole point of this module.  `L_pixel` and the
Haar term already exist and already work (they are the current 34.31 dB
baseline).  Everything here is additive, mask-weighted, and off by default, so
that "add physics" can never quietly change what the baseline arm computes.

What each term is allowed to do
-------------------------------
L_forward  A_φ(pred) must reproduce the OBSERVED LR.  This is the only term
           that can catch a network inventing HF the lens could never record.
           Weighted by M_geo·M_photo -- a masked-mean (not a plain mean), so
           an image with 30% unreliable area does not get a 3x weaker gradient.

L_photo    Low-frequency brightness/colour agreement only.  Applied after a
           heavy blur so it cannot compete with the HF terms; its job is to stop
           the exposure difference between the two bodies from becoming a
           high-gradient signal the net tries to fit.

L_geo      Edge-position agreement, weighted down (not blurred) where
           registration is unreliable.  Blurring the target is the tempting
           shortcut and it is wrong: it teaches the net to produce soft edges
           everywhere instead of confident edges where confidence is earned.

Gradient-balance note
---------------------
λ_phys is not transferable across configurations.  The docx says to record the
effective gradient ratio and scan {0.02, 0.05, 0.10}; `grad_ratio()` below reports
the actual ‖∇L_forward‖ / ‖∇L_pixel‖ so a weight can be chosen by measurement
rather than by copying `--optical-weight 0.1` from an older run.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F

from ..optics.operator import ForwardModel
from ..optics.registration import Reliability


# --------------------------------------------------------------------------- #
# robust penalties
# --------------------------------------------------------------------------- #

def charbonnier(x: torch.Tensor, eps: float = 1e-3) -> torch.Tensor:
    """sqrt(x^2 + eps^2) - eps -- L1-like near zero, L2-like for big errors.

    Better than L1 at the origin (smooth gradient) and better than L2 at
    outliers (misregistered patches do not dominate).
    """
    return torch.sqrt(x * x + eps * eps) - eps


def _masked_mean(v: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Masked mean that resolves the three resolutions in play.

    Masks are naturally computed at LR (they describe the observation), while
    `v` lives at HR.  Silently broadcasting would either crash or, worse, align
    the wrong corner of the mask with the wrong corner of the image.  So:
    resize the mask to `v`'s spatial size, replicate channels, then reduce.
    """
    if mask is None:
        return v.mean()
    m = mask
    if m.shape[-2:] != v.shape[-2:]:
        m = F.interpolate(m, size=v.shape[-2:], mode="nearest")
    if m.shape[1] != v.shape[1]:
        m = m.expand(-1, v.shape[1], -1, -1) if m.shape[1] == 1 else m[:, :v.shape[1]]
    return (v * m).sum() / m.sum().clamp_min(1.0)


# --------------------------------------------------------------------------- #
# L_forward
# --------------------------------------------------------------------------- #

def forward_loss(
    pred_hr: torch.Tensor,
    lr_obs: torch.Tensor,
    fm: ForwardModel,
    mask: torch.Tensor | None = None,
    delta: torch.Tensor | None = None,
    eps: float = 1e-3,
) -> torch.Tensor:
    """ρ( M · (A_φ(pred) - y_LR) ), masked-mean reduced.

    `pred_hr` is the network output at HR; `lr_obs` is the LR that was actually
    photographed.  Passing a re-derived pseudo-LR here is the P0 bug this repo
    already fixed once -- see train_pixel.forward_loss.
    """
    lr_hat = fm(pred_hr, delta)
    r = fm.photometric_residual(lr_hat, lr_obs)
    return _masked_mean(charbonnier(r, eps), mask)


# --------------------------------------------------------------------------- #
# L_photo
# --------------------------------------------------------------------------- #

def photo_loss(
    pred_hr: torch.Tensor,
    ref_hr: torch.Tensor,
    mask: torch.Tensor | None = None,
    blur: int = 15,
) -> torch.Tensor:
    """Low-frequency brightness/colour consistency.

    Deliberately blunt: a 15-tap box blur before comparing removes essentially
    all detail, so this term can only see DC-level drift.  If it were sharper it
    would duplicate L_pixel and the weight scan would be meaningless.
    """
    k = blur if blur % 2 else blur + 1
    pred_lf = F.avg_pool2d(pred_hr, k, stride=1, padding=k // 2)
    ref_lf = F.avg_pool2d(ref_hr, k, stride=1, padding=k // 2)
    return _masked_mean((pred_lf - ref_lf).abs(), mask)


# --------------------------------------------------------------------------- #
# L_geo
# --------------------------------------------------------------------------- #

def _sobel(x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """Per-channel Sobel gradients, both directions, at full resolution."""
    k = torch.tensor([[-1.0, 0, 1], [-2, 0, 2], [-1, 0, 1]], device=x.device, dtype=x.dtype)
    kx = k.view(1, 1, 3, 3).expand(x.shape[1], 1, 3, 3)
    ky = k.t().contiguous().view(1, 1, 3, 3).expand(x.shape[1], 1, 3, 3)
    gx = F.conv2d(x, kx, padding=1, groups=x.shape[1])
    gy = F.conv2d(x, ky, padding=1, groups=x.shape[1])
    return gx, gy


def geo_loss(
    pred_hr: torch.Tensor,
    ref_hr: torch.Tensor,
    mask: torch.Tensor | None = None,
) -> torch.Tensor:
    """Gradient-magnitude agreement, down-weighted where registration is unsure.

    Compares edge *strength* rather than position directly: sub-pixel position
    differences that survived registration show up as magnitude differences, and
    this cannot pull an edge sideways the way a displacement loss would.

    The mask scales the per-pixel contribution; it never smooths the target.
    A region with M_geo=0.2 contributes 20% of its mismatch, so a weak edge is
    allowed to stay weak where confidence is low, but a confident edge is still
    supervised at full strength.
    """
    gx_p, gy_p = _sobel(pred_hr)
    gx_r, gy_r = _sobel(ref_hr)
    mag_p = torch.sqrt(gx_p * gx_p + gy_p * gy_p + 1e-6)
    mag_r = torch.sqrt(gx_r * gx_r + gy_r * gy_r + 1e-6)
    return _masked_mean((mag_p - mag_r).abs(), mask)


# --------------------------------------------------------------------------- #
# bundle
# --------------------------------------------------------------------------- #

def physics_losses(
    pred_hr: torch.Tensor,
    lr_obs: torch.Tensor,
    ref_hr: torch.Tensor,
    fm: ForwardModel | None = None,
    reliability: Reliability | None = None,
    *,
    lam_phys: float = 0.0,
    lam_photo: float = 0.0,
    lam_geo: float = 0.0,
) -> dict[str, torch.Tensor]:
    """Assemble the three terms.  Any weight at 0 skips the term entirely.

    Returns a dict with the individual terms (for logging) plus `total`, which
    the trainer adds to the existing pixel+Haar loss.  Returning the parts means
    every run can log which term actually moved, instead of only a total that
    cannot be attributed.
    """
    out: dict[str, torch.Tensor] = {}

    if reliability is not None:
        mask = reliability.supervise          # M_geo * M_photo
    else:
        mask = None

    if lam_phys > 0:
        if fm is None:
            raise ValueError("lam_phys > 0 requires a ForwardModel")
        out["forward"] = forward_loss(pred_hr, lr_obs, fm, mask=mask)
        out["total"] = lam_phys * out["forward"]
    else:
        out["total"] = torch.zeros((), device=pred_hr.device, dtype=pred_hr.dtype)

    if lam_photo > 0:
        out["photo"] = photo_loss(pred_hr, ref_hr, mask=mask)
        out["total"] = out["total"] + lam_photo * out["photo"]
    if lam_geo > 0:
        out["geo"] = geo_loss(pred_hr, ref_hr, mask=mask)
        out["total"] = out["total"] + lam_geo * out["geo"]

    return out


# --------------------------------------------------------------------------- #
# gradient balance
# --------------------------------------------------------------------------- #

def grad_ratio(loss_new: torch.Tensor, loss_base: torch.Tensor,
               params: list[torch.nn.Parameter]) -> float:
    """‖∇L_new‖ / ‖∇L_base‖ on the shared parameters.

    The docx requires this to be recorded: a λ that looks small in the loss value
    can still dominate the gradient, which is exactly how "we added a tiny
    physics term" ends up changing the arm completely.

    Call this BEFORE the normal backward -- it consumes the graph for L_base.
    After `.backward()` the saved tensors are gone and this raises; use
    `grad_ratio_split()` in that case, or wrap the call sites in try/except when
    the value is only diagnostic.
    """
    if not loss_new.requires_grad or not loss_base.requires_grad:
        raise RuntimeError(
            "grad_ratio needs live graphs for both losses. If you already called "
            ".backward(), the graph is freed -- compute the ratio first, or use "
            "torch.autograd.grad(..., retain_graph=True) upstream."
        )
    g_new = torch.autograd.grad(loss_new, params, retain_graph=True, allow_unused=True)
    g_base = torch.autograd.grad(loss_base, params, retain_graph=True, allow_unused=True)
    n_new = torch.sqrt(sum((g.pow(2).sum() for g in g_new if g is not None),
                           torch.zeros((), device=loss_new.device)))
    n_base = torch.sqrt(sum((g.pow(2).sum() for g in g_base if g is not None),
                            torch.zeros((), device=loss_base.device)))
    return float(n_new / n_base.clamp_min(1e-12))


__all__ = ["charbonnier", "forward_loss", "photo_loss", "geo_loss",
           "physics_losses", "grad_ratio"]
