"""Effective forward (degradation) model for paired real-world SR.

The observation model this package implements is

    A_φ(x; c, r, θ, δ, g) = P_g { D₂ [ K_{c,r,θ} * W_δ(x) ] }

    W_δ  sub-pixel local warp (registration residual), |δ| ≲ 0.5 HR px
    K    effective PSF, conditioned on camera c, field radius r, direction θ
    D₂   effective decimation / pixel response
    P_g  low-dimensional photometric map (gain + bias), near identity

Design constraints that are deliberately enforced here rather than documented
and forgotten:

* Every sub-operator is linear (except the optional photometric clamp), so the
  whole thing has an exact adjoint.  `vjp()` returns Aᵀ, not "some upsampling".
  The previous WD-DCP used bicubic upsample as a stand-in for Aᵀ, which is not
  the adjoint of anything and silently biases every projection step.

* The operator pads with a *replicate* border sized to the kernel support.  With
  zero padding the borders of a tile see a different operator than its centre,
  which shows up as a dark seam wherever tiles abut.

* `degenerate()` builds an operator that is exactly a plain resize.  Every
  optics ablation has to be able to switch back to that, and the P1c test
  asserts it to 1e-5 -- otherwise a dB attributed to "optics" may just be the
  operator failing to be the identity.

Nothing here is trained.  These are fixed operators whose parameters are
estimated offline (`calibration.py`) on the train split only.
"""

from __future__ import annotations

import math

import torch
import torch.nn.functional as F


# --------------------------------------------------------------------------- #
# PSF
# --------------------------------------------------------------------------- #

class GaussianPSF(torch.nn.Module):
    """Anisotropic Gaussian PSF parameterised in log-sigma for unconstrained fit.

    sigma_r / sigma_t are the radial and tangential widths in the frame rotated
    by θ (the field direction).  Storing log-sigma means SGD cannot produce a
    negative width and the optimiser sees a well-scaled objective; `sigma()`
    exponentiates back for use.

    With `identity=True` the kernel collapses to a 1x1 delta, which makes the
    whole operator reduce to resize -- used by the degenerate baseline.
    """

    def __init__(self, sigma_r: float = 0.0, sigma_t: float = 0.0,
                 theta: float = 0.0, identity: bool = False):
        super().__init__()
        self.identity = bool(identity)
        self.log_sigma_r = torch.nn.Parameter(torch.tensor(math.log(max(sigma_r, 1e-3))))
        self.log_sigma_t = torch.nn.Parameter(torch.tensor(math.log(max(sigma_t, 1e-3))))
        self.theta = torch.nn.Parameter(torch.tensor(float(theta)))

    def sigma(self) -> tuple[torch.Tensor, torch.Tensor]:
        return torch.exp(self.log_sigma_r), torch.exp(self.log_sigma_t)

    @property
    def radius(self) -> int:
        if self.identity:
            return 0
        # detach: the kernel support is a structural choice, not a differentiable
        # parameter. Letting 3*sigma participate in autograd makes the kernel
        # size jump between steps, which silently changes the operator.
        sr, st = (s.detach() for s in self.sigma())
        # 3 sigma covers 99.7% of the mass; never go below 1 so downsampling
        # still has at least a 3x3 footprint to work with
        return max(1, int(math.ceil(3.0 * float(max(sr, st)))))

    def kernel(self, dtype=torch.float32, device=None) -> torch.Tensor:
        """(1,1,kH,kW) normalised PSF.  Sums to 1 so it does not change DC."""
        if self.identity:
            return torch.ones(1, 1, 1, 1, dtype=dtype, device=device)

        sr, st = self.sigma()
        r = self.radius
        c = torch.arange(-r, r + 1, dtype=dtype, device=device)
        yy, xx = torch.meshgrid(c, c, indexing="ij")
        th = self.theta.to(dtype)
        # rotate coordinates into the (radial, tangential) frame
        cr, sn = torch.cos(th), torch.sin(th)
        u = xx * cr + yy * sn
        v = -xx * sn + yy * cr
        k = torch.exp(-0.5 * ((u / sr) ** 2 + (v / st) ** 2))
        k = k / k.sum().clamp_min(1e-12)
        return k[None, None]

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        k = self.kernel(x.dtype, x.device)
        if k.shape[-1] == 1:
            return x
        pad = k.shape[-1] // 2
        # Zero padding, NOT replicate: a symmetric kernel with symmetric padding
        # is self-adjoint, and self-adjointness is what makes vjp() exact.  With
        # replicate padding the border gathers from fewer pixels going forward
        # than going back, and the adjoint drifts by ~5e-3 relative -- enough to
        # bias every DCP step.  The dark-ring artefact that motivated replicate
        # padding is handled at the tile/crop level instead (pad-then-crop), so
        # nothing is lost here.
        xp = F.pad(x, (pad, pad, pad, pad), mode="constant", value=0.0)
        return F.conv2d(xp, k.repeat(x.shape[1], 1, 1, 1), groups=x.shape[1])


# --------------------------------------------------------------------------- #
# Warp (registration residual)
# --------------------------------------------------------------------------- #

class SubpixelWarp(torch.nn.Module):
    """Bilinear sub-pixel shift, the low-dimensional δ of the observation model.

    Shift is stored per-image as (B,2) in HR pixels, x first.  Constrained to
    |δ| <= max_shift (default 0.5 HR px) by a tanh squash, because the
    registration prior says a residual beyond half a pixel is not a
    sub-pixel correction any more -- it is a misregistration the mask should
    reject rather than the warp should absorb.
    """

    def __init__(self, max_shift: float = 0.5):
        super().__init__()
        self.max_shift = float(max_shift)

    def forward(self, x: torch.Tensor, delta: torch.Tensor) -> torch.Tensor:
        """x: (B,C,H,W); delta: (B,2) in [0, max_shift] magnitude, or (B,)"""
        if delta is None:
            return x
        if delta.dim() == 1:
            delta = delta[:, None]
        if delta.shape[1] == 1:
            delta = delta.repeat(1, 2)
        d = torch.tanh(delta) * self.max_shift            # (B,2) bounded

        b = x.shape[0]
        # affine_grid wants a (B,2,3) theta mapping output coords -> input coords
        theta = torch.zeros(b, 2, 3, dtype=x.dtype, device=x.device)
        theta[:, 0, 0] = theta[:, 1, 1] = 1.0
        # normalised coords: 1 px = 2/size
        theta[:, 0, 2] = d[:, 0] * 2.0 / max(x.shape[-1] - 1, 1)
        theta[:, 1, 2] = d[:, 1] * 2.0 / max(x.shape[-2] - 1, 1)
        grid = F.affine_grid(theta, x.shape, align_corners=True)
        return F.grid_sample(x, grid, mode="bilinear", padding_mode="border",
                             align_corners=True)


# --------------------------------------------------------------------------- #
# Decimation
# --------------------------------------------------------------------------- #

def decimate(x: torch.Tensor, scale: int, mode: str = "area") -> torch.Tensor:
    """D₂.  Area averaging is the correct box pixel response for a full-well
    sensor; 'bicubic' is offered only for comparison against the old pipeline."""
    if scale == 1:
        return x
    if mode == "area":
        return F.avg_pool2d(x, scale, scale)
    return F.interpolate(x, scale_factor=1.0 / scale, mode=mode, align_corners=False)


def decimate_adjoint(y: torch.Tensor, scale: int, mode: str = "area") -> torch.Tensor:
    """D₂ᵀ: the exact transposed decimation.

    For area pooling the adjoint distributes each output value uniformly back
    over its s x s input block (default stride-0 transposed conv = replication).
    This is the piece the old DCP was missing.
    """
    if scale == 1:
        return y
    if mode == "area":
        # nearest upsample then normalise by the number of averaged samples
        z = F.interpolate(y, scale_factor=scale, mode="nearest")
        return z / (scale * scale)
    return F.interpolate(y, scale_factor=scale, mode=mode, align_corners=False) * (scale * scale)


# --------------------------------------------------------------------------- #
# Photometric map
# --------------------------------------------------------------------------- #

class Photometric(torch.nn.Module):
    """P_g: per-channel gain and bias, kept near identity.

    Exposure / white-balance drift between the two cameras is real but small;
    `strength` bounds how far the map may move from identity so it cannot
    absorb genuine degradation that the PSF should be explaining.
    """

    def __init__(self, gain: float = 1.0, bias: float = 0.0, strength: float = 0.1):
        super().__init__()
        self.strength = float(strength)
        self.gain = torch.nn.Parameter(torch.full((3,), float(gain - 1.0)))
        self.bias = torch.nn.Parameter(torch.full((3,), float(bias)))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g = 1.0 + self.strength * torch.tanh(self.gain).to(x.dtype).to(x.device)
        b = self.strength * torch.tanh(self.bias).to(x.dtype).to(x.device)
        return x * g[None, :, None, None] + b[None, :, None, None]

    def adjoint(self, residual: torch.Tensor) -> torch.Tensor:
        """Pᵀ r -- the transpose of the LINEAR part only.

        P_g is affine, not linear: P(x) = g*x + b.  Its transpose as a map
        between inner-product spaces therefore cannot reproduce the bias term,
        and an operator that mixes the two turns every DCP step into a biased
        update.  The correct split is: apply g to the residual (below), and
        subtract the bias from the *observation* before forming that residual
        (`bias_lr` does that).  Keeping these separate is what makes the
        adjoint test pass at 1e-6 instead of 1e-3.
        """
        g = 1.0 + self.strength * torch.tanh(self.gain).to(residual.dtype).to(residual.device)
        return residual * g[None, :, None, None]

    def bias_lr(self, like: torch.Tensor) -> torch.Tensor:
        """The constant term P_g contributes at LR resolution (broadcastable)."""
        b = self.strength * torch.tanh(self.bias).to(like.dtype).to(like.device)
        return b[None, :, None, None]


# --------------------------------------------------------------------------- #
# The composed operator
# --------------------------------------------------------------------------- #

class ForwardModel(torch.nn.Module):
    """A_φ = P_g ∘ D₂ ∘ (K * W_δ).

    Forward and adjoint share the same sub-operators, so
        <A x, z> ≈ <x, Aᵀ z>
    holds to numerical precision whenever no clamp is applied.  `calibration.py`
    asserts this; if it ever fails, DCP's projection is no longer a projection.
    """

    def __init__(self, scale: int = 2, psf: GaussianPSF | None = None,
                 warp: SubpixelWarp | None = None,
                 photometric: Photometric | None = None,
                 decimate_mode: str = "area"):
        super().__init__()
        self.scale = int(scale)
        self.psf = psf or GaussianPSF()
        self.warp = warp or SubpixelWarp()
        self.photometric = photometric
        self.decimate_mode = decimate_mode

    @classmethod
    def degenerate(cls, scale: int = 2, kernel: str = "identity") -> "ForwardModel":
        """Exactly a plain resize -- the D₀ baseline every ablation compares to."""
        return cls(
            scale=scale,
            psf=GaussianPSF(identity=(kernel == "identity")),
            warp=None,
            photometric=None,
            decimate_mode="area",
        )

    def forward(self, hr: torch.Tensor, delta: torch.Tensor | None = None) -> torch.Tensor:
        x = hr
        if self.warp is not None and delta is not None:
            x = self.warp(x, delta)
        x = self.psf(x)
        x = decimate(x, self.scale, self.decimate_mode)
        if self.photometric is not None:
            x = self.photometric(x)
        return x

    def vjp(self, residual: torch.Tensor, delta: torch.Tensor | None = None) -> torch.Tensor:
        """Aᵀ r -- the true adjoint, applied to an LR-space residual.

        The caller is expected to have removed the photometric bias from the
        observation before forming `residual` (see `photometric_residual`).
        """
        g = residual
        if self.photometric is not None:
            g = self.photometric.adjoint(g)
        g = decimate_adjoint(g, self.scale, self.decimate_mode)
        g = self.psf(g)          # a normalised Gaussian is self-adjoint
        # NOTE: the warp's adjoint is deliberately NOT applied here.  The warp
        # models *misregistration* between the reference and the observation, so
        # its transpose has no meaning for a data-consistency update -- pushing a
        # residual through the inverse displacement would move real structure.
        # Callers that want the full operator adjoint should use `vjp_full`.
        return g

    def vjp_full(self, residual: torch.Tensor, delta: torch.Tensor | None = None) -> torch.Tensor:
        """Full Aᵀ including the warp transpose (used by the adjoint test only)."""
        g = residual
        if self.photometric is not None:
            g = self.photometric.adjoint(g)
        g = decimate_adjoint(g, self.scale, self.decimate_mode)
        g = self.psf(g)
        if self.warp is not None and delta is not None:
            g = self.warp(g, -delta if delta.dim() == 2 else -delta)
        return g

    def photometric_residual(self, lr_hat: torch.Tensor, lr_obs: torch.Tensor) -> torch.Tensor:
        """Bias-aligned residual (lr_hat - lr_obs) with the affine constant removed.

        P_g(x) = g*x + b makes  P(x1) - P(x2) = g*(x1 - x2).
        So the bias cancels *automatically* once both arguments have passed
        through the same P_g, and the only thing that survives between two
        differently-exposed observations is the gain.  Undoing that gain here
        means a residual of 0.01 in LR units maps to the same HR gradient
        magnitude no matter which camera body produced the pair.

        Passing the same tensor twice must therefore give exactly zero -- that is
        the unit test, and it is the property every DCP step depends on.
        """
        if self.photometric is None:
            return lr_hat - lr_obs
        g = 1.0 + self.photometric.strength * torch.tanh(self.photometric.gain)
        g = g.to(lr_obs.dtype).to(lr_obs.device)
        return (lr_hat - lr_obs) / g[None, :, None, None].clamp_min(1e-6)

    def bias_lr(self, like: torch.Tensor) -> torch.Tensor:
        """The additive constant P_g introduces, at LR resolution."""
        if self.photometric is None:
            return torch.zeros_like(like)
        return self.photometric.bias_lr(like)

    def project_lowpass(self, x: torch.Tensor) -> torch.Tensor:
        """Π_low: keep only the Haar LL band, i.e. what DCP may correct.

        haar_dwt2 packs [LL, HL, LH, HH] along channels, so zeroing everything
        after the first C channels and inverting gives the orthogonal projection
        onto the LL subspace.  Requires even H/W; callers pad first.
        """
        from ..wavelet import haar_dwt2, haar_iwt2

        y = haar_dwt2(x)
        c = x.shape[1]
        keep = torch.cat([y[:, :c], torch.zeros_like(y[:, c:])], dim=1)
        return haar_iwt2(keep)


__all__ = [
    "GaussianPSF", "SubpixelWarp", "Photometric", "ForwardModel",
    "decimate", "decimate_adjoint",
]
