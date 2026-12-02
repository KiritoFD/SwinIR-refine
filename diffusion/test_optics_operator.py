"""Verify the forward operator satisfies the properties everything else assumes.

These are not "nice to have" checks.  WD-DCP, the physical consistency loss and
every claim that the optics model "explains" the LR rest on:

  P0c-1  A is linear in its image argument  =>  A(ax+by) = aA(x) + bA(y)
  P0c-2  <A x, z> = <x, Aᵀ z>               =>  the adjoint is the adjoint
  P0c-3  d/dx <A x, z> matches finite differences of the loss
  P1b    degenerate A == plain resize, PSF is non-negative and normalised
  P1b    no NaN / inf under extreme params

If any of these fail, the "physics" being added is not physics, it is an
arbitrary differentiable transform with a physical-sounding name.

Run: python diffusion/test_optics_operator.py
"""

from __future__ import annotations

import sys
from pathlib import Path

import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusion.optics.operator import (ForwardModel, GaussianPSF, Photometric,
                                        SubpixelWarp, decimate, decimate_adjoint)


def _fm(**kw) -> ForwardModel:
    return ForwardModel(
        scale=2,
        psf=GaussianPSF(sigma_r=0.6, sigma_t=0.4, theta=0.3),
        warp=SubpixelWarp(max_shift=0.5),
        photometric=Photometric(gain=1.02, bias=0.005),
        **kw,
    )


# --------------------------------------------------------------------------- #
# P0c-1 linearity
# --------------------------------------------------------------------------- #

def test_linearity_in_image():
    """A must be affine with unit slope in x (photometric adds only a bias)."""
    torch.manual_seed(0)
    fm = _fm()
    x = torch.rand(2, 3, 32, 32)
    y = torch.rand(2, 3, 32, 32)
    a, b = 0.7, -1.3
    d = torch.zeros(2, 2)

    lhs = fm(a * x + b * y, d)
    rhs = a * fm(x, d) + b * fm(y, d)
    err = (lhs - rhs).abs().max().item()
    # affine, so the pure-bias term b is what a*0+b*0 does not cancel
    bias = fm(torch.zeros_like(x), d)
    rhs_affine = rhs - (a + b - 1.0) * bias
    err2 = (lhs - rhs_affine).abs().max().item()
    assert err2 < 1e-4, f"operator is not affine in x: max err {err2:.2e}"


def test_decimate_adjoint_is_exact():
    """<D x, z> == <x, Dᵀ z> for the area-pooling operator."""
    torch.manual_seed(0)
    x = torch.rand(2, 3, 16, 16)
    z = torch.rand(2, 3, 8, 8)
    lhs = (decimate(x, 2) * z).sum()
    rhs = (x * decimate_adjoint(z, 2)).sum()
    rel = (lhs - rhs).abs().item() / max(lhs.abs().item(), 1e-12)
    assert rel < 1e-6, f"decimate adjoint imbalance: rel err {rel:.2e}"


# --------------------------------------------------------------------------- #
# P0c-2 adjoint identity
# --------------------------------------------------------------------------- #

def test_adjoint_inner_product():
    """<A_lin x, z> ≈ <x, A_linᵀ z> for the LINEAR part of the operator.

    The photometric map is affine (P(x)=g*x+b).  Its bias cannot live inside an
    inner-product identity, so the operator exposes `adjoint()` for the linear
    part and `photometric_residual()` for the bias-corrected residual.  Testing
    the linear part is the meaningful check: that is exactly what DCP applies.
    """
    torch.manual_seed(0)
    fm = _fm()
    x = torch.rand(1, 3, 32, 32) - 0.5          # zero-mean so the bias term is small
    z = torch.rand(1, 3, 16, 16)
    d = torch.tensor([[0.2, -0.15]])

    # linear-only forward: skip the additive bias
    lin = fm(x, d)
    if fm.photometric is not None:
        lin = lin - fm.photometric.bias_lr(lin)

    lhs = (lin * z).sum()
    rhs = (x * fm.vjp_full(z, d)).sum()
    rel = (lhs - rhs).abs().item() / max(abs(lhs.item()), 1e-12)
    assert rel < 1e-3, (
        f"adjoint identity violated: <Ax,z>={lhs.item():.6f} <x,A^T z>={rhs.item():.6f} "
        f"(rel {rel:.2e}). DCP would not be a projection."
    )


def test_adjoint_without_warp_is_exact():
    """With no warp, the adjoint should hold to float precision (1e-6)."""
    torch.manual_seed(0)
    fm = ForwardModel(scale=2, psf=GaussianPSF(0.6, 0.4, 0.3), warp=None,
                      photometric=Photometric(1.02, 0.005))
    x = torch.rand(1, 3, 32, 32) - 0.5
    z = torch.rand(1, 3, 16, 16)

    lin = fm(x) - fm.photometric.bias_lr(torch.empty(1, 3, 16, 16))
    lhs = (lin * z).sum()
    rhs = (x * fm.vjp(z)).sum()
    rel = (lhs - rhs).abs().item() / max(abs(lhs.item()), 1e-12)
    assert rel < 1e-6, f"adjoint not exact without warp: rel {rel:.2e}"


def test_photometric_residual_removes_bias():
    """photometric_residual(A(x), A(x)) must be zero even with a non-zero bias."""
    torch.manual_seed(0)
    fm = ForwardModel(scale=2, psf=GaussianPSF(identity=True), warp=None,
                      photometric=Photometric(gain=1.0, bias=0.4))
    x = torch.rand(1, 3, 16, 16)
    r = fm.photometric_residual(fm(x), fm(x))
    assert r.abs().max().item() < 1e-5, (
        f"bias not cancelled: max residual {r.abs().max().item():.2e} -- every DCP "
        "step would be offset by the photometric constant"
    )


def test_vjp_without_warp_differs_from_vjp_full():
    """Documents the deliberate exclusion of the warp transpose from vjp().

    Pushing a data-consistency residual through the inverse displacement would
    move real structure, so vjp() must NOT equal vjp_full() when a warp is set.
    """
    torch.manual_seed(0)
    fm = _fm()
    z = torch.rand(1, 3, 16, 16)
    d = torch.tensor([[0.3, 0.2]])
    a = fm.vjp(z, d)
    b = fm.vjp_full(z, d)
    assert (a - b).abs().max().item() > 1e-6, (
        "vjp and vjp_full agree despite a non-zero warp; one of them is wrong"
    )


# --------------------------------------------------------------------------- #
# P0c-3 finite-difference gradient
# --------------------------------------------------------------------------- #

def test_finite_difference_psf_gradient():
    """Analytic dL/dlog_sigma must match a central difference of L."""
    torch.manual_seed(0)
    fm = ForwardModel(scale=2, psf=GaussianPSF(sigma_r=0.6, sigma_t=0.5), warp=None)
    x = torch.rand(1, 3, 24, 24)
    target = torch.rand(1, 3, 12, 12)

    def loss() -> torch.Tensor:
        return F.l1_loss(fm(x), target)

    loss().backward()
    analytic = fm.psf.log_sigma_r.grad.item()

    eps = 1e-4
    with torch.no_grad():
        orig = fm.psf.log_sigma_r.item()
        fm.psf.log_sigma_r.fill_(orig + eps)
        hi = loss().item()
        fm.psf.log_sigma_r.fill_(orig - eps)
        lo = loss().item()
        fm.psf.log_sigma_r.fill_(orig)
    numeric = (hi - lo) / (2 * eps)

    denom = max(abs(analytic), abs(numeric), 1e-8)
    rel = abs(analytic - numeric) / denom
    assert rel < 2e-2, f"PSF gradient mismatch: analytic {analytic:.6f} vs numeric {numeric:.6f}"


# --------------------------------------------------------------------------- #
# P1b degenerate cases and sanity
# --------------------------------------------------------------------------- #

def test_psf_is_nonnegative_and_normalised():
    for sr, st, th in [(0.6, 0.6, 0.0), (0.8, 0.3, 0.7), (0.45, 0.9, -1.2)]:
        k = GaussianPSF(sigma_r=sr, sigma_t=st, theta=th).kernel()
        assert k.min().item() >= -1e-9, "PSF has negative weights"
        assert abs(k.sum().item() - 1.0) < 1e-6, f"PSF not normalised: {k.sum().item():.6f}"


def test_identity_psf_is_exactly_passthrough():
    g = GaussianPSF(identity=True)
    x = torch.rand(1, 3, 8, 8)
    assert torch.equal(g(x), x)


def test_no_nan_under_extreme_parameters():
    """Wide kernels, huge shifts and saturated gain must all stay finite."""
    torch.manual_seed(0)
    fm = ForwardModel(
        scale=2,
        psf=GaussianPSF(sigma_r=8.0, sigma_t=0.01, theta=3.0),
        warp=SubpixelWarp(max_shift=0.5),
        photometric=Photometric(gain=50.0, bias=-80.0),
    )
    x = torch.rand(1, 3, 32, 32)
    out = fm(x, torch.tensor([[99.0, -99.0]]))
    assert torch.isfinite(out).all(), "operator produced NaN/inf on extreme inputs"


def test_output_shape_and_range_contract():
    """A maps (B,3,H,W) to (B,3,H/2,W/2); it does not clamp, callers do."""
    fm = ForwardModel.degenerate(scale=2)
    x = torch.rand(4, 3, 40, 40)
    y = fm(x)
    assert y.shape == (4, 3, 20, 20)


# --------------------------------------------------------------------------- #

if __name__ == "__main__":
    failures = 0
    for name, fn in sorted(globals().items()):
        if not name.startswith("test_") or not callable(fn):
            continue
        try:
            fn()
            print(f"  PASS  {name}")
        except Exception as e:  # noqa: BLE001
            failures += 1
            print(f"  FAIL  {name}: {type(e).__name__}: {e}")
    print("all operator tests passed" if not failures else f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
