"""Tests for the D0->D3 calibration ladder.

The ladder's job is not to produce a number; it is to decide whether the
physical story is *identifiable* from the data.  These tests pin down the two
ways that decision can go silently wrong:

1. A rung is kept because val error dropped, while the parameters that make it
   a richer model stayed at zero.  That is a re-fitted simpler model wearing a
   more impressive name (see the "dormant" guard in `calibrate`).
2. The ladder is fitted on test data, or on pairs that still carry an autograd
   graph.  Both produce plausible-looking numbers that cannot be reported.

Synthetic data is used throughout: we know the true sigma, so "did it recover
it" is checkable, which is not true on RealSR.
"""

from __future__ import annotations

import sys
from pathlib import Path

import pytest
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from diffusion.optics.calibration import (CalibrationResult, SplitGuard,  # noqa: E402
                                          calibrate, reprojection_error)
from diffusion.optics.operator import ForwardModel, GaussianPSF  # noqa: E402


def _blobs(n: int = 4, size: int = 96, sigma_true: float = 0.6,
           seed: int = 0) -> tuple[list, float]:
    """HR frames with blob structure, and the LR their true operator produces.

    Structure matters: a flat or noise field has no gradient basin, so a wrong
    sigma would look as good as the right one and the test would prove nothing.
    """
    g = torch.Generator().manual_seed(seed)
    ys = torch.arange(size, dtype=torch.float32)
    yy = ys[None, :].repeat(size, 1)
    xx = ys[:, None].repeat(1, size)

    pairs = []
    with torch.no_grad():
        fm_true = ForwardModel(scale=2, psf=GaussianPSF(sigma_r=sigma_true,
                                                        sigma_t=sigma_true))
        for i in range(n):
            hr = torch.zeros(1, 1, size, size)
            for _ in range(6):
                cy, cx = torch.rand(2, generator=g) * size
                s = 3.0 + torch.rand(1, generator=g).item() * 4.0
                blob = torch.exp(-((yy - cy) ** 2 + (xx - cx) ** 2) / (2 * s * s))
                hr = hr + blob[None, None] * (0.5 + torch.rand(1, generator=g).item())
            hr = hr / hr.max().clamp_min(1e-6)
            lr = fm_true(hr)
            pairs.append((hr.detach(), lr.detach()))
    return pairs, sigma_true


# ---------------------------------------------------------------- split guard

def test_split_guard_refuses_test_paths():
    guard = SplitGuard(["train", "val"])
    with pytest.raises(PermissionError):
        guard.check_path("/data/RealSR(V3)/Test/Canon/foo.png")
    with pytest.raises(PermissionError):
        guard.check_path("/data/test_set/x.png")
    # train and val must both be allowed -- they are the two the docx permits
    guard.check_path("/data/RealSR(V3)/Train/Canon/foo.png")
    guard.check_path("/data/RealSR/VAL/4001.png")


def test_split_guard_is_case_and_separator_tolerant():
    """A guard that only catches the exact spelling is not a guard."""
    guard = SplitGuard(["train", "val"])
    for bad in ("/x/TEST/a.png", "/x/test/a.png", "C:\\\\x\\\\Test\\\\a.png"):
        with pytest.raises(PermissionError):
            guard.check_path(bad)


# ---------------------------------------------------------------- the estimate

def test_global_psf_recovers_a_known_sigma():
    pairs, true_sigma = _blobs(sigma_true=0.6)
    res = calibrate(pairs, pairs[:2], rungs=("D0", "D1"), steps=120)
    # One-sided: a wider kernel always fits noise better, so under-estimating is
    # the informative failure and over-estimating within tolerance is expected.
    assert 0.45 < res.psf_sigma_r < 1.05, res.psf_sigma_r
    assert abs(res.psf_sigma_r - true_sigma) < 0.35, res.psf_sigma_r
    assert res.rung in ("D1", "D2", "D3")


def test_d1_beats_d0_on_data_that_was_actually_blurred():
    pairs, _ = _blobs(sigma_true=0.9)
    res = calibrate(pairs, pairs[:2], rungs=("D0", "D1"), steps=150)
    assert res.rung == "D1", res.notes
    assert res.val_error < res.train_error or abs(res.val_error - res.train_error) < 0.05


def test_d0_is_selected_when_resize_explains_everything():
    """Sharpen-free data: the identity operator must win, and D1 must lose."""
    pairs, _ = _blobs(sigma_true=0.05)   # ~no blur introduced
    res = calibrate(pairs, pairs[:2], rungs=("D0", "D1"), steps=80)
    assert res.rung == "D0", f"{res.rung} accepted; notes={res.notes}"


# ------------------------------------------------------ the dormant-rung guard

def test_dormant_d2_is_not_reported_as_field_dependence():
    """The regression this guard exists for.

    D2 is initialised from the accepted D1 sigma, so its a0 already sits at the
    right value and a1/a2/a3 can stay at 0 while val error still nudges down by
    ~1e-5.  Reporting that as "field-varying PSF" would attach a physical claim
    to a number that carries none.
    """
    pairs, _ = _blobs(sigma_true=0.6)
    res = calibrate(pairs, pairs[:2], rungs=("D0", "D1", "D2"), steps=120)
    assert res.rung != "D2", "D2 reported with zero field coefficients"
    assert any("dormant" in r.lower() or "field coefficients" in r.lower()
               for r in res.rejected), res.rejected
    # a D1 result must not carry stale D2 coefficients into its json
    assert res.field == {} or res.rung in ("D2", "D3"), res.field


def test_rejected_rungs_are_recorded_not_just_printed():
    pairs, _ = _blobs(sigma_true=0.05)
    res = calibrate(pairs, pairs[:2], rungs=("D0", "D1"), steps=60)
    assert res.rejected, "a rejected D1 left no trace on the result"


# ------------------------------------------------------------ ladder ordering

def test_d2_without_accepted_d1_raises():
    pairs, _ = _blobs()
    with pytest.raises(RuntimeError, match="D2"):
        calibrate(pairs, pairs[:2], rungs=("D0", "D2"), steps=10)


def test_ladder_does_not_climb_after_a_rejection():
    """A failed D1 must stop the ladder; trying D1 and D3 is not a ladder."""
    pairs, _ = _blobs(sigma_true=0.05)
    res = calibrate(pairs, pairs[:2], rungs=("D0", "D1", "D3"), steps=50)
    assert res.rung == "D0"
    assert not any(r.startswith("D3") for r in res.rejected), res.rejected


# ------------------------------------------------------------ data discipline

def test_graph_attached_pairs_are_refused_with_a_useful_message():
    """Synthetic data made by running the operator itself keeps a graph.

    Without this check the failure surfaces as "backward through the graph a
    second time" from somewhere deep in autograd, which says nothing about the
    actual mistake.
    """
    psf = GaussianPSF(sigma_r=0.6, sigma_t=0.6)
    fm = ForwardModel(scale=2, psf=psf)
    hr = torch.rand(1, 1, 64, 64)
    lr = fm(hr)                     # NOT detached, NOT under no_grad
    with pytest.raises(ValueError, match="autograd graph"):
        calibrate([(hr, lr)], [(hr, lr)], rungs=("D0",), steps=1)


def test_reprojection_error_is_zero_for_a_perfect_observation():
    fm = ForwardModel(scale=2, psf=GaussianPSF(sigma_r=0.6, sigma_t=0.6))
    hr = torch.rand(1, 1, 48, 48)
    with torch.no_grad():
        lr = fm(hr)
    assert float(reprojection_error(fm, hr, lr)) == pytest.approx(0.0, abs=1e-6)


def test_reprojection_error_grows_with_operator_mismatch():
    hr = torch.rand(1, 1, 48, 48)
    fm_true = ForwardModel(scale=2, psf=GaussianPSF(sigma_r=0.6, sigma_t=0.6))
    with torch.no_grad():
        lr = fm_true(hr)
    errs = []
    for s in (0.6, 0.9, 1.4):
        fm = ForwardModel(scale=2, psf=GaussianPSF(sigma_r=s, sigma_t=s))
        errs.append(float(reprojection_error(fm, hr, lr)))
    assert errs[0] < errs[1] < errs[2], errs


# --------------------------------------------------------------- serialisation

def test_result_round_trips_through_json(tmp_path):
    pairs, _ = _blobs(sigma_true=0.7)
    res = calibrate(pairs, pairs[:2], rungs=("D0", "D1"), steps=100)
    p = tmp_path / "c.json"
    res.save(p)
    back = CalibrationResult.load(p)
    assert back.rung == res.rung
    assert back.psf_sigma_r == pytest.approx(res.psf_sigma_r)
    assert back.rejected == res.rejected
    # the rebuilt operator must match the fitted one on the same input
    hr = torch.rand(1, 1, 40, 40)
    with torch.no_grad():
        a = res.build(scale=2)(hr)
        b = back.build(scale=2)(hr)
    assert torch.allclose(a, b, atol=1e-6)


if __name__ == "__main__":
    raise SystemExit(pytest.main([__file__, "-q"]))
