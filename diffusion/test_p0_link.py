"""Regression tests for the P0 correctness fixes (no GPU, no real data needed).

Run:  python -m pytest diffusion/test_p0_link.py -q
   or python diffusion/test_p0_link.py      (plain asserts)

These lock in three things that were wrong and are easy to silently re-break:

P0a  eval and train build the SAME network from a checkpoint.
     Previously eval_official's inline builder omitted `optical_cond`, so any
     --optical-cond checkpoint either failed strict load or (worse) loaded with
     the optical head missing.

P0b  the training-time optical consistency loss sees the REAL observed LR.
     It used to rebuild a pseudo-LR with bicubic(bicubic(lr)), which contains the
     net's own upsampling and none of the camera degradation.

P1c  a forward model with identity PSF / no warp / no photometric gain must
     reduce to a plain resize -- otherwise every dB attributed to "optics" is
     contaminated by the operator itself.
"""

from __future__ import annotations

import sys

import torch
import torch.nn.functional as F

sys.path.insert(0, str(__import__("pathlib").Path(__file__).resolve().parents[1]))


# --------------------------------------------------------------------------- #
# P0a -- one builder for train and eval
# --------------------------------------------------------------------------- #

def _ckpt_args(**over):
    base = {
        "backbone": "unet", "base": 32, "mult": "1,2", "num_res": 1,
        "attn_levels": "", "native_lr": 1, "lr_patch": 64, "scale": 2,
        "objective": "reg",
    }
    base.update(over)
    return base


def _ckpt(**over):
    args = _ckpt_args(**over)
    return {"mode": "pixel", "objective": "reg", "in_channels": 6,
            "hr_px": 128, "args": args}


def test_optical_cond_is_honoured_on_the_eval_side():
    """build_from_ckpt must create opt_embed when the ckpt was trained with it."""
    from diffusion.model_factory import build_from_ckpt, build_model, resolve_spec

    ck = _ckpt(optical_cond=True)
    spec = resolve_spec(ck)
    assert spec.optical_cond is True, "resolve_spec dropped optical_cond"

    model = build_model(spec)
    assert hasattr(model, "opt_embed"), "optical head missing from the built model"
    assert model.optical_cond is True

    # a checkpoint written by this architecture must round-trip under strict=True
    ck["model"] = model.state_dict()
    reloaded, spec2 = build_from_ckpt(ck, strict=True)
    assert spec2.optical_cond is True
    assert hasattr(reloaded, "opt_embed")


def test_mismatched_architecture_fails_loudly():
    """Dropping optical_cond from the args must raise, not silently succeed.

    This is the exact bug in the old eval path: the state dict had opt_embed.*
    keys but the model it was loaded into did not have those parameters.
    """
    from diffusion.model_factory import build_model, resolve_spec

    good = build_model(resolve_spec(_ckpt(optical_cond=True)))
    state = good.state_dict()

    bad = build_model(resolve_spec(_ckpt(optical_cond=False)))
    missing, unexpected = bad.load_state_dict(state, strict=False)
    assert unexpected, ("the state dict from an optical model must contain keys the "
                        "non-optical model cannot accept -- otherwise this test is vacuous")


def test_align_matches_unet_formula():
    """align = in_stride * 2**(levels-1) * out_scale; native_lr=1 -> 2*2*2 = 8 for 2 levels."""
    from diffusion.model_factory import resolve_spec

    spec = resolve_spec(_ckpt(native_lr=1))
    assert spec.align == 2 * (2 ** (len(spec.mult) - 1)) * 2

    spec_no_native = resolve_spec(_ckpt(native_lr=0))
    assert spec_no_native.align == 1 * (2 ** (len(spec_no_native.mult) - 1)) * 1

    # non-U-Net backbones are not internally strided
    dit = {"mode": "pixel", "objective": "reg", "in_channels": 6, "hr_px": 128,
           "args": {"backbone": "dit", "patch": 2}}
    assert resolve_spec(dit).align == 1


def test_b64_param_count_is_stable():
    """Guard against an accidental architecture drift (frozen at 18.67M per RESULT_LEDGER)."""
    from diffusion.model_factory import build_model, resolve_spec

    ck = {"mode": "pixel", "objective": "reg", "in_channels": 6, "hr_px": 128,
          "args": {"backbone": "unet", "base": 64, "mult": "1,2,4,4", "num_res": 2,
                   "attn_levels": "2,3", "native_lr": 1, "lr_patch": 64, "scale": 2}}
    n = sum(p.numel() for p in build_model(resolve_spec(ck)).parameters())
    assert 18.5e6 < n < 18.9e6, f"b64 param count drifted: {n/1e6:.3f}M"


# --------------------------------------------------------------------------- #
# P0b -- the optical loss must see the real observation
# --------------------------------------------------------------------------- #

def test_pseudo_lr_differs_from_real_lr():
    """Documents the bug: bicubic(up(lr)) downsampled again is NOT the observed lr.

    If this ever becomes an identity, the old code would have been harmless.
    It is not: the round trip loses sensor detail, so the old loss was fitting
    the network to an operator it had itself produced.
    """
    torch.manual_seed(0)
    lr = torch.rand(1, 3, 32, 32)
    lr_up = F.interpolate(lr, scale_factor=2, mode="bicubic", align_corners=False).clamp(0, 1)
    pseudo = F.interpolate(lr_up, scale_factor=0.5, mode="bicubic", align_corners=False)

    err = (pseudo - lr).abs().mean().item()
    assert pseudo.shape == lr.shape
    assert err > 1e-4, ("bicubic round trip returned the input bit-for-bit; the P0b "
                        "rationale no longer holds and the test needs revisiting")
    # sanity: the two are strongly correlated, so this is a subtle, not gross, error
    corr = torch.corrcoef(torch.stack([pseudo.flatten(), lr.flatten()]))[0, 1]
    assert corr > 0.95, f"unexpectedly decorrelated ({corr:.3f}); check order/normalisation"


def test_forward_loss_signature_accepts_raw_lr():
    """train_pixel.forward_loss must expose raw_lr -- grep-level guard."""
    src = (__import__("pathlib").Path(__file__).parent / "train_pixel.py").read_text(encoding="utf-8")
    assert "def forward_loss(inp, lr_up, hr, optics=None, raw_lr=None" in src
    # the optical loss must consume the passed raw_lr rather than rebuilding it
    assert "optical_consistency_loss(pred, raw_lr" in src
    assert "raw_lr=lr" in src, "the training loop must pass the observed LR down"
    # physics terms must default to zero so an unflagged run is baseline-identical
    assert 'p.add_argument("--lam-phys", type=float, default=0.0' in src
    assert 'p.add_argument("--lam-photo", type=float, default=0.0' in src
    assert 'p.add_argument("--lam-geo", type=float, default=0.0' in src


# --------------------------------------------------------------------------- #
# P1c -- degenerate forward model == plain resize
# --------------------------------------------------------------------------- #

def test_identity_forward_model_reduces_to_resize():
    """With identity PSF, zero warp and identity photometric map, A(x) must be a
    plain area/bicubic resize. Any deviation here is a bug in the operator."""
    from diffusion.optics.operator import ForwardModel

    torch.manual_seed(1)
    hr = torch.rand(1, 3, 32, 32)

    fm = ForwardModel.degenerate(scale=2, kernel="identity")
    out = fm(hr)
    assert out.shape == (1, 3, 16, 16)

    ref = F.interpolate(hr, scale_factor=0.5, mode="area")
    err = (out - ref).abs().max().item()
    assert err < 1e-5, f"identity operator deviates from area resize by {err:.2e}"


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
    print("all p0 link tests passed" if not failures else f"{failures} failure(s)")
    sys.exit(1 if failures else 0)
