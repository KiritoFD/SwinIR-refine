"""Single source of truth for rebuilding a model from a checkpoint.

Why this module exists
----------------------
`train_pixel.py` and `eval_official.py` each grew their own copy of the "read the
saved args, then call build_unet / build_dit / baselines_official.build" logic.
They drifted: `train_pixel` passes `optical_cond=args.optical_cond` when it builds
the network, `eval_official` did not.  A checkpoint trained with `--optical-cond`
therefore carries `opt_embed.*` weights that the eval-side model has no slot for,
and `load_state_dict(..., strict=True)` fails.  With `strict=False` it silently
drops them, which is worse -- the numbers look fine and mean nothing.

The contract here is: **train and eval must call the same function**.  Anything
about architecture that depends on saved args is resolved in one place.

Usage
-----
    from .model_factory import build_from_ckpt

    ck = torch.load(path, map_location="cpu", weights_only=False)
    spec = resolve_spec(ck)                       # pure data, no torch modules
    model = build_from_ckpt(ck, device)           # built + strict-loaded + eval()

`build_from_ckpt` also returns the spec so callers can read `input_size`,
`align`, `default_tile` etc. without re-deriving them from raw args.

Compatibility
-------------
Every parameter name produced here is identical to what `train_pixel.py` produced
before this module existed, so existing b64 / b96 checkpoints load unchanged.
The only behaviour that *changes* is that `optical_cond` is now honoured on the
eval side, which is what makes those checkpoints loadable at all.
"""

from __future__ import annotations

import sys
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import torch


# --------------------------------------------------------------------------- #
# spec resolution: everything that can be decided from the checkpoint alone
# --------------------------------------------------------------------------- #

@dataclass
class ModelSpec:
    """All architecture facts needed to build the model, resolved from a ckpt."""

    backbone: str
    objective: str
    mode: str
    size: str
    patch: int
    in_channels: int
    residual: bool
    base: int
    mult: tuple[int, ...]
    num_res: int
    attn_levels: tuple[int, ...]
    input_size: int
    default_tile: int
    native_lr: int
    # optical conditioning: the whole point of this module
    optical_cond: bool = False
    coord: bool = False
    # passthrough of the raw args dict for callers that need something exotic
    targs: dict[str, Any] = field(default_factory=dict)
    # VAE handle for latent checkpoints (loaded lazily, not part of the net)
    vae: Any = None
    vae_info: Any = None

    @property
    def align(self) -> int:
        """Tile alignment required by strided U-Nets, matching UNet.align:

            align = in_stride * 2**(levels-1) * out_scale

        With native_lr the U-Net has in_stride=out_scale=2 and 4 levels -> 32.
        Non-U-Net backbones do not down/upsample internally, so align = 1.
        """
        if self.backbone != "unet":
            return 1
        stride = 2 if self.native_lr else 1
        return stride * (2 ** (len(self.mult) - 1)) * stride


def _ints(value, default: str) -> tuple[int, ...]:
    """Parse the '1,2,4,4' style args. Mirrors eval_official._ints."""
    parts = [x for x in str(value if value is not None else default).split(",") if x.strip()]
    return tuple(int(x) for x in parts) or tuple(int(x) for x in default.split(","))


def resolve_spec(ck: dict, vae_name: str | None = None) -> ModelSpec:
    """Derive the architecture from a checkpoint dict. Pure, no module building.

    Mirrors the resolution order in eval_official.main() but keeps `optical_cond`,
    which is the bug this module was created to fix.
    """
    targs: dict[str, Any] = ck.get("args") or {}

    mode = ck.get("mode") or ("latent" if ("latent_size" in ck or targs.get("vae")) else "pixel")
    objective = ck.get("objective") or targs.get("objective") or "flow"
    in_ch = int(ck.get("in_channels") or targs.get("in_channels") or (32 if mode == "latent" else 6))
    size = targs.get("size", "S")
    patch = int(targs.get("patch", 2))
    residual = bool(targs.get("residual", False))

    vae = vinfo = None
    if mode == "latent":
        from .vae import load_vae

        name = vae_name or ck.get("vae") or targs.get("vae") or "flux1-vae"
        vae, vinfo = load_vae(name, device="cpu")
        down = getattr(vinfo, "downscale", 8)
        input_size = int(ck.get("latent_size") or (targs.get("lr_patch", 128) * targs.get("scale", 2) // down))
        default_tile = int(targs.get("lr_patch", 128))
    else:
        input_size = int(ck.get("hr_px") or targs.get("lr_patch", 64) * targs.get("scale", 2))
        default_tile = input_size // int(targs.get("scale", 2))

    # native_lr: -1 (auto) resolves to 1 for reg and 0 for flow, matching train_pixel
    native_lr = int(targs.get("native_lr", -1))
    if native_lr < 0:
        native_lr = 1 if objective == "reg" else 0

    return ModelSpec(
        backbone=str(targs.get("backbone", "dit")),
        objective=objective,
        mode=mode,
        size=size,
        patch=patch,
        in_channels=in_ch,
        residual=residual,
        base=int(targs.get("base", 0) or 0),
        mult=_ints(targs.get("mult"), "1,2,4,4"),
        num_res=int(targs.get("num_res", 2)),
        attn_levels=_ints(targs.get("attn_levels"), "2,3"),
        input_size=input_size,
        default_tile=default_tile,
        native_lr=native_lr,
        # ---- the previously-dropped flag --------------------------------------
        optical_cond=bool(targs.get("optical_cond", False)),
        coord=bool(targs.get("coord", False)) and mode == "pixel",
        targs=targs,
        vae=vae,
        vae_info=vinfo,
    )


# --------------------------------------------------------------------------- #
# building
# --------------------------------------------------------------------------- #

def build_model(spec: ModelSpec) -> torch.nn.Module:
    """Instantiate the network described by `spec` (no weights loaded)."""
    from .baselines_official import OFFICIAL
    from .baselines_sr import (build_edsr, build_hat, build_rcan, build_rdn,
                               build_rlfN, build_rrdb, build_srformer, build_srresnet,
                               build_srcnn, build_vdsr)
    from .dit import build_dit
    from .unet import build_unet, build_wavelet_dual

    targs = spec.targs
    backbone = spec.backbone
    scale = int(targs.get("scale", 2))
    in_size, in_ch = spec.input_size, spec.in_channels

    if backbone in OFFICIAL:
        from .baselines_official import build as _build_official

        return _build_official(backbone, scale=scale)

    if backbone in ("edsr", "rcan", "srresnet", "rrdb", "srcnn", "vdsr", "rdn",
                    "rlfn", "srformer", "hat"):
        bmap = {"edsr": build_edsr, "rcan": build_rcan, "srresnet": build_srresnet,
                "rrdb": build_rrdb, "srcnn": build_srcnn, "vdsr": build_vdsr,
                "rdn": build_rdn, "rlfn": build_rlfN, "srformer": build_srformer,
                "hat": build_hat}
        bkw: dict[str, Any] = dict(input_size=in_size, in_channels=in_ch, scale=scale)
        if spec.base:
            bkw["dim" if backbone in ("srformer", "hat") else "nf"] = spec.base
        return bmap[backbone](size=spec.size, **bkw)

    if backbone == "unet":
        if bool(targs.get("dwt_dual", False)):
            model = build_wavelet_dual(
                in_size, input_size=in_size, in_channels=3,
                base=spec.base,
                mult=spec.mult,
                num_res=spec.num_res,
                attn_levels=spec.attn_levels,
            )
        else:
            ns = spec.native_lr
            model = build_unet(
                in_size, input_size=in_size, in_channels=in_ch,
                base=spec.base,
                mult=spec.mult,
                num_res=spec.num_res,
                attn_levels=spec.attn_levels,
                in_stride=2 if ns else 1,
                out_scale=2 if ns else 1,
                ffn=bool(targs.get("ffn", False)),
                ffn_ratio=float(targs.get("ffn_ratio", 2.66)),
                align=int(targs.get("align", 128)),
                coord_channels=2 if spec.coord else 0,
                freq_route=bool(targs.get("freq_route", False)),
                wavelet=bool(targs.get("dwt_unet", False)),
                # ---- the fix: eval now builds the optical head too -------------
                optical_cond=spec.optical_cond,
            )
        if int(targs.get("lora_r", 0) or 0) > 0:
            from .unet import LoraUNet

            model = LoraUNet(model, r=int(targs["lora_r"]), in_ch=in_ch)
        return model

    if backbone == "mamba":
        from .mamba_sr import build_mambasr

        return build_mambasr(
            in_size, input_size=in_size, in_channels=in_ch,
            dim=spec.base or None,
            num_groups=int(targs.get("num_groups", 4)),
            num_res=int(targs.get("num_res", 4)),
            d_state=int(targs.get("ssm_state", 16)),
            expand=float(targs.get("ssm_expand", 2)),
            backend=str(targs.get("ssm_backend", "auto")),
            coord_channels=2 if spec.coord else 0,
            ssm_scale=int(targs.get("ssm_scale", 1)),
            ssm_window=int(targs.get("ssm_window", 0)),
            ssm_shift=bool(targs.get("ssm_shift", False)),
        )

    model = build_dit(in_size, input_size=in_size, patch_size=spec.patch, in_channels=in_ch)
    if int(targs.get("lora_r", 0) or 0) > 0:
        from .unet import LoraUNet

        model = LoraUNet(model, r=int(targs["lora_r"]), in_ch=in_ch)
    return model


def build_from_ckpt(
    ck: dict,
    device: torch.device | str = "cpu",
    *,
    strict: bool = True,
    use_ema: bool = True,
    vae_name: str | None = None,
) -> tuple[torch.nn.Module, ModelSpec]:
    """Build the model a checkpoint describes and load its weights.

    `strict=True` is deliberate and must stay the default: a silent key mismatch
    is exactly how the optical head went missing on the eval side.  If a ckpt
    legitimately cannot load strictly, that is a bug to fix, not a flag to flip.
    """
    spec = resolve_spec(ck, vae_name=vae_name)
    model = build_model(spec)

    state = ck.get("model")
    if state is None:
        raise KeyError("checkpoint has no 'model' state_dict")
    # save_payload() stores the EMA weights under "model" when EMA is on, so
    # "model" is always the weights you want to evaluate; "ema" is the same
    # tensors.  `use_ema` is kept for callers that explicitly want the raw net.
    if not use_ema and ck.get("ema") is not None and ck.get("_raw_model") is not None:
        state = ck["_raw_model"]

    missing, unexpected = model.load_state_dict(state, strict=False)
    if strict and (missing or unexpected):
        raise RuntimeError(
            "strict load failed for this checkpoint:\n"
            f"  missing   ({len(missing)}): {missing[:8]}\n"
            f"  unexpected({len(unexpected)}): {unexpected[:8]}\n"
            f"  backbone={spec.backbone} optical_cond={spec.optical_cond} "
            f"coord={spec.coord} native_lr={spec.native_lr}\n"
            "This means the architecture this factory built does not match what "
            "training produced. Fix resolve_spec/build_model rather than passing "
            "strict=False -- a dropped module silently invalidates the numbers."
        )
    model.eval()
    return model.to(device), spec


__all__ = ["ModelSpec", "resolve_spec", "build_model", "build_from_ckpt"]
