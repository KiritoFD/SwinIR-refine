import sys
from diffusion import model_factory as mf
from diffusion.dit import build_dit
_original = mf.build_model
def _fixed(spec):
    if spec.backbone == "dit":
        return build_dit(spec.size, input_size=spec.input_size, patch_size=spec.patch, in_channels=spec.in_channels)
    return _original(spec)
mf.build_model = _fixed
from diffusion import eval_official
common = ["--data-root", "data/RealSR(V3)", "--mode", "pixel", "--objective", "reg", "--max-pairs", "100", "--tile", "64", "--pad", "16", "--tile-batch", "16", "--steps", "8"]
for ckpt, name, extra in [
    ("experiments/diffusion/pixel_reg/ckpt_best.pt", "all_dit", []),
    ("experiments/diffusion/mamba_matrix/m_s2_c96_full/ckpt_best.pt", "all_mamba", []),
    ("experiments/diffusion/mech_best/p_shift4/ckpt_best.pt", "all_wavesr", ["--tta"]),
]:
    sys.argv = ["eval_official", "--ckpt", ckpt, *common, *extra, "--save-sr", f"experiments/visual_{name}", "--out", f"experiments/visual_{name}_eval"]
    eval_official.main()
