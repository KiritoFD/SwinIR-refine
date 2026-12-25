import sys
from diffusion import model_factory as mf
from diffusion.dit import build_dit
orig_build=mf.build_model
def fixed_build(spec):
    if spec.backbone == "dit":
        return build_dit(spec.size,input_size=spec.input_size,patch_size=spec.patch,in_channels=spec.in_channels)
    return orig_build(spec)
mf.build_model=fixed_build
from diffusion import eval_official
a=eval_official.build_index
def selected(root,cameras=("Canon","Nikon"),split="Test",scale=2):
    return [p for p in a(root,cameras,split,scale) if "Canon_045_LR2" in p[0]]
eval_official.build_index=selected
models=[("edsr","baselines_official/edsr_off"),("vdsr","baselines_official/vdsr_off"),("rcan","baselines_official/rcan_off"),("rdn","baselines_official/rdn_off"),("swinir","baselines_official/swinir_off"),("hat","baselines_official/hat_off"),("srformer","baselines_official/srformer_off"),("wavesr","mech_best/p_shift4")]
common=["--data-root","data/RealSR(V3)","--mode","pixel","--objective","reg","--tile","64","--pad","16","--tile-batch","16","--steps","8","--tta"]
for name,rel in models:
    sys.argv=["eval_official","--ckpt",f"experiments/diffusion/{rel}/ckpt_best.pt",*common,"--save-sr",f"experiments/visual_published_{name}","--out",f"experiments/visual_published_{name}_eval"]
    eval_official.main()
