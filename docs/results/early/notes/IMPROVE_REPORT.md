# Mod-SwinIR Improvement Log (2026-09-11)

## Goal
Close the gap vs SwinIR-largeish (3.96M) on RealSR V3 ×2, same 12-image tiled Test protocol.

## Changes
1. `--l1-only`: plain L1 for Mod (ablation off UWCL).
2. `--ema`: exponential moving average of weights; eval/save EMA.
3. Fix resume: restore `best_psnr`; re-init EMA from loaded weights.
4. Train recipe: batch=8, LR patch=64, AMP fp16, 5k steps + low-LR finetune.

## Results (12 Test images, PSNR / SSIM)

| Model | Params | Loss | PSNR | SSIM |
|-------|--------|------|------|------|
| Mod-base UWCL (prior E3) | 4.12M | UWCL | 30.14 | 0.869 |
| SwinIR-light (E1) | 0.61M | L1 | 31.07 | 0.886 |
| **Mod-base L1+EMA 5k (E6)** | 4.12M | L1 | **31.09** | **0.886** |
| Mod-base L1+EMA +3k ft (E6b) | 4.12M | L1 | 31.10 | 0.886 |
| SwinIR-largeish (E2) | 3.96M | L1 | **31.16** | **0.890** |

## Takeaways
- **UWCL was the main PSNR tax** on this short schedule: switching to L1 + EMA recovered **+0.95 dB**.
- Mod-base now **matches** capacity-matched SwinIR within **~0.07 dB**.
- Low-LR finetune from 5k→8k added **~0.01 dB** (saturated); more steps at schedule end with lr≈5e-5 from a fresh cosine would help more.
- EMA is cheap and should stay default for Mod.

## Best checkpoints
- `experiments/improve/E6_mod_base_l1_ema/ckpt_step5000.pt` (and `ckpt_best.pt`)
- `experiments/improve/E6b_mod_base_l1_ema_ft/ckpt_best.pt`

## Next
- Longer schedule (10–15k) from scratch with L1+EMA (not truncated cosine).
- Soften UWCL: `w_plain=0.9, w_ctx=0.02` or train L1 then short UWCL finetune.
- Optional: disable AMF/DCN if further simplification helps optimization.
