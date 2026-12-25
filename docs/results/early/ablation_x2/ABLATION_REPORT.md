# Loss Component Ablation — RealSR V3 ×2

**Date:** 2026-09-11\
**Protocol:** ModSwinIR-v2 base **4.15M**, residual bicubic + AMF-v2 + FiLM-RAPE + DCN + KPN gate\
**Train:** batch=8, LR patch=64, 6000 steps, cosine, AMP fp16, same seed/data\
**Eval:** 6 tiled Test pairs every 1000 steps\

---

## Results (best online eval @ 6k)

| ID | L1 | patch-amp | conf-HF | EMA | Best PSNR | SSIM | Δ vs A1 |
|----|----|-----------|---------|-----|-----------|------|---------|
| A0 | ✓ | — | — | — | 32.10 | 0.9144 | +0.01 |
| A1 | ✓ | — | — | ✓ | 32.09 | 0.9136 | 0 |
| A2 | ✓ | 0.05 | — | ✓ | 32.10 | 0.9139 | +0.01 |
| A3 | ✓ | — | 0.25 | ✓ | **32.12** | **0.9144** | **+0.03** |
| A4 | ✓ | 0.05 | 0.25 | ✓ | 31.38@2k* | — | incomplete |

\*A4 was interrupted after step~3000 (session wall time); at matched step 2000 it was **31.38** vs A1 **31.30** (+0.08).

### Step-wise curves (PSNR)

| step | A0 | A1 | A2 | A3 | A4 |
|------|----|----|----|----|-----|
| 1000 | **31.52** | 30.66 | 30.67 | 30.68 | 30.68 |
| 2000 | 31.71 | 31.30 | 31.34 | 31.33 | **31.38** |
| 3000 | 31.78 | 31.71 | 31.72 | **31.75** | — |
| 4000 | 31.89 | 31.93 | 31.95 | 31.93 | — |
| 5000 | 32.08 | 32.05 | 32.05 | **32.07** | — |
| 6000 | **32.10** | 32.09 | 32.10 | **32.12** | — |

---

## What is actually effective (at 6k / this budget)

### Strong (already locked in for all runs)
1. **Residual bicubic reconstruction** — not ablated here (all arms share it); earlier work showed +huge vs absolute RGB.
2. **v2 trunk (OCA/GDFN/AMF-v2/FiLM-RAPE)** — all arms share it.

### Weak / noise-level at 6k (≤0.03 dB)
3. **EMA 0.999** — A0 vs A1 almost identical at 6k. EMA is *slower early* (1k: −0.86 dB) because it lags raw weights, then catches up. Prefer EMA for long runs / final ckpt, not as a free lunch at short schedules.
4. **Patch amplitude (0.05)** — A2 ≈ A1 (+0.01). Not harmful; not decisive at 6k.
5. **Conf-weighted HF (0.25)** — A3 best by +0.03 dB — **within eval noise** (6-pair, single seed).
6. **Full combo A4** — slightly ahead at 2k (+0.08) but incomplete; cannot claim superiority.

### Still true from earlier (not re-ablated)
- **UWCL as primary loss** was clearly *worse* (−0.95 dB at 5k) — do not revive for PSNR track.
- **Longer schedule** (E10 15k full recipe) reached **32.48** on the same 6-pair protocol — **more steps dominate any single loss tweak at 6k**.

---

## Honest interpretation

At **6k steps / 406 pairs / 4.15M**, the problem is **optimization-budget bound**, not loss-term bound.\
L1 alone with residual recon is already ~32.1 dB. Patch-amp / conf-HF / EMA are **safe extras with ~0 benefit** on this window.

**Implication for paper-style claims:**\
- Do **not** attribute large gains to amp/HF/EMA without **≥15–20k steps + full 100-pair Test** and multiple seeds.\
- The **real story** so far is: residual recon + (optional) light spectral/HF terms + enough steps; UWCL hurts.

---

## Gaps / next ablations (if continuing)

| # | Experiment | Why |
|---|------------|-----|
| 1 | Finish A4 to 6k; then A0–A4 to **15k** | Separate noise from signal |
| 2 | All arms on **full 100 Test** | Kill 6-pair variance |
| 3 | EMA only in last 2k (late EMA) | Avoid early lag |
| 4 | w_hf_conf ∈ {0, 0.1, 0.5} at 15k | Dose–response |
| 5 | Disable KPN/AMF/DCN one-by-one | Architecture ablation (loss held fixed) |

---

## Artifacts

- Runs: `experiments/ablation_x2/A0_…` … `A4_…`
- Script: `mod_swinir/run_ablation.py`
- Long-run reference: `experiments/improve/E10_realsr_loss_15k` (32.48 @15k, same 6-pair)
