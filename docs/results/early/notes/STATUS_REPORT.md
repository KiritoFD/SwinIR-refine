# RealSR V3 ×2 — Status: What Works, What's Next

Date: 2026-09-11\
Canonical checkpoint: `experiments/improve/E9_v2_long12k/ckpt_best.pt` (step 12000, ModSwinIR-base 4.15M)

---

## 1. Headline numbers

| Protocol | Model | PSNR | SSIM |
|----------|-------|------|------|
| **Full Test ×2 (100 pairs)** | **E9 Mod v2 12k** | **31.68** | **0.895** |
| 12-image tiled | E7/E8 Mod v2 5k | 31.49–31.51 | 0.896–0.898 |
| 12-image tiled | SwinIR-largeish 3.96M | 31.16 | 0.890 |
| 12-image tiled | Mod v1 UWCL | 30.14 | 0.869 |

6-pair online eval curve (E9): 30.6 → 32.1 → **32.31** from 1k → 5k → 12k steps (still rising slowly; cosine nearly flat after 8k).

Literature context: paper RealSR ×2 Y-PSNR often ~33.5–34.5 with **100k–1M** iters and larger models [1]. We are at 12k iters / 4.15M params — gap is mostly **budget**, not pipeline.

---

## 2. What is actually effective (ordered by evidence)

### A. High confidence (repeated wins)

1. **Residual reconstruction** \(\hat Y = \mathrm{bicubic}(X) + f_\theta\), \(f_\theta\) zero-init\
   Step-0 train PSNR **4.6 → 28.8**. Always on.

2. **Plain L1 (+ light amp spectrum 0.05) + EMA 0.999**\
   UWCL cost **−0.95 dB** on short schedules. Drop CX/NLL for PSNR track.

3. **AMF residual gain** \(A'=A(1+\tanh\Phi)\) vs sigmoid (only attenuates)\
   Part of v2; identity-init spectral block.

4. **FiLM-RAPE** (shallow + mid, zero-init)\
   Space-variant PSF conditioning; cheap and stable.

5. **Longer schedule**\
   5k → 12k: +~0.8 dB on 6-pair eval (31.5 → 32.3). Biggest remaining lever under fixed arch.

### B. Weak / neutral at current budget

6. **LP-KPN local kernel head** — 31.51 vs 31.49 (noise). May help after 20k+ or with larger k / applied only as residual gate.

7. **Capacity 4M vs 0.6M SwinIR** — tiny gap at 4–5k steps; data-bound regime confirmed by literature.

### C. Failed / discarded

8. **UWCL as primary loss** — hurts PSNR on this data size.\
9. **fp16 + lr=2e-4 on large (10M)** — NaN collapse; use **bf16 + lr≤1e-4 + grad_accum** if going large.\
10. **batch=1 equal steps** — under-trains; always scale steps with batch.

---

## 3. Effective recipe (copy-paste)

```text
ModSwinIR base (4.15M): OCA + GDFN + AMF-v2 + RAPE-FiLM + DCN + residual bicubic
Loss: L1 + 0.05 * |FFT amp|     EMA: 0.999
Train: batch=8, LR patch=64, AMP fp16, AdamW 2e-4 cosine, warmup 150
Steps: 12k (→ ~32.3 on 6-pair; full Test 31.68)
```

Command: see `mod_swinir/train.py --arch mod --model-size base --l1-only --w-amp 0.05 --ema 0.999`

---

## 4. Next steps (priority)

| # | Action | Why | Cost |
|---|--------|-----|------|
| 1 | **Train ×3 and ×4** with same recipe (or multi-scale shared) | Validated only on ×2; RealSR paper reports all scales | ~2×12k runs or 1 multi-scale run |
| 2 | **Push ×2 to 30–50k steps** | Curve still rising; official uses 100k+ | ~4–8 h |
| 3 | **E7 vs E9 full-Test A/B** on same 100 pairs | E7 only has 12-img numbers | ~20 min eval |
| 4 | Optional: KPN **only as residual gate** \(Y=\mathrm{bicubic}+\alpha\odot f\) | Cleaner PSF modeling without fighting trunk | 1 train |
| 5 | Optional: paper protocol 192² HR / batch 16 | Match literature; needs more VRAM or accum | research |

**Not recommended now:** UWCL primary loss; 10M+ without more data/pretrain; pure batch-1 equal-step.

---

## 5. Artifacts

- Best ×2: `experiments/improve/E9_v2_long12k/ckpt_best.pt`\
- Full Test JSON: `experiments/improve/E9_v2_long12k/eval_full/eval.json`\
- Math writeup: `experiments/improve/V2_MATH_REPORT.md`\
- Matrix: `experiments/matrix_x2/MATRIX_REPORT.md`

[1] Cai et al., RealSR, ICCV 2019.
