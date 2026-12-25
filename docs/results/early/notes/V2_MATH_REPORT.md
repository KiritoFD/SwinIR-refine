# ModSwinIR v2 — Mathematical Redesign for RealSR V3

Date: 2026-09-11\
Task: Real-World SR on RealSR V3 ×2 (Canon+Nikon, 406 train pairs, real optical PSF + 1–3 px non-rigid misregistration)

---

## 1. What the task actually is (not bicubic)

RealSR pairs are **two photographs** of the same scene at different focal settings, not a downsampling operator. Three physical facts dominate the math:

| Fact | Consequence for the model |
|------|---------------------------|
| Optical PSF is **space-variant** (lens: center sharp, corners blurry / CA) | Spatially-invariant filters are systematically wrong at edges |
| Registration is **imperfect** (~1–3 px non-rigid) | Pixel-aligned L1 is ill-posed; optimum under L1 ≈ blurred multi-modal mean |
| Only **~400 pairs/scale** | Capacity > ~4–12M overfits unless the inductive bias is strong |

Fourier view of misregistration: a shift \(x(p)\mapsto x(p-\delta)\) multiplies the spectrum by a **linear phase** \(e^{-i2\pi \langle \omega,\delta\rangle}\) and **leaves amplitude \(|F|\) unchanged**. Texture energy lives in amplitude; structure location lives in phase.

---

## 2. Bugs / mismatches found in v1

### 2.1 AMF could only *destroy* high frequencies

v1: \(A' = A \cdot \sigma(\Phi(A))\) with \(\sigma\in(0,1)\)\
\(\Rightarrow A' \in (0, A]\) — the map can only **suppress** frequencies.

The stated goal was “enhance high-frequency texture”. That is mathematically impossible under a sigmoid gate. **Fix:**

\[
A' = A \cdot \bigl(1 + \tanh(\Phi(A))\bigr) \in (0, 2A]
\]

with \(\Phi\) zero-initialized so the block starts as the identity. Phase is still frozen (misalignment-safe).

### 2.2 Absolute RGB prediction is badly conditioned

v1 predicted \(\hat Y\) from scratch. For real SR the identity-ish map is **bicubic upsample**. Learning \(\hat Y - \mathrm{bicubic}(X)\) is a much smaller residual (high-frequency + optical correction only). **Fix:**

\[
\hat Y = \mathrm{Up}_{\mathrm{bicubic}}(X) + f_\theta(X),\qquad f_\theta \text{ zero-init} \Rightarrow \hat Y(0)=\mathrm{bicubic}(X)
\]

Empirically: train PSNR at step 0 jumps from **~4.6 dB → ~28.8 dB**.

### 2.3 RAPE was a one-shot additive PE

A single \(+\mathrm{PE}(r)\) at the shallow trunk is linearly mixed away by later layers. Lens PSF needs **persistent multiplicative conditioning** (FiLM):

\[
x \leftarrow x \odot (1+\gamma(r)) + \beta(r),\qquad r=\|(x,y)\|_{\text{optical center}}
\]

applied at shallow **and** mid depth, with \(\gamma,\beta\) zero-init (identity).

### 2.4 Loss fought registration

Plain L1 on RealSR asks the net to match a pixel that is systematically offset. **Amplitude-spectrum loss** supervises texture without penalizing global/small shifts:

\[
\mathcal L_{\mathrm{amp}} = \bigl\| |\mathcal F(\hat Y)| - |\mathcal F(Y)| \bigr\|_1
\]

Used lightly (\(w=0.05\)) so PSNR/SSIM (still phase-sensitive) stay primary.

---

## 3. v2 dataflow

```
X (LR) ──► 3×3 conv ──► FiLM(γ,β; r) ──► DeformAlign
              │
              ▼
        RSTB ×6  (each: OCA → GDFN → AMF-v2)
              │  mid: FiLM again
              ▼
        PixelShuffle ──► f_θ  ──► (+) bicubic(X) ──► Ŷ
```

| Module | Role | Math note |
|--------|------|-----------|
| OCA | cross-window attention | Q in \(M\times M\), K/V in \((M{+}2O)^2\) — soft boundary, no grid cut |
| GDFN | local gated filter | \(X_1\odot \mathrm{DWConv}(X_2)\) — adaptive spatial filter for sensor noise |
| AMF v2 | spectral amplitude reweight | identity init, can boost or cut HF |
| DeformAlign | sub-pixel warp | \(\sum_k w_k X(p+p_k+\Delta p_k)m_k\) absorbs residual misalign |
| FiLM-RAPE | space-variant PSF prior | channel-wise scale/shift by radius \(r\) |
| Residual head | conditioning | starts at bicubic |

---

## 4. Results (12 tiled Test images, same protocol)

| Model | Params | PSNR | SSIM | Δ vs E7 |
|-------|--------|------|------|---------|
| Mod UWCL v1 | 4.12M | 30.14 | 0.869 | −1.35 |
| SwinIR-light | 0.61M | 31.07 | 0.886 | −0.42 |
| Mod L1+EMA v1 | 4.12M | 31.09 | 0.886 | −0.40 |
| SwinIR-largeish | 3.96M | 31.16 | 0.890 | −0.33 |
| **Mod v2 (this work)** | **4.13M** | **31.49** | **0.896** | — |

**+0.40 dB over v1-L1-EMA, +0.33 dB over capacity-matched SwinIR, +1.35 dB over v1-UWCL.**

Training: batch=8, LR64, 5k steps, L1+0.05·amp, EMA 0.999, AMP fp16, peak VRAM 4.9 GB.\
Best ckpt: `experiments/improve/E7_mod_v2_l1_amp_ema/ckpt_best.pt` (step 4500).

---

## 5. What still limits us (honest)

1. **12-image Test is noisy** — gaps of 0.3 dB can flip with the sample. Full Test (50 scenes/scale) needed for a paper claim.
2. **406 pairs** caps capacity; SwinIR-light ≈ largeish on this protocol confirms data-bound, not param-bound.
3. **Phase is still not supervised** when pairs are misaligned — true fix is alignment-invariant features (e.g. style/texture losses, or explicit kernel prediction à la LP-KPN).
4. **Official RealSR schedule** is 192² HR patches, batch 16, 100k–1M iters [1]; we use 128² HR, 5k iters — absolute numbers will rise with budget.
5. EMA + residual recon are **optimization** wins; OCA/GDFN/AMF/FiLM are **inductive-bias** wins — separating them (ablation) is still incomplete.

---

## 6. Next mathematical bets (ranked)

1. **LP-KPN-style local kernel head** on top of the trunk — RealSR paper’s best small model; directly models space-variant PSF as a per-pixel blending kernel.
2. **Full-test protocol** + longer cosine (15–20k) — verify +0.3 dB is real.
3. **Multi-scale train** (×2/×3/×4 with scale token) — more data, shared PSF stats.
4. Drop UWCL entirely for PSNR track; keep CX only as a late perceptual finetune.

---

## Sources
[1] Cai et al., RealSR (ICCV 2019), arXiv:1904.00523 — kernel/noise injection; LP-KPN strong small model; official train recipe.
[2] Liang et al., SwinIR, arXiv:2108.10257.
[3] Chen et al., HAT, arXiv:2205.04437 — OCA.
[4] Chu et al., NAFNet — GDFN-style gated FFN.
