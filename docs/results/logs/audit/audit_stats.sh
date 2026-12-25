#!/usr/bin/env bash
# Two follow-ups to the ladder audit (CPU only):
#  (A) why does sum(state_dict) != trainable params for the transformer arms? Separate the
#      registered buffers (relative position index / attention masks) from trainable tensors,
#      so the table's "Params" column has ONE stated meaning.
#  (B) is each margin significant? Per-pair sign test + Wilcoxon-style statistic for
#      unet_ctrl and the DELIVERED champion against every official baseline (TTA vs TTA).
cd /home/ds/realsr || exit 1
P=/home/ds/miniconda3/envs/harness-qwen/bin/python
$P - <<'PY'
import json, glob, os, math
import torch

OUT = "experiments/diffusion/baselines_official"

print("===== (A) trainable params vs state_dict total =====")
print("%-13s %10s %10s %10s  %s" % ("arm", "trainable", "buffers", "state_dict", "buffer names (count)"))
for a in sorted(os.path.basename(p.rstrip("/")) for p in glob.glob(OUT + "/*/")):
    p = f"{OUT}/{a}/ckpt_best.pt"
    if not os.path.exists(p):
        p = f"{OUT}/{a}/ckpt_last.pt"
    if not os.path.exists(p):
        continue
    sd = torch.load(p, map_location="cpu", weights_only=False)["model"]
    isbuf = lambda k: (not sd[k].dtype.is_floating_point
                        or k.endswith(("attn_mask", "relative_position_index",
                                       "aligned_relative_position_index", "rpe_idx")))
    tr = sum(v.numel() for k, v in sd.items() if not isbuf(k))
    bu = {k: sd[k].numel() for k in sd if isbuf(k)}
    print("%-13s %9.2fM %9.2fM %9.2fM  %s" % (
        a, tr / 1e6, sum(bu.values()) / 1e6, sum(v.numel() for v in sd.values()) / 1e6,
        ", ".join(f"{k}x{c}" for k, c in list(bu.items())[:2]) + f"  (+{max(len(bu)-2,0)} more)" if bu else "-"))

print()
print("===== (B) per-pair significance, both modes (no-TTA single forward, and D4x8 TTA) =====")
def load(path):
    o = json.load(open(path))
    return {r["name"]: r for r in o.get("per_image") or []}, o

base = {}
for mode, sub in (("no-TTA", "eval_iqa"), ("TTA", "eval_iqa_tta")):
    for f in sorted(glob.glob(f"{OUT}/*/{sub}/eval.json")):
        arm = f.split("/")[-3]
        pi, o = load(f); base[(arm, mode)] = pi
    for f in ["experiments/diffusion/mech_best/p_shift4/eval_iqa/eval.json",
              "experiments/diffusion/mech_best/p_shift4/eval_iqa_tta/eval.json"]:
        if os.path.exists(f):
            pi, o = load(f); base[("OURS", "no-TTA" if "eval_iqa/" in f else "TTA")] = pi

def sign_two_sided(w, n):
    # exact two-sided binomial p under p=0.5 (must divide by 2**n - that omission made every
    # p come out as 1.0)
    tail = sum(math.comb(n, k) for k in range(0, min(w, n - w) + 1))
    return min(1.0, 2 * tail / 2.0 ** n)

def wilcoxon_z(d):
    absd = sorted((abs(x), i) for i, x in enumerate(d))
    ranks = [0.0] * len(d)
    i = 0
    while i < len(absd):
        j = i
        while j + 1 < len(absd) and absd[j + 1][0] == absd[i][0]:
            j += 1
        r = (i + j) / 2.0 + 1
        for k in range(i, j + 1):
            ranks[absd[k][1]] = r
        i = j + 1
    wp = sum(r for r, x in zip(ranks, d) if x > 0)
    wn = sum(r for r, x in zip(ranks, d) if x < 0)
    n = sum(1 for x in d if x != 0); s = max(wp, wn)
    mu = n * (n + 1) / 4.0; sig = math.sqrt(n * (n + 1) * (2 * n + 1) / 24.0)
    z = (abs(s - mu) - 0.5) / sig if sig else 0.0
    return wp, wn, z

for mode in ("no-TTA", "TTA"):
    for ref in ("unet_ctrl", "OURS"):
        if (ref, mode) not in base: continue
        print("  [%s] reference = %s" % (mode, ref))
        for (a, m2) in sorted(base):
            if m2 != mode or a == ref: continue
            shared = sorted(set(base[(ref, mode)]) & set(base[(a, mode)]))
            if not shared: continue
            d = [base[(ref, mode)][k]["psnr_y"] - base[(a, mode)][k]["psnr_y"] for k in shared]
            w = sum(1 for x in d if x > 0); n = len(d); mean = sum(d) / n
            wp, wn, z = wilcoxon_z(d)
            p = sign_two_sided(w, n)
            ds = sum((x - mean) ** 2 for x in d) / (n - 1) / n
            t = mean / math.sqrt(ds) if ds else float("inf")
            tp = 2 * (1 - 0.5 * (1 + math.erf(abs(t) / math.sqrt(2))))
            print("    vs %-12s n=%3d mean %+6.4f dB wins %3d/%3d  sign-p %.1e  paired-t %+5.2f (p %.1e)  Wilcoxon z %5.2f  %s"
                  % (a, n, mean, w, n, p, t, tp, z, "SIG" if min(p, tp) < 0.05 else "not sig"))
PY
