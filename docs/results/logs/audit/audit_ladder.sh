#!/usr/bin/env bash
# Independent audit of the official-ladder numbers (CPU only, does not touch the running arm):
#  (1) is the checkpoint really the official net? args + param count + state_dict naming
#  (2) does each arm actually super-resolve? per-image stats, per-image win-rate vs the
#      other arms, and rank correlation (a mis-wired arm decorrelates or sits at bicubic)
#  (3) are training and test consistent? VAL(16) vs TEST(100), monotone curves
cd /home/ds/realsr || exit 1
P=/home/ds/miniconda3/envs/harness-qwen/bin/python

$P - <<'PY'
import json, glob, os, itertools
import torch

OUT = "experiments/diffusion/baselines_official"
arms = sorted(os.path.basename(p.rstrip("/")) for p in glob.glob(OUT + "/*/"))

print("===== (1) checkpoint identity =====")
print("%-13s %-9s %-6s %-7s %-6s %8s  %s" % ("arm", "backbone", "in", "residual", "batch", "params", "first state_dict keys"))
for a in arms:
    d = f"{OUT}/{a}"
    p = f"{d}/ckpt_best.pt"
    if not os.path.exists(p):
        p = f"{d}/ckpt_last.pt"
    if not os.path.exists(p):
        print("%-13s (no ckpt)" % a); continue
    ck = torch.load(p, map_location="cpu", weights_only=False)
    sd = ck["model"]
    npar = sum(v.numel() for v in sd.values()) / 1e6
    ag = ck.get("args", {}) or {}
    keys = list(sd.keys())
    print("%-13s %-9s %-6s %-7s %-6s %8.2fM  %s ... %s" % (
        a, ag.get("backbone"), ag.get("net_input"), ag.get("residual"), ag.get("batch"),
        npar, ", ".join(k.split(".")[-2] + "." + k.split(".")[-1] for k in keys[:3]), keys[-1]))

print()
print("===== (2) per-image behaviour from eval.json (no-TTA) =====")
data, names = {}, None
for a in arms:
    f = f"{OUT}/{a}/eval_iqa/eval.json"
    if not os.path.exists(f):
        continue
    o = json.load(open(f))
    pi = o.get("per_image") or []
    if not pi:
        print("%-13s per_image missing" % a); continue
    data[a] = {r["name"]: r["psnr_y"] for r in pi}
    ss = [r["psnr_y"] for r in pi]
    print("%-13s n=%3d  mean %7.4f  min %6.2f  p25 %6.2f  med %6.2f  p75 %6.2f  max %6.2f  std %5.3f"
          % (a, len(ss), sum(ss)/len(ss), min(ss), sorted(ss)[len(ss)//4], sorted(ss)[len(ss)//2],
             sorted(ss)[3*len(ss)//4], max(ss), (sum((x-sum(ss)/len(ss))**2 for x in ss)/len(ss))**.5))

def spearman(x, y):
    def rank(v):
        s = sorted(range(len(v)), key=lambda i: v[i]); r = [0]*len(v)
        for i, j in enumerate(s): r[j] = i
        return r
    rx, ry = rank(x), rank(y); n = len(x)
    mx, my = sum(rx)/n, sum(ry)/n
    num = sum((rx[i]-mx)*(ry[i]-my) for i in range(n))
    den = (sum((rx[i]-mx)**2 for i in range(n)) * sum((ry[i]-my)**2 for i in range(n)))**.5
    return num/den if den else float("nan")

if len(data) >= 2:
    print()
    print("  pairwise: Spearman rank correlation / %-13s wins on shared pairs" % "first arm")
    ref = "unet_ctrl" if "unet_ctrl" in data else sorted(data)[0]
    for a in sorted(data):
        if a == ref: continue
        shared = sorted(set(data[ref]) & set(data[a]))
        x = [data[ref][k] for k in shared]; y = [data[a][k] for k in shared]
        wins = sum(1 for u, v in zip(x, y) if u > v)
        print("   %-12s vs %-12s rho=%6.3f   %s wins %3d/%3d   mean gap %+.4f dB"
              % (ref, a, spearman(x, y), ref, wins, len(shared), (sum(x)-sum(y))/len(x)))

print()
print("===== (3) VAL(16-pair, centre-crop 256) vs TEST(100) =====")
for a in arms:
    v = f"{OUT}/{a}/val_log.jsonl"; f = f"{OUT}/{a}/eval_iqa/eval.json"
    if not (os.path.exists(v) and os.path.exists(f)):
        continue
    rows = [json.loads(l) for l in open(v) if l.strip()]
    if not rows: continue
    best = max(r["psnr_y"] for r in rows); last = rows[-1]["psnr_y"]
    test = json.load(open(f))["psnr_y"]
    print("  %-13s vals seen=%3d  best_val %6.3f (last %6.3f)  test100 %6.3f  test-best %+5.2f  step_best=%s"
          % (a, len(rows), best, last, test, test-best,
             next((r["step"] for r in rows if abs(r["psnr_y"]-best) < 1e-9), "?")))
PY
