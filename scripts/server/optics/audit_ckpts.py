#!/usr/bin/env python
"""Strict-load audit: can every checkpoint be rebuilt exactly?

Why this exists
---------------
The `optical_cond` bug was invisible until a run finished and its eval crashed.
The cheap version of that lesson is a script that rebuilds every ckpt under
`experiments/` and reports, per file, whether `strict=True` succeeds.

Output is a json list; the S0 stage fails loudly on anything "mismatch", because
a checkpoint that cannot be rebuilt is not a result -- it is a file.

Usage:
    python scripts/server/optics/audit_ckpts.py --root experiments --out audit.json
"""

from __future__ import annotations

import argparse
import json
import sys
import traceback
from pathlib import Path

import torch


def audit_one(path: Path, device: str = "cpu") -> dict:
    """Return {path, status, detail, params} for a single checkpoint."""
    from diffusion.model_factory import build_from_ckpt, resolve_spec

    rec: dict = {"path": str(path), "status": "ok", "detail": "", "params": 0}
    try:
        ck = torch.load(path, map_location="cpu", weights_only=False)
    except Exception as e:  # noqa: BLE001
        rec["status"] = "unreadable"
        rec["detail"] = f"{type(e).__name__}: {e}"
        return rec

    if not isinstance(ck, dict) or "model" not in ck:
        rec["status"] = "not-a-checkpoint"
        rec["detail"] = "no 'model' key"
        return rec

    try:
        spec = resolve_spec(ck)
        rec.update({
            "backbone": spec.backbone,
            "objective": spec.objective,
            "base": spec.base,
            "native_lr": spec.native_lr,
            "optical_cond": spec.optical_cond,
            "coord": spec.coord,
            "align": spec.align,
        })
        model, spec = build_from_ckpt(ck, device=device, strict=True)
        rec["params"] = sum(p.numel() for p in model.parameters())
        rec["step"] = int(ck.get("step", -1))
        rec["best_psnr_y"] = ck.get("best_psnr_y")
    except Exception as e:  # noqa: BLE001
        rec["status"] = "mismatch"
        rec["detail"] = f"{type(e).__name__}: {str(e)[:400]}"
        if "--traceback" in sys.argv:
            rec["traceback"] = traceback.format_exc()[-2000:]
    return rec


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--root", default="experiments")
    ap.add_argument("--out", required=True)
    ap.add_argument("--log", default="")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--pattern", default="**/ckpt*.pt")
    args = ap.parse_args()

    root = Path(args.root)
    files = sorted(root.glob(args.pattern))
    if not files:
        print(f"no checkpoints under {root}/{args.pattern}", file=sys.stderr)

    recs = []
    counts: dict[str, int] = {}
    for i, f in enumerate(files, 1):
        r = audit_one(f, device=args.device)
        recs.append(r)
        counts[r["status"]] = counts.get(r["status"], 0) + 1
        line = f"[{i}/{len(files)}] {r['status']:16s} {f}"
        print(line, flush=True)
        if r["status"] != "ok":
            print(f"        {r['detail']}", flush=True)

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps({"counts": counts, "records": recs}, indent=2), encoding="utf-8")

    print("\n=== summary ===")
    for k, v in sorted(counts.items()):
        print(f"  {k:16s} {v}")
    print(f"-> {out}")

    if args.log:
        Path(args.log).write_text(
            "\n".join(f"{r['status']}\t{r['path']}\t{r['detail']}" for r in recs),
            encoding="utf-8")

    # a mismatched ckpt is a correctness failure, not a warning
    return 1 if counts.get("mismatch") else 0


if __name__ == "__main__":
    raise SystemExit(main())
