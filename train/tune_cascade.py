"""Tune two-stage cascade (Stage-1 HashLinear -> Stage-2 HybridNet) strictly on internal Dev split.

Saves the chosen operating point to `train/checkpoints/pilot_v1/cascade_config.json`.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import torch

from train.models import build_model_from_config
from train.script_guard import LABEL_TO_ID
from train.train_ablation import MemCachedSplit


@torch.no_grad()
def _collect_dev_logits(ckpt_path: Path, dev_ds: MemCachedSplit, device: torch.device) -> np.ndarray:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model_from_config(payload["config"])
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    temp = float(payload["temperature"])

    chunks: list[np.ndarray] = []
    for start in range(0, dev_ds.n, 2048):
        idx = np.arange(start, min(dev_ds.n, start + 2048))
        h_ids, h_off, b_ids, st, _ = dev_ds.get_batch(idx, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(h_ids, h_off, b_ids, st).float() / temp
        chunks.append(logits.cpu().numpy())
    return np.concatenate(chunks, axis=0)


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune Stage-1 -> Stage-2 cascade on internal Dev set.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "pilot_v1")
    parser.add_argument("--ckpt-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints" / "pilot_v1")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    dev_ds = MemCachedSplit(args.data_dir / "cache", "dev", need_hash=True, need_bytes=True)

    s1_logits = _collect_dev_logits(args.ckpt_dir / "exp_a_hashlinear.pt", dev_ds, device)
    s2_logits = _collect_dev_logits(args.ckpt_dir / "exp_c_hybrid.pt", dev_ds, device)
    y = dev_ds.labels.astype(np.int64)
    blens = dev_ds.byte_lens

    # Stage-1 probabilities & top-2 margins
    z1 = s1_logits - s1_logits.max(axis=1, keepdims=True)
    e1 = np.exp(z1)
    p1 = e1 / e1.sum(axis=1, keepdims=True)
    part = np.partition(p1, -2, axis=1)
    top1_p = part[:, -1]
    top2_p = part[:, -2]
    margin1 = top1_p - top2_p
    pred1 = s1_logits.argmax(axis=1)
    pred2 = s2_logits.argmax(axis=1)

    s1_acc = float((pred1 == y).mean())
    s2_acc = float((pred2 == y).mean())
    print(f"Dev Solo Acc | Stage-1 HashLinear: {s1_acc*100:.2f}% | Stage-2 HybridNet: {s2_acc*100:.2f}%")

    # Find best blend weight on full Dev
    best_w = 0.25
    best_ens = -1.0
    for w in (0.0, 0.15, 0.25, 0.35, 0.50):
        ens_pred = (w * s1_logits + (1.0 - w) * s2_logits).argmax(axis=1)
        acc = float((ens_pred == y).mean())
        print(f"  Blend w_s1={w:.2f}: Dev Acc={acc*100:.2f}%")
        if acc > best_ens:
            best_ens = acc
            best_w = w

    blended_pred = (best_w * s1_logits + (1.0 - best_w) * s2_logits).argmax(axis=1)
    zxx_id = LABEL_TO_ID["zxx_Zxxx"]
    und_id = LABEL_TO_ID["und_Zyyy"]
    not_noise = (pred1 != zxx_id) & (pred1 != und_id)

    print("\nCascade Pareto Sweep on Dev (tau, margin -> Stage2 rate, Dev Acc, Delta vs Full Ensemble):")
    sweep_rows = []
    chosen = None
    for tau, margin in [
        (0.99, 0.98),
        (0.97, 0.95),
        (0.95, 0.90),
        (0.92, 0.85),
        (0.88, 0.80),
        (0.80, 0.65),
        (0.70, 0.50),
    ]:
        early = (blens >= 12) & (top1_p >= tau) & (margin1 >= margin) & not_noise
        casc_pred = np.where(early, pred1, blended_pred)
        acc = float((casc_pred == y).mean())
        s2_rate = float((~early).mean())
        delta = acc - best_ens
        print(f"  tau={tau:.2f} margin={margin:.2f} -> Stage2={s2_rate*100:5.1f}% | Acc={acc*100:.2f}% ({delta*100:+.3f} pp)")
        row = {"tau": tau, "margin": margin, "min_len": 12, "s1_weight": best_w, "stage2_rate": round(s2_rate, 4), "dev_acc": round(acc, 5)}
        sweep_rows.append(row)
        # Pick fastest point within 0.08 pp of full ensemble accuracy
        if delta >= -0.0008:
            chosen = row

    if chosen is None:
        chosen = sweep_rows[0]

    out_cfg = {**chosen, "s1_solo_acc": round(s1_acc, 5), "s2_solo_acc": round(s2_acc, 5), "ensemble_acc": round(best_ens, 5), "sweep": sweep_rows}
    out_path = args.ckpt_dir / "cascade_config.json"
    out_path.write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    print(f"\nSelected Cascade Config -> {out_path}: tau={chosen['tau']}, margin={chosen['margin']}, Stage2={chosen['stage2_rate']*100:.1f}%, DevAcc={chosen['dev_acc']*100:.2f}%")


if __name__ == "__main__":
    main()
