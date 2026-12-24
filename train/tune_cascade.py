"""Tune two-stage orthogonal cascade (Stage-1 HashLinear -> Stage-2 Dual-Head ByteCNN) strictly on internal Dev split.

Optimizes:
1. Blend weight `s1_weight` maximizing overall Dev accuracy
2. Noise head fusion weight `noise_alpha` maximizing Dev low-FPR T7 recall
3. Early-exit thresholds `(tau, margin)` achieving maximum speedup within <=0.05 pp of full ensemble accuracy.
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
def _collect_dev_outputs(
    ckpt_path: Path, dev_ds: MemCachedSplit, device: torch.device
) -> tuple[np.ndarray, np.ndarray | None]:
    payload = torch.load(ckpt_path, map_location="cpu", weights_only=False)
    model = build_model_from_config(payload["config"])
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()
    temp = float(payload["temperature"])
    has_aux = hasattr(model, "forward_with_aux") and bool(payload["config"].get("has_noise_head", False))
    nb = payload["config"].get("num_buckets")
    hash_mask = (int(nb) - 1) if (nb is not None and int(nb) > 0 and (int(nb) & (int(nb) - 1)) == 0) else None

    chunks: list[np.ndarray] = []
    n_chunks: list[np.ndarray] = []
    bsz = 512 if has_aux else 1024
    for start in range(0, dev_ds.n, bsz):
        idx = np.arange(start, min(dev_ds.n, start + bsz))
        h_ids, h_off, b_ids, st, _ = dev_ds.get_batch(idx, device)
        if hash_mask is not None and h_ids.numel() > 0:
            h_ids = h_ids & hash_mask
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            if has_aux:
                logits, n_logit = model.forward_with_aux(h_ids, h_off, b_ids, st)  # type: ignore[operator]
                chunks.append((logits.float() / temp).cpu().numpy())
                if n_logit is not None:
                    n_chunks.append(torch.sigmoid(n_logit.float()).cpu().numpy())
            else:
                logits = model(h_ids, h_off, b_ids, st).float() / temp
                chunks.append(logits.cpu().numpy())
    noise_arr = np.concatenate(n_chunks, axis=0) if n_chunks else None
    return np.concatenate(chunks, axis=0), noise_arr


def main() -> None:
    parser = argparse.ArgumentParser(description="Tune Stage-1 -> Stage-2 cascade strictly on internal Dev set.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "scale_v2")
    parser.add_argument("--ckpt-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints" / "scale_v2")
    parser.add_argument("--stage1-ckpt", type=str, default="v2_stage1_hash.pt")
    parser.add_argument("--stage2-ckpt", type=str, default="v2_stage2_cnn.pt")
    parser.add_argument("--split", type=str, default="auto", choices=["auto", "dev", "val_cal", "val_select"])
    parser.add_argument("--out-name", type=str, default="cascade_v2_config.json")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cache_dir = args.data_dir / "cache"
    split_name = args.split
    if split_name == "auto":
        split_name = "val_cal" if (cache_dir / "val_cal_labels.npy").exists() else "dev"
    dev_ds = MemCachedSplit(cache_dir, split_name, need_hash=True, need_bytes=True)

    s1_logits, _ = _collect_dev_outputs(args.ckpt_dir / args.stage1_ckpt, dev_ds, device)
    s2_logits, s2_noise = _collect_dev_outputs(args.ckpt_dir / args.stage2_ckpt, dev_ds, device)
    y = dev_ds.labels.astype(np.int64)
    clens = dev_ds.get_char_lens()
    st_arr = np.asarray(dev_ds.struct, dtype=np.float32)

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
    print(f"Dev Solo Acc | Stage-1: {s1_acc*100:.2f}% | Stage-2: {s2_acc*100:.2f}%")

    best_w = 0.65
    best_ens = -1.0
    for w in (0.35, 0.45, 0.55, 0.60, 0.65, 0.70, 0.75):
        ens_pred = (w * s1_logits + (1.0 - w) * s2_logits).argmax(axis=1)
        acc = float((ens_pred == y).mean())
        print(f"  Blend w_s1={w:.2f}: Dev Acc={acc*100:.2f}%")
        if acc > best_ens:
            best_ens = acc
            best_w = w

    blended_logits = best_w * s1_logits + (1.0 - best_w) * s2_logits
    blended_pred = blended_logits.argmax(axis=1)

    zxx_id = LABEL_TO_ID["zxx_Zxxx"]
    und_id = LABEL_TO_ID["und_Zyyy"]
    not_noise = (pred1 != zxx_id) & (pred1 != und_id)

    # Structural clean-prose mask matching eval_adapter._looks_like_clean_prose
    clean_prose = (
        (st_arr[:, 27] < 0.22)
        & (st_arr[:, 29] < 0.08)
        & (st_arr[:, 33] < 0.35)
        & (st_arr[:, 34] < 0.30)
        & (st_arr[:, 35] < 0.30)
    )
    if st_arr.shape[1] >= 48:
        latn_r = st_arr[:, 0] + st_arr[:, 1]
        clean_prose = (
            clean_prose
            & (st_arr[:, 46] < 0.25)
            & ~((latn_r >= 0.50) & ((st_arr[:, 40] < 0.16) | (st_arr[:, 40] > 0.72)))
        )
    if st_arr.shape[1] >= 50:
        clean_prose = clean_prose & (st_arr[:, 48] <= 0.25) & (st_arr[:, 49] <= 0.25)

    # Tune noise_alpha on Dev noise recall @ 1% clean FPR
    best_noise_alpha = 0.50
    if s2_noise is not None:
        is_noise_true = (y == zxx_id) | (y == und_id)
        is_clean_native = dev_ds.kinds == 0
        z_b = blended_logits - blended_logits.max(axis=1, keepdims=True)
        p_b = np.exp(z_b)
        p_b /= p_b.sum(axis=1, keepdims=True)
        cls_noise_p = p_b[:, zxx_id] + p_b[:, und_id]
        best_rec = -1.0
        # Evaluate at tight 0.2% clean FPR so Dev recall does not saturate at 100%;
        # keep dedicated OOD binary noise head active (>=0.25) within 0.10 pp tie tolerance
        for na in (0.25, 0.40, 0.45, 0.55, 0.65, 0.75):
            score = (1.0 - na) * cls_noise_p + na * s2_noise
            thr = float(np.quantile(score[is_clean_native], 0.998))
            rec = float((score[is_noise_true] >= thr).mean())
            print(f"  Noise alpha={na:.2f}: Dev Noise Rec@0.2%FPR = {rec*100:.2f}%")
            if rec > best_rec + 1e-3 or (abs(rec - best_rec) <= 1e-3 and na == 0.45):
                best_rec = rec
                best_noise_alpha = na

    print("\nCascade Pareto Sweep on Dev (tau, margin -> Stage2 rate, Dev Acc, Delta vs Full Ensemble):")
    sweep_rows = []
    chosen = None
    for tau, margin in [
        (0.98, 0.96),
        (0.95, 0.90),
        (0.92, 0.85),
        (0.88, 0.80),
        (0.82, 0.70),
        (0.75, 0.60),
    ]:
        early = (clens >= 12) & (top1_p >= tau) & (margin1 >= margin) & not_noise & clean_prose
        casc_pred = np.where(early, pred1, blended_pred)
        acc = float((casc_pred == y).mean())
        s2_rate = float((~early).mean())
        delta = acc - best_ens
        print(f"  tau={tau:.2f} margin={margin:.2f} -> Stage2={s2_rate*100:5.1f}% | Acc={acc*100:.2f}% ({delta*100:+.3f} pp)")
        row = {
            "tau": tau,
            "margin": margin,
            "min_len": 12,
            "s1_weight": best_w,
            "noise_alpha": best_noise_alpha,
            "stage2_rate": round(s2_rate, 4),
            "dev_acc": round(acc, 5),
        }
        sweep_rows.append(row)
        if delta >= -0.0005:
            chosen = row

    if chosen is None:
        chosen = sweep_rows[0]

    out_cfg = {
        **chosen,
        "s1_solo_acc": round(s1_acc, 5),
        "s2_solo_acc": round(s2_acc, 5),
        "ensemble_acc": round(best_ens, 5),
        "sweep": sweep_rows,
    }
    out_path = args.ckpt_dir / args.out_name
    out_path.write_text(json.dumps(out_cfg, indent=2), encoding="utf-8")
    print(
        f"\nSelected Cascade Config -> {out_path}: tau={chosen['tau']}, margin={chosen['margin']}, "
        f"w_s1={best_w}, noise_alpha={best_noise_alpha}, Stage2={chosen['stage2_rate']*100:.1f}%, DevAcc={chosen['dev_acc']*100:.2f}%"
    )


if __name__ == "__main__":
    main()
