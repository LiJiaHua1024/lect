"""Controlled ablation: Frozen-Stage-1 Residual Specialist Fine-Tuning for Stage-2 ByteCNN.

Keeps Stage-1 (`v2b_stage1_hash.pt`) 100% frozen to preserve standalone early-exit accuracy
and calibration, selects the exact training samples that route past Stage-1's early-exit gate
(plus a small 10% replay sample of easy prose to prevent forgetting), and fine-tunes Stage-2
directly on the cascaded ensemble objective:

    L = CE(w1 * sg(z1) + (1 - w1) * z2, y) + solo_weight * CE(z2, y) + noise_weight * BCE(n2, y_noise)

Usage:
    descend run --name lect-v2b-specialist -- uv run --group bench --group train \
        python -m train.finetune_specialist --data-dir train/data/scale_v2b
"""

from __future__ import annotations

import argparse
import json
import math
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from train.models import build_model_from_config
from train.script_guard import LABEL_TO_ID, V1_LABELS_ORDERED
from train.train_ablation import (
    MemCachedSplit,
    evaluate_dev,
    fit_temperature_and_threshold,
)


def _clean_prose_mask_np(st_arr: np.ndarray) -> np.ndarray:
    m = (
        (st_arr[:, 29] < 0.08)
        & (st_arr[:, 27] < 0.22)
        & (st_arr[:, 33] < 0.35)
        & (st_arr[:, 34] < 0.30)
        & (st_arr[:, 35] < 0.30)
    )
    if st_arr.shape[1] >= 48:
        latn_r = st_arr[:, 0] + st_arr[:, 1]
        m = (
            m
            & (st_arr[:, 46] < 0.25)
            & ~((latn_r >= 0.50) & ((st_arr[:, 40] < 0.16) | (st_arr[:, 40] > 0.72)))
        )
    if st_arr.shape[1] >= 50:
        m = m & (st_arr[:, 48] <= 0.25) & (st_arr[:, 49] <= 0.25)
    return m


@torch.no_grad()
def _select_routed_indices(
    s1_model: torch.nn.Module,
    s1_temp: float,
    ds: MemCachedSplit,
    device: torch.device,
    *,
    tau: float,
    margin: float,
    min_len: int,
    replay_frac: float,
    seed: int,
) -> tuple[np.ndarray, int, int]:
    """Run frozen Stage-1 across full train split (~20s on GPU) to find exact routed indices."""
    zxx_id = LABEL_TO_ID["zxx_Zxxx"]
    und_id = LABEL_TO_ID["und_Zyyy"]
    st_arr = ds.struct.astype(np.float32)
    clean_prose = _clean_prose_mask_np(st_arr)
    blens = ds.byte_lens.astype(np.int32)

    routed_mask = np.zeros(ds.n, dtype=bool)
    bsz = 8192
    for start in range(0, ds.n, bsz):
        end = min(ds.n, start + bsz)
        idx = np.arange(start, end, dtype=np.int64)
        h_ids, h_off, b_ids, st, _ = ds.get_batch(idx, device)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = s1_model(h_ids, h_off, b_ids, st).float() / s1_temp
        probs = torch.softmax(logits, dim=1)
        top2_vals, top2_idx = probs.topk(2, dim=1)
        p1 = top2_vals[:, 0].cpu().numpy()
        p2 = top2_vals[:, 1].cpu().numpy()
        pred1 = top2_idx[:, 0].cpu().numpy()

        early = (
            (blens[start:end] >= min_len)
            & (p1 >= tau)
            & ((p1 - p2) >= margin)
            & (pred1 != zxx_id)
            & (pred1 != und_id)
            & clean_prose[start:end]
        )
        routed_mask[start:end] = ~early

    routed_idx = np.flatnonzero(routed_mask)
    easy_idx = np.flatnonzero(~routed_mask)
    rng = np.random.default_rng(seed)
    n_replay = int(len(easy_idx) * replay_frac)
    replay_idx = rng.choice(easy_idx, size=n_replay, replace=False) if n_replay > 0 else np.empty(0, dtype=np.int64)
    selected = np.concatenate([routed_idx, replay_idx])
    return selected, len(routed_idx), len(replay_idx)


@torch.no_grad()
def _eval_ensemble_dev(
    s1_logits_dev: np.ndarray,
    s2_model: torch.nn.Module,
    s2_temp_init: float,
    dev_ds: MemCachedSplit,
    device: torch.device,
    *,
    w1: float,
    tau: float,
    margin: float,
    min_len: int,
) -> dict[str, float]:
    s2_model.eval()
    dev_m, s2_raw_t, _, y_t = evaluate_dev(s2_model, dev_ds, device, batch_size=2048)
    s2_raw = s2_raw_t.numpy() if isinstance(s2_raw_t, torch.Tensor) else np.asarray(s2_raw_t)
    y = y_t.numpy() if isinstance(y_t, torch.Tensor) else np.asarray(y_t)
    s2_scaled = s2_raw / s2_temp_init
    ens = w1 * s1_logits_dev + (1.0 - w1) * s2_scaled

    # Cascade evaluation on Dev using exact early-exit gate
    z1 = s1_logits_dev - s1_logits_dev.max(axis=1, keepdims=True)
    p1_all = np.exp(z1)
    p1_all /= p1_all.sum(axis=1, keepdims=True)
    part = np.argpartition(-p1_all, 2, axis=1)[:, :2]
    rows = np.arange(len(y))
    v0 = p1_all[rows, part[:, 0]]
    v1 = p1_all[rows, part[:, 1]]
    top1_p = np.maximum(v0, v1)
    top2_p = np.minimum(v0, v1)
    pred1 = p1_all.argmax(axis=1)
    zxx_id = LABEL_TO_ID["zxx_Zxxx"]
    und_id = LABEL_TO_ID["und_Zyyy"]
    clean_prose = _clean_prose_mask_np(dev_ds.struct.astype(np.float32))
    early = (
        (dev_ds.byte_lens >= min_len)
        & (top1_p >= tau)
        & ((top1_p - top2_p) >= margin)
        & (pred1 != zxx_id)
        & (pred1 != und_id)
        & clean_prose
    )

    routed = ~early
    ens_loss = float(F.cross_entropy(torch.from_numpy(ens), torch.from_numpy(y)).item())
    routed_loss = float(F.cross_entropy(torch.from_numpy(ens[routed]), torch.from_numpy(y[routed])).item())
    ens_acc = float((ens.argmax(axis=1) == y).mean())
    casc_pred = np.where(early, pred1, ens.argmax(axis=1))
    casc_acc = float((casc_pred == y).mean())
    routed_acc = float((ens[routed].argmax(axis=1) == y[routed]).mean())
    short_mask = dev_ds.kinds == 1
    short_acc = float((casc_pred[short_mask] == y[short_mask]).mean()) if short_mask.any() else 0.0
    return {
        "val_loss": routed_loss,
        "ens_loss": ens_loss,
        "casc_acc": casc_acc,
        "ens_acc": ens_acc,
        "routed_acc": routed_acc,
        "short_acc": short_acc,
        "s2_solo_acc": float(dev_m["val_acc"]),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Frozen-Stage-1 Residual Specialist Fine-Tuning for Stage-2.")
    parser.add_argument("--data-dir", type=Path, default=Path("train/data/scale_v2b"))
    parser.add_argument("--ckpt-dir", type=Path, default=Path("train/checkpoints/scale_v2b"))
    parser.add_argument("--stage1-ckpt", type=str, default="v2b_stage1_hash.pt")
    parser.add_argument("--stage2-ckpt", type=str, default="v2b_stage2_cnn.pt")
    parser.add_argument("--cascade-cfg", type=str, default="cascade_v2b_config.json")
    parser.add_argument("--out-name", type=str, default="v2b_stage2_specialist")
    parser.add_argument("--epochs", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=1536)
    parser.add_argument("--lr", type=float, default=5e-4)
    parser.add_argument("--replay-frac", type=float, default=0.10)
    parser.add_argument("--solo-weight", type=float, default=0.25)
    parser.add_argument("--noise-loss-weight", type=float, default=0.35)
    parser.add_argument("--label-smoothing", type=float, default=0.03)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--seed", type=int, default=20261212)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Load cascade config & checkpoints
    cc = json.loads((args.ckpt_dir / args.cascade_cfg).read_text(encoding="utf-8"))
    tau = float(cc["tau"])
    margin = float(cc["margin"])
    min_len = int(cc["min_len"])
    w1 = float(cc["s1_weight"])

    s1_payload = torch.load(args.ckpt_dir / args.stage1_ckpt, map_location="cpu", weights_only=False)
    s1_model = build_model_from_config(s1_payload["config"])
    s1_model.load_state_dict(s1_payload["state_dict"])
    s1_model.to(device).eval()
    for p in s1_model.parameters():
        p.requires_grad_(False)
    s1_temp = float(s1_payload["temperature"])

    s2_payload = torch.load(args.ckpt_dir / args.stage2_ckpt, map_location="cpu", weights_only=False)
    s2_model = build_model_from_config(s2_payload["config"])
    s2_model.load_state_dict(s2_payload["state_dict"])
    s2_model.to(device)
    s2_temp_init = float(s2_payload["temperature"])

    cache_dir = args.data_dir / "cache"
    print(f"[specialist] Loading train/dev caches from {cache_dir}...", flush=True)
    train_ds = MemCachedSplit(cache_dir, "train", need_hash=True, need_bytes=True, mmap=False)
    dev_ds = MemCachedSplit(cache_dir, "dev", need_hash=True, need_bytes=True, mmap=False)

    # Precompute frozen Stage-1 Dev logits once
    s1_dev_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for start in range(0, dev_ds.n, 4096):
            idx = np.arange(start, min(dev_ds.n, start + 4096), dtype=np.int64)
            h_ids, h_off, b_ids, st, _ = dev_ds.get_batch(idx, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = s1_model(h_ids, h_off, b_ids, st).float() / s1_temp
            s1_dev_chunks.append(lg.cpu().numpy())
    s1_logits_dev = np.concatenate(s1_dev_chunks, axis=0)

    # Baseline Dev metrics BEFORE specialist fine-tuning
    base_m = _eval_ensemble_dev(
        s1_logits_dev, s2_model, s2_temp_init, dev_ds, device, w1=w1, tau=tau, margin=margin, min_len=min_len
    )
    print(
        f"[epoch 0 / baseline] val_loss={base_m['val_loss']:.4f} casc_acc={base_m['casc_acc']*100:.2f}% "
        f"routed_acc={base_m['routed_acc']*100:.2f}% short_acc={base_m['short_acc']*100:.2f}% "
        f"s2_solo={base_m['s2_solo_acc']*100:.2f}%",
        flush=True,
    )

    t_sel = time.perf_counter()
    selected_idx, n_routed, n_replay = _select_routed_indices(
        s1_model, s1_temp, train_ds, device, tau=tau, margin=margin, min_len=min_len, replay_frac=args.replay_frac, seed=args.seed
    )
    print(
        f"[specialist] Selected {len(selected_idx):,} train samples in {time.perf_counter()-t_sel:.1f}s "
        f"(routed={n_routed:,} [{n_routed/train_ds.n*100:.1f}%] + replay={n_replay:,})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(s2_model.parameters(), lr=args.lr, weight_decay=1e-2)
    steps_per_epoch = math.ceil(len(selected_idx) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(50, int(total_steps * 0.08))

    def _lr_lambda(step: int) -> float:
        if step < warmup_steps:
            return float(step + 1) / float(warmup_steps)
        prog = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_lambda)

    zxx_id = LABEL_TO_ID["zxx_Zxxx"]
    und_id = LABEL_TO_ID["und_Zyyy"]
    rng = np.random.default_rng(args.seed)

    best_loss = base_m["val_loss"]
    best_state = {k: v.detach().cpu().clone() for k, v in s2_model.state_dict().items()}

    global_step = 0
    t_start = time.perf_counter()
    for epoch in range(1, args.epochs + 1):
        s2_model.train()
        perm = rng.permutation(selected_idx)
        t_ep = time.perf_counter()
        running_loss = 0.0
        running_steps = 0

        for start in range(0, len(perm), args.batch_size):
            batch_idx = perm[start : start + args.batch_size]
            h_ids, h_off, b_ids, st, y = train_ds.get_batch(batch_idx, device)

            with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                z1 = s1_model(h_ids, h_off, b_ids, st).float() / s1_temp

            optimizer.zero_grad(set_to_none=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits2, noise_logit2 = s2_model.forward_with_aux(h_ids, h_off, b_ids, st)  # type: ignore[operator]
                z2 = logits2.float() / s2_temp_init
                z_ens = w1 * z1 + (1.0 - w1) * z2
                loss_ens = F.cross_entropy(z_ens, y, label_smoothing=args.label_smoothing)
                loss_solo = F.cross_entropy(z2, y, label_smoothing=args.label_smoothing)
                loss = loss_ens + args.solo_weight * loss_solo
                if noise_logit2 is not None:
                    is_noise = ((y == zxx_id) | (y == und_id)).float()
                    loss = loss + args.noise_loss_weight * F.binary_cross_entropy_with_logits(
                        noise_logit2.float(), is_noise
                    )

            loss.backward()
            torch.nn.utils.clip_grad_norm_(s2_model.parameters(), 2.0)
            optimizer.step()
            scheduler.step()

            global_step += 1
            running_loss += float(loss.item())
            running_steps += 1
            if global_step % args.log_every == 0 or global_step == 1:
                avg_l = running_loss / running_steps
                lr_cur = optimizer.param_groups[0]["lr"]
                print(
                    f"epoch={epoch}/{args.epochs} step={global_step}/{total_steps} "
                    f"loss={avg_l:.4f} lr={lr_cur:.6f} elapsed={time.perf_counter()-t_start:.1f}s",
                    flush=True,
                )
                running_loss = 0.0
                running_steps = 0

        m = _eval_ensemble_dev(
            s1_logits_dev, s2_model, s2_temp_init, dev_ds, device, w1=w1, tau=tau, margin=margin, min_len=min_len
        )
        print(
            f"[epoch {epoch}] val_loss={m['val_loss']:.4f} casc_acc={m['casc_acc']*100:.2f}% "
            f"routed_acc={m['routed_acc']*100:.2f}% short_acc={m['short_acc']*100:.2f}% "
            f"s2_solo={m['s2_solo_acc']*100:.2f}% ep_sec={time.perf_counter()-t_ep:.1f}s",
            flush=True,
        )
        if m["val_loss"] < best_loss:
            best_loss = m["val_loss"]
            best_state = {k: v.detach().cpu().clone() for k, v in s2_model.state_dict().items()}

    s2_model.load_state_dict(best_state)
    final_m, dev_logits, dev_noise, dev_y = evaluate_dev(s2_model, dev_ds, device, batch_size=2048)
    temp, rel_thresh, noise_thresh, ece, cal_nll = fit_temperature_and_threshold(
        dev_logits, dev_y, dev_ds.kinds, dev_noise
    )
    out_pt = args.ckpt_dir / f"{args.out_name}.pt"
    torch.save(
        {
            "name": args.out_name,
            "config": s2_model.config_dict(),  # type: ignore[operator]
            "labels": list(V1_LABELS_ORDERED),
            "temperature": temp,
            "rel_thresh": rel_thresh,
            "noise_thresh": noise_thresh,
            "state_dict": {k: v.cpu() for k, v in s2_model.state_dict().items()},
            "dev_metrics": final_m,
            "ece": ece,
            "cal_nll": cal_nll,
        },
        out_pt,
    )
    print(
        f"[{args.out_name}] FINISHED in {time.perf_counter()-t_start:.1f}s | "
        f"best_routed_loss={best_loss:.4f} (base={base_m['val_loss']:.4f}) | "
        f"T={temp:.4f} ECE={ece:.4f} -> saved {out_pt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
