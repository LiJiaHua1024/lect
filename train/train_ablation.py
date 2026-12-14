"""Architecture trainer with BF16, hash feature dropout, auxiliary Noise/OOD head, Dev calibration, and INT8 export.

Designed to be wrapped with `descend run --name <exp> -- uv run --group bench --group train python -m train.train_ablation ...`
so step-level train/val losses stream live to the desktop monitor.
"""

from __future__ import annotations

import argparse
import itertools
import json
import math
import os
import signal
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from train.features import BYTE_PAD_ID, DEFAULT_NUM_BUCKETS
from train.featurize_cache import ID_TO_KIND
from train.models import ByteCNNNet, HashLinearNet, HybridNet
from train.script_guard import LABEL_TO_ID, NUM_CLASSES, V1_LABELS_ORDERED


class MemCachedSplit:
    """Fast memory-mapped or RAM-backed split supporting CSR hash slicing and dynamic byte padding."""

    def __init__(
        self,
        cache_dir: Path,
        split: str,
        *,
        need_hash: bool,
        need_bytes: bool,
        mmap: bool = False,
        hash_mask: int | None = None,
    ) -> None:
        self.split = split
        self.need_hash = need_hash
        self.need_bytes = need_bytes
        self.hash_mask = hash_mask
        mode = "r" if mmap else None
        self.labels = np.load(cache_dir / f"{split}_labels.npy")
        self.kinds = np.load(cache_dir / f"{split}_kinds.npy")
        self.struct = np.load(cache_dir / f"{split}_struct.npy", mmap_mode=mode)
        self.struct_dim = int(self.struct.shape[1])
        self.n = len(self.labels)

        if need_hash:
            self.hash_ids = np.load(cache_dir / f"{split}_hash_ids.npy", mmap_mode=mode)
            self.hash_offsets = np.load(cache_dir / f"{split}_hash_offsets.npy")
        else:
            self.hash_ids = None
            self.hash_offsets = None

        if need_bytes:
            self.byte_ids = np.load(cache_dir / f"{split}_byte_ids.npy", mmap_mode=mode)
            self.byte_lens = np.load(cache_dir / f"{split}_byte_lens.npy")
        else:
            self.byte_ids = None
            self.byte_lens = None

    def get_batch(
        self,
        idx: np.ndarray,
        device: torch.device,
        *,
        pad_mult: int = 1,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz = len(idx)
        y = torch.from_numpy(self.labels[idx].astype(np.int64)).to(device, non_blocking=True)
        st = torch.from_numpy(np.asarray(self.struct[idx], dtype=np.float32)).to(device, non_blocking=True)

        if self.need_hash:
            assert self.hash_ids is not None and self.hash_offsets is not None
            starts = self.hash_offsets[idx]
            ends = self.hash_offsets[idx + 1]
            lens = ends - starts
            total_h = int(lens.sum())
            local_offsets = np.empty(bsz, dtype=np.int64)
            local_offsets[0] = 0
            if bsz > 1:
                np.cumsum(lens[:-1], out=local_offsets[1:])
            flat_pos = np.repeat(starts - local_offsets, lens) + np.arange(total_h, dtype=np.int64)
            h_ids = torch.from_numpy(np.asarray(self.hash_ids[flat_pos], dtype=np.int64)).to(device, non_blocking=True)
            if self.hash_mask is not None:
                h_ids = h_ids & self.hash_mask
            h_off = torch.from_numpy(local_offsets).to(device, non_blocking=True)
        else:
            h_ids = torch.empty(0, dtype=torch.long, device=device)
            h_off = torch.empty(0, dtype=torch.long, device=device)

        if self.need_bytes:
            assert self.byte_ids is not None and self.byte_lens is not None
            blens = self.byte_lens[idx]
            max_cap = int(self.byte_ids.shape[1])
            raw_max = max(8, int(blens.max()))
            if pad_mult > 1:
                max_l = min(max_cap, max(pad_mult, ((raw_max + pad_mult - 1) // pad_mult) * pad_mult))
            else:
                max_l = min(max_cap, raw_max)
            if device.type == "cuda":
                b_u8 = torch.from_numpy(np.ascontiguousarray(self.byte_ids[idx, :max_l])).to(
                    device, non_blocking=True
                )
                bl_t = torch.from_numpy(blens.astype(np.int32)).to(device, non_blocking=True)
                pos = torch.arange(max_l, device=device, dtype=torch.int32).unsqueeze(0)
                b_ids = torch.where(pos >= bl_t.unsqueeze(1), BYTE_PAD_ID, b_u8.to(torch.long))
            else:
                raw_b = np.asarray(self.byte_ids[idx, :max_l], dtype=np.int64)
                pos_np = np.arange(max_l, dtype=np.uint16)[None, :]
                raw_b[pos_np >= blens[:, None]] = BYTE_PAD_ID
                b_ids = torch.from_numpy(raw_b)
        else:
            b_ids = torch.empty(0, dtype=torch.long, device=device)

        return h_ids, h_off, b_ids, st, y


def _atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _make_epoch_batches(
    n: int,
    batch_size: int,
    *,
    seed: int,
    epoch: int,
    byte_lens: np.ndarray | None,
    bucket_by_length: bool,
) -> list[np.ndarray]:
    """Deterministically build epoch mini-batches (optionally length-bucketed, then batch-shuffled)."""
    ep_rng = np.random.default_rng(seed + epoch * 1_000_003)
    perm = ep_rng.permutation(n)
    if bucket_by_length and byte_lens is not None:
        keys = byte_lens[perm].astype(np.float32) + ep_rng.uniform(0.0, 8.0, size=n).astype(np.float32)
        perm = perm[np.argsort(keys, kind="mergesort")]
        batches = [perm[i : i + batch_size] for i in range(0, n, batch_size)]
        ep_rng.shuffle(batches)
        return batches
    return [perm[i : i + batch_size] for i in range(0, n, batch_size)]


@torch.no_grad()
def evaluate_dev(
    model: nn.Module,
    dev: MemCachedSplit,
    device: torch.device,
    *,
    batch_size: int = 2048,
    use_amp: bool = True,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor | None, torch.Tensor]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_noise: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    total_loss = 0.0
    total_n = 0
    has_aux = hasattr(model, "forward_with_aux")

    sort_bytes = dev.need_bytes and dev.byte_lens is not None
    if sort_bytes:
        assert dev.byte_lens is not None
        order = np.argsort(dev.byte_lens, kind="mergesort")
        pad_mult = 16
    else:
        order = None
        pad_mult = 1

    for start in range(0, dev.n, batch_size):
        if order is not None:
            idx = order[start : min(dev.n, start + batch_size)]
        else:
            idx = np.arange(start, min(dev.n, start + batch_size))
        h_ids, h_off, b_ids, st, y = dev.get_batch(idx, device, pad_mult=pad_mult)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
            if has_aux:
                logits, n_logit = model.forward_with_aux(h_ids, h_off, b_ids, st)  # type: ignore[operator]
            else:
                logits = model(h_ids, h_off, b_ids, st)
                n_logit = None
            loss = F.cross_entropy(logits.float(), y)
        total_loss += float(loss.item()) * len(idx)
        total_n += len(idx)
        all_logits.append(logits.float().cpu())
        if n_logit is not None:
            all_noise.append(n_logit.float().cpu())
        all_y.append(y.cpu())

    logits_t = torch.cat(all_logits, dim=0)
    noise_t = torch.cat(all_noise, dim=0) if all_noise else None
    y_t = torch.cat(all_y, dim=0)
    if order is not None:
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(len(order))
        inv_t = torch.from_numpy(inv_order)
        logits_t = logits_t.index_select(0, inv_t)
        if noise_t is not None:
            noise_t = noise_t.index_select(0, inv_t)
        y_t = y_t.index_select(0, inv_t)
    preds = logits_t.argmax(dim=1)
    correct = (preds == y_t).numpy()
    overall_acc = float(correct.mean())

    y_np = y_t.numpy()
    p_np = preds.numpy()
    f1s: list[float] = []
    for c in range(NUM_CLASSES):
        tp = int(((y_np == c) & (p_np == c)).sum())
        fp = int(((y_np != c) & (p_np == c)).sum())
        fn = int(((y_np == c) & (p_np != c)).sum())
        if tp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn)
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    by_kind: dict[str, float] = {}
    for kid, kname in ID_TO_KIND.items():
        mask = dev.kinds == kid
        if mask.any():
            by_kind[kname] = round(float(correct[mask].mean()), 5)

    metrics = {
        "val_loss": round(total_loss / max(1, total_n), 5),
        "val_acc": round(overall_acc, 5),
        "val_macro_f1": round(macro_f1, 5),
        "by_kind": by_kind,
    }
    return metrics, logits_t, noise_t, y_t


def fit_temperature_and_threshold(
    logits: torch.Tensor,
    y: torch.Tensor,
    kinds: np.ndarray,
    noise_logits: torch.Tensor | None = None,
) -> tuple[float, float, float, float, float]:
    """Fit post-hoc temperature T on dev NLL, clean <=1% FPR threshold, and optional noise_head threshold."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.25, 5.0)
        loss = F.cross_entropy(logits / temp, y)
        loss.backward()
        return loss

    opt.step(_closure)
    temp_val = float(torch.exp(log_t.detach()).clamp(0.25, 5.0).item())

    probs = torch.softmax(logits / temp_val, dim=1)
    max_p, preds = probs.max(dim=1)
    max_p_np = max_p.numpy()
    preds_np = preds.numpy()
    correct_np = (preds == y).numpy()

    ece = 0.0
    bins = np.linspace(0.0, 1.0, 16)
    for b0, b1 in itertools.pairwise(bins):
        m = (max_p_np >= b0) & (max_p_np < b1 if b1 < 1.0 else max_p_np <= b1)
        if m.any():
            ece += float(m.mean()) * abs(float(correct_np[m].mean()) - float(max_p_np[m].mean()))

    zxx_id = LABEL_TO_ID["zxx_Zxxx"]
    und_id = LABEL_TO_ID["und_Zyyy"]
    clean_mask = kinds == 0
    clean_probs = max_p_np[clean_mask]
    clean_noise_pred = (preds_np[clean_mask] == zxx_id) | (preds_np[clean_mask] == und_id)
    base_fpr = float(clean_noise_pred.mean())
    rem_budget = max(0.0, 0.01 - base_fpr)
    if rem_budget > 0.0 and (~clean_noise_pred).any():
        rel_thresh = float(np.quantile(clean_probs[~clean_noise_pred], rem_budget))
    else:
        rel_thresh = 0.0
    rel_thresh = round(float(np.clip(rel_thresh, 0.0, 0.90)), 4)

    noise_thresh = 0.75
    if noise_logits is not None:
        n_probs = torch.sigmoid(noise_logits).numpy()
        # Pick noise_head threshold holding FPR <= 0.5% on clean native dev text
        noise_thresh = round(float(np.clip(np.quantile(n_probs[clean_mask], 0.995), 0.35, 0.98)), 4)

    nll = float(F.cross_entropy(logits / temp_val, y).item())
    return round(temp_val, 4), rel_thresh, noise_thresh, round(ece, 5), round(nll, 5)


def export_hashlinear_int8(model: HashLinearNet, out_path: Path, rel_thresh: float) -> float:
    """Export HashLinearNet to a compact pure-NumPy INT8 .npz artifact (zero PyTorch at inference)."""
    state = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    # Drop training-only padding bucket row if present
    emb_w = state["emb.weight"][: model.num_buckets]
    scales = np.max(np.abs(emb_w), axis=1, keepdims=True) / 127.0
    scales = np.where(scales < 1e-8, 1.0, scales).astype(np.float16)
    emb_q = np.clip(np.round(emb_w / scales.astype(np.float32)), -127, 127).astype(np.int8)

    np.savez(
        out_path,
        emb_q=emb_q,
        emb_scale=scales.squeeze(1),
        in_norm_w=state["in_norm.weight"].astype(np.float32),
        in_norm_b=state["in_norm.bias"].astype(np.float32),
        fc1_w=state["fc1.weight"].astype(np.float32),
        fc1_b=state["fc1.bias"].astype(np.float32),
        fc2_w=state["fc2.weight"].astype(np.float32),
        fc2_b=state["fc2.bias"].astype(np.float32),
        temperature=np.array([float(model.temperature.item())], dtype=np.float32),
        rel_thresh=np.array([rel_thresh], dtype=np.float32),
        struct_dim=np.array([model.struct_dim], dtype=np.int32),
        labels=np.array(V1_LABELS_ORDERED),
    )
    return round(out_path.stat().st_size / (1024 * 1024), 2)


def train_experiment(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")

    cache_dir = args.data_dir / "cache"
    need_hash = args.arch in ("hash_linear", "hybrid")
    need_bytes = args.arch in ("byte_cnn", "hybrid")

    print(
        f"[{args.name}] Loading cache from {cache_dir} (arch={args.arch}, device={device}, mmap={args.mmap})...",
        flush=True,
    )
    hash_mask = (
        args.num_buckets - 1
        if need_hash and args.num_buckets > 0 and (args.num_buckets & (args.num_buckets - 1)) == 0
        else None
    )
    train_ds = MemCachedSplit(
        cache_dir, "train", need_hash=need_hash, need_bytes=need_bytes, mmap=args.mmap, hash_mask=hash_mask
    )
    dev_ds = MemCachedSplit(
        cache_dir, "dev", need_hash=need_hash, need_bytes=need_bytes, mmap=False, hash_mask=hash_mask
    )
    struct_dim = train_ds.struct_dim
    print(f"[{args.name}] Train={train_ds.n:,} | Dev={dev_ds.n:,} | Classes={NUM_CLASSES} | StructDim={struct_dim}", flush=True)

    if args.arch == "hash_linear":
        model: nn.Module = HashLinearNet(
            num_buckets=args.num_buckets,
            embed_dim=args.hash_dim,
            hidden_dim=args.hidden_dim,
            num_classes=NUM_CLASSES,
            struct_dim=struct_dim,
            dropout=args.dropout,
            feat_drop=args.feat_drop,
            use_pad_bucket=True,
        )
    elif args.arch == "byte_cnn":
        model = ByteCNNNet(
            byte_embed_dim=args.byte_embed_dim,
            branch_channels=args.branch_channels,
            cnn_out_dim=args.cnn_out_dim,
            hidden_dim=args.hidden_dim,
            num_classes=NUM_CLASSES,
            struct_dim=struct_dim,
            num_dilated_blocks=args.dilated_blocks,
            has_noise_head=args.noise_head,
            norm_type=args.norm_type,
            dropout=args.dropout,
        )
    elif args.arch == "hybrid":
        model = HybridNet(
            num_buckets=args.num_buckets,
            hash_dim=args.hash_dim,
            byte_embed_dim=32,
            branch_channels=64,
            cnn_out_dim=192,
            hidden_dim=args.hidden_dim,
            num_classes=NUM_CLASSES,
            struct_dim=struct_dim,
            dropout=args.dropout,
            modality_drop=args.modality_drop,
        )
    else:
        raise ValueError(f"Unknown arch: {args.arch}")

    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    dense_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("emb."))
    print(f"[{args.name}] Total params: {total_params:,} (dense={dense_params:,})", flush=True)

    emb_params = [p for n, p in model.named_parameters() if n.startswith("emb.")]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("emb.")]
    param_groups = []
    if emb_params:
        param_groups.append({"params": emb_params, "weight_decay": args.emb_wd, "lr": args.lr * args.emb_lr_mult})
    param_groups.append({"params": other_params, "weight_decay": args.weight_decay, "lr": args.lr})
    try:
        optimizer = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = math.ceil(train_ds.n / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(100, int(total_steps * 0.04))

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_scale)

    zxx_id = LABEL_TO_ID["zxx_Zxxx"]
    und_id = LABEL_TO_ID["und_Zyyy"]
    has_aux = isinstance(model, ByteCNNNet) and model.noise_head is not None
    bucket_by_length = bool(args.bucket_by_length and need_bytes)
    pad_mult = 16 if bucket_by_length else 1

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = out_dir / f"{args.name}_resume.pt"
    best_path = out_dir / f"{args.name}_best.pt"

    best_score = -1e9 if args.select_by == "val_acc" else 1e9
    best_state: dict[str, torch.Tensor] | None = None
    global_step = 0
    start_epoch = 1
    start_batch_idx = 0
    prior_elapsed = 0.0

    if args.resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if int(ckpt["next_batch_idx"]) > 0 and (
            int(ckpt.get("batch_size", args.batch_size)) != args.batch_size
            or bool(ckpt.get("bucket_by_length", bucket_by_length)) != bucket_by_length
        ):
            raise ValueError(
                f"Mid-epoch resume requires matching batch_size ({ckpt.get('batch_size')}) "
                f"and bucket_by_length ({ckpt.get('bucket_by_length')})."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt["global_step"])
        if int(ckpt.get("total_epochs", args.epochs)) == args.epochs:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        else:
            scheduler.last_epoch = global_step
            for pg, base_lr in zip(optimizer.param_groups, scheduler.base_lrs, strict=True):
                pg["lr"] = base_lr * _lr_scale(global_step)
        start_epoch = int(ckpt["next_epoch"])
        start_batch_idx = int(ckpt["next_batch_idx"])
        best_score = float(ckpt["best_score"])
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        if best_path.exists():
            best_state = torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"]
        print(
            f"[{args.name}] RESUMED from {resume_path.name} | "
            f"next_epoch={start_epoch}/{args.epochs} next_batch={start_batch_idx} "
            f"step={global_step}/{total_steps} best_score={best_score:.5f} prior={prior_elapsed:.1f}s",
            flush=True,
        )
    elif args.resume:
        print(f"[{args.name}] --resume set but {resume_path.name} not found; starting fresh.", flush=True)

    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[{args.name}] Signal {signum} received; saving resume checkpoint after current step...", flush=True)

    prev_sigint = signal.signal(signal.SIGINT, _handle_stop)
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)

    t_start = time.perf_counter()
    last_save_t = t_start

    def _save_resume(next_epoch: int, next_batch_idx: int, *, finished: bool = False) -> None:
        nonlocal last_save_t
        elapsed_total = prior_elapsed + (time.perf_counter() - t_start)
        payload_r = {
            "name": args.name,
            "config": model.config_dict(),  # type: ignore[operator]
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "next_epoch": next_epoch,
            "next_batch_idx": next_batch_idx,
            "global_step": global_step,
            "total_epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "bucket_by_length": bucket_by_length,
            "best_score": best_score,
            "elapsed_sec": round(elapsed_total, 2),
            "finished": finished,
        }
        _atomic_torch_save(payload_r, resume_path)
        last_save_t = time.perf_counter()
        print(
            f"[{args.name}] [ckpt] saved {resume_path.name} "
            f"(next_ep={next_epoch} next_batch={next_batch_idx} step={global_step}/{total_steps})",
            flush=True,
        )

    pos_weight_t = torch.tensor(2.0, device=device)

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            batches = _make_epoch_batches(
                train_ds.n,
                args.batch_size,
                seed=args.seed,
                epoch=epoch,
                byte_lens=train_ds.byte_lens,
                bucket_by_length=bucket_by_length,
            )
            t_ep = time.perf_counter()
            running_loss = 0.0
            running_steps = 0
            ep_start_idx = start_batch_idx if epoch == start_epoch else 0

            for b_idx in range(ep_start_idx, len(batches)):
                idx = batches[b_idx]
                h_ids, h_off, b_ids, st, y = train_ds.get_batch(idx, device, pad_mult=pad_mult)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    if has_aux:
                        logits, n_logit = model.forward_with_aux(h_ids, h_off, b_ids, st)  # type: ignore[operator]
                        loss = F.cross_entropy(logits.float(), y, label_smoothing=args.label_smoothing)
                        if n_logit is not None:
                            y_noise = ((y == zxx_id) | (y == und_id)).float()
                            bce = F.binary_cross_entropy_with_logits(
                                n_logit.float(), y_noise, pos_weight=pos_weight_t
                            )
                            loss = loss + args.noise_loss_weight * bce
                    else:
                        logits = model(h_ids, h_off, b_ids, st)
                        loss = F.cross_entropy(logits.float(), y, label_smoothing=args.label_smoothing)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()

                global_step += 1
                running_loss += float(loss.item())
                running_steps += 1

                if global_step % args.log_every == 0 or global_step == 1:
                    avg_l = running_loss / running_steps
                    lr_cur = optimizer.param_groups[-1]["lr"]
                    elapsed_total = prior_elapsed + (time.perf_counter() - t_start)
                    print(
                        f"epoch={epoch}/{args.epochs} step={global_step}/{total_steps} "
                        f"loss={avg_l:.4f} lr={lr_cur:.6f} elapsed={elapsed_total:.1f}s",
                        flush=True,
                    )
                    running_loss = 0.0
                    running_steps = 0

                if stop_requested:
                    _save_resume(epoch, b_idx + 1, finished=False)
                    print(f"[{args.name}] Paused cleanly. Re-run with --resume to continue.", flush=True)
                    return

                if args.save_every_sec > 0 and (time.perf_counter() - last_save_t) >= args.save_every_sec:
                    _save_resume(epoch, b_idx + 1, finished=False)

            eval_bs = min(1024, args.batch_size)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            dev_metrics, _, _, _ = evaluate_dev(model, dev_ds, device, batch_size=eval_bs)
            ep_sec = time.perf_counter() - t_ep
            print(
                f"[epoch {epoch}] val_loss={dev_metrics['val_loss']:.4f} val_acc={dev_metrics['val_acc']*100:.2f}% "
                f"val_f1={dev_metrics['val_macro_f1']*100:.2f}% ep_sec={ep_sec:.1f}s kinds={dev_metrics['by_kind']}",
                flush=True,
            )
            is_better = (
                dev_metrics["val_acc"] > best_score
                if args.select_by == "val_acc"
                else dev_metrics["val_loss"] < best_score
            )
            if is_better:
                best_score = dev_metrics["val_acc"] if args.select_by == "val_acc" else dev_metrics["val_loss"]
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                _atomic_torch_save(
                    {
                        "name": args.name,
                        "epoch": epoch,
                        "best_score": best_score,
                        "dev_metrics": dev_metrics,
                        "state_dict": best_state,
                    },
                    best_path,
                )
            _save_resume(epoch + 1, 0, finished=(epoch >= args.epochs))
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    if best_state is None:
        if best_path.exists():
            best_state = torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"]
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    final_metrics, dev_logits, dev_noise, dev_y = evaluate_dev(model, dev_ds, device, batch_size=min(1024, args.batch_size))
    temp, rel_thresh, noise_thresh, ece, cal_nll = fit_temperature_and_threshold(
        dev_logits, dev_y, dev_ds.kinds, dev_noise
    )
    model.temperature.fill_(temp)  # type: ignore[operator]

    ckpt_path = out_dir / f"{args.name}.pt"
    total_train_sec = round(prior_elapsed + (time.perf_counter() - t_start), 1)
    payload = {
        "name": args.name,
        "config": model.config_dict(),  # type: ignore[operator]
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "labels": list(V1_LABELS_ORDERED),
        "temperature": temp,
        "rel_thresh": rel_thresh,
        "noise_thresh": noise_thresh,
        "dev_metrics": {
            **final_metrics,
            "temperature": temp,
            "rel_thresh_1pct_fpr": rel_thresh,
            "noise_thresh_05pct_fpr": noise_thresh,
            "dev_ece": ece,
            "dev_calibrated_nll": cal_nll,
            "train_sec": total_train_sec,
            "total_params": total_params,
            "dense_params": dense_params,
        },
    }
    _atomic_torch_save(payload, ckpt_path)
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    int8_mb = None
    if isinstance(model, HashLinearNet):
        int8_path = out_dir / f"{args.name}_int8.npz"
        int8_mb = export_hashlinear_int8(model, int8_path, rel_thresh)
        payload["dev_metrics"]["int8_npz_mb"] = int8_mb

    meta_path = out_dir / f"{args.name}_summary.json"
    meta_path.write_text(
        json.dumps({"config": payload["config"], "ckpt_mb": ckpt_mb, **payload["dev_metrics"]}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[{args.name}] FINISHED in {payload['dev_metrics']['train_sec']}s | "
        f"dev_acc={final_metrics['val_acc']*100:.2f}% | dev_f1={final_metrics['val_macro_f1']*100:.2f}% | "
        f"T={temp} | ECE={ece:.4f} | rel_thresh={rel_thresh} | noise_thresh={noise_thresh} | ckpt={ckpt_mb}MB"
        + (f" | int8={int8_mb}MB" if int8_mb is not None else ""),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lect architecture candidate.")
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--arch", type=str, choices=["hash_linear", "byte_cnn", "hybrid"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "scale_v2")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints" / "scale_v2")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--num-buckets", type=int, default=DEFAULT_NUM_BUCKETS)
    parser.add_argument("--hash-dim", type=int, default=64)
    parser.add_argument("--byte-embed-dim", type=int, default=64)
    parser.add_argument("--branch-channels", type=int, default=128)
    parser.add_argument("--cnn-out-dim", type=int, default=320)
    parser.add_argument("--dilated-blocks", type=int, default=2)
    parser.add_argument("--norm-type", choices=["layernorm", "groupnorm"], default="layernorm")
    parser.add_argument("--noise-head", action="store_true", default=True)
    parser.add_argument("--no-noise-head", dest="noise_head", action="store_false")
    parser.add_argument("--noise-loss-weight", type=float, default=0.35)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--feat-drop", type=float, default=0.15)
    parser.add_argument("--emb-wd", type=float, default=2e-3)
    parser.add_argument("--emb-lr-mult", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--select-by", choices=["val_loss", "val_acc"], default="val_loss")
    parser.add_argument("--modality-drop", type=float, default=0.10)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--save-every-sec", type=int, default=300)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--bucket-by-length", action="store_true", default=True)
    parser.add_argument("--no-bucket-by-length", dest="bucket_by_length", action="store_false")
    parser.add_argument("--mmap", action="store_true")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train_experiment(args)


if __name__ == "__main__":
    main()
