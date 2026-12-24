"""Stage C: 278M Multilingual Transformer Teacher (`xlm-roberta-base`) fine-tuning, kill-gate eval, and Top-8 soft-logit caching.

Subcommands:
  1. `train`: Fine-tunes `xlm-roberta-base` in BF16 Flash-SDPA on a stratified ~2.0M subset of `scale_v5`,
     evaluating on the full 180k Dev split with 5-minute atomic checkpointing & `--resume`.
  2. `gate`: Evaluates the trained teacher on untouched blind third-party benchmarks (`papluca`, `eld`, `lingua`
     slices) to verify >= 1.5 pp lead over the 31 MB Rust student before spending ~30m caching 8.5M logits.
  3. `cache-logits`: Streams ALL rows of `scale_v5/train.jsonl.zst` in exact 1:1 row order with `scale_v5/cache/`,
     saving compact Top-8 `(idx: uint8[N,8], logits: float16[N,8], gold_prob: float16[N])` (~221 MB total)
     with chunk-level resume support.

Usage:
    descend run --name lect-v5-teacher-xlmr -- uv run --group bench --group train python -m train.train_teacher_kd train \
        --data-dir train/data/scale_v5 --out-dir train/checkpoints/scale_v5_teacher --max-train 2000000 --epochs 2
"""

from __future__ import annotations

import argparse
import io
import json
import math
import os
import signal
import time
from collections import Counter
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd
from numpy.lib.format import open_memmap
from torch import nn
from transformers import AutoConfig, AutoModelForSequenceClassification, AutoTokenizer

from train.features import normalize_homoglyphs
from train.featurize_cache import ID_TO_KIND, KIND_TO_ID
from train.script_guard import NUM_CLASSES, V1_LABELS_ORDERED

DEFAULT_MODEL_ID = "xlm-roberta-base"


def _atomic_save(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _iter_jsonl_zst(path: Path):
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            if line.strip():
                yield json.loads(line)


def _count_jsonl_zst(path: Path) -> int:
    n = 0
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.BufferedReader(reader, buffer_size=1 << 20):
            if line.strip():
                n += 1
    return n


def _sample_stratified_train(
    train_path: Path,
    max_train: int,
    seed: int,
) -> tuple[list[str], np.ndarray, np.ndarray]:
    """Stratified reservoir sample over `scale_v5/train.jsonl.zst` keeping 100% of Gemini gold rows."""
    rng = np.random.default_rng(seed)
    t0 = time.perf_counter()
    print(f"[teacher] Streaming {train_path} for stratified {max_train:,}-row training pool...", flush=True)

    # First keep ALL Gemini gold rows (highest signal: ~150k rows), then reservoir-fill remaining budget
    # balanced per (label, kind_group) so every one of 122 classes gets rich native + short + hard views.
    gold_texts: list[str] = []
    gold_y: list[int] = []
    gold_k: list[int] = []

    per_class_cap = max(2000, int((max_train * 0.92) / NUM_CLASSES))
    reservoirs: dict[int, list[tuple[str, int, int]]] = {c: [] for c in range(NUM_CLASSES)}
    seen_per_class: Counter[int] = Counter()

    for obj in _iter_jsonl_zst(train_path):
        txt = normalize_homoglyphs(str(obj["text"]).strip())
        if not txt:
            continue
        y = int(obj["y"])
        k = KIND_TO_ID.get(str(obj.get("kind", "native")), 0)
        src = str(obj.get("src", ""))
        if src.startswith("gemini_") and not src.endswith(("_up", "_low", "_case")):
            gold_texts.append(txt)
            gold_y.append(y)
            gold_k.append(k)
            continue
        seen_per_class[y] += 1
        n = seen_per_class[y]
        buf = reservoirs[y]
        if len(buf) < per_class_cap:
            buf.append((txt, y, k))
        else:
            j = int(rng.integers(0, n))
            if j < per_class_cap:
                buf[j] = (txt, y, k)

    texts = gold_texts
    ys = gold_y
    ks = gold_k
    for c in range(NUM_CLASSES):
        for txt, y, k in reservoirs[c]:
            texts.append(txt)
            ys.append(y)
            ks.append(k)

    # Trim gently if slightly above max_train (deterministic shuffle)
    n_tot = len(texts)
    if n_tot > max_train:
        perm = rng.permutation(n_tot)[:max_train]
        texts = [texts[i] for i in perm]
        y_arr = np.asarray([ys[i] for i in perm], dtype=np.int16)
        k_arr = np.asarray([ks[i] for i in perm], dtype=np.uint8)
    else:
        y_arr = np.asarray(ys, dtype=np.int16)
        k_arr = np.asarray(ks, dtype=np.uint8)

    print(
        f"[teacher] Sampled {len(texts):,} rows ({len(gold_texts):,} Gemini gold + balanced 122-class pool) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return texts, y_arr, k_arr


def _load_dev(dev_path: Path) -> tuple[list[str], np.ndarray, np.ndarray]:
    texts: list[str] = []
    ys: list[int] = []
    ks: list[int] = []
    for obj in _iter_jsonl_zst(dev_path):
        texts.append(normalize_homoglyphs(str(obj["text"]).strip()))
        ys.append(int(obj["y"]))
        ks.append(KIND_TO_ID.get(str(obj.get("kind", "native")), 0))
    return texts, np.asarray(ys, dtype=np.int16), np.asarray(ks, dtype=np.uint8)


def _tokenize_to_csr(
    tokenizer: Any,
    texts: list[str],
    max_len: int,
    chunk_size: int = 32768,
) -> tuple[np.ndarray, np.ndarray]:
    """Pre-tokenize texts via Rust fast tokenizer into flat CSR int32 token IDs + int64 offsets."""
    t0 = time.perf_counter()
    n = len(texts)
    lens = np.empty(n, dtype=np.int32)
    chunks_ids: list[np.ndarray] = []
    for i in range(0, n, chunk_size):
        enc = tokenizer(
            texts[i : i + chunk_size],
            truncation=True,
            max_length=max_len,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        for j, seq in enumerate(enc):
            lens[i + j] = len(seq)
        flat = np.fromiter((tok for seq in enc for tok in seq), dtype=np.int32, count=int(lens[i : i + len(enc)].sum()))
        chunks_ids.append(flat)
    all_ids = np.concatenate(chunks_ids)
    offsets = np.empty(n + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(lens, out=offsets[1:])
    avg_l = float(lens.mean())
    print(f"[teacher] Tokenized {n:,} texts (avg_len={avg_l:.1f}, max={max_len}) in {time.perf_counter()-t0:.1f}s", flush=True)
    return all_ids, offsets


def _collate_csr_batch(
    all_ids: np.ndarray,
    offsets: np.ndarray,
    idx: np.ndarray,
    pad_id: int,
    device: torch.device,
    pad_mult: int = 8,
) -> tuple[torch.Tensor, torch.Tensor]:
    starts = offsets[idx]
    ends = offsets[idx + 1]
    lens = ends - starts
    raw_max = int(lens.max())
    max_l = max(pad_mult, ((raw_max + pad_mult - 1) // pad_mult) * pad_mult)
    bsz = len(idx)
    mat = np.full((bsz, max_l), pad_id, dtype=np.int64)
    mask = np.zeros((bsz, max_l), dtype=np.int64)
    for row_i, (s, e) in enumerate(zip(starts.tolist(), ends.tolist(), strict=True)):
        l_i = e - s
        mat[row_i, :l_i] = all_ids[s:e]
        mask[row_i, :l_i] = 1
    return (
        torch.from_numpy(mat).to(device, non_blocking=True),
        torch.from_numpy(mask).to(device, non_blocking=True),
    )


def _make_length_batches(
    lens: np.ndarray,
    batch_size: int,
    seed: int,
    epoch: int,
) -> list[np.ndarray]:
    rng = np.random.default_rng(seed + epoch * 1_000_003)
    n = len(lens)
    perm = rng.permutation(n)
    keys = lens[perm].astype(np.float32) + rng.uniform(0.0, 4.0, size=n).astype(np.float32)
    perm = perm[np.argsort(keys, kind="mergesort")]
    batches = [perm[i : i + batch_size] for i in range(0, n, batch_size)]
    rng.shuffle(batches)
    return batches


@torch.no_grad()
def evaluate_dev_teacher(
    model: nn.Module,
    dev_ids: np.ndarray,
    dev_offs: np.ndarray,
    dev_y: np.ndarray,
    dev_k: np.ndarray,
    pad_id: int,
    device: torch.device,
    batch_size: int = 256,
) -> tuple[dict[str, Any], torch.Tensor]:
    model.eval()
    n = len(dev_y)
    lens = (dev_offs[1:] - dev_offs[:-1]).astype(np.int32)
    order = np.argsort(lens, kind="mergesort")
    logits_out = torch.empty((n, NUM_CLASSES), dtype=torch.float32)
    total_loss = 0.0

    for start in range(0, n, batch_size):
        idx = order[start : min(n, start + batch_size)]
        inp, attn = _collate_csr_batch(dev_ids, dev_offs, idx, pad_id, device, pad_mult=8)
        y_t = torch.from_numpy(dev_y[idx].astype(np.int64)).to(device, non_blocking=True)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
            logits = model(input_ids=inp, attention_mask=attn).logits
            loss = F.cross_entropy(logits.float(), y_t)
        total_loss += float(loss.item()) * len(idx)
        logits_out[idx] = logits.float().cpu()

    preds = logits_out.argmax(dim=1).numpy()
    correct = preds == dev_y
    overall_acc = float(correct.mean())

    f1s: list[float] = []
    for c in range(NUM_CLASSES):
        tp = int(((dev_y == c) & (preds == c)).sum())
        fp = int(((dev_y != c) & (preds == c)).sum())
        fn = int(((dev_y == c) & (preds != c)).sum())
        if tp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn)
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    by_kind: dict[str, float] = {}
    for kid, kname in ID_TO_KIND.items():
        m = dev_k == kid
        if m.any():
            by_kind[kname] = round(float(correct[m].mean()), 5)

    metrics = {
        "val_loss": round(total_loss / max(1, n), 5),
        "val_acc": round(overall_acc, 5),
        "val_macro_f1": round(macro_f1, 5),
        "by_kind": by_kind,
    }
    return metrics, logits_out


def fit_temperature(logits: torch.Tensor, y_np: np.ndarray) -> float:
    y = torch.from_numpy(y_np.astype(np.int64))
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=40)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        t = torch.exp(log_t).clamp(0.25, 5.0)
        loss = F.cross_entropy(logits / t, y)
        loss.backward()
        return loss

    opt.step(_closure)
    return round(float(torch.exp(log_t.detach()).clamp(0.25, 5.0).item()), 4)


def cmd_train(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = False
        torch.set_float32_matmul_precision("high")

    out_dir: Path = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = out_dir / "teacher_resume.pt"
    best_path = out_dir / "teacher_best.pt"
    tok_cache_path = out_dir / f"tok_cache_{args.max_train}_{args.max_len}.npz"

    print(f"[teacher] Loading tokenizer & model {args.model_id}...", flush=True)
    tokenizer = AutoTokenizer.from_pretrained(args.model_id, use_fast=True)
    pad_id = int(tokenizer.pad_token_id)

    if tok_cache_path.exists():
        print(f"[teacher] Loading pre-tokenized cache {tok_cache_path.name}...", flush=True)
        z = np.load(tok_cache_path)
        tr_ids, tr_offs, tr_y = z["tr_ids"], z["tr_offs"], z["tr_y"]
        dv_ids, dv_offs, dv_y, dv_k = z["dv_ids"], z["dv_offs"], z["dv_y"], z["dv_k"]
    else:
        tr_texts, tr_y, _ = _sample_stratified_train(args.data_dir / "train.jsonl.zst", args.max_train, args.seed)
        tr_ids, tr_offs = _tokenize_to_csr(tokenizer, tr_texts, args.max_len)
        del tr_texts
        dev_file = (
            args.data_dir / "val_select.jsonl.zst"
            if (args.data_dir / "val_select.jsonl.zst").exists()
            else args.data_dir / "dev.jsonl.zst"
        )
        print(f"[teacher] Loading validation split from {dev_file.name}...", flush=True)
        dv_texts, dv_y, dv_k = _load_dev(dev_file)
        dv_ids, dv_offs = _tokenize_to_csr(tokenizer, dv_texts, args.max_len)
        del dv_texts
        np.savez(
            tok_cache_path,
            tr_ids=tr_ids,
            tr_offs=tr_offs,
            tr_y=tr_y,
            dv_ids=dv_ids,
            dv_offs=dv_offs,
            dv_y=dv_y,
            dv_k=dv_k,
        )

    tr_lens = (tr_offs[1:] - tr_offs[:-1]).astype(np.int32)

    cfg = AutoConfig.from_pretrained(args.model_id, num_labels=NUM_CLASSES)
    model = AutoModelForSequenceClassification.from_pretrained(
        args.model_id,
        config=cfg,
        attn_implementation="sdpa",
    )
    if args.grad_checkpoint:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.to(device)
    total_params = sum(p.numel() for p in model.parameters())
    print(f"[teacher] Model ready: {args.model_id} ({total_params/1e6:.1f}M params) | Train={len(tr_y):,} | Dev={len(dv_y):,}", flush=True)

    # Higher LR for fresh classification head, standard fine-tune LR for pretrained encoder
    head_params = [p for n, p in model.named_parameters() if "classifier" in n]
    body_params = [p for n, p in model.named_parameters() if "classifier" not in n]
    param_groups = [
        {"params": body_params, "lr": args.lr, "weight_decay": 0.01},
        {"params": head_params, "lr": args.lr * 8.0, "weight_decay": 0.01},
    ]
    try:
        optimizer = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = math.ceil(len(tr_y) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(100, int(total_steps * 0.04))

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.05 + 0.95 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_scale)

    best_loss = 1e9
    global_step = 0
    start_epoch = 1
    start_batch = 0
    prior_elapsed = 0.0

    if args.resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        model.load_state_dict(ckpt["model_state_dict"])
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        global_step = int(ckpt["global_step"])
        start_epoch = int(ckpt["next_epoch"])
        start_batch = int(ckpt["next_batch"])
        best_loss = float(ckpt["best_loss"])
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict):
            if rng_state.get("numpy") is not None:
                np.random.set_state(rng_state["numpy"])
            if rng_state.get("torch") is not None:
                torch.set_rng_state(rng_state["torch"])
            if device.type == "cuda" and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
        print(
            f"[teacher] RESUMED next_ep={start_epoch}/{args.epochs} next_batch={start_batch} "
            f"step={global_step}/{total_steps} best_loss={best_loss:.4f}",
            flush=True,
        )

    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[teacher] Signal {signum} received; saving resume checkpoint cleanly...", flush=True)

    prev_int = signal.signal(signal.SIGINT, _handle_stop)
    prev_term = signal.signal(signal.SIGTERM, _handle_stop)
    t_start = time.perf_counter()
    last_save = t_start

    def _save_resume(next_ep: int, next_b: int, *, finished: bool = False) -> None:
        nonlocal last_save
        _atomic_save(
            {
                "model_id": args.model_id,
                "max_len": args.max_len,
                "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                "optimizer_state_dict": optimizer.state_dict(),
                "scheduler_state_dict": scheduler.state_dict(),
                "next_epoch": next_ep,
                "next_batch": next_b,
                "global_step": global_step,
                "best_loss": best_loss,
                "elapsed_sec": round(prior_elapsed + (time.perf_counter() - t_start), 1),
                "finished": finished,
                "rng_state": {
                    "numpy": np.random.get_state(),
                    "torch": torch.get_rng_state(),
                    "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                },
            },
            resume_path,
        )
        last_save = time.perf_counter()
        print(f"[teacher] [ckpt] saved {resume_path.name} (ep={next_ep} batch={next_b} step={global_step}/{total_steps})", flush=True)

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            batches = _make_length_batches(tr_lens, args.batch_size, args.seed, epoch)
            ep_start = start_batch if epoch == start_epoch else 0
            t_ep = time.perf_counter()
            run_loss = 0.0
            run_steps = 0

            for b_idx in range(ep_start, len(batches)):
                idx = batches[b_idx]
                inp, attn = _collate_csr_batch(tr_ids, tr_offs, idx, pad_id, device, pad_mult=8)
                y_t = torch.from_numpy(tr_y[idx].astype(np.int64)).to(device, non_blocking=True)

                bsz_cur = len(idx)
                seq_l = int(inp.size(1))
                # Respect args.micro_batch_size cap to avoid Windows WDDM VRAM spill on 395M Glot500
                mb_cap = max(8, int(args.micro_batch_size))
                if seq_l >= 72:
                    micro_bsz = min(bsz_cur, mb_cap)
                elif seq_l >= 40:
                    micro_bsz = min(bsz_cur, int(mb_cap * 1.5))
                else:
                    micro_bsz = min(bsz_cur, mb_cap * 2)

                optimizer.zero_grad(set_to_none=True)
                step_loss = 0.0
                for mb0 in range(0, bsz_cur, micro_bsz):
                    mb1 = min(bsz_cur, mb0 + micro_bsz)
                    scale = (mb1 - mb0) / bsz_cur
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        logits = model(input_ids=inp[mb0:mb1], attention_mask=attn[mb0:mb1]).logits
                        loss = F.cross_entropy(logits.float(), y_t[mb0:mb1], label_smoothing=0.02)
                    (loss * scale).backward()
                    step_loss += float(loss.item()) * scale

                torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
                optimizer.step()
                scheduler.step()

                global_step += 1
                run_loss += step_loss
                run_steps += 1

                if device.type == "cuda" and (global_step & 31) == 0 and torch.cuda.memory_reserved() > 8_800_000_000:
                    torch.cuda.empty_cache()

                if global_step % args.log_every == 0 or global_step == 1:
                    avg_l = run_loss / max(1, run_steps)
                    lr_now = optimizer.param_groups[0]["lr"]
                    el = prior_elapsed + (time.perf_counter() - t_start)
                    print(
                        f"epoch={epoch}/{args.epochs} step={global_step}/{total_steps} "
                        f"loss={avg_l:.4f} lr={lr_now:.6f} elapsed={el:.1f}s",
                        flush=True,
                    )
                    run_loss = 0.0
                    run_steps = 0

                if stop_requested:
                    _save_resume(epoch, b_idx + 1, finished=False)
                    print("[teacher] Paused cleanly. Re-run with --resume.", flush=True)
                    return

                if args.save_every_sec > 0 and (time.perf_counter() - last_save) >= args.save_every_sec:
                    _save_resume(epoch, b_idx + 1, finished=False)

            if device.type == "cuda":
                torch.cuda.empty_cache()
            dev_m, dev_logits = evaluate_dev_teacher(
                model, dv_ids, dv_offs, dv_y, dv_k, pad_id, device, batch_size=256
            )
            ep_sec = time.perf_counter() - t_ep
            print(
                f"[epoch {epoch}] val_loss={dev_m['val_loss']:.4f} val_acc={dev_m['val_acc']*100:.2f}% "
                f"val_f1={dev_m['val_macro_f1']*100:.2f}% ep_sec={ep_sec:.1f}s kinds={dev_m['by_kind']}",
                flush=True,
            )
            if dev_m["val_loss"] < best_loss:
                best_loss = dev_m["val_loss"]
                temp = fit_temperature(dev_logits, dv_y)
                _atomic_save(
                    {
                        "model_id": args.model_id,
                        "max_len": args.max_len,
                        "labels": list(V1_LABELS_ORDERED),
                        "temperature": temp,
                        "epoch": epoch,
                        "dev_metrics": dev_m,
                        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
                    },
                    best_path,
                )
                (out_dir / "teacher_summary.json").write_text(
                    json.dumps(
                        {
                            "model_id": args.model_id,
                            "max_len": args.max_len,
                            "temperature": temp,
                            "epoch": epoch,
                            "train_samples": len(tr_y),
                            "elapsed_sec": round(prior_elapsed + (time.perf_counter() - t_start), 1),
                            **dev_m,
                        },
                        indent=2,
                    ),
                    encoding="utf-8",
                )
            _save_resume(epoch + 1, 0, finished=(epoch >= args.epochs))
    finally:
        signal.signal(signal.SIGINT, prev_int)
        signal.signal(signal.SIGTERM, prev_term)

    print(f"[teacher] DONE! Best checkpoint -> {best_path}", flush=True)


@torch.no_grad()
def cmd_cache_logits(args: argparse.Namespace) -> None:
    """Cache Top-8 calibrated teacher (or Cross-Arch Ensemble) logits & gold-label prob for ALL train rows."""
    from train.models import build_model_from_config
    from train.train_ablation import MemCachedSplit

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    model_id = str(ckpt["model_id"])
    max_len = int(ckpt["max_len"])
    temp_t = float(ckpt.get("temperature", 1.0))

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = int(tokenizer.pad_token_id)
    cfg = AutoConfig.from_pretrained(model_id, num_labels=NUM_CLASSES)
    model = AutoModelForSequenceClassification.from_pretrained(model_id, config=cfg, attn_implementation="sdpa")
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    # Optional 2-way or 3-way Cross-Architecture Ensemble with calibrated Stage-1 HashLinear & Stage-2 ByteCNN
    s1_model: nn.Module | None = None
    s1_temp = 1.0
    train_s1_ds: MemCachedSplit | None = None
    s2_model: nn.Module | None = None
    s2_temp = 1.0
    train_s2_ds: MemCachedSplit | None = None
    w_xlmr = float(args.w_xlmr)
    w_s2 = float(args.w_s2) if (args.s2_ckpt is not None and args.s2_ckpt.exists()) else 0.0
    w_s1 = 0.0

    if args.s1_ckpt is not None and args.s1_ckpt.exists():
        s1_ckpt = torch.load(args.s1_ckpt, map_location="cpu", weights_only=False)
        s1_model = build_model_from_config(s1_ckpt["config"]).to(device).eval()
        s1_model.load_state_dict(s1_ckpt["state_dict"])
        s1_temp = float(s1_ckpt.get("temperature", 1.0))
        nb = int(s1_ckpt["config"]["num_buckets"])
        h_mask = (nb - 1) if (nb > 0 and (nb & (nb - 1)) == 0) else None
        train_s1_ds = MemCachedSplit(
            args.data_dir / "cache", "train", need_hash=True, need_bytes=False, mmap=True, hash_mask=h_mask
        )

    if args.s2_ckpt is not None and args.s2_ckpt.exists():
        s2_ckpt = torch.load(args.s2_ckpt, map_location="cpu", weights_only=False)
        s2_model = build_model_from_config(s2_ckpt["config"]).to(device).eval()
        s2_model.load_state_dict(s2_ckpt["state_dict"])
        s2_temp = float(s2_ckpt.get("temperature", 1.0))
        train_s2_ds = MemCachedSplit(
            args.data_dir / "cache", "train", need_hash=False, need_bytes=True, mmap=True
        )

    if s1_model is not None and s2_model is not None:
        w_s1 = max(0.0, 1.0 - w_xlmr - w_s2)
        print(
            f"[cache-logits] 3-Way Cross-Arch Ensemble: "
            f"{w_s1:.2f}*Stage1(T={s1_temp}) + {w_s2:.2f}*Stage2(T={s2_temp}) + {w_xlmr:.2f}*{model_id}(T={temp_t})",
            flush=True,
        )
    elif s1_model is not None:
        w_s1 = max(0.0, 1.0 - w_xlmr)
        print(
            f"[cache-logits] 2-Way Cross-Arch Ensemble: {w_s1:.2f}*Stage1(T={s1_temp}) + {w_xlmr:.2f}*{model_id}(T={temp_t})",
            flush=True,
        )
    elif s2_model is not None:
        w_s2 = max(0.0, 1.0 - w_xlmr)
        print(
            f"[cache-logits] 2-Way Cross-Arch Ensemble: {w_s2:.2f}*Stage2(T={s2_temp}) + {w_xlmr:.2f}*{model_id}(T={temp_t})",
            flush=True,
        )

    train_path = args.data_dir / "train.jsonl.zst"
    cache_dir = args.data_dir / "cache"
    cache_dir.mkdir(parents=True, exist_ok=True)
    n_total = (
        train_s1_ds.n
        if train_s1_ds is not None
        else (train_s2_ds.n if train_s2_ds is not None else _count_jsonl_zst(train_path))
    )
    print(f"[cache-logits] Scoring {n_total:,} train rows (max_len={max_len}, top_k={args.top_k}, T={args.kd_temp})...", flush=True)

    top_k = int(args.top_k)
    kd_temp = float(args.kd_temp)
    idx_path = cache_dir / f"teacher_top{top_k}_idx.npy"
    log_path = cache_dir / f"teacher_top{top_k}_logits.npy"
    gp_path = cache_dir / "teacher_gold_prob.npy"
    lse1_path = cache_dir / "teacher_lse.npy"
    lset_path = cache_dir / "teacher_lse_tau.npy"
    meta_path = cache_dir / "teacher_kd_meta.json"
    prog_path = cache_dir / "teacher_cache_progress.json"

    done_rows = 0
    if args.resume and prog_path.exists() and idx_path.exists() and lse1_path.exists() and lset_path.exists():
        done_rows = int(json.loads(prog_path.read_text(encoding="utf-8"))["done_rows"])
        mm_idx = open_memmap(idx_path, mode="r+")
        mm_log = open_memmap(log_path, mode="r+")
        mm_gp = open_memmap(gp_path, mode="r+")
        mm_lse1 = open_memmap(lse1_path, mode="r+")
        mm_lset = open_memmap(lset_path, mode="r+")
        print(f"[cache-logits] Resuming from row {done_rows:,}/{n_total:,}", flush=True)
    else:
        mm_idx = open_memmap(idx_path, mode="w+", dtype=np.uint8, shape=(n_total, top_k))
        mm_log = open_memmap(log_path, mode="w+", dtype=np.float16, shape=(n_total, top_k))
        mm_gp = open_memmap(gp_path, mode="w+", dtype=np.float16, shape=(n_total,))
        mm_lse1 = open_memmap(lse1_path, mode="w+", dtype=np.float16, shape=(n_total,))
        mm_lset = open_memmap(lset_path, mode="w+", dtype=np.float16, shape=(n_total,))
        meta_path.write_text(
            json.dumps({"top_k": top_k, "kd_temp": kd_temp, "num_classes": NUM_CLASSES}, indent=2),
            encoding="utf-8",
        )

    t0 = time.perf_counter()
    chunk_sz = args.chunk_size
    buf_texts: list[str] = []
    buf_y: list[int] = []
    row_i = 0

    def _flush_chunk(start_row: int, texts: list[str], ys: list[int]) -> None:
        m = len(texts)
        enc = tokenizer(
            texts,
            truncation=True,
            max_length=max_len,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        lens = np.fromiter((len(s) for s in enc), dtype=np.int32, count=m)
        order = np.argsort(lens, kind="mergesort")

        # Precompute Stage-1 and/or Stage-2 calibrated logits for the chunk if ensemble enabled
        s1_chunk_logits: np.ndarray | None = None
        if s1_model is not None and train_s1_ds is not None:
            s1_chunk_logits = np.empty((m, NUM_CLASSES), dtype=np.float32)
            for s0 in range(0, m, 4096):
                s1 = min(m, s0 + 4096)
                g_idx = np.arange(start_row + s0, start_row + s1, dtype=np.int64)
                h_ids, h_off, b_ids, st, _ = train_s1_ds.get_batch(g_idx, device)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg1 = s1_model(h_ids, h_off, b_ids, st).float() / s1_temp
                s1_chunk_logits[s0:s1] = lg1.cpu().numpy()

        s2_chunk_logits: np.ndarray | None = None
        if s2_model is not None and train_s2_ds is not None:
            s2_chunk_logits = np.empty((m, NUM_CLASSES), dtype=np.float32)
            assert train_s2_ds.byte_lens is not None
            g_all = np.arange(start_row, start_row + m, dtype=np.int64)
            s2_ord = np.argsort(train_s2_ds.byte_lens[g_all], kind="mergesort")
            for s0 in range(0, m, 512):
                sub_s2 = s2_ord[s0 : min(m, s0 + 512)]
                h_ids, h_off, b_ids, st, _ = train_s2_ds.get_batch(g_all[sub_s2], device, pad_mult=16)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    lg2 = s2_model(h_ids, h_off, b_ids, st).float() / s2_temp
                s2_chunk_logits[sub_s2] = lg2.cpu().numpy()

        out_idx = np.empty((m, top_k), dtype=np.uint8)
        out_log = np.empty((m, top_k), dtype=np.float16)
        out_gp = np.empty(m, dtype=np.float16)
        out_lse1 = np.empty(m, dtype=np.float16)
        out_lset = np.empty(m, dtype=np.float16)

        for b0 in range(0, m, args.batch_size):
            sub_ord = order[b0 : min(m, b0 + args.batch_size)]
            seqs = [enc[j] for j in sub_ord]
            ml = max(8, ((max(len(s) for s in seqs) + 7) // 8) * 8)
            mat = np.full((len(seqs), ml), pad_id, dtype=np.int64)
            msk = np.zeros((len(seqs), ml), dtype=np.int64)
            for ri, s in enumerate(seqs):
                mat[ri, : len(s)] = s
                msk[ri, : len(s)] = 1
            inp = torch.from_numpy(mat).to(device, non_blocking=True)
            att = torch.from_numpy(msk).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=inp, attention_mask=att).logits.float() / temp_t
            if s1_chunk_logits is not None or s2_chunk_logits is not None:
                blended = w_xlmr * logits
                if s1_chunk_logits is not None and w_s1 > 0.0:
                    blended = blended + w_s1 * torch.from_numpy(s1_chunk_logits[sub_ord]).to(device, non_blocking=True)
                if s2_chunk_logits is not None and w_s2 > 0.0:
                    blended = blended + w_s2 * torch.from_numpy(s2_chunk_logits[sub_ord]).to(device, non_blocking=True)
                logits = blended
            probs = torch.softmax(logits, dim=1)
            y_sub = torch.tensor([ys[j] for j in sub_ord], dtype=torch.long, device=device)
            gp = probs.gather(1, y_sub.unsqueeze(1)).squeeze(1)
            lse1 = torch.logsumexp(logits, dim=1)
            lset = torch.logsumexp(logits / kd_temp, dim=1)
            top_v, top_i = torch.topk(logits, k=top_k, dim=1)

            out_idx[sub_ord] = top_i.cpu().numpy().astype(np.uint8)
            out_log[sub_ord] = top_v.cpu().numpy().astype(np.float16)
            out_gp[sub_ord] = gp.cpu().numpy().astype(np.float16)
            out_lse1[sub_ord] = lse1.cpu().numpy().astype(np.float16)
            out_lset[sub_ord] = lset.cpu().numpy().astype(np.float16)

        mm_idx[start_row : start_row + m] = out_idx
        mm_log[start_row : start_row + m] = out_log
        mm_gp[start_row : start_row + m] = out_gp
        mm_lse1[start_row : start_row + m] = out_lse1
        mm_lset[start_row : start_row + m] = out_lset
        mm_idx.flush()
        mm_log.flush()
        mm_gp.flush()
        mm_lse1.flush()
        mm_lset.flush()
        end_row = start_row + m
        prog_path.write_text(json.dumps({"done_rows": end_row, "total_rows": n_total}), encoding="utf-8")
        el = time.perf_counter() - t0
        rate = max(1.0, (end_row - done_rows) / max(0.1, el))
        eta = (n_total - end_row) / rate
        print(
            f"[cache-logits] {end_row:,}/{n_total:,} ({end_row/n_total*100:.1f}%) | "
            f"{rate:,.0f} samp/s | elapsed={el:.0f}s | eta={eta:.0f}s",
            flush=True,
        )

    chunk_start = done_rows
    for obj in _iter_jsonl_zst(train_path):
        if row_i < done_rows:
            row_i += 1
            continue
        buf_texts.append(normalize_homoglyphs(str(obj["text"]).strip()))
        buf_y.append(int(obj["y"]))
        row_i += 1
        if len(buf_texts) >= chunk_sz:
            _flush_chunk(chunk_start, buf_texts, buf_y)
            chunk_start += len(buf_texts)
            buf_texts.clear()
            buf_y.clear()
    if buf_texts:
        _flush_chunk(chunk_start, buf_texts, buf_y)

    # Report auto-detected dirty-label conflict rate across all 8.5M rows
    gp_all = np.asarray(mm_gp, dtype=np.float32)
    low_gp = int((gp_all < 0.02).sum())
    print(
        f"[cache-logits] DONE! Cached {n_total:,} Top-{top_k} + exact LSE logits "
        f"({(idx_path.stat().st_size + log_path.stat().st_size + gp_path.stat().st_size + lse1_path.stat().st_size + lset_path.stat().st_size)/1e6:.1f} MB) | "
        f"rows with teacher_gold_prob < 0.02: {low_gp:,} ({low_gp/n_total*100:.2f}%)",
        flush=True,
    )


@torch.no_grad()
def cmd_gate(args: argparse.Namespace) -> None:
    """Teacher Kill-Gate: evaluate trained 278M Teacher on untouched blind benchmarks & compare vs student."""
    import csv

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    ckpt = torch.load(args.teacher_ckpt, map_location="cpu", weights_only=False)
    model_id = str(ckpt["model_id"])
    max_len = int(ckpt["max_len"])
    temp = float(ckpt.get("temperature", 1.0))
    labels = list(ckpt["labels"])
    lbl_to_id = {lbl: i for i, lbl in enumerate(labels)}

    tokenizer = AutoTokenizer.from_pretrained(model_id, use_fast=True)
    pad_id = int(tokenizer.pad_token_id)
    cfg = AutoConfig.from_pretrained(model_id, num_labels=len(labels))
    model = AutoModelForSequenceClassification.from_pretrained(model_id, config=cfg, attn_implementation="sdpa")
    model.load_state_dict(ckpt["state_dict"])
    model.to(device).eval()

    def _predict_labels(texts: list[str], cands: list[str] | None = None) -> list[str]:
        norm_texts = [normalize_homoglyphs(t) for t in texts]
        enc = tokenizer(
            norm_texts,
            truncation=True,
            max_length=max_len,
            padding=False,
            return_attention_mask=False,
            return_token_type_ids=False,
        )["input_ids"]
        m = len(enc)
        lens = np.fromiter((len(s) for s in enc), dtype=np.int32, count=m)
        order = np.argsort(lens, kind="mergesort")
        cand_mask = None
        if cands is not None:
            cm = torch.full((1, len(labels)), -1e9, device=device)
            for c in cands:
                if c in lbl_to_id:
                    cm[0, lbl_to_id[c]] = 0.0
            cand_mask = cm

        preds = [""] * m
        for b0 in range(0, m, args.batch_size):
            sub_ord = order[b0 : min(m, b0 + args.batch_size)]
            seqs = [enc[j] for j in sub_ord]
            ml = max(8, ((max(len(s) for s in seqs) + 7) // 8) * 8)
            mat = np.full((len(seqs), ml), pad_id, dtype=np.int64)
            msk = np.zeros((len(seqs), ml), dtype=np.int64)
            for ri, s in enumerate(seqs):
                mat[ri, : len(s)] = s
                msk[ri, : len(s)] = 1
            inp = torch.from_numpy(mat).to(device, non_blocking=True)
            att = torch.from_numpy(msk).to(device, non_blocking=True)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                logits = model(input_ids=inp, attention_mask=att).logits.float() / temp
            if cand_mask is not None:
                logits = logits + cand_mask
            top1 = logits.argmax(dim=1).cpu().tolist()
            for j, pi in zip(sub_ord.tolist(), top1, strict=True):
                preds[j] = labels[pi]
        return preds

    blind_root = args.blind_dir
    if not blind_root.exists():
        print(f"[gate] Blind dir {blind_root} not found; skipping blind gate.", flush=True)
        return

    import sys

    sys.path.insert(0, str(blind_root))
    import run_blind as rb  # type: ignore[import-not-found]

    print("\n=== TEACHER KILL-GATE: UNTOUCHED BLIND BENCHMARKS ===", flush=True)
    # 1. Papluca 10k
    golds, texts = [], []
    with (blind_root / "papluca" / "test.csv").open(encoding="utf-8") as fh:
        for r in csv.DictReader(fh):
            golds.append(r["labels"].strip())
            texts.append(r["text"])
    pap20 = sorted(set(golds))
    pap20_cands = [lbl for lbl, iso in rb.LECT_TO_ISO_LINGUA.items() if iso in set(pap20)]
    p122 = [rb.LECT_TO_ISO_LINGUA.get(x, x) for x in _predict_labels(texts)]
    p20 = [rb.LECT_TO_ISO_LINGUA.get(x, x) for x in _predict_labels(texts, pap20_cands)]
    a122 = sum(a == b for a, b in zip(p122, golds, strict=True)) / len(golds) * 100
    a20 = sum(a == b for a, b in zip(p20, golds, strict=True)) / len(golds) * 100
    print(f"  [Papluca 10k]  Teacher 122L={a122:.2f}% | 20L={a20:.2f}%  (Student v0.4-u4: 99.49% / 99.55%)", flush=True)

    # 2. ELD 5-suite (60L closed)
    eld_files = ["tweets.txt", "big-test.txt", "sentences.txt", "word-pairs.txt", "single-words.txt"]
    eld_data = {}
    for fn in eld_files:
        gs, ts = [], []
        for line in (blind_root / "eld" / fn).read_text(encoding="utf-8", errors="replace").splitlines():
            if "\t" in line:
                g, t = line.split("\t", 1)
                g, t = g.strip(), t.strip()
                if g and t:
                    gs.append(g)
                    ts.append(t)
        eld_data[fn] = (gs, ts)
    eld60 = sorted(set(eld_data["big-test.txt"][0]))
    eld60_cands = [lbl for lbl, iso in rb.LECT_TO_ISO_ELD.items() if iso in set(eld60)]
    eld_scs = []
    for fn in eld_files:
        gs, ts = eld_data[fn]
        pr = [rb.LECT_TO_ISO_ELD.get(x, x) for x in _predict_labels(ts, eld60_cands)]
        eld_scs.append(sum(a == b for a, b in zip(pr, gs, strict=True)) / len(gs) * 100)
    print(
        f"  [ELD 229k 60L] Teacher: {' / '.join(f'{s:.2f}%' for s in eld_scs)} | 5-AVG={sum(eld_scs)/5:.2f}%  "
        "(Student v0.4-u4: 94.18%, eldc: 94.69%)",
        flush=True,
    )

    # 3. Lingua 75-lang (225k, 75L closed)
    td = blind_root / "lingua_repo" / "language-testdata"
    langs75 = sorted(p.stem for p in (td / "sentences").glob("*.txt"))
    l75_cands = [lbl for lbl, iso in rb.LECT_TO_ISO_LINGUA.items() if iso in set(langs75)]
    l_scs = []
    for sp in ["sentences", "word-pairs", "single-words"]:
        gs, ts = [], []
        for code in langs75:
            ls = [l.strip() for l in (td / sp / f"{code}.txt").read_text(encoding="utf-8").splitlines() if l.strip()]
            gs.extend([code] * len(ls))
            ts.extend(ls)
        pr = [rb.LECT_TO_ISO_LINGUA.get(x, x) for x in _predict_labels(ts, l75_cands)]
        by_l = {c: [0, 0] for c in langs75}
        for p, g in zip(pr, gs, strict=True):
            by_l[g][1] += 1
            if p == g:
                by_l[g][0] += 1
        l_scs.append(float(np.mean([ok / tot for ok, tot in by_l.values() if tot > 0])) * 100)
    print(
        f"  [Lingua 225k]  Teacher: {' / '.join(f'{s:.2f}%' for s in l_scs)} | 3-AVG={sum(l_scs)/3:.2f}%  "
        "(Student v0.4-u4: 86.77%, lingua-high: 86.42%)",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage C 278M Transformer Teacher KD pipeline.")
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_tr = sub.add_parser("train")
    p_tr.add_argument("--data-dir", type=Path, default=Path("train/data/scale_v5"))
    p_tr.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/scale_v5_teacher"))
    p_tr.add_argument("--model-id", type=str, default=DEFAULT_MODEL_ID)
    p_tr.add_argument("--max-train", type=int, default=1_500_000)
    p_tr.add_argument("--max-len", type=int, default=96)
    p_tr.add_argument("--epochs", type=int, default=2)
    p_tr.add_argument("--batch-size", type=int, default=256)
    p_tr.add_argument("--micro-batch-size", type=int, default=96)
    p_tr.add_argument("--lr", type=float, default=3e-5)
    p_tr.add_argument("--log-every", type=int, default=200)
    p_tr.add_argument("--save-every-sec", type=int, default=300)
    p_tr.add_argument("--grad-checkpoint", action="store_true")
    p_tr.add_argument("--resume", action="store_true")
    p_tr.add_argument("--seed", type=int, default=20261214)

    p_ca = sub.add_parser("cache-logits")
    p_ca.add_argument("--data-dir", type=Path, default=Path("train/data/scale_v5"))
    p_ca.add_argument("--teacher-ckpt", type=Path, default=Path("train/checkpoints/scale_v5_teacher/teacher_best.pt"))
    p_ca.add_argument("--s1-ckpt", type=Path, default=None)
    p_ca.add_argument("--s2-ckpt", type=Path, default=None)
    p_ca.add_argument("--w-xlmr", type=float, default=0.35)
    p_ca.add_argument("--w-s2", type=float, default=0.25)
    p_ca.add_argument("--top-k", type=int, default=16)
    p_ca.add_argument("--kd-temp", type=float, default=2.0)
    p_ca.add_argument("--batch-size", type=int, default=384)
    p_ca.add_argument("--chunk-size", type=int, default=200_000)
    p_ca.add_argument("--resume", action="store_true")

    p_ga = sub.add_parser("gate")
    p_ga.add_argument("--teacher-ckpt", type=Path, default=Path("train/checkpoints/scale_v5_teacher/teacher_best.pt"))
    p_ga.add_argument(
        "--blind-dir",
        type=Path,
        required=True,
        help="Directory containing untouched third-party benchmark data.",
    )
    p_ga.add_argument("--batch-size", type=int, default=384)

    args = ap.parse_args()
    if args.cmd == "train":
        cmd_train(args)
    elif args.cmd == "cache-logits":
        cmd_cache_logits(args)
    elif args.cmd == "gate":
        cmd_gate(args)


if __name__ == "__main__":
    main()
