"""Frozen-Stage-1 Residual Specialist + Clean 1w/2w TitleCase Polish for Stage-2 ByteCNN.

Keeps polished Stage-1 100% frozen, selects all hard/short/noisy/romanized/antspeak samples
routed past Stage-1's early-exit gate (plus easy replay), and fine-tunes Stage-2 jointly on:
  1. Cascaded ensemble objective (`w1 * sg(z1) + (1 - w1) * z2`) with ground-truth labels
     (no Glot500 KD contamination on antspeak / romanized / short crops).
  2. Standalone Stage-2 classification + binary noise-head BCE (`pos_weight=2.0`).
  3. Clean teacher-gated 1-word + 2-word isolated phrases (`mined_clean_1w2w_s2_texts.txt.zst`)
     with real online `.title()` (20%) / `.upper()` (8%) UTF-8 case jitter.
  4. Optional targeted Wave 7 ground-truth JSONL (`--extra-jsonl`) featurized on the fly (~4s).

Strict hygiene:
  - Model selection on `val_select` only.
  - Final temperature / threshold calibration on `val_cal` only.
"""

from __future__ import annotations

import argparse
import io
import json
import math
import queue
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd

from lect._core import extract_struct_batch_py
from train.features import BYTE_PAD_ID, DEFAULT_MAX_HASHES, extract_hash_ids, normalize_bytes_text
from train.finetune_specialist import _clean_prose_mask_np
from train.models import build_model_from_config
from train.script_guard import LABEL_TO_ID, V1_LABELS_ORDERED
from train.train_ablation import (
    MemCachedSplit,
    _atomic_torch_save,
    _make_epoch_batches,
    evaluate_dev,
    fit_temperature_and_threshold,
)

ZXX_ID = LABEL_TO_ID["zxx_Zxxx"]
UND_ID = LABEL_TO_ID["und_Zyyy"]


@torch.no_grad()
def _select_routed_indices_fast(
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
    st_arr = ds.struct.astype(np.float32)
    clean_prose = _clean_prose_mask_np(st_arr)
    clens = ds.get_char_lens()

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
            (clens[start:end] >= min_len)
            & (p1 >= tau)
            & ((p1 - p2) >= margin)
            & (pred1 != ZXX_ID)
            & (pred1 != UND_ID)
            & clean_prose[start:end]
        )
        # Always retain all ortho_aug (kind=2), romanized (kind=4), zxx (kind=5), und (kind=6)
        force_keep = (ds.kinds[start:end] == 2) | (ds.kinds[start:end] >= 4)
        routed_mask[start:end] = (~early) | force_keep

    routed_idx = np.flatnonzero(routed_mask)
    easy_idx = np.flatnonzero(~routed_mask)
    rng = np.random.default_rng(seed)
    n_replay = int(len(easy_idx) * replay_frac)
    replay_idx = rng.choice(easy_idx, size=n_replay, replace=False) if n_replay > 0 else np.empty(0, dtype=np.int64)
    selected = np.concatenate([routed_idx, replay_idx])
    return selected, len(routed_idx), len(replay_idx)


def _load_clean_1w2w_for_stage2(
    texts_zst: Path,
    idx_npy: Path,
    mined_npz: Path,
    *,
    max_word_bytes: int = 48,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    with texts_zst.open("rb") as fh:
        texts = zstd.ZstdDecompressor().stream_reader(fh).read().decode("utf-8").splitlines()
    s2_idx = np.load(idx_npy).astype(np.int64)
    wz = np.load(mined_npz)
    n = min(len(texts), len(s2_idx))
    texts = texts[:n]
    s2_idx = s2_idx[:n]

    # Pre-encode lowercase bytes AND retain texts list for cheap online .title()/.upper() on Latin items
    w_bytes = np.full((n, max_word_bytes), BYTE_PAD_ID, dtype=np.uint16)
    w_blens = np.empty(n, dtype=np.uint8)
    for i, w in enumerate(texts):
        raw = w.encode("utf-8", errors="ignore")[:max_word_bytes]
        ln = len(raw)
        if ln > 0:
            w_bytes[i, :ln] = np.frombuffer(raw, dtype=np.uint8)
        w_blens[i] = max(8, ln)

    # Compact CSR hash_ids for just the selected s2_idx items
    src_hoff = wz["hash_offsets"]
    src_hids = wz["hash_ids"]
    starts = src_hoff[s2_idx]
    ends = src_hoff[s2_idx + 1]
    lens = ends - starts
    out_hoff = np.empty(n + 1, dtype=np.int64)
    out_hoff[0] = 0
    np.cumsum(lens, out=out_hoff[1:])
    flat_pos = np.repeat(starts - out_hoff[:-1], lens) + np.arange(int(out_hoff[-1]), dtype=np.int64)
    out_hids = np.ascontiguousarray(src_hids[flat_pos], dtype=np.int32)

    n_1w_global = int(wz["n_1w"][0])
    n_1w_local = int((s2_idx < n_1w_global).sum())

    out = {
        "texts": texts,
        "hash_ids": out_hids,
        "hash_offsets": out_hoff,
        "byte_ids": w_bytes,
        "byte_lens": w_blens,
        "struct": np.asarray(wz["struct"][s2_idx], dtype=np.float16),
        "top_idx": np.asarray(wz["top_idx"][s2_idx], dtype=np.uint8),
        "top_prob": np.asarray(wz["top_prob"][s2_idx], dtype=np.float16),
        "tot_raw": np.asarray(wz["tot_raw"][s2_idx], dtype=np.float32),
        "is_latn": np.asarray(wz["is_latn"][s2_idx], dtype=np.bool_),
        "char_lens": np.asarray(wz["char_lens"][s2_idx], dtype=np.uint8),
        "n_1w": n_1w_local,
    }
    print(
        f"[s2-spec] Prepared {n:,} clean 1w+2w items (1w={n_1w_local:,}, 2w={n-n_1w_local:,}) "
        f"for Stage-2 in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return out


def _load_extra_jsonl(
    extra_path: Path,
    *,
    num_buckets: int,
    max_bytes: int = 256,
) -> dict[str, np.ndarray]:
    t0 = time.perf_counter()
    texts: list[str] = []
    labels: list[int] = []
    dctx = zstd.ZstdDecompressor()
    with extra_path.open("rb") as fh, dctx.stream_reader(fh) as r:
        for line in io.TextIOWrapper(r, encoding="utf-8"):
            if not line.strip():
                continue
            obj = json.loads(line)
            txt = str(obj["text"]).strip()
            lbl = str(obj["label"])
            if txt and lbl in LABEL_TO_ID:
                texts.append(txt)
                labels.append(LABEL_TO_ID[lbl])
    n = len(texts)
    st_arr = np.asarray(extract_struct_batch_py(texts), dtype=np.float16)
    hoff = np.empty(n + 1, dtype=np.int64)
    hoff[0] = 0
    h_list: list[int] = []
    b_arr = np.full((n, max_bytes), BYTE_PAD_ID, dtype=np.uint16)
    blens = np.empty(n, dtype=np.int32)
    cur = 0
    for i, txt in enumerate(texts):
        hids = extract_hash_ids(txt, num_buckets=num_buckets, max_features=DEFAULT_MAX_HASHES)
        h_list.extend(hids)
        cur += len(hids)
        hoff[i + 1] = cur
        raw = txt.encode("utf-8", errors="ignore")[:max_bytes]
        if raw:
            b_arr[i, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
        blens[i] = max(8, len(raw))
    print(f"[s2-spec] Featurized {n:,} extra Wave 7 rows from {extra_path.name} in {time.perf_counter()-t0:.1f}s", flush=True)
    return {
        "hash_ids": np.asarray(h_list, dtype=np.int32),
        "hash_offsets": hoff,
        "byte_ids": b_arr,
        "byte_lens": blens,
        "struct": st_arr,
        "labels": np.asarray(labels, dtype=np.int64),
    }


@torch.no_grad()
def _eval_val_select(
    s1_logits: np.ndarray,
    s2_model: torch.nn.Module,
    s2_temp_init: float,
    ds: MemCachedSplit,
    device: torch.device,
    *,
    w1: float,
    tau: float,
    margin: float,
    min_len: int,
) -> dict[str, float]:
    s2_model.eval()
    dev_m, s2_raw_t, s2_noise_t, y_t = evaluate_dev(s2_model, ds, device, batch_size=2048)
    s2_raw = s2_raw_t.numpy()
    y = y_t.numpy()
    s2_scaled = s2_raw / s2_temp_init
    ens = w1 * s1_logits + (1.0 - w1) * s2_scaled

    z1 = s1_logits - s1_logits.max(axis=1, keepdims=True)
    p1_all = np.exp(z1)
    p1_all /= p1_all.sum(axis=1, keepdims=True)
    part = np.argpartition(-p1_all, 2, axis=1)[:, :2]
    rows = np.arange(len(y))
    v0 = p1_all[rows, part[:, 0]]
    v1 = p1_all[rows, part[:, 1]]
    top1_p = np.maximum(v0, v1)
    top2_p = np.minimum(v0, v1)
    pred1 = p1_all.argmax(axis=1)
    clean_prose = _clean_prose_mask_np(ds.struct.astype(np.float32))
    early = (
        (ds.get_char_lens() >= min_len)
        & (top1_p >= tau)
        & ((top1_p - top2_p) >= margin)
        & (pred1 != ZXX_ID)
        & (pred1 != UND_ID)
        & clean_prose
    )
    routed = ~early
    routed_loss = float(F.cross_entropy(torch.from_numpy(ens[routed]), torch.from_numpy(y[routed])).item())
    casc_pred = np.where(early, pred1, ens.argmax(axis=1))
    casc_acc = float((casc_pred == y).mean())
    short_m = ds.kinds == 1
    ortho_m = ds.kinds == 2
    rom_m = ds.kinds == 4
    noise_m = (y == ZXX_ID) | (y == UND_ID)

    noise_rec = 0.0
    if s2_noise_t is not None:
        np_arr = torch.sigmoid(s2_noise_t).numpy()
        clean_nat = ds.kinds == 0
        th = float(np.quantile(np_arr[clean_nat], 0.995))
        noise_rec = float((np_arr[noise_m] >= th).mean())

    return {
        "val_loss": routed_loss,
        "casc_acc": casc_acc,
        "short_acc": float((casc_pred[short_m] == y[short_m]).mean()),
        "ortho_acc": float((casc_pred[ortho_m] == y[ortho_m]).mean()),
        "rom_acc": float((casc_pred[rom_m] == y[rom_m]).mean()),
        "s2_solo_acc": float(dev_m["val_acc"]),
        "s2_ortho_acc": float(dev_m["by_kind"].get("ortho_aug", 0.0)),
        "s2_short_acc": float(dev_m["by_kind"].get("short_crop", 0.0)),
        "noise_rec_05fpr": noise_rec,
    }


def main() -> None:
    ap = argparse.ArgumentParser(description="Stage-2 Residual Specialist + Clean 1w/2w TitleCase Polish.")
    ap.add_argument("--data-dir", type=Path, default=Path("train/data/scale_v6"))
    ap.add_argument("--ckpt-dir", type=Path, default=Path("train/checkpoints/scale_v6"))
    ap.add_argument("--stage1-ckpt", type=str, default="v6_stage1_1m_clean_lex2.pt")
    ap.add_argument("--stage2-ckpt", type=str, default="v6_stage2_cnn_kd.pt")
    ap.add_argument("--cascade-cfg", type=str, default="cascade_v6_clean_lex2_config.json")
    ap.add_argument("--out-name", type=str, default="v6_stage2_cnn_clean_spec")
    ap.add_argument("--extra-jsonl", type=Path, default=None)
    ap.add_argument("--extra-batch-size", type=int, default=192)
    ap.add_argument("--extra-loss-weight", type=float, default=0.35)
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=1280)
    ap.add_argument("--max-long-micro-bsz", type=int, default=640)
    ap.add_argument("--word-batch-size", type=int, default=1280)
    ap.add_argument("--word-loss-weight", type=float, default=0.55)
    ap.add_argument("--lr", type=float, default=3.5e-4)
    ap.add_argument("--replay-frac", type=float, default=0.10)
    ap.add_argument("--solo-weight", type=float, default=0.60)
    ap.add_argument("--noise-loss-weight", type=float, default=0.45)
    ap.add_argument("--label-smoothing", type=float, default=0.0)
    ap.add_argument("--antspeak-prob", type=float, default=0.025)
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.backends.cudnn.benchmark = True
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.cuda, "set_per_process_memory_fraction"):
            torch.cuda.set_per_process_memory_fraction(0.72)

    cc = json.loads((args.ckpt_dir / args.cascade_cfg).read_text(encoding="utf-8"))
    tau = float(cc["tau"])
    margin = float(cc["margin"])
    min_len = int(cc["min_len"])
    w1 = float(cc["s1_weight"])

    s1_payload = torch.load(args.ckpt_dir / args.stage1_ckpt, map_location="cpu", weights_only=False)
    num_buckets = int(s1_payload["config"]["num_buckets"])
    hash_mask = num_buckets - 1
    s1_model = build_model_from_config(s1_payload["config"]).to(device).eval()
    s1_model.load_state_dict(s1_payload["state_dict"])
    for p in s1_model.parameters():
        p.requires_grad_(False)
    s1_temp = float(s1_payload["temperature"])

    s2_payload = torch.load(args.ckpt_dir / args.stage2_ckpt, map_location="cpu", weights_only=False)
    s2_model = build_model_from_config(s2_payload["config"]).to(device)
    s2_model.load_state_dict(s2_payload["state_dict"])
    s2_temp_init = float(s2_payload["temperature"])

    cache_dir = args.data_dir / "cache"
    print(f"[s2-spec] Loading RAM-backed train/val_select/val_cal from {cache_dir}...", flush=True)
    train_ds = MemCachedSplit(
        cache_dir, "train", need_hash=True, need_bytes=True, num_buckets=num_buckets, hash_mask=hash_mask, mmap=False
    )
    sel_ds = MemCachedSplit(
        cache_dir, "val_select", need_hash=True, need_bytes=True, num_buckets=num_buckets, hash_mask=hash_mask, mmap=False
    )
    cal_ds = MemCachedSplit(
        cache_dir, "val_cal", need_hash=True, need_bytes=True, num_buckets=num_buckets, hash_mask=hash_mask, mmap=False
    )

    wp_pack = _load_clean_1w2w_for_stage2(
        cache_dir / "mined_clean_1w2w_s2_texts.txt.zst",
        cache_dir / "mined_clean_1w2w_s2_idx.npy",
        cache_dir / "mined_clean_1w2w_1m.npz",
    )
    extra_pack = _load_extra_jsonl(args.extra_jsonl, num_buckets=num_buckets) if args.extra_jsonl is not None else None

    w_texts: list[str] = wp_pack["texts"]
    w_hids = wp_pack["hash_ids"]
    w_hoff = wp_pack["hash_offsets"]
    w_bids = wp_pack["byte_ids"]
    w_blens = wp_pack["byte_lens"]
    w_struct = wp_pack["struct"]
    w_tidx = wp_pack["top_idx"]
    w_tprob = wp_pack["top_prob"]
    w_tot = wp_pack["tot_raw"]
    w_is_latn = wp_pack["is_latn"]
    w_clens = wp_pack["char_lens"]
    n_1w = int(wp_pack["n_1w"])
    n_all_w = len(w_tot)
    n_2w = n_all_w - n_1w

    w1_wt = np.power(w_tot[:n_1w].astype(np.float64), 0.35)
    w1_wt /= w1_wt.sum()
    w1_cdf = np.cumsum(w1_wt)
    w1_cdf[-1] = 1.0

    w2_wt = np.power(w_tot[n_1w:].astype(np.float64), 0.35)
    w2_wt /= w2_wt.sum()
    w2_cdf = np.cumsum(w2_wt)
    w2_cdf[-1] = 1.0

    # Precompute frozen Stage-1 logits on val_select
    s1_sel_chunks: list[np.ndarray] = []
    with torch.no_grad():
        for s0 in range(0, sel_ds.n, 4096):
            idx = np.arange(s0, min(sel_ds.n, s0 + 4096), dtype=np.int64)
            h_ids, h_off, b_ids, st, _ = sel_ds.get_batch(idx, device)
            with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                lg = s1_model(h_ids, h_off, b_ids, st).float() / s1_temp
            s1_sel_chunks.append(lg.cpu().numpy())
    s1_logits_sel = np.concatenate(s1_sel_chunks, axis=0)

    base_m = _eval_val_select(
        s1_logits_sel, s2_model, s2_temp_init, sel_ds, device, w1=w1, tau=tau, margin=margin, min_len=min_len
    )
    print(
        f"[START] routed_loss={base_m['val_loss']:.4f} casc={base_m['casc_acc']*100:.2f}% "
        f"short={base_m['short_acc']*100:.2f}% ortho={base_m['ortho_acc']*100:.2f}% rom={base_m['rom_acc']*100:.2f}% "
        f"| s2_solo={base_m['s2_solo_acc']*100:.2f}% s2_short={base_m['s2_short_acc']*100:.2f}% "
        f"s2_ortho={base_m['s2_ortho_acc']*100:.2f}% noise_rec@0.5%={base_m['noise_rec_05fpr']*100:.2f}%",
        flush=True,
    )

    t_sel = time.perf_counter()
    selected_idx, n_routed, n_replay = _select_routed_indices_fast(
        s1_model, s1_temp, train_ds, device, tau=tau, margin=margin, min_len=min_len, replay_frac=args.replay_frac, seed=args.seed
    )
    print(
        f"[s2-spec] Selected {len(selected_idx):,} rows in {time.perf_counter()-t_sel:.1f}s "
        f"(routed+special={n_routed:,} [{n_routed/train_ds.n*100:.1f}%] + replay={n_replay:,})",
        flush=True,
    )

    optimizer = torch.optim.AdamW(s2_model.parameters(), lr=args.lr, weight_decay=1e-2, fused=(device.type == "cuda"))
    steps_per_epoch = math.ceil(len(selected_idx) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(80, int(total_steps * 0.06))

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_scale)
    ema_state = {k: v.detach().clone().float() for k, v in s2_model.state_dict().items()}
    sd_live = s2_model.state_dict()
    ema_fp_dsts = [ema_state[k] for k, v in sd_live.items() if v.is_floating_point()]
    ema_fp_srcs = [v.detach() for _, v in sd_live.items() if v.is_floating_point()]

    pos_weight_t = torch.tensor(2.0, device=device)
    best_casc = base_m["casc_acc"]
    best_loss = base_m["val_loss"]
    best_state = {k: v.detach().cpu().clone() for k, v in s2_model.state_dict().items()}

    def _prepare_word_batch_cpu(
        w_idx: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz_w = len(w_idx)
        starts = w_hoff[w_idx]
        ends = w_hoff[w_idx + 1]
        lens = ends - starts
        total_h = int(lens.sum())
        local_off = np.empty(bsz_w, dtype=np.int64)
        local_off[0] = 0
        if bsz_w > 1:
            np.cumsum(lens[:-1], out=local_off[1:])
        flat_pos = np.repeat(starts - local_off, lens) + np.arange(total_h, dtype=np.int64)
        h_cpu = torch.from_numpy(np.ascontiguousarray(w_hids[flat_pos], dtype=np.int32))
        ho_cpu = torch.from_numpy(local_off)

        max_bl = int(w_blens[w_idx].max())
        max_bl = min(int(w_bids.shape[1]), max(16, ((max_bl + 15) // 16) * 16))
        b_np = np.array(w_bids[w_idx, :max_bl], dtype=np.int32, copy=True)
        st_np = np.array(w_struct[w_idx], dtype=np.float32, copy=True)

        # Real online Title Case (20%) & UPPERCASE (8%) on BOTH UTF-8 bytes AND struct[32]!
        latn_m = w_is_latn[w_idx]
        if latn_m.any():
            u = rng.random(bsz_w)
            tc_pos = np.flatnonzero(latn_m & (u < 0.20))
            up_pos = np.flatnonzero(latn_m & (u >= 0.20) & (u < 0.28))
            for k in tc_pos.tolist():
                gi = int(w_idx[k])
                raw = w_texts[gi].title().encode("utf-8", errors="ignore")[:max_bl]
                b_np[k, :] = BYTE_PAD_ID
                if raw:
                    b_np[k, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
                is_2w = gi >= n_1w
                cl = max(float(w_clens[gi]) - (1.0 if is_2w else 0.0), 2.0)
                st_np[k, 32] = min(1.0, max(0.05, (2.0 if is_2w else 1.0) / cl))
            for k in up_pos.tolist():
                gi = int(w_idx[k])
                raw = w_texts[gi].upper().encode("utf-8", errors="ignore")[:max_bl]
                b_np[k, :] = BYTE_PAD_ID
                if raw:
                    b_np[k, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
                st_np[k, 32] = 1.0

        b_cpu = torch.from_numpy(b_np)
        st_cpu = torch.from_numpy(st_np)
        ti_cpu = torch.from_numpy(np.ascontiguousarray(w_tidx[w_idx], dtype=np.uint8))
        tp_cpu = torch.from_numpy(np.ascontiguousarray(w_tprob[w_idx], dtype=np.float16))
        tot_cpu = torch.from_numpy(np.ascontiguousarray(w_tot[w_idx], dtype=np.float32))
        return h_cpu, ho_cpu, b_cpu, st_cpu, ti_cpu, tp_cpu, tot_cpu

    def _prepare_extra_batch_cpu(
        e_idx: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        assert extra_pack is not None
        bsz_e = len(e_idx)
        starts = extra_pack["hash_offsets"][e_idx]
        ends = extra_pack["hash_offsets"][e_idx + 1]
        lens = ends - starts
        total_h = int(lens.sum())
        local_off = np.empty(bsz_e, dtype=np.int64)
        local_off[0] = 0
        if bsz_e > 1:
            np.cumsum(lens[:-1], out=local_off[1:])
        flat_pos = np.repeat(starts - local_off, lens) + np.arange(total_h, dtype=np.int64)
        h_cpu = torch.from_numpy(np.ascontiguousarray(extra_pack["hash_ids"][flat_pos], dtype=np.int32))
        ho_cpu = torch.from_numpy(local_off)
        max_bl = int(extra_pack["byte_lens"][e_idx].max())
        max_bl = min(int(extra_pack["byte_ids"].shape[1]), max(16, ((max_bl + 15) // 16) * 16))
        b_cpu = torch.from_numpy(np.ascontiguousarray(extra_pack["byte_ids"][e_idx, :max_bl], dtype=np.int32))
        st_cpu = torch.from_numpy(np.ascontiguousarray(extra_pack["struct"][e_idx], dtype=np.float32))
        y_cpu = torch.from_numpy(np.ascontiguousarray(extra_pack["labels"][e_idx], dtype=np.int64))
        return h_cpu, ho_cpu, b_cpu, st_cpu, y_cpu

    w_bsz = args.word_batch_size
    n_1w_step = int(w_bsz * 0.65)
    n_2w_step = w_bsz - n_1w_step
    n_1w_perm = n_1w_step // 2
    n_2w_perm = n_2w_step // 2
    n_extra = len(extra_pack["labels"]) if extra_pack is not None else 0

    def _make_online_antspeak_batch(
        b_idx: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor] | None:
        if args.antspeak_prob <= 0.0 or train_ds.byte_ids is None or train_ds.byte_lens is None:
            return None
        nat_pos = np.flatnonzero(train_ds.kinds[b_idx] == 0)
        if len(nat_pos) == 0:
            return None
        chosen = nat_pos[rng.random(len(nat_pos)) < args.antspeak_prob]
        if len(chosen) == 0:
            return None
        ant_texts: list[str] = []
        ant_labels: list[int] = []
        for k in chosen.tolist():
            gi = int(b_idx[k])
            bl = int(train_ds.byte_lens[gi])
            if bl < 12:
                continue
            s = bytes(train_ds.byte_ids[gi, :bl]).decode("utf-8", errors="ignore").strip()
            # Keep clean spaced prose (avoid CJK/already-antspeak)
            if " " not in s or len(s) < 12:
                continue
            chars = [ch for ch in s if not ch.isspace()][:96]
            if len(chars) < 10:
                continue
            ant_texts.append(" ".join(chars))
            ant_labels.append(int(train_ds.labels[gi]))
        if not ant_texts:
            return None
        na = len(ant_texts)
        st_np = np.asarray(extract_struct_batch_py(ant_texts), dtype=np.float32)
        hoff = np.empty(na + 1, dtype=np.int64)
        hoff[0] = 0
        h_list: list[int] = []
        b_arr = np.full((na, 192), BYTE_PAD_ID, dtype=np.int32)
        max_bl = 16
        cur = 0
        for i, at in enumerate(ant_texts):
            hids = extract_hash_ids(at, num_buckets=num_buckets, max_features=DEFAULT_MAX_HASHES)
            h_list.extend(hids)
            cur += len(hids)
            hoff[i + 1] = cur
            raw = normalize_bytes_text(at).encode("utf-8", errors="ignore")[:192]
            if raw:
                b_arr[i, : len(raw)] = np.frombuffer(raw, dtype=np.uint8)
                max_bl = max(max_bl, len(raw))
        max_bl = min(192, max(16, ((max_bl + 15) // 16) * 16))
        return (
            torch.from_numpy(np.asarray(h_list, dtype=np.int32)),
            torch.from_numpy(hoff[:-1]),
            torch.from_numpy(np.ascontiguousarray(b_arr[:, :max_bl])),
            torch.from_numpy(st_np),
            torch.from_numpy(np.asarray(ant_labels, dtype=np.int64)),
        )

    def _producer(
        batches: list[np.ndarray],
        p1: np.ndarray,
        p2: np.ndarray,
        rng: np.random.Generator,
        out_q: queue.Queue[Any],
        stop_ev: threading.Event,
    ) -> None:
        c1 = c2 = 0
        wp1, wp2 = p1, p2
        try:
            for b_idx in batches:
                if stop_ev.is_set():
                    return
                b_cpu = train_ds.prepare_batch_cpu(b_idx, pad_mult=16)

                if c1 + n_1w_perm > n_1w:
                    wp1 = rng.permutation(n_1w)
                    c1 = 0
                i1_a = wp1[c1 : c1 + n_1w_perm]
                c1 += n_1w_perm
                i1_b = np.searchsorted(w1_cdf, rng.random(n_1w_step - n_1w_perm)).clip(0, n_1w - 1)

                if c2 + n_2w_perm > n_2w:
                    wp2 = rng.permutation(n_2w) + n_1w
                    c2 = 0
                i2_a = wp2[c2 : c2 + n_2w_perm]
                c2 += n_2w_perm
                i2_b = np.searchsorted(w2_cdf, rng.random(n_2w_step - n_2w_perm)).clip(0, n_2w - 1) + n_1w

                w_cpu = _prepare_word_batch_cpu(np.concatenate([i1_a, i1_b, i2_a, i2_b]), rng)
                e_cpu = (
                    _prepare_extra_batch_cpu(rng.integers(0, n_extra, size=args.extra_batch_size))
                    if n_extra > 0
                    else None
                )
                a_cpu = _make_online_antspeak_batch(b_idx, rng)
                out_q.put((b_cpu, w_cpu, e_cpu, a_cpu))
        except BaseException as exc:  # noqa: BLE001
            out_q.put(("__ERR__", exc))
        finally:
            out_q.put(None)

    global_step = 0
    t_start = time.perf_counter()

    for epoch in range(1, args.epochs + 1):
        s2_model.train()
        batches = _make_epoch_batches(
            selected_idx,
            args.batch_size,
            seed=args.seed,
            epoch=epoch,
            byte_lens=train_ds.byte_lens,
            bucket_by_length=True,
        )
        ep_rng = np.random.default_rng(args.seed + epoch * 1_000_033)
        p1 = ep_rng.permutation(n_1w)
        p2 = ep_rng.permutation(n_2w) + n_1w
        t_ep = time.perf_counter()
        run_loss = torch.zeros((), device=device)
        run_wloss = torch.zeros((), device=device)
        run_n = 0

        prefetch_q: queue.Queue[Any] = queue.Queue(maxsize=3)
        prefetch_stop = threading.Event()
        prod_thr = threading.Thread(
            target=_producer, args=(batches, p1, p2, ep_rng, prefetch_q, prefetch_stop), daemon=True
        )
        prod_thr.start()

        try:
            while True:
                item = prefetch_q.get()
                if item is None:
                    break
                if isinstance(item, tuple) and len(item) == 2 and item[0] == "__ERR__":
                    raise item[1]
                b_cpu, w_cpu, e_cpu, a_cpu = item
                h_ids, h_off, b_ids, st, y = train_ds.batch_cpu_to_device(b_cpu, device)
                wh_cpu, who_cpu, wb_cpu, wst_cpu, wti_cpu, wtp_cpu, wtot_cpu = w_cpu
                wh_ids = wh_cpu.to(device, non_blocking=True).long() & hash_mask
                wh_off = who_cpu.to(device, non_blocking=True)
                wb_ids = wb_cpu.to(device, non_blocking=True).long()
                wst = wst_cpu.to(device, non_blocking=True)
                wti = wti_cpu.to(device, non_blocking=True).long()
                wtp = wtp_cpu.to(device, non_blocking=True).float()
                wtot = wtot_cpu.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)

                # Micro-batch long Stage-2 batches (> 144 bytes) so VRAM stays < 6 GB while short batches run full-speed!
                cur_bsz = int(y.shape[0])
                max_l = int(b_ids.shape[1])
                n_chunks = 2 if (max_l > 144 and cur_bsz > args.max_long_micro_bsz) else 1
                main_loss_val = torch.zeros((), device=device)

                with torch.no_grad(), torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    z1_full = s1_model(h_ids, h_off, b_ids, st).float() / s1_temp
                    wz1 = s1_model(wh_ids, wh_off, wb_ids, wst).float() / s1_temp

                empty_h = torch.empty(0, dtype=torch.long, device=device)
                for ci in range(n_chunks):
                    c0 = (cur_bsz * ci) // n_chunks
                    c1 = (cur_bsz * (ci + 1)) // n_chunks
                    frac = float(c1 - c0) / float(cur_bsz)
                    with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                        lg2, nl2 = s2_model.forward_with_aux(empty_h, empty_h, b_ids[c0:c1], st[c0:c1])  # type: ignore[operator]
                        z2 = lg2.float() / s2_temp_init
                        z_ens = w1 * z1_full[c0:c1] + (1.0 - w1) * z2
                        ml = F.cross_entropy(z_ens, y[c0:c1], label_smoothing=args.label_smoothing) + args.solo_weight * F.cross_entropy(
                            z2, y[c0:c1], label_smoothing=args.label_smoothing
                        )
                        if nl2 is not None:
                            is_n = ((y[c0:c1] == ZXX_ID) | (y[c0:c1] == UND_ID)).float()
                            ml = ml + args.noise_loss_weight * F.binary_cross_entropy_with_logits(
                                nl2.float(), is_n, pos_weight=pos_weight_t
                            )
                        scaled_ml = ml * frac
                    scaled_ml.backward()
                    main_loss_val.add_(scaled_ml.detach())

                # 2. Clean 1w+2w isolated soft-posterior loss (with real TitleCase bytes!)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    w_lg2, w_nl2 = s2_model.forward_with_aux(empty_h, empty_h, wb_ids, wst)  # type: ignore[operator]
                    wz2 = w_lg2.float() / s2_temp_init
                    wz_ens = w1 * wz1 + (1.0 - w1) * wz2
                    wtp_norm = wtp / wtp.sum(dim=1, keepdim=True).clamp_min(1e-6)
                    conf_w = wtot / (wtot + 4.0)
                    w_ce_ens = -(wtp_norm * F.log_softmax(wz_ens, dim=1).gather(1, wti)).sum(dim=1) * conf_w
                    w_ce_solo = -(wtp_norm * F.log_softmax(wz2, dim=1).gather(1, wti)).sum(dim=1) * conf_w
                    word_loss = w_ce_ens.mean() + 0.80 * w_ce_solo.mean()
                    if w_nl2 is not None:
                        word_loss = word_loss + 0.10 * F.binary_cross_entropy_with_logits(
                            w_nl2.float(), torch.zeros_like(w_nl2, dtype=torch.float32)
                        )
                    aux_loss = args.word_loss_weight * word_loss

                    # 3. Optional Wave 7 targeted ground-truth batch
                    if e_cpu is not None:
                        eh_c, eho_c, eb_c, est_c, ey_c = e_cpu
                        eh = eh_c.to(device, non_blocking=True).long() & hash_mask
                        eho = eho_c.to(device, non_blocking=True)
                        eb = eb_c.to(device, non_blocking=True).long()
                        est = est_c.to(device, non_blocking=True)
                        ey = ey_c.to(device, non_blocking=True)
                        with torch.no_grad():
                            ez1 = s1_model(eh, eho, eb, est).float() / s1_temp
                        elg2, enl2 = s2_model.forward_with_aux(empty_h, empty_h, eb, est)  # type: ignore[operator]
                        ez2 = elg2.float() / s2_temp_init
                        ez_ens = w1 * ez1 + (1.0 - w1) * ez2
                        el = F.cross_entropy(ez_ens, ey) + 0.60 * F.cross_entropy(ez2, ey)
                        if enl2 is not None:
                            el = el + 0.10 * F.binary_cross_entropy_with_logits(
                                enl2.float(), torch.zeros_like(enl2, dtype=torch.float32)
                            )
                        aux_loss = aux_loss + args.extra_loss_weight * el

                    # 4. Online bit-exact single-space antspeak augmentation (multi-language, zero Glot500 KD bias)
                    if a_cpu is not None:
                        ah_c, aho_c, ab_c, ast_c, ay_c = a_cpu
                        ah = ah_c.to(device, non_blocking=True).long() & hash_mask
                        aho = aho_c.to(device, non_blocking=True)
                        ab = ab_c.to(device, non_blocking=True).long()
                        ast = ast_c.to(device, non_blocking=True)
                        ay = ay_c.to(device, non_blocking=True)
                        with torch.no_grad():
                            az1 = s1_model(ah, aho, ab, ast).float() / s1_temp
                        alg2, anl2 = s2_model.forward_with_aux(empty_h, empty_h, ab, ast)  # type: ignore[operator]
                        az2 = alg2.float() / s2_temp_init
                        az_ens = w1 * az1 + (1.0 - w1) * az2
                        al = F.cross_entropy(az_ens, ay) + 0.80 * F.cross_entropy(az2, ay)
                        if anl2 is not None:
                            al = al + 0.10 * F.binary_cross_entropy_with_logits(
                                anl2.float(), torch.zeros_like(anl2, dtype=torch.float32)
                            )
                        aux_loss = aux_loss + 0.25 * al

                aux_loss.backward()
                torch.nn.utils.clip_grad_norm_(s2_model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()

                global_step += 1
                with torch.no_grad():
                    d_eff = min(0.999, (1.0 + global_step) / (10.0 + global_step))
                    torch._foreach_mul_(ema_fp_dsts, d_eff)
                    torch._foreach_add_(ema_fp_dsts, ema_fp_srcs, alpha=1.0 - d_eff)
                    run_loss.add_(main_loss_val)
                    run_wloss.add_(word_loss.detach())
                    run_n += 1

                if global_step % 300 == 0 or global_step == 1:
                    print(
                        f"epoch={epoch}/{args.epochs} step={global_step}/{total_steps} "
                        f"loss={float(run_loss.item())/run_n:.4f} wloss={float(run_wloss.item())/run_n:.4f} "
                        f"lr={optimizer.param_groups[0]['lr']:.6f} elapsed={time.perf_counter()-t_start:.1f}s",
                        flush=True,
                    )
                    run_loss.zero_()
                    run_wloss.zero_()
                    run_n = 0
        finally:
            prefetch_stop.set()
            while not prefetch_q.empty():
                try:
                    prefetch_q.get_nowait()
                except queue.Empty:
                    break
            prod_thr.join(timeout=5.0)

        raw_m = _eval_val_select(
            s1_logits_sel, s2_model, s2_temp_init, sel_ds, device, w1=w1, tau=tau, margin=margin, min_len=min_len
        )
        raw_backup = {k: v.detach().clone() for k, v in s2_model.state_dict().items()}
        s2_model.load_state_dict(ema_state)
        ema_m = _eval_val_select(
            s1_logits_sel, s2_model, s2_temp_init, sel_ds, device, w1=w1, tau=tau, margin=margin, min_len=min_len
        )
        use_ema = (ema_m["casc_acc"], -ema_m["val_loss"]) >= (raw_m["casc_acc"], -raw_m["val_loss"])
        cand_m = ema_m if use_ema else raw_m
        cand_sd = {k: v.detach().cpu().clone() for k, v in (ema_state if use_ema else raw_backup).items()}
        s2_model.load_state_dict(raw_backup)
        print(
            f"[epoch {epoch}] raw_loss={raw_m['val_loss']:.4f} casc={raw_m['casc_acc']*100:.2f}% "
            f"| ema_loss={ema_m['val_loss']:.4f} casc={ema_m['casc_acc']*100:.2f}% "
            f"short={cand_m['short_acc']*100:.2f}% ortho={cand_m['ortho_acc']*100:.2f}% rom={cand_m['rom_acc']*100:.2f}% "
            f"| s2_solo={cand_m['s2_solo_acc']*100:.2f}% s2_ortho={cand_m['s2_ortho_acc']*100:.2f}% "
            f"noise_rec@0.5%={cand_m['noise_rec_05fpr']*100:.2f}% ep_sec={time.perf_counter()-t_ep:.1f}s",
            flush=True,
        )
        loss_ok = cand_m["val_loss"] <= (base_m["val_loss"] + 0.015)
        noise_ok = cand_m["noise_rec_05fpr"] >= (base_m["noise_rec_05fpr"] - 0.005)
        if loss_ok and noise_ok and (cand_m["casc_acc"] > best_casc or (cand_m["casc_acc"] == best_casc and cand_m["val_loss"] < best_loss)):
            best_casc = cand_m["casc_acc"]
            best_loss = cand_m["val_loss"]
            best_state = cand_sd

    s2_model.load_state_dict(best_state)
    cal_m, cal_logits, cal_noise, cal_y = evaluate_dev(s2_model, cal_ds, device, batch_size=2048)
    temp, rel_thresh, noise_thresh, ece, cal_nll = fit_temperature_and_threshold(
        cal_logits, cal_y, cal_ds.kinds, cal_noise
    )
    out_pt = args.ckpt_dir / f"{args.out_name}.pt"
    payload = {
        "name": args.out_name,
        "config": s2_model.config_dict(),  # type: ignore[operator]
        "labels": list(V1_LABELS_ORDERED),
        "temperature": temp,
        "rel_thresh": rel_thresh,
        "noise_thresh": noise_thresh,
        "state_dict": {k: v.detach().cpu() for k, v in s2_model.state_dict().items()},
        "dev_metrics": {
            **cal_m,
            "temperature": temp,
            "rel_thresh_1pct_fpr": rel_thresh,
            "noise_thresh_05pct_fpr": noise_thresh,
            "dev_ece": ece,
            "dev_calibrated_nll": cal_nll,
            "train_sec": round(time.perf_counter() - t_start, 1),
        },
    }
    _atomic_torch_save(payload, out_pt)
    (args.ckpt_dir / f"{args.out_name}_summary.json").write_text(
        json.dumps(payload["dev_metrics"], indent=2), encoding="utf-8"
    )
    print(
        f"[{args.out_name}] FINISHED in {payload['dev_metrics']['train_sec']}s | "
        f"best_routed_loss={best_loss:.4f} (base={base_m['val_loss']:.4f}) | "
        f"val_cal acc={cal_m['val_acc']*100:.2f}% f1={cal_m['val_macro_f1']*100:.2f}% "
        f"T={temp:.4f} ECE={ece:.4f} kinds={cal_m['by_kind']} -> {out_pt}",
        flush=True,
    )


if __name__ == "__main__":
    main()
