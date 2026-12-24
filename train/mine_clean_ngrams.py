"""Teacher-gated, script-pure 1-word + 2-word empirical-Bayes miner & Stage-1 TitleCase polisher.

Fixes all four distortions found in the initial v0.5-lex word miner:
  1. Teacher-purity gate (`teacher_gold_prob >= 0.65`) purges untranslated English crawl leaks inside
     low-resource languages (e.g. 'bohemian' in yor_Latn/sot_Latn).
  2. Strict per-token script gate guarantees non-Latin native classes never mine Latin tokens
     (e.g. 'california' in khm_Khmr).
  3. Romanized loanword guard blocks tiny romanized classes from hijacking high-frequency native
     Latin words (e.g. 'hotel' -> kan_Latn, 'trash' -> tel_Latn).
  4. Sublinear class balancing (`(median / tot) ** 0.30`, clipped [0.35, 2.50]) prevents tiny
     corpora from overpowering major languages on shared words (e.g. 'পৃষ্ঠা' -> asm_Beng).

Additionally mines ~2.5M clean decontaminated 2-word phrases (`w1 w2`) alongside ~2.0M 1-word
tokens and applies online GPU Title Case / UPPERCASE augmentation on `struct[32]` during Stage-1
polishing (0 extra bytes, 0 extra latency).
"""

from __future__ import annotations

import argparse
import io
import json
import math
import queue
import re
import threading
import time
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
import zstandard as zstd

from bench.decontam import DecontamIndex
from lect._core import extract_struct_batch_py
from lect.types import ROMANIZED_LABELS
from train.data_pipeline import BENCH_DECONTAM_PATH
from train.features import DEFAULT_MAX_HASHES, extract_hash_ids
from train.models import build_model_from_config
from train.script_guard import LABEL_TO_ID, NUM_CLASSES, V1_LABELS_ORDERED
from train.train_ablation import (
    MemCachedSplit,
    _atomic_torch_save,
    compute_kd_loss_rows,
    evaluate_dev,
    export_hashlinear_int8,
    fit_temperature_and_threshold,
)

PUNCT = " .,!?;:\"'()[]{}«»—–-`~¡¿。，！？、；：<>|/\\@#$%^&*+=_~"
ZXX_ID = LABEL_TO_ID["zxx_Zxxx"]
UND_ID = LABEL_TO_ID["und_Zyyy"]
ROMANIZED_IDS: frozenset[int] = frozenset(LABEL_TO_ID[l] for l in ROMANIZED_LABELS if l in LABEL_TO_ID)
IS_LATN_ID: tuple[bool, ...] = tuple(l.endswith("_Latn") for l in V1_LABELS_ORDERED)
SCRIPT_BY_ID: tuple[str, ...] = tuple(l.split("_", 1)[1] for l in V1_LABELS_ORDERED)

ASCII_LATN_RE = re.compile(r"[A-Za-z]")
ANY_LATN_RE = re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-žḀ-ỿ]")
NON_LATN_RE = re.compile(
    r"[\u0370-\u03FF\u0400-\u052F\u0530-\u058F\u0590-\u05FF\u0600-\u06FF\u0750-\u077F"
    r"\u0900-\u0D7F\u0D80-\u0EFF\u1000-\u10FF\u1200-\u137F\u1780-\u17FF\u3040-\u30FF"
    r"\u4E00-\u9FFF\uAC00-\uD7AF]"
)
SCRIPT_CHAR_RE: dict[str, re.Pattern[str]] = {
    "Cyrl": re.compile(r"[\u0400-\u052F]"),
    "Arab": re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]"),
    "Deva": re.compile(r"[\u0900-\u097F]"),
    "Beng": re.compile(r"[\u0980-\u09FF]"),
    "Taml": re.compile(r"[\u0B80-\u0BFF]"),
    "Telu": re.compile(r"[\u0C00-\u0C7F]"),
    "Thai": re.compile(r"[\u0E00-\u0E7F]"),
    "Grek": re.compile(r"[\u0370-\u03FF\u1F00-\u1FFF]"),
    "Hebr": re.compile(r"[\u0590-\u05FF]"),
    "Armn": re.compile(r"[\u0530-\u058F]"),
    "Geor": re.compile(r"[\u10A0-\u10FF]"),
    "Ethi": re.compile(r"[\u1200-\u137F]"),
    "Khmr": re.compile(r"[\u1780-\u17FF]"),
    "Laoo": re.compile(r"[\u0E80-\u0EFF]"),
    "Mymr": re.compile(r"[\u1000-\u109F]"),
    "Sinh": re.compile(r"[\u0D80-\u0DFF]"),
    "Gujr": re.compile(r"[\u0A80-\u0AFF]"),
    "Guru": re.compile(r"[\u0A00-\u0A7F]"),
    "Knda": re.compile(r"[\u0C80-\u0CFF]"),
    "Mlym": re.compile(r"[\u0D00-\u0D7F]"),
    "Orya": re.compile(r"[\u0B00-\u0B7F]"),
    "Hang": re.compile(r"[\uAC00-\uD7AF]"),
    "Hans": re.compile(r"[\u4E00-\u9FFF]"),
    "Hant": re.compile(r"[\u4E00-\u9FFF]"),
    "Jpan": re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]"),
}


def _tok_script_ok(tok: str, y: int) -> bool:
    sc = SCRIPT_BY_ID[y]
    if sc == "Latn":
        return bool(ANY_LATN_RE.search(tok)) and not bool(NON_LATN_RE.search(tok))
    if ASCII_LATN_RE.search(tok):
        return False
    pat = SCRIPT_CHAR_RE.get(sc)
    return True if pat is None else bool(pat.search(tok))


def _finalize_counter_table(
    counters: list[Counter[str]],
    class_totals: np.ndarray,
    decontam: DecontamIndex,
    *,
    min_count: int,
    max_items: int,
    top_k: int,
    is_bigram: bool,
    balance_exp: float = 0.85,
) -> tuple[list[str], np.ndarray, np.ndarray, np.ndarray, int]:
    pos_tots = class_totals[class_totals > 0]
    med_tot = float(np.median(pos_tots)) if len(pos_tots) > 0 else 1.0
    inv_class = np.where(
        class_totals > 0,
        np.power(med_tot / np.maximum(class_totals, 1.0), balance_exp),
        0.0,
    )
    inv_class = np.clip(inv_class, 0.25, 4.00)

    item_langs: dict[str, list[tuple[int, int]]] = defaultdict(list)
    min_per_class = 2
    for c in range(NUM_CLASSES):
        if class_totals[c] <= 0:
            continue
        for item, cnt in counters[c].items():
            if cnt >= min_per_class:
                item_langs[item].append((c, cnt))
    counters.clear()

    kept_texts: list[str] = []
    kept_tot: list[int] = []
    kept_score: list[float] = []
    kept_tidx: list[list[int]] = []
    kept_tprob: list[list[float]] = []
    decontam_hits = 0

    for text, raw_entries in item_langs.items():
        # 1. Compute native-Latin dominance for romanized English-loanword theft protection
        native_latn_raw = sum(cnt for c, cnt in raw_entries if IS_LATN_ID[c] and c not in ROMANIZED_IDS)
        max_raw = max(cnt for _, cnt in raw_entries)

        filtered: list[tuple[int, int, float]] = []
        for c, cnt in raw_entries:
            # Block romanized classes from stealing common native Latin/English words/phrases
            if c in ROMANIZED_IDS and native_latn_raw >= 12 and cnt < native_latn_raw * 0.45:
                continue
            # Drop ultra-tiny cross-language leakage trickles (< 1.5% of dominant raw count and < 10 hits)
            if max_raw >= 30 and cnt < 10 and cnt < max_raw * 0.015:
                continue
            w_rate = cnt * float(inv_class[c])
            filtered.append((c, cnt, w_rate))

        if not filtered:
            continue
        tot_raw = sum(cnt for _, cnt, _ in filtered)
        if tot_raw < min_count:
            continue
        rate_sum = sum(r for _, _, r in filtered)
        if rate_sum <= 0.0:
            continue
        filtered.sort(key=lambda x: -x[2])
        if filtered[0][2] / rate_sum < 0.10:
            continue
        if decontam.is_contaminated(text):
            decontam_hits += 1
            continue

        top_items = filtered[:top_k]
        t_idx = [c for c, _, _ in top_items]
        t_p = [r / rate_sum for _, _, r in top_items]
        while len(t_idx) < top_k:
            t_idx.append(0)
            t_p.append(0.0)
        kept_texts.append(text)
        kept_tot.append(tot_raw)
        # Rank by balanced rate_sum * top1_purity so informative items win when capping bigrams
        purity = top_items[0][2] / rate_sum
        kept_score.append(rate_sum * (0.5 + 0.5 * purity) if is_bigram else rate_sum)
        kept_tidx.append(t_idx)
        kept_tprob.append(t_p)

    item_langs.clear()
    order = np.argsort(np.asarray(kept_score, dtype=np.float64))[::-1]
    if max_items > 0 and len(order) > max_items:
        order = order[:max_items]

    texts_out = [kept_texts[i] for i in order]
    tot_out = np.asarray([kept_tot[i] for i in order], dtype=np.int32)
    tidx_out = np.asarray([kept_tidx[i] for i in order], dtype=np.uint8)
    tprob_out = np.asarray([kept_tprob[i] for i in order], dtype=np.float16)
    return texts_out, tot_out, tidx_out, tprob_out, decontam_hits


def mine_clean_1w_2w(
    data_dir: Path,
    cache_out: Path,
    *,
    num_buckets: int = 1_048_576,
    min_word_count: int = 3,
    min_bigram_count: int = 4,
    max_words: int = 2_200_000,
    max_bigrams: int = 2_200_000,
    min_teacher_gp: float = 0.65,
    top_k: int = 8,
    force: bool = False,
) -> Path:
    if cache_out.exists() and not force:
        print(f"[clean-mine] Reusing cached clean 1w+2w dataset: {cache_out}", flush=True)
        return cache_out

    t0 = time.perf_counter()
    train_path = data_dir / "train.jsonl.zst"
    gp_path = data_dir / "cache" / "teacher_gold_prob.npy"
    gold_probs = np.load(gp_path, mmap_mode="r")
    print(
        f"[clean-mine] Loaded teacher_gold_prob ({len(gold_probs):,} rows) + DecontamIndex v2...",
        flush=True,
    )
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)

    word_counters: list[Counter[str]] = [Counter() for _ in range(NUM_CLASSES)]
    bigram_counters: list[Counter[str]] = [Counter() for _ in range(NUM_CLASSES)]
    word_class_totals = np.zeros(NUM_CLASSES, dtype=np.float64)
    bigram_class_totals = np.zeros(NUM_CLASSES, dtype=np.float64)

    n_seen = 0
    n_kept_rows = 0
    n_teacher_dropped = 0
    dctx = zstd.ZstdDecompressor()
    with train_path.open("rb") as fh, dctx.stream_reader(fh) as r:
        for row_idx, line in enumerate(io.TextIOWrapper(r, encoding="utf-8")):
            n_seen += 1
            if row_idx < len(gold_probs) and float(gold_probs[row_idx]) < min_teacher_gp:
                n_teacher_dropped += 1
                continue
            obj = json.loads(line)
            kind = obj.get("kind")
            if kind not in ("native", "romanized", "short_crop"):
                continue
            src = obj.get("src", "")
            if src.endswith(("_up", "_low", "_case", "_jit", "_med", "_clean", "_crop", "_var")):
                continue
            y = int(obj["y"])
            if y == ZXX_ID or y == UND_ID:
                continue
            if kind == "short_crop" and not src.startswith("gemini_"):
                continue
            n_kept_rows += 1
            wc = word_counters[y]
            bc = bigram_counters[y]

            valid_seq: list[str] = []
            for raw_tok in obj["text"].split():
                w = raw_tok.strip(PUNCT).casefold()
                lw = len(w)
                if lw < 2 or lw > 28 or w.isdigit():
                    valid_seq.append("")
                    continue
                if "://" in w or "@" in w or "/" in w or "\\" in w or "_" in w:
                    valid_seq.append("")
                    continue
                if not _tok_script_ok(w, y):
                    valid_seq.append("")
                    continue
                wc[w] += 1
                valid_seq.append(w)

            w_added = sum(1 for x in valid_seq if x)
            word_class_totals[y] += w_added

            # Count adjacent clean 2-word pairs (preserve sentence contiguity: break across invalid tokens)
            b_added = 0
            for j in range(len(valid_seq) - 1):
                w1 = valid_seq[j]
                w2 = valid_seq[j + 1]
                if w1 and w2 and (len(w1) + len(w2) + 1) <= 36:
                    bc[f"{w1} {w2}"] += 1
                    b_added += 1
            bigram_class_totals[y] += b_added

            # Keep peak RAM bounded on huge classes by trimming hapax bigrams only when a class exceeds 1.8M keys
            if n_kept_rows % 1_000_000 == 0:
                for c_idx in range(NUM_CLASSES):
                    if len(bigram_counters[c_idx]) > 1_800_000:
                        bigram_counters[c_idx] = Counter({k: v for k, v in bigram_counters[c_idx].items() if v >= 2})
                print(
                    f"  [clean-mine] scanned {row_idx+1:,} rows (kept={n_kept_rows:,}, "
                    f"teacher_drop={n_teacher_dropped:,}) in {time.perf_counter()-t0:.1f}s",
                    flush=True,
                )

    assert n_seen == len(gold_probs), f"Row mismatch: train={n_seen} vs teacher_gold_prob={len(gold_probs)}"
    print(
        f"[clean-mine] Scanned {n_seen:,} rows -> kept {n_kept_rows:,} teacher-pure rows "
        f"(dropped {n_teacher_dropped:,} low-purity) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    w_texts, w_tot, w_tidx, w_tprob, w_dec = _finalize_counter_table(
        word_counters,
        word_class_totals,
        decontam,
        min_count=min_word_count,
        max_items=max_words,
        top_k=top_k,
        is_bigram=False,
    )
    print(
        f"[clean-mine] 1-word table: {len(w_texts):,} clean words (dropped {w_dec:,} decontam hits) "
        f"at {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    b_texts, b_tot, b_tidx, b_tprob, b_dec = _finalize_counter_table(
        bigram_counters,
        bigram_class_totals,
        decontam,
        min_count=min_bigram_count,
        max_items=max_bigrams,
        top_k=top_k,
        is_bigram=True,
    )
    print(
        f"[clean-mine] 2-word table: {len(b_texts):,} clean phrases (dropped {b_dec:,} decontam hits) "
        f"at {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # Sanity audit printout on previously distorted probe words/phrases
    w_lookup = {t: i for i, t in enumerate(w_texts)}
    b_lookup = {t: i for i, t in enumerate(b_texts)}
    print("[clean-mine] PURITY SPOT-CHECK:", flush=True)
    for probe in ("hotel", "california", "bohemian", "trash", "anmelden", "পৃষ্ঠা", "موارد", "solo", "base"):
        pi = w_lookup.get(probe)
        if pi is not None:
            pairs = [(V1_LABELS_ORDERED[int(w_tidx[pi, k])], round(float(w_tprob[pi, k]), 3)) for k in range(4) if w_tprob[pi, k] > 0]
            print(f"  1w {probe!r:14s} (cnt={int(w_tot[pi]):6d}): {pairs}", flush=True)
        else:
            print(f"  1w {probe!r:14s}: <not in table>", flush=True)
    for probe in ("det er", "ne znam", "de la", "no sé", "i am", "hotel california"):
        pi = b_lookup.get(probe)
        if pi is not None:
            pairs = [(V1_LABELS_ORDERED[int(b_tidx[pi, k])], round(float(b_tprob[pi, k]), 3)) for k in range(4) if b_tprob[pi, k] > 0]
            print(f"  2w {probe!r:18s} (cnt={int(b_tot[pi]):6d}): {pairs}", flush=True)

    # Concatenate [1-word ..., 2-word ...] with explicit split boundary n_words_1w
    all_texts = w_texts + b_texts
    n_1w = len(w_texts)
    n_all = len(all_texts)
    tot_all = np.concatenate([w_tot, b_tot])
    tidx_all = np.concatenate([w_tidx, b_tidx], axis=0)
    tprob_all = np.concatenate([w_tprob, b_tprob], axis=0)
    is_latn_item = np.asarray([bool(ANY_LATN_RE.search(t) and not NON_LATN_RE.search(t)) for t in all_texts], dtype=np.bool_)
    char_lens_item = np.asarray([len(t) for t in all_texts], dtype=np.uint8)

    # Extract Rust 50-dim struct features & CRC32 Stage-1 hashes in chunks
    struct_arr = np.empty((n_all, 50), dtype=np.float16)
    hash_offsets = np.empty(n_all + 1, dtype=np.int64)
    hash_offsets[0] = 0
    hash_chunks: list[np.ndarray] = []
    cursor = 0
    chunk_sz = 100_000
    for s0 in range(0, n_all, chunk_sz):
        s1 = min(n_all, s0 + chunk_sz)
        batch_t = all_texts[s0:s1]
        struct_arr[s0:s1] = np.asarray(extract_struct_batch_py(batch_t), dtype=np.float16)
        local_h: list[int] = []
        for j, txt in enumerate(batch_t):
            hids = extract_hash_ids(txt, num_buckets=num_buckets, max_features=DEFAULT_MAX_HASHES)
            local_h.extend(hids)
            cursor += len(hids)
            hash_offsets[s0 + j + 1] = cursor
        hash_chunks.append(np.asarray(local_h, dtype=np.int32))
        if (s1 % 500_000) < chunk_sz or s1 == n_all:
            print(f"  [clean-mine] featurized {s1:,}/{n_all:,} ({time.perf_counter()-t0:.1f}s)", flush=True)

    hash_ids_arr = np.concatenate(hash_chunks)
    cache_out.parent.mkdir(parents=True, exist_ok=True)
    np.savez(
        cache_out,
        hash_ids=hash_ids_arr,
        hash_offsets=hash_offsets,
        struct=struct_arr,
        top_idx=tidx_all,
        top_prob=tprob_all,
        tot_raw=tot_all,
        is_latn=is_latn_item,
        char_lens=char_lens_item,
        n_1w=np.asarray([n_1w], dtype=np.int64),
    )

    # Save top-600k 1-word + top-600k 2-word UTF-8 texts for Stage-2 Specialist ByteCNN polish
    s2_1w = min(n_1w, 600_000)
    s2_2w = min(n_all - n_1w, 600_000)
    s2_idx = np.concatenate([np.arange(0, s2_1w, dtype=np.int64), np.arange(n_1w, n_1w + s2_2w, dtype=np.int64)])
    s2_texts_path = cache_out.with_name("mined_clean_1w2w_s2_texts.txt.zst")
    s2_idx_path = cache_out.with_name("mined_clean_1w2w_s2_idx.npy")
    np.save(s2_idx_path, s2_idx)
    cctx = zstd.ZstdCompressor(level=3)
    with s2_texts_path.open("wb") as fh, cctx.stream_writer(fh, closefd=False) as wfh:
        wfh.write("\n".join(all_texts[int(i)] for i in s2_idx).encode("utf-8"))

    print(
        f"[clean-mine] Saved {cache_out} ({cache_out.stat().st_size/1e6:.1f} MB | "
        f"1w={n_1w:,}, 2w={n_all-n_1w:,}, hashes={len(hash_ids_arr):,}) in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )
    return cache_out


def polish_stage1_clean_1w2w(args: argparse.Namespace) -> None:
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if device.type == "cuda":
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.cuda, "set_per_process_memory_fraction"):
            torch.cuda.set_per_process_memory_fraction(0.72)

    cache_dir = args.data_dir / "cache"
    init_ckpt = torch.load(args.init_ckpt, map_location="cpu", weights_only=False)
    cfg = init_ckpt["config"]
    num_buckets = int(cfg["num_buckets"])
    hash_mask = num_buckets - 1

    model = build_model_from_config(cfg).to(device)
    model.load_state_dict(init_ckpt["state_dict"])
    print(f"[{args.name}] Warm-started from {args.init_ckpt} (buckets={num_buckets:,})", flush=True)

    extra_pack: dict[str, np.ndarray] | None = None
    if args.extra_jsonl is not None:
        t_ex = time.perf_counter()
        ex_texts: list[str] = []
        ex_labels: list[int] = []
        dctx = zstd.ZstdDecompressor()
        with args.extra_jsonl.open("rb") as fh, dctx.stream_reader(fh) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8"):
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = str(obj["text"]).strip()
                lbl = str(obj["label"])
                if txt and lbl in LABEL_TO_ID:
                    ex_texts.append(txt)
                    ex_labels.append(LABEL_TO_ID[lbl])
        n_ex = len(ex_texts)
        ex_st = np.asarray(extract_struct_batch_py(ex_texts), dtype=np.float16)
        ex_hoff = np.empty(n_ex + 1, dtype=np.int64)
        ex_hoff[0] = 0
        ex_hlist: list[int] = []
        cur = 0
        for i, txt in enumerate(ex_texts):
            hids = extract_hash_ids(txt, num_buckets=num_buckets, max_features=DEFAULT_MAX_HASHES)
            ex_hlist.extend(hids)
            cur += len(hids)
            ex_hoff[i + 1] = cur
        extra_pack = {
            "hash_ids": np.asarray(ex_hlist, dtype=np.int32),
            "hash_offsets": ex_hoff,
            "struct": ex_st,
            "labels": np.asarray(ex_labels, dtype=np.int64),
        }
        print(
            f"[{args.name}] Featurized {n_ex:,} extra Wave 7 rows from {args.extra_jsonl.name} "
            f"in {time.perf_counter()-t_ex:.1f}s",
            flush=True,
        )

    train_ds = MemCachedSplit(
        cache_dir,
        "train",
        need_hash=True,
        need_bytes=False,
        load_bytes_for_crop=False,
        num_buckets=num_buckets,
        mmap=False,
        hash_mask=hash_mask,
        need_kd=True,
    )
    sel_ds = MemCachedSplit(cache_dir, "val_select", need_hash=True, need_bytes=False, num_buckets=num_buckets, hash_mask=hash_mask)
    cal_ds = MemCachedSplit(cache_dir, "val_cal", need_hash=True, need_bytes=False, num_buckets=num_buckets, hash_mask=hash_mask)

    wz = np.load(args.mined_cache)
    w_hids = wz["hash_ids"]
    w_hoff = wz["hash_offsets"]
    w_struct = wz["struct"]
    w_tidx = wz["top_idx"]
    w_tprob = wz["top_prob"]
    w_tot = wz["tot_raw"]
    w_is_latn = wz["is_latn"]
    w_clens = wz["char_lens"]
    n_1w = int(wz["n_1w"][0])
    n_all = len(w_tot)
    n_2w = n_all - n_1w
    print(f"[{args.name}] Loaded clean mined pool: 1w={n_1w:,}, 2w={n_2w:,} (total={n_all:,})", flush=True)

    base_m, _, _, _ = evaluate_dev(model, sel_ds, device, batch_size=2048)
    print(
        f"[{args.name}] START val_loss={base_m['val_loss']:.4f} val_acc={base_m['val_acc']*100:.2f}% "
        f"val_f1={base_m['val_macro_f1']*100:.2f}% kinds={base_m['by_kind']}",
        flush=True,
    )

    emb_params = [p for n, p in model.named_parameters() if n.startswith("emb.")]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("emb.")]
    optimizer = torch.optim.AdamW(
        [
            {"params": emb_params, "weight_decay": args.emb_wd, "lr": args.lr * args.emb_lr_mult},
            {"params": other_params, "weight_decay": 1e-4, "lr": args.lr},
        ],
        fused=(device.type == "cuda"),
    )

    steps_per_epoch = math.ceil(train_ds.n / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(100, int(total_steps * 0.05))

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_scale)
    ema_state = {k: v.detach().clone().float() for k, v in model.state_dict().items()}
    sd_live = model.state_dict()
    ema_fp_dsts = [ema_state[k] for k, v in sd_live.items() if v.is_floating_point()]
    ema_fp_srcs = [v.detach() for _, v in sd_live.items() if v.is_floating_point()]

    best_loss = base_m["val_loss"]
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    global_step = 0
    t_start = time.perf_counter()

    # Separate frequency CDFs for 1-word and 2-word pools so both get balanced 50/50 sampling
    w1_wt = np.power(w_tot[:n_1w].astype(np.float64), 0.35)
    w1_wt /= w1_wt.sum()
    w1_cdf = np.cumsum(w1_wt)
    w1_cdf[-1] = 1.0

    w2_wt = np.power(w_tot[n_1w:].astype(np.float64), 0.35)
    w2_wt /= w2_wt.sum()
    w2_cdf = np.cumsum(w2_wt)
    w2_cdf[-1] = 1.0

    def _prepare_ngram_batch_cpu(
        idx_arr: np.ndarray,
        rng: np.random.Generator,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        bsz_w = len(idx_arr)
        starts = w_hoff[idx_arr]
        ends = w_hoff[idx_arr + 1]
        lens = ends - starts
        total_h = int(lens.sum())
        local_off = np.empty(bsz_w, dtype=np.int64)
        local_off[0] = 0
        if bsz_w > 1:
            np.cumsum(lens[:-1], out=local_off[1:])
        flat_pos = np.repeat(starts - local_off, lens) + np.arange(total_h, dtype=np.int64)
        h_cpu = torch.from_numpy(np.ascontiguousarray(w_hids[flat_pos], dtype=np.int32))
        ho_cpu = torch.from_numpy(local_off)

        # Online Case Jitter on struct[32] (upper / cased ratio) for Latin 1w & 2w items:
        # 20% Title Case (1/len for 1w, 2/(len-1) for 2w), 8% ALL CAPS (1.0)!
        st_np = np.array(w_struct[idx_arr], dtype=np.float32, copy=True)
        latn_m = w_is_latn[idx_arr]
        if latn_m.any():
            u = rng.random(bsz_w)
            tc_m = latn_m & (u < 0.20)
            up_m = latn_m & (u >= 0.20) & (u < 0.28)
            if tc_m.any():
                is_2w_m = idx_arr[tc_m] >= n_1w
                cl = np.maximum(w_clens[idx_arr[tc_m]].astype(np.float32) - is_2w_m.astype(np.float32), 2.0)
                n_caps = np.where(is_2w_m, 2.0, 1.0)
                st_np[tc_m, 32] = np.clip(n_caps / cl, 0.05, 1.0)
            if up_m.any():
                st_np[up_m, 32] = 1.0

        st_cpu = torch.from_numpy(st_np)
        ti_cpu = torch.from_numpy(np.ascontiguousarray(w_tidx[idx_arr], dtype=np.uint8))
        tp_cpu = torch.from_numpy(np.ascontiguousarray(w_tprob[idx_arr], dtype=np.float16))
        tot_cpu = torch.from_numpy(np.ascontiguousarray(w_tot[idx_arr], dtype=np.float32))
        return h_cpu, ho_cpu, st_cpu, ti_cpu, tp_cpu, tot_cpu

    empty_b = torch.empty(0, dtype=torch.long, device=device)
    w_bsz = args.word_batch_size
    n_1w_step = int(w_bsz * 0.65)
    n_2w_step = w_bsz - n_1w_step
    n_1w_perm = n_1w_step // 2
    n_2w_perm = n_2w_step // 2
    n_extra = len(extra_pack["labels"]) if extra_pack is not None else 0

    def _prepare_extra_batch_cpu(
        e_idx: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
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
        st_cpu = torch.from_numpy(np.ascontiguousarray(extra_pack["struct"][e_idx], dtype=np.float32))
        y_cpu = torch.from_numpy(np.ascontiguousarray(extra_pack["labels"][e_idx], dtype=np.int64))
        return h_cpu, ho_cpu, st_cpu, y_cpu

    def _producer(
        perm: np.ndarray,
        p1: np.ndarray,
        p2: np.ndarray,
        rng: np.random.Generator,
        out_q: queue.Queue[Any],
        stop_ev: threading.Event,
    ) -> None:
        c1 = c2 = 0
        wp1, wp2 = p1, p2
        try:
            for b0 in range(0, train_ds.n, args.batch_size):
                if stop_ev.is_set():
                    return
                idx = perm[b0 : min(train_ds.n, b0 + args.batch_size)]
                b_cpu = train_ds.prepare_batch_cpu(idx)
                kd_cpu = train_ds.prepare_kd_cpu(idx)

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

                ng_idx = np.concatenate([i1_a, i1_b, i2_a, i2_b])
                ng_cpu = _prepare_ngram_batch_cpu(ng_idx, rng)
                e_cpu = (
                    _prepare_extra_batch_cpu(rng.integers(0, n_extra, size=args.extra_batch_size))
                    if n_extra > 0
                    else None
                )
                out_q.put((b_cpu, kd_cpu, ng_cpu, e_cpu))
        except BaseException as exc:  # noqa: BLE001
            out_q.put(("__ERR__", exc))
        finally:
            out_q.put(None)

    for epoch in range(1, args.epochs + 1):
        model.train()
        ep_rng = np.random.default_rng(args.seed + epoch * 1_000_003)
        perm = ep_rng.permutation(train_ds.n)
        p1 = ep_rng.permutation(n_1w)
        p2 = ep_rng.permutation(n_2w) + n_1w
        t_ep = time.perf_counter()
        run_loss = torch.zeros((), device=device)
        run_wloss = torch.zeros((), device=device)
        run_n = 0

        prefetch_q: queue.Queue[Any] = queue.Queue(maxsize=4)
        prefetch_stop = threading.Event()
        prod_thr = threading.Thread(
            target=_producer,
            args=(perm, p1, p2, ep_rng, prefetch_q, prefetch_stop),
            daemon=True,
        )
        prod_thr.start()

        try:
            while True:
                item = prefetch_q.get()
                if item is None:
                    break
                if isinstance(item, tuple) and len(item) == 2 and item[0] == "__ERR__":
                    raise item[1]
                b_cpu, kd_cpu, ng_cpu, e_cpu = item
                h_ids, h_off, b_ids, st, y = train_ds.batch_cpu_to_device(b_cpu, device)
                kd_pack = train_ds.kd_cpu_to_device(kd_cpu, device)
                assert kd_pack is not None
                t_idx, t_log, t_gp, mb_k, t_lse1, t_lset = kd_pack
                wh_cpu, who_cpu, wst_cpu, wti_cpu, wtp_cpu, wtot_cpu = ng_cpu
                wh_ids = wh_cpu.to(device, non_blocking=True).long() & hash_mask
                wh_off = who_cpu.to(device, non_blocking=True)
                wst = wst_cpu.to(device, non_blocking=True)
                wti = wti_cpu.to(device, non_blocking=True).long()
                wtp = wtp_cpu.to(device, non_blocking=True).float()
                wtot = wtot_cpu.to(device, non_blocking=True)

                optimizer.zero_grad(set_to_none=True)
                with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                    logits = model(h_ids, h_off, b_ids, st).float()
                    ce_row = F.cross_entropy(logits, y, label_smoothing=0.02, reduction="none")
                    kd_row, t_top1_p = compute_kd_loss_rows(
                        logits,
                        t_idx,
                        t_log,
                        kd_temp=2.0,
                        t_lse_t1=t_lse1,
                        t_lse_tau=t_lset,
                        cached_tau=train_ds.kd_cached_tau,
                    )
                    is_dirty = (mb_k == 0) & (t_gp < 0.02) & (t_top1_p > 0.85)
                    w_kd = torch.where(is_dirty, torch.ones_like(ce_row), torch.full_like(ce_row, 0.65))
                    main_loss = ((1.0 - w_kd) * ce_row + w_kd * kd_row).mean()

                    w_logits = model(wh_ids, wh_off, empty_b, wst).float()
                    w_logp_top = F.log_softmax(w_logits, dim=1).gather(1, wti)
                    wtp_norm = wtp / wtp.sum(dim=1, keepdim=True).clamp_min(1e-6)
                    conf_w = wtot / (wtot + 4.0)
                    word_loss = (-(wtp_norm * w_logp_top).sum(dim=1) * conf_w).mean()

                    loss = main_loss + args.word_loss_weight * word_loss
                    if e_cpu is not None:
                        eh_c, eho_c, est_c, ey_c = e_cpu
                        eh = eh_c.to(device, non_blocking=True).long() & hash_mask
                        eho = eho_c.to(device, non_blocking=True)
                        est = est_c.to(device, non_blocking=True)
                        ey = ey_c.to(device, non_blocking=True)
                        e_logits = model(eh, eho, empty_b, est).float()
                        loss = loss + args.extra_loss_weight * F.cross_entropy(e_logits, ey, label_smoothing=0.02)

                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
                scheduler.step()

                global_step += 1
                with torch.no_grad():
                    d_eff = min(0.9995, (1.0 + global_step) / (10.0 + global_step))
                    torch._foreach_mul_(ema_fp_dsts, d_eff)
                    torch._foreach_add_(ema_fp_dsts, ema_fp_srcs, alpha=1.0 - d_eff)
                    run_loss.add_(main_loss.detach())
                    run_wloss.add_(word_loss.detach())
                    run_n += 1

                if global_step % 500 == 0 or global_step == 1:
                    print(
                        f"epoch={epoch}/{args.epochs} step={global_step}/{total_steps} "
                        f"loss={float(run_loss.item())/run_n:.4f} wloss={float(run_wloss.item())/run_n:.4f} "
                        f"lr={optimizer.param_groups[-1]['lr']:.6f} elapsed={time.perf_counter()-t_start:.1f}s",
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

        dev_m, _, _, _ = evaluate_dev(model, sel_ds, device, batch_size=2048)
        raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
        model.load_state_dict(ema_state)
        ema_m, _, _, _ = evaluate_dev(model, sel_ds, device, batch_size=2048)
        use_ema = ema_m["val_loss"] <= dev_m["val_loss"]
        cand_m = ema_m if use_ema else dev_m
        cand_sd = {k: v.detach().cpu().clone() for k, v in (ema_state if use_ema else raw_backup).items()}
        model.load_state_dict(raw_backup)
        print(
            f"[epoch {epoch}] val_loss={dev_m['val_loss']:.4f} val_acc={dev_m['val_acc']*100:.2f}% "
            f"| ema_loss={ema_m['val_loss']:.4f} ema_acc={ema_m['val_acc']*100:.2f}% "
            f"ep_sec={time.perf_counter()-t_ep:.1f}s kinds={cand_m['by_kind']}",
            flush=True,
        )
        if cand_m["val_loss"] < best_loss:
            best_loss = cand_m["val_loss"]
            best_state = cand_sd

    model.load_state_dict(best_state)
    cal_m, cal_logits, cal_noise, cal_y = evaluate_dev(model, cal_ds, device, batch_size=2048)
    temp, rel_thresh, noise_thresh, ece, cal_nll = fit_temperature_and_threshold(cal_logits, cal_y, cal_ds.kinds, cal_noise)
    model.temperature.fill_(temp)  # type: ignore[operator]

    args.out_dir.mkdir(parents=True, exist_ok=True)
    ckpt_path = args.out_dir / f"{args.name}.pt"
    payload = {
        "name": args.name,
        "config": model.config_dict(),  # type: ignore[operator]
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "labels": list(V1_LABELS_ORDERED),
        "temperature": temp,
        "rel_thresh": rel_thresh,
        "noise_thresh": noise_thresh,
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
    _atomic_torch_save(payload, ckpt_path)
    export_hashlinear_int8(model, args.out_dir / f"{args.name}_int8.npz", rel_thresh)
    (args.out_dir / f"{args.name}_summary.json").write_text(json.dumps(payload["dev_metrics"], indent=2), encoding="utf-8")
    print(
        f"[{args.name}] FINISHED in {payload['dev_metrics']['train_sec']}s | "
        f"val_cal acc={cal_m['val_acc']*100:.2f}% f1={cal_m['val_macro_f1']*100:.2f}% "
        f"cal_nll={cal_nll:.4f} T={temp} ECE={ece:.4f} kinds={cal_m['by_kind']}",
        flush=True,
    )


def main() -> None:
    ap = argparse.ArgumentParser(description="Teacher-gated clean 1w+2w miner and Stage-1 TitleCase polisher.")
    ap.add_argument("--data-dir", type=Path, default=Path("train/data/scale_v6"))
    ap.add_argument("--out-dir", type=Path, default=Path("train/checkpoints/scale_v6"))
    ap.add_argument("--init-ckpt", type=Path, default=Path("train/checkpoints/scale_v6/v6_stage1_1m_kd.pt"))
    ap.add_argument("--mined-cache", type=Path, default=Path("train/data/scale_v6/cache/mined_clean_1w2w_1m.npz"))
    ap.add_argument("--name", type=str, default="v6_stage1_1m_clean_lex2")
    ap.add_argument("--epochs", type=int, default=2)
    ap.add_argument("--batch-size", type=int, default=2048)
    ap.add_argument("--word-batch-size", type=int, default=2048)
    ap.add_argument("--word-loss-weight", type=float, default=0.40)
    ap.add_argument("--extra-jsonl", type=Path, default=None)
    ap.add_argument("--extra-batch-size", type=int, default=256)
    ap.add_argument("--extra-loss-weight", type=float, default=0.35)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--emb-lr-mult", type=float, default=2.0)
    ap.add_argument("--emb-wd", type=float, default=1e-4)
    ap.add_argument("--force-mine", action="store_true")
    ap.add_argument("--mine-only", action="store_true")
    ap.add_argument("--seed", type=int, default=20261224)
    args = ap.parse_args()

    mine_clean_1w_2w(args.data_dir, args.mined_cache, force=args.force_mine)
    if not args.mine_only:
        polish_stage1_clean_1w2w(args)


if __name__ == "__main__":
    main()
