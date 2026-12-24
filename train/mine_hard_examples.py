"""Clean source-disjoint Goldilocks Active Learning hard-example miner (Phase 2B).

Streams strictly fresh unseen shards/row-groups from OPUS-100, HPLT2, and FineWeb-2
(including Dialectal Arabic varieties), filters every candidate through script purity
guards, raw_cache_v2 deduplication, and the frozen LectBench DecontamIndex, then scores
all candidates on GPU with Phase 2A Stage-1 (`v2_stage1_hash.pt`) and retains only
Goldilocks boundary examples (rejecting both trivial easy samples and likely upstream
web mislabels with ultra-low p_gold).

Usage:
    uv run --group bench --group train python -m train.mine_hard_examples
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import numpy as np
import pyarrow.parquet as pq
import requests
import torch
import zstandard as zstd
from huggingface_hub import HfApi

from bench.decontam import DecontamIndex
from bench.taxonomy import V1_CORE_ROMANIZED_LABELS
from train.augment import random_short_crop
from train.data_pipeline import (
    BENCH_DECONTAM_PATH,
    FINEWEB2_ALIAS,
    HPLT2_ALIAS,
    OPUS100_MAP,
    RAW_CACHE_V2_DIR,
    HttpRangeFile,
    _discover_hplt2_dirs,
    _list_parquets_in_hplt,
    _read_raw_cache,
)
from train.features import extract_hash_ids, extract_struct_features
from train.models import build_model_from_config
from train.romanize import ROMANIZE_SOURCE_MAP, romanize_sample
from train.script_guard import LABEL_TO_ID, passes_native_purity

DEFAULT_TEACHER_CKPT = Path(__file__).resolve().parent / "checkpoints" / "scale_v2" / "v2_stage1_hash.pt"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data" / "hard_mined_v2b"

# FineWeb-2 Dialectal Arabic varieties mapped cleanly into ara_Arab
DIALECTAL_ARABIC_CODES: tuple[str, ...] = (
    "arz_Arab",  # Egyptian
    "apc_Arab",  # Levantine
    "ary_Arab",  # Moroccan Darija
    "ars_Arab",  # Najdi / Gulf
    "acm_Arab",  # Mesopotamian
)

# Top error-driver native classes from Phase 2A error diagnosis (higher per-class cap)
HIGH_CAP_NATIVE: frozenset[str] = frozenset(
    {
        "ara_Arab", "fas_Arab", "urd_Arab",
        "nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "isl_Latn",
        "hin_Deva", "mar_Deva", "nep_Deva", "ben_Beng", "asm_Beng",
        "nld_Latn", "afr_Latn", "deu_Latn", "eng_Latn",
        "hrv_Latn", "bos_Latn", "srp_Latn", "slv_Latn", "ces_Latn", "slk_Latn",
        "rus_Cyrl", "ukr_Cyrl", "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl",
        "lav_Latn", "lit_Latn", "est_Latn", "fin_Latn",
        "tur_Latn", "aze_Latn", "ind_Latn", "msa_Latn",
    }
)

# All 65 close-cousin & short-text target native languages for active-learning mining
MINE_NATIVE_LABELS: tuple[str, ...] = (
    # Arabic / Perso-Arabic
    "ara_Arab", "fas_Arab", "urd_Arab", "kur_Arab",
    # South Asian Brahmic
    "hin_Deva", "mar_Deva", "nep_Deva", "ben_Beng", "asm_Beng",
    "guj_Gujr", "pan_Guru", "tam_Taml", "tel_Telu", "kan_Knda",
    "mal_Mlym", "ori_Orya", "sin_Sinh",
    # Nordic & Germanic
    "nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "isl_Latn",
    "nld_Latn", "afr_Latn", "deu_Latn", "eng_Latn",
    # Slavic (Latin & Cyrillic)
    "ces_Latn", "slk_Latn", "pol_Latn", "hrv_Latn", "bos_Latn",
    "srp_Latn", "slv_Latn", "rus_Cyrl", "ukr_Cyrl", "bel_Cyrl",
    "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl",
    # Romance
    "spa_Latn", "por_Latn", "cat_Latn", "glg_Latn", "ita_Latn",
    "fra_Latn", "ron_Latn",
    # Turkic / Baltic / Finnic / SE Asian / CJK / Other
    "tur_Latn", "aze_Latn", "uzb_Latn", "lav_Latn", "lit_Latn",
    "est_Latn", "fin_Latn", "hun_Latn", "ind_Latn", "msa_Latn",
    "tgl_Latn", "vie_Latn", "zho_Hans", "zho_Hant", "yue_Hant",
    "jpn_Jpan", "kor_Hang", "ell_Grek", "sqi_Latn", "swa_Latn",
)

_WS_RE = re.compile(r"\s+")
_LEADING_DASH_RE = re.compile(r"^[\-\–\—\•\*\s\"]+")
_SUB_NOISE_RE = re.compile(
    r"(opensubtitles|subtitles by|www\.|http://|https://|\[.*\]|♪|♫)",
    flags=re.IGNORECASE,
)


def _load_existing_keys(cache_dir: Path, label: str) -> set[str]:
    p = cache_dir / f"{label}.jsonl.zst"
    if not p.exists():
        return set()
    rows = _read_raw_cache(p)
    return {r["text"][:100].casefold() for r in rows if r.get("text")}


def _stream_fresh_opus(
    cfg: str,
    side: str,
    label: str,
    target_count: int,
    existing_keys: set[str],
    *,
    max_bytes: int = 35 * 1024 * 1024,
) -> list[str]:
    """Stream strictly unseen late row-groups (second half) from OPUS-100."""
    url = f"https://huggingface.co/datasets/Helsinki-NLP/opus-100/resolve/main/{cfg}/train-00000-of-00001.parquet"
    collected: list[str] = []
    seen = set(existing_keys)
    try:
        f = HttpRangeFile(url)
    except requests.RequestException:
        return []
    try:
        pf = pq.ParquetFile(f)
        n_rg = pf.num_row_groups
        start_rg = max(1, int(n_rg * 0.45)) if n_rg > 1 else 0
        for rg in range(start_rg, n_rg):
            if len(collected) >= target_count or f.bytes_read >= max_bytes:
                break
            tbl = pf.read_row_group(rg, columns=["translation"])
            items = tbl["translation"].to_pylist()
            if n_rg == 1 and len(items) > 40_000:
                items = items[len(items) // 2 :]
            for item in items:
                if not isinstance(item, dict):
                    continue
                raw = item.get(side, "")
                if not raw or _SUB_NOISE_RE.search(raw):
                    continue
                s = _WS_RE.sub(" ", _LEADING_DASH_RE.sub("", raw.strip())).strip()
                if len(s) < 2 or len(s) > 160:
                    continue
                if not passes_native_purity(s, label, strict_web=False):
                    continue
                key = s[:100].casefold()
                if key in seen:
                    continue
                seen.add(key)
                collected.append(s)
                if len(collected) >= target_count:
                    break
    except (requests.RequestException, OSError, ValueError):
        pass
    finally:
        f.close()
    return collected


def _stream_fresh_web(
    url: str,
    label: str,
    target_count: int,
    existing_keys: set[str],
    *,
    score_col: str | None = "prob",
    min_score: float = 0.94,
    start_frac: float = 0.45,
    max_bytes: int = 55 * 1024 * 1024,
) -> list[str]:
    """Stream strictly unseen late row-groups from HPLT2 or FineWeb-2 with high purity."""
    collected: list[str] = []
    seen = set(existing_keys)
    try:
        f = HttpRangeFile(url)
    except requests.RequestException:
        return []
    try:
        pf = pq.ParquetFile(f)
        avail = set(pf.schema_arrow.names)
        cols = ["text"]
        if score_col and score_col in avail:
            cols.append(score_col)
        n_rg = pf.num_row_groups
        start_rg = int(n_rg * start_frac) if n_rg > 1 else 0
        for rg in range(start_rg, n_rg):
            if len(collected) >= target_count or f.bytes_read >= max_bytes:
                break
            tbl = pf.read_row_group(rg, columns=cols)
            texts = tbl["text"].to_pylist()
            scores = tbl[score_col].to_pylist() if (score_col and score_col in cols) else [None] * len(texts)
            if n_rg == 1 and len(texts) > 6000:
                cut0 = int(len(texts) * start_frac)
                texts = texts[cut0:]
                scores = scores[cut0:]
            for doc_text, sc in zip(texts, scores, strict=False):
                if not doc_text:
                    continue
                if sc is not None:
                    val = float(sc[0]) if isinstance(sc, list) and sc else float(sc)
                    if val < min_score:
                        continue
                taken_doc = 0
                for para in str(doc_text).splitlines():
                    para = _WS_RE.sub(" ", para).strip()
                    if len(para) < 6:
                        continue
                    if len(para) > 220:
                        cut = para.rfind(" ", 90, 220)
                        para = para[: cut if cut > 0 else 180].strip()
                    if not passes_native_purity(para, label, strict_web=True):
                        continue
                    key = para[:100].casefold()
                    if key in seen:
                        continue
                    seen.add(key)
                    collected.append(para)
                    taken_doc += 1
                    if len(collected) >= target_count:
                        return collected
                    if taken_doc >= 4:
                        break
    except (requests.RequestException, OSError, ValueError):
        pass
    finally:
        f.close()
    return collected


def _mine_stream_one_lang(
    label: str,
    hplt_dirs: dict[str, list[str]],
    *,
    cache_dir: Path,
    opus_target: int,
    web_target: int,
    seed: int,
) -> tuple[str, list[tuple[str, str, str]]]:
    """Stream fresh candidate lines for one language -> list of (text, src, trust)."""
    existing_keys = _load_existing_keys(cache_dir, label)
    out: list[tuple[str, str, str]] = []
    seen_local: set[str] = set(existing_keys)

    def _add(lines: list[str], src: str, trust: str) -> None:
        for s in lines:
            k = s[:100].casefold()
            if k not in seen_local:
                seen_local.add(k)
                out.append((s, src, trust))

    # 1. Fresh unseen OPUS-100 conversational lines (highest label trust)
    if label in OPUS100_MAP:
        cfg, side = OPUS100_MAP[label]
        opus_lines = _stream_fresh_opus(cfg, side, label, opus_target, seen_local)
        _add(opus_lines, "mine_opus100", "high")

    # 2. Dialectal Arabic from FineWeb-2 (critical for colloquial Arabic + Arabizi)
    if label == "ara_Arab":
        per_dial = max(2500, web_target // len(DIALECTAL_ARABIC_CODES))
        for dcode in DIALECTAL_ARABIC_CODES:
            d_url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/{dcode}/train/000_00000.parquet"
            d_lines = _stream_fresh_web(
                d_url, "ara_Arab", per_dial, seen_local, score_col="language_score", min_score=0.84, start_frac=0.50
            )
            _add(d_lines, f"mine_fw2_{dcode}", "web")

    # 3. Fresh unseen HPLT2 shard (prefer shard #2 or late row-groups of shard #0/#1)
    if label not in ("lat_Latn", "srp_Latn"):
        hplt_key = HPLT2_ALIAS.get(label, label)
        dirs = hplt_dirs.get(hplt_key, [])
        if dirs:
            api = HfApi()
            pq_paths: list[str] = []
            for d in dirs[:3]:
                pq_paths.extend(_list_parquets_in_hplt(api, d, limit=3))
                if len(pq_paths) >= 3:
                    break
            if pq_paths:
                # Prefer shard #2 (completely untouched by raw_cache_v2 which reads [:2]); fallback to late RGs
                pick_path = pq_paths[2] if len(pq_paths) >= 3 else pq_paths[-1]
                start_f = 0.0 if len(pq_paths) >= 3 else 0.50
                h_url = f"https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned/resolve/main/{pick_path}"
                h_lines = _stream_fresh_web(
                    h_url, label, web_target, seen_local, score_col="prob", min_score=0.94, start_frac=start_f
                )
                _add(h_lines, "mine_hplt2", "web")

    # 4. FineWeb-2 fallback for srp_Latn or low-yield languages
    if len(out) < int((opus_target + web_target) * 0.45):
        fw_code = FINEWEB2_ALIAS.get(label, label)
        if label == "fas_Arab":
            fw_code = "fas_Arab"
        fw_url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/{fw_code}/train/000_00000.parquet"
        need = max(4000, web_target - len(out))
        fw_lines = _stream_fresh_web(
            fw_url, label, need, seen_local, score_col="language_score", min_score=0.84, start_frac=0.50
        )
        _add(fw_lines, "mine_fineweb2", "web")

    # Expand with natural short boundary crops (2-10 chars & 11-26 chars) for short-text mining!
    lbl_digest = int.from_bytes(hashlib.blake2b(label.encode("utf-8"), digest_size=4).digest(), "little")
    rng = random.Random(seed + (lbl_digest % 100000))
    expanded: list[tuple[str, str, str]] = []
    for txt, src, trust in out:
        if len(txt) <= 80:
            expanded.append((txt, src, trust))
        else:
            c_med = random_short_crop(txt, rng, min_chars=18, max_chars=70)
            if c_med and passes_native_purity(c_med, label, strict_web=False):
                expanded.append((c_med, src, trust))
        if len(txt) > 10:
            c_ultra = random_short_crop(txt, rng, min_chars=2, max_chars=10)
            if c_ultra and c_ultra != txt and passes_native_purity(c_ultra, label, strict_web=False):
                expanded.append((c_ultra, f"{src}_short", trust))
        if len(txt) > 22 and rng.random() < 0.65:
            c_short = random_short_crop(txt, rng, min_chars=11, max_chars=26)
            if c_short and c_short != txt and passes_native_purity(c_short, label, strict_web=False):
                expanded.append((c_short, f"{src}_short", trust))

    return label, expanded


def _featurize_batch_worker(args: tuple[list[str], int, int]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    texts, num_buckets, struct_dim = args
    h_chunks: list[np.ndarray] = []
    lens = np.empty(len(texts), dtype=np.int32)
    st = np.empty((len(texts), struct_dim), dtype=np.float32)
    for i, t in enumerate(texts):
        hids = extract_hash_ids(t, num_buckets=num_buckets)
        arr = np.asarray(hids, dtype=np.int32)
        h_chunks.append(arr)
        lens[i] = len(arr)
        st[i] = extract_struct_features(t)[:struct_dim]
    h_flat = np.concatenate(h_chunks) if h_chunks else np.empty(0, dtype=np.int32)
    return h_flat, lens, st


@torch.no_grad()
def _score_candidates_gpu(
    candidates: list[tuple[str, int, str, str]],
    teacher_ckpt: Path,
    *,
    workers: int = 8,
    batch_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """Score candidate (text, y, src, trust) tuples with Phase 2A Stage-1 on GPU -> (p_gold, pred_id)."""
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    payload = torch.load(teacher_ckpt, map_location="cpu", weights_only=False)
    cfg = payload["config"]
    num_buckets = int(cfg["num_buckets"])
    struct_dim = int(cfg["struct_dim"])
    temp = float(payload["temperature"])

    model = build_model_from_config(cfg)
    model.load_state_dict(payload["state_dict"])
    model.to(device).eval()

    n = len(candidates)
    p_gold = np.empty(n, dtype=np.float32)
    pred_id = np.empty(n, dtype=np.int32)

    chunk_size = 65536
    dummy_bytes = torch.empty(0, dtype=torch.long, device=device)

    with ProcessPoolExecutor(max_workers=workers) as pool:
        for start in range(0, n, chunk_size):
            end = min(n, start + chunk_size)
            chunk_texts = [candidates[i][0] for i in range(start, end)]
            chunk_y = np.asarray([candidates[i][1] for i in range(start, end)], dtype=np.int64)

            sub_sz = max(1024, (len(chunk_texts) + workers - 1) // workers)
            tasks = [
                (chunk_texts[j : j + sub_sz], num_buckets, struct_dim)
                for j in range(0, len(chunk_texts), sub_sz)
            ]
            parts = list(pool.map(_featurize_batch_worker, tasks))
            h_flat = np.concatenate([p[0] for p in parts])
            h_lens = np.concatenate([p[1] for p in parts])
            st_mat = np.concatenate([p[2] for p in parts], axis=0)

            h_off = np.empty(len(h_lens) + 1, dtype=np.int64)
            h_off[0] = 0
            np.cumsum(h_lens, out=h_off[1:])

            m = len(chunk_texts)
            for b0 in range(0, m, batch_size):
                b1 = min(m, b0 + batch_size)
                s_h = int(h_off[b0])
                e_h = int(h_off[b1])
                b_h_ids = torch.from_numpy(h_flat[s_h:e_h].astype(np.int64, copy=False)).to(device, non_blocking=True)
                b_h_off = torch.from_numpy(h_off[b0:b1] - s_h).to(device, non_blocking=True)
                b_st = torch.from_numpy(st_mat[b0:b1]).to(device, non_blocking=True)
                with torch.amp.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=(device.type == "cuda")):
                    logits = model(b_h_ids, b_h_off, dummy_bytes, b_st)
                probs = torch.softmax(logits.float() / temp, dim=1)
                by = torch.from_numpy(chunk_y[b0:b1]).to(device, non_blocking=True)
                pg = probs.gather(1, by.unsqueeze(1)).squeeze(1)
                pr = probs.argmax(dim=1)
                p_gold[start + b0 : start + b1] = pg.cpu().numpy()
                pred_id[start + b0 : start + b1] = pr.cpu().numpy()

    return p_gold, pred_id


def mine_hard_examples(
    *,
    teacher_ckpt: Path = DEFAULT_TEACHER_CKPT,
    out_dir: Path = DEFAULT_OUT_DIR,
    cache_dir: Path = RAW_CACHE_V2_DIR,
    opus_target: int = 12000,
    web_target: int = 16000,
    high_cap: int = 20000,
    base_cap: int = 12000,
    rom_cap: int = 8000,
    stream_workers: int = 10,
    feat_workers: int = 8,
    seed: int = 20261213,
) -> None:
    t0 = time.perf_counter()
    print(
        f"[1/4] Streaming fresh unseen corpora for {len(MINE_NATIVE_LABELS)} priority languages "
        f"(opus={opus_target:,}, web={web_target:,}, workers={stream_workers})...",
        flush=True,
    )
    api = HfApi()
    hplt_dirs = _discover_hplt2_dirs(api)

    raw_by_lang: dict[str, list[tuple[str, str, str]]] = {}
    with ThreadPoolExecutor(max_workers=stream_workers) as ex:
        futs = {
            ex.submit(
                _mine_stream_one_lang,
                lbl,
                hplt_dirs,
                cache_dir=cache_dir,
                opus_target=opus_target,
                web_target=web_target,
                seed=seed,
            ): lbl
            for lbl in MINE_NATIVE_LABELS
        }
        for done, fut in enumerate(as_completed(futs), 1):
            lbl, items = fut.result()
            raw_by_lang[lbl] = items
            if done % 10 == 0 or done == len(MINE_NATIVE_LABELS):
                print(
                    f"  [{done:2d}/{len(MINE_NATIVE_LABELS)}] {lbl:10s}: {len(items):6,} raw+cropped candidates ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    print(f"[2/4] Synthesizing romanized boundary candidates & filtering via DecontamIndex ({BENCH_DECONTAM_PATH.name})...", flush=True)
    t_dc = time.perf_counter()
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)
    rng = random.Random(seed)

    # Collect decontaminated candidates as (text, y_id, src, trust)
    candidates: list[tuple[str, int, str, str]] = []
    decontam_dropped = 0
    seen_global: set[str] = set()

    def _try_append(txt: str, lbl: str, src: str, trust: str) -> None:
        nonlocal decontam_dropped
        s = txt.strip()
        if len(s) < 2:
            return
        gk = f"{lbl}\x00{s.casefold()}"
        if gk in seen_global:
            return
        if decontam.is_contaminated(s):
            decontam_dropped += 1
            return
        seen_global.add(gk)
        candidates.append((s, LABEL_TO_ID[lbl], src, trust))

    for lbl in MINE_NATIVE_LABELS:
        for txt, src, trust in raw_by_lang.get(lbl, []):
            _try_append(txt, lbl, src, trust)

    # Also synthesize fresh romanized boundary candidates from the newly streamed native pools
    for rom_lbl in V1_CORE_ROMANIZED_LABELS:
        src_lbl = ROMANIZE_SOURCE_MAP[rom_lbl]
        src_items = raw_by_lang.get(src_lbl, [])
        if not src_items:
            continue
        target_rom_cand = 26000 if rom_lbl in ("rus_Latn", "ara_Latn", "hin_Latn", "urd_Latn") else 14000
        rng.shuffle(src_items)
        added_rom = 0
        for txt, src, _ in src_items:
            if added_rom >= target_rom_cand:
                break
            if len(txt) > 100:
                txt = random_short_crop(txt, rng, min_chars=8, max_chars=70)
            rom_txt = romanize_sample(txt, rom_lbl, rng)
            if len(rom_txt) < 3 or not any(c.isalpha() for c in rom_txt):
                continue
            _try_append(rom_txt, rom_lbl, f"mine_rom_{src}", "high")
            added_rom += 1

    print(
        f"  Prepared {len(candidates):,} clean decontaminated candidates (dropped {decontam_dropped:,} benchmark overlaps) "
        f"in {time.perf_counter()-t_dc:.1f}s",
        flush=True,
    )

    print(f"[3/4] Scoring {len(candidates):,} candidates on GPU with {teacher_ckpt.name}...", flush=True)
    t_sc = time.perf_counter()
    p_gold, pred_id = _score_candidates_gpu(candidates, teacher_ckpt, workers=feat_workers)
    print(f"  Scored {len(candidates):,} candidates in {time.perf_counter()-t_sc:.1f}s", flush=True)

    print("[4/4] Applying Goldilocks anti-poisoning filter & per-class uncertainty caps...", flush=True)
    by_class: dict[int, list[tuple[float, int, str, str]]] = {}
    rejected_too_low = 0
    rejected_too_easy = 0
    for idx, (txt, y, src, trust) in enumerate(candidates):
        pg = float(p_gold[idx])
        pr = int(pred_id[idx])
        lo = 0.02 if trust == "high" else 0.08
        hi = 0.72 if trust == "high" else 0.68
        if pg < lo:
            rejected_too_low += 1
            continue
        if pg > hi:
            rejected_too_easy += 1
            continue
        # Priority score: lower score = picked first.
        # Strongly prioritize actual misclassifications (pr != y) and ultra-short strings (<= 28 chars).
        err_bonus = -0.35 if pr != y else 0.0
        len_bonus = -0.15 if len(txt) <= 14 else (-0.08 if len(txt) <= 30 else 0.0)
        prio = pg + err_bonus + len_bonus
        by_class.setdefault(y, []).append((prio, idx, txt, src))

    id_to_lbl = {v: k for k, v in LABEL_TO_ID.items()}
    rom_set = set(V1_CORE_ROMANIZED_LABELS)
    kept_records: list[dict[str, Any]] = []
    kept_by_lbl: Counter[str] = Counter()

    for y, items in sorted(by_class.items()):
        lbl = id_to_lbl[y]
        if lbl in rom_set:
            cap = 14000 if lbl in ("rus_Latn", "ara_Latn") else rom_cap
        elif lbl in HIGH_CAP_NATIVE:
            cap = high_cap
        else:
            cap = base_cap
        items.sort(key=lambda x: x[0])
        chosen = items[:cap]
        for _, _, txt, src in chosen:
            kind = "romanized" if lbl in rom_set else ("short_crop" if len(txt) <= 26 else "native")
            kept_records.append({"text": txt, "label": lbl, "y": y, "src": src, "kind": kind})
            kept_by_lbl[lbl] += 1

    rng.shuffle(kept_records)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / "hard.jsonl.zst"
    cctx = zstd.ZstdCompressor(level=4)
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as fh, cctx.stream_writer(fh, closefd=False) as comp:
        for rec in kept_records:
            comp.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    tmp.replace(out_path)

    manifest = {
        "teacher_ckpt": str(teacher_ckpt),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "total_candidates_scored": len(candidates),
        "decontam_dropped": decontam_dropped,
        "rejected_likely_mislabel_low_pgold": rejected_too_low,
        "rejected_too_easy_high_pgold": rejected_too_easy,
        "kept_total": len(kept_records),
        "kept_classes": len(kept_by_lbl),
        "file_bytes": out_path.stat().st_size,
        "kept_by_label": dict(sorted(kept_by_lbl.items())),
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Done in {manifest['elapsed_sec']}s! Kept {len(kept_records):,} Goldilocks hard examples "
        f"({out_path.stat().st_size/1e6:.1f} MB) across {len(kept_by_lbl)} classes | "
        f"Rejected: {rejected_too_low:,} low-p(gold) mislabels, {rejected_too_easy:,} easy samples.",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Goldilocks Active Learning hard-example miner.")
    parser.add_argument("--teacher-ckpt", type=Path, default=DEFAULT_TEACHER_CKPT)
    parser.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    parser.add_argument("--opus-target", type=int, default=12000)
    parser.add_argument("--web-target", type=int, default=16000)
    parser.add_argument("--high-cap", type=int, default=20000)
    parser.add_argument("--base-cap", type=int, default=12000)
    parser.add_argument("--rom-cap", type=int, default=8000)
    parser.add_argument("--stream-workers", type=int, default=10)
    parser.add_argument("--feat-workers", type=int, default=8)
    args = parser.parse_args()
    mine_hard_examples(
        teacher_ckpt=args.teacher_ckpt,
        out_dir=args.out_dir,
        opus_target=args.opus_target,
        web_target=args.web_target,
        high_cap=args.high_cap,
        base_cap=args.base_cap,
        rom_cap=args.rom_cap,
        stream_workers=args.stream_workers,
        feat_workers=args.feat_workers,
    )


if __name__ == "__main__":
    main()
