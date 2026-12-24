"""Source-disjoint, decontaminated training corpus builder for lect (Phase 2A scale_v2).

Streams bounded Parquet row-groups over HTTP Range directly from Hugging Face CDN
across 95 native languages, applies script purity guards and frozen LectBench
DecontamIndex filtering, then synthesizes multi-scale short crops, orthographic
perturbations, 25 informal romanizations (incl. 14 South Asian languages),
hard-negative loanword/code-switch mixes, and diverse zxx/und noise.

Usage:
    uv run --group bench --group train python -m train.data_pipeline --out train/data/scale_v2 --preset scale_v2
"""

from __future__ import annotations

import argparse
import io
import json
import random
import re
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from typing import Any

import pyarrow.parquet as pq
import requests
import zstandard as zstd
from huggingface_hub import HfApi

from bench.decontam import DecontamIndex, normalize_text
from bench.taxonomy import V1_CORE_NATIVE_LABELS, V1_CORE_ROMANIZED_LABELS
from train.augment import (
    apply_orthography_aug,
    generate_und_sample,
    generate_zxx_sample,
    inject_loanword_mix,
    mix_code_switch,
    random_short_crop,
)
from train.romanize import ROMANIZE_SOURCE_MAP, romanize_sample
from train.script_guard import LABEL_TO_ID, passes_native_purity

BENCH_DECONTAM_PATH = Path(__file__).resolve().parents[1] / "bench" / "data" / "frozen" / "decontam_index.json.zst"
RAW_CACHE_V2_DIR = Path(__file__).resolve().parent / "data" / "raw_cache_v2"
RAW_CACHE_V3_DIR = Path(__file__).resolve().parent / "data" / "raw_cache_v3"

# High-confusion close-cousin labels requiring stricter HPLT2 probability guard (>=0.92)
HIGH_PURITY_COUSINS: frozenset[str] = frozenset(
    {
        "ind_Latn", "msa_Latn", "yue_Hant", "zho_Hant", "bos_Latn", "hrv_Latn", "srp_Latn",
        "nno_Latn", "nob_Latn", "dan_Latn", "ukr_Cyrl", "bel_Cyrl", "mkd_Cyrl", "glg_Latn",
        "cat_Latn", "afr_Latn", "asm_Beng", "kur_Arab", "slk_Latn", "ces_Latn",
    }
)

# All 48 close-cousin classes adjudicated by Gemini Task A; exclude raw unverified hard_mined_v2b on these
COUSIN_EXCLUDE_RAW_HARD: frozenset[str] = frozenset(
    {
        "nld_Latn", "afr_Latn", "deu_Latn", "nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "isl_Latn",
        "spa_Latn", "por_Latn", "cat_Latn", "glg_Latn", "ita_Latn",
        "bos_Latn", "hrv_Latn", "srp_Latn", "slv_Latn", "ces_Latn", "slk_Latn", "pol_Latn",
        "rus_Cyrl", "ukr_Cyrl", "bel_Cyrl", "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl",
        "ind_Latn", "msa_Latn", "tgl_Latn", "tur_Latn", "aze_Latn", "uzb_Latn",
        "lav_Latn", "lit_Latn", "est_Latn", "fin_Latn", "xho_Latn", "zul_Latn",
        "ara_Arab", "fas_Arab", "urd_Arab", "kur_Arab", "hin_Deva", "mar_Deva", "nep_Deva",
        "ben_Beng", "asm_Beng", "zho_Hans", "zho_Hant", "yue_Hant",
    }
)

_PUNCT_STRIP_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)

# HPLT v2 macro-code aliases (verified against HPLT/HPLT2.0_cleaned: est_Latn and ara_Arab are direct!)
HPLT2_ALIAS: dict[str, str] = {
    "aze_Latn": "azj_Latn",
    "fas_Arab": "pes_Arab",
    "kur_Arab": "ckb_Arab",
    "lav_Latn": "lvs_Latn",
    "mon_Cyrl": "khk_Cyrl",
    "msa_Latn": "zsm_Latn",
    "nep_Deva": "npi_Deva",
    "ori_Orya": "ory_Orya",
    "sqi_Latn": "als_Latn",
    "swa_Latn": "swh_Latn",
    "uzb_Latn": "uzn_Latn",
}

# FineWeb-2 fallback language codes (used for lat_Latn, srp_Latn, and low-yield HPLT2 languages)
FINEWEB2_ALIAS: dict[str, str] = {
    **HPLT2_ALIAS,
    "est_Latn": "ekk_Latn",
    "ara_Arab": "arb_Arab",
    "fas_Arab": "fas_Arab",
    "zho_Hans": "cmn_Hani",
    "zho_Hant": "cmn_Hani",
    "yue_Hant": "yue_Hani",
}

# FineWeb-2 Dialectal Arabic varieties merged into ara_Arab (~30% colloquial coverage)
DIALECTAL_ARABIC_CODES: tuple[str, ...] = ("arz_Arab", "apc_Arab", "ary_Arab", "ars_Arab")

# Map native label -> (opus-100 config, side key inside `translation` struct)
# NOTE: ind_Latn and msa_Latn intentionally omitted from opus-100 because subtitle
# uploads frequently cross-label Indonesian and Malay; they use pure HPLT2 + FineWeb-2 instead.
OPUS100_MAP: dict[str, tuple[str, str]] = {
    "afr_Latn": ("af-en", "af"), "amh_Ethi": ("am-en", "am"), "ara_Arab": ("ar-en", "ar"),
    "asm_Beng": ("as-en", "as"), "aze_Latn": ("az-en", "az"), "bel_Cyrl": ("be-en", "be"),
    "bul_Cyrl": ("bg-en", "bg"), "ben_Beng": ("bn-en", "bn"), "bos_Latn": ("bs-en", "bs"),
    "cat_Latn": ("ca-en", "ca"), "ces_Latn": ("cs-en", "cs"), "cym_Latn": ("cy-en", "cy"),
    "dan_Latn": ("da-en", "da"), "deu_Latn": ("de-en", "de"), "ell_Grek": ("el-en", "el"),
    "eng_Latn": ("de-en", "en"), "epo_Latn": ("en-eo", "eo"), "spa_Latn": ("en-es", "es"),
    "est_Latn": ("en-et", "et"), "eus_Latn": ("en-eu", "eu"), "fas_Arab": ("en-fa", "fa"),
    "fin_Latn": ("en-fi", "fi"), "fra_Latn": ("en-fr", "fr"), "gle_Latn": ("en-ga", "ga"),
    "glg_Latn": ("en-gl", "gl"), "guj_Gujr": ("en-gu", "gu"), "hau_Latn": ("en-ha", "ha"),
    "heb_Hebr": ("en-he", "he"), "hin_Deva": ("en-hi", "hi"), "hrv_Latn": ("en-hr", "hr"),
    "hun_Latn": ("en-hu", "hu"), "hye_Armn": ("en-hy", "hy"),
    "isl_Latn": ("en-is", "is"), "ita_Latn": ("en-it", "it"), "jpn_Jpan": ("en-ja", "ja"),
    "kat_Geor": ("en-ka", "ka"), "kaz_Cyrl": ("en-kk", "kk"), "khm_Khmr": ("en-km", "km"),
    "kan_Knda": ("en-kn", "kn"), "kor_Hang": ("en-ko", "ko"), "kur_Arab": ("en-ku", "ku"),
    "lit_Latn": ("en-lt", "lt"), "lav_Latn": ("en-lv", "lv"), "mkd_Cyrl": ("en-mk", "mk"),
    "mal_Mlym": ("en-ml", "ml"), "mon_Cyrl": ("en-mn", "mn"), "mar_Deva": ("en-mr", "mr"),
    "mlt_Latn": ("en-mt", "mt"), "mya_Mymr": ("en-my", "my"),
    "nob_Latn": ("en-nb", "nb"), "nep_Deva": ("en-ne", "ne"), "nld_Latn": ("en-nl", "nl"),
    "nno_Latn": ("en-nn", "nn"), "ori_Orya": ("en-or", "or"), "pan_Guru": ("en-pa", "pa"),
    "pol_Latn": ("en-pl", "pl"), "por_Latn": ("en-pt", "pt"), "ron_Latn": ("en-ro", "ro"),
    "rus_Cyrl": ("en-ru", "ru"), "sin_Sinh": ("en-si", "si"), "slk_Latn": ("en-sk", "sk"),
    "slv_Latn": ("en-sl", "sl"), "sqi_Latn": ("en-sq", "sq"), "srp_Cyrl": ("en-sr", "sr"),
    "srp_Latn": ("en-sr", "sr"), "swe_Latn": ("en-sv", "sv"), "tam_Taml": ("en-ta", "ta"),
    "tel_Telu": ("en-te", "te"), "tha_Thai": ("en-th", "th"), "tur_Latn": ("en-tr", "tr"),
    "ukr_Cyrl": ("en-uk", "uk"), "urd_Arab": ("en-ur", "ur"), "uzb_Latn": ("en-uz", "uz"),
    "vie_Latn": ("en-vi", "vi"), "xho_Latn": ("en-xh", "xh"), "yor_Latn": ("en-yo", "yo"),
    "zho_Hans": ("en-zh", "zh"), "zul_Latn": ("en-zu", "zu"),
}

PRIORITY_NATIVE: frozenset[str] = frozenset(
    {
        "eng_Latn", "zho_Hans", "zho_Hant", "yue_Hant", "jpn_Jpan", "kor_Hang",
        "ind_Latn", "msa_Latn", "bos_Latn", "hrv_Latn", "srp_Latn", "srp_Cyrl",
        "nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "spa_Latn", "por_Latn",
        "fra_Latn", "deu_Latn", "rus_Cyrl", "ukr_Cyrl", "bul_Cyrl", "mkd_Cyrl",
        "ara_Arab", "fas_Arab", "hin_Deva", "urd_Arab", "ben_Beng", "tam_Taml",
        "tel_Telu", "mar_Deva", "guj_Gujr", "kan_Knda", "mal_Mlym", "pan_Guru",
        "vie_Latn", "tur_Latn", "pol_Latn", "ces_Latn", "slk_Latn", "nld_Latn",
        "ita_Latn", "ell_Grek", "tha_Thai", "tgl_Latn", "ron_Latn", "hun_Latn",
        "fin_Latn", "est_Latn", "cat_Latn", "slv_Latn",
    }
)

DIACRITIC_HEAVY_LATN: frozenset[str] = frozenset(
    {
        "vie_Latn", "fra_Latn", "deu_Latn", "spa_Latn", "por_Latn", "pol_Latn",
        "ces_Latn", "slk_Latn", "tur_Latn", "ron_Latn", "hun_Latn", "hrv_Latn",
        "bos_Latn", "srp_Latn", "slv_Latn", "lit_Latn", "lav_Latn", "est_Latn",
        "cat_Latn", "isl_Latn", "swe_Latn", "dan_Latn", "nob_Latn", "nno_Latn",
        "fin_Latn", "glg_Latn", "mlt_Latn", "aze_Latn", "sqi_Latn", "yor_Latn",
    }
)

_WS_RE = re.compile(r"\s+")
_LEADING_DASH_RE = re.compile(r"^[\-\–\—\•\*\s\"]+")
_SUB_NOISE_RE = re.compile(
    r"(opensubtitles|subtitles by|www\.|http://|https://|\[.*\]|♪|♫)",
    flags=re.IGNORECASE,
)


class HttpRangeFile(io.RawIOBase):
    """Minimal seekable HTTP Range file wrapper for zero-full-download Parquet reading."""

    def __init__(self, url: str, timeout: int = 30, max_bytes: int | None = None) -> None:
        self._timeout = timeout
        self._max_bytes = max_bytes
        self._sess = requests.Session()
        self._sess.headers.update({"User-Agent": "lect-trainer/0.5"})
        head = self._sess.head(url, allow_redirects=True, timeout=timeout)
        head.raise_for_status()
        self.resolved_url = head.url
        self.size = int(head.headers["Content-Length"])
        self.pos = 0
        self.bytes_read = 0

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def seek(self, offset: int, whence: int = 0) -> int:
        if whence == 0:
            self.pos = offset
        elif whence == 1:
            self.pos += offset
        elif whence == 2:
            self.pos = self.size + offset
        self.pos = max(0, min(self.size, self.pos))
        return self.pos

    def tell(self) -> int:
        return self.pos

    def read(self, n: int = -1) -> bytes:
        if n == 0 or self.pos >= self.size:
            return b""
        end = self.size - 1 if n < 0 else min(self.size - 1, self.pos + n - 1)
        expected_len = end - self.pos + 1
        if self._max_bytes is not None and (self.bytes_read + expected_len) > self._max_bytes:
            raise OSError(
                f"HTTP range read budget exceeded ({self.bytes_read + expected_len} > {self._max_bytes} bytes)"
            )
        for attempt in range(3):
            try:
                r = self._sess.get(
                    self.resolved_url,
                    headers={"Range": f"bytes={self.pos}-{end}"},
                    timeout=self._timeout,
                )
                r.raise_for_status()
                if r.status_code == 206:
                    cr = r.headers.get("Content-Range", "")
                    m = re.match(r"^bytes\s+(\d+)-(\d+)/(\d+|\*)$", cr.strip())
                    if not m or int(m.group(1)) != self.pos or int(m.group(2)) != end:
                        raise OSError(
                            f"Unexpected Content-Range header {cr!r} for bytes={self.pos}-{end}"
                        )
                    data = r.content
                elif r.status_code == 200 and self.pos == 0 and end == self.size - 1:
                    data = r.content
                else:
                    raise OSError(
                        f"Expected HTTP 206 Partial Content for bytes={self.pos}-{end}, got {r.status_code}"
                    )
                if len(data) != expected_len:
                    raise OSError(
                        f"Range length mismatch for bytes={self.pos}-{end}: got {len(data)}, expected {expected_len}"
                    )
                self.pos += len(data)
                self.bytes_read += len(data)
                return data
            except requests.RequestException:
                if attempt == 2:
                    raise
                time.sleep(1.0 * (attempt + 1))
        return b""

    def readinto(self, b: bytearray | memoryview) -> int:  # type: ignore[override]
        data = self.read(len(b))
        n = len(data)
        b[:n] = data
        return n

    def close(self) -> None:
        self._sess.close()
        super().close()


def _stream_opus100_parquet(
    cfg: str,
    side: str,
    label: str,
    target_count: int,
    *,
    max_bytes: int = 45 * 1024 * 1024,
) -> list[str]:
    url = f"https://huggingface.co/datasets/Helsinki-NLP/opus-100/resolve/main/{cfg}/train-00000-of-00001.parquet"
    collected: list[str] = []
    seen: set[str] = set()
    try:
        f = HttpRangeFile(url, max_bytes=max_bytes)
    except requests.RequestException:
        return []
    try:
        pf = pq.ParquetFile(f)
        for rg in range(pf.num_row_groups):
            if len(collected) >= target_count or f.bytes_read >= max_bytes:
                break
            tbl = pf.read_row_group(rg, columns=["translation"])
            for item in tbl["translation"].to_pylist():
                if not isinstance(item, dict):
                    continue
                raw = item.get(side, "")
                if not raw or _SUB_NOISE_RE.search(raw):
                    continue
                s = _WS_RE.sub(" ", _LEADING_DASH_RE.sub("", raw.strip())).strip()
                if len(s) < 2 or len(s) > 220:
                    continue
                if not passes_native_purity(s, label, strict_web=False):
                    continue
                key = s.casefold()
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


def _stream_web_parquet(
    url: str,
    label: str,
    target_count: int,
    *,
    score_col: str | None = "prob",
    min_score: float = 0.85,
    max_bytes: int = 85 * 1024 * 1024,
    seen: set[str] | None = None,
    return_doc_ids: bool = False,
) -> list[Any]:
    collected: list[Any] = []
    seen_local = seen if seen is not None else set()
    try:
        f = HttpRangeFile(url, max_bytes=max_bytes)
    except requests.RequestException:
        return []
    try:
        pf = pq.ParquetFile(f)
        avail = set(pf.schema_arrow.names)
        cols = ["text"]
        if score_col and score_col in avail:
            cols.append(score_col)

        doc_counter = 0
        for rg in range(pf.num_row_groups):
            if len(collected) >= target_count or f.bytes_read >= max_bytes:
                break
            tbl = pf.read_row_group(rg, columns=cols)
            texts = tbl["text"].to_pylist()
            scores = tbl[score_col].to_pylist() if (score_col and score_col in cols) else [None] * len(texts)
            for doc_text, sc in zip(texts, scores, strict=False):
                doc_counter += 1
                if not doc_text:
                    continue
                if sc is not None:
                    val = float(sc[0]) if isinstance(sc, list) and sc else float(sc)
                    if val < min_score:
                        continue
                doc_id = f"rg{rg}_d{doc_counter}"
                taken_doc = 0
                for para in str(doc_text).splitlines():
                    para = _WS_RE.sub(" ", para).strip()
                    if len(para) < 10:
                        continue
                    if len(para) > 360:
                        cut = para.rfind(" ", 180, 360)
                        para = para[: cut if cut > 0 else 320].strip()
                    if not passes_native_purity(para, label, strict_web=True):
                        continue
                    key = para[:120].casefold()
                    if key in seen_local:
                        continue
                    seen_local.add(key)
                    collected.append((para, doc_id) if return_doc_ids else para)
                    taken_doc += 1
                    if len(collected) >= target_count:
                        return collected
                    if taken_doc >= 5:
                        break
    except (requests.RequestException, OSError, ValueError):
        pass
    finally:
        f.close()
    return collected


def _discover_hplt2_dirs(api: HfApi) -> dict[str, list[str]]:
    """Map base HPLT2 lang_Script -> sorted list of directory names in HPLT/HPLT2.0_cleaned."""
    root_dirs = sorted(
        x.path
        for x in api.list_repo_tree("HPLT/HPLT2.0_cleaned", repo_type="dataset")
        if "/" not in x.path and not x.path.startswith(".")
    )
    mapping: dict[str, list[str]] = {}
    for d in root_dirs:
        parts = d.split("_")
        if len(parts) >= 2:
            base = f"{parts[0]}_{parts[1]}"
            mapping.setdefault(base, []).append(d)
    return mapping


def _list_parquets_in_hplt(api: HfApi, dir_name: str, limit: int = 2) -> list[str]:
    try:
        items = list(api.list_repo_tree("HPLT/HPLT2.0_cleaned", path_in_repo=dir_name, repo_type="dataset"))
    except Exception:  # noqa: BLE001
        return []
    return sorted(x.path for x in items if x.path.endswith(".parquet"))[:limit]


def _write_raw_cache(path: Path, rows: list[dict[str, str]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=5)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh, cctx.stream_writer(fh, closefd=False) as comp:
        for row in rows:
            comp.write((json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    tmp.replace(path)


def _read_raw_cache(path: Path) -> list[dict[str, str]]:
    dctx = zstd.ZstdDecompressor()
    rows: list[dict[str, str]] = []
    with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def fetch_native_language(
    label: str,
    hplt_dirs: dict[str, list[str]],
    *,
    cache_dir: Path,
    base_target: int,
    priority_target: int,
    force_refresh: bool = False,
) -> tuple[str, list[dict[str, str]]]:
    cache_path = cache_dir / f"{label}.jsonl.zst"
    target = priority_target if label in PRIORITY_NATIVE else base_target
    if cache_path.exists() and not force_refresh:
        cached = _read_raw_cache(cache_path)
        if len(cached) >= int(target * 0.80):
            return label, cached

    rows: list[dict[str, str]] = []
    seen_keys: set[str] = set()
    spoken_target = int(target * 0.38)

    # 1. Conversational / parallel short sentences from OPUS-100
    # Exclude pairs with severe OpenSubtitles/KDE cross-labeling identified by Gemini Task A audit
    opus_skip = {"bos_Latn", "nno_Latn", "ukr_Cyrl", "glg_Latn"}
    if label in OPUS100_MAP and label not in opus_skip:
        cfg, side = OPUS100_MAP[label]
        lines = _stream_opus100_parquet(cfg, side, label, spoken_target)
        for s in lines:
            k = s[:120].casefold()
            if k not in seen_keys:
                seen_keys.add(k)
                rows.append({"text": s, "src": "opus100"})

    # 1B. Dialectal Arabic supplement from FineWeb-2 (Egyptian/Levantine/Darija/Gulf -> colloquial Arabic & Arabizi)
    if label == "ara_Arab":
        per_dial = max(2500, int(target * 0.30) // len(DIALECTAL_ARABIC_CODES))
        for dcode in DIALECTAL_ARABIC_CODES:
            d_url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/{dcode}/train/000_00000.parquet"
            d_lines = _stream_web_parquet(
                d_url,
                "ara_Arab",
                per_dial,
                score_col="language_score",
                min_score=0.82,
                seen=seen_keys,
                return_doc_ids=True,
            )
            for s, did in d_lines:
                rows.append({"text": s, "src": f"fineweb2_{dcode}", "doc_id": f"fw2_{dcode}_{did}"})

    # 2. Clean web prose from HPLT2 (multi-shard capable)
    min_sc = 0.92 if label in HIGH_PURITY_COUSINS else 0.86

    if label not in ("lat_Latn", "srp_Latn"):
        hplt_key = HPLT2_ALIAS.get(label, label)
        dirs = hplt_dirs.get(hplt_key, [])
        if dirs:
            api = HfApi()
            # Pull up to 3 shards across dirs if needed
            pq_paths: list[str] = []
            for d in dirs[:3]:
                pq_paths.extend(_list_parquets_in_hplt(api, d, limit=3))
                if len(pq_paths) >= 3:
                    break
            for pq_idx, pq_path in enumerate(pq_paths[:3]):
                need = target - len(rows)
                if need <= 0:
                    break
                url = f"https://huggingface.co/datasets/HPLT/HPLT2.0_cleaned/resolve/main/{pq_path}"
                lines = _stream_web_parquet(
                    url,
                    label,
                    need,
                    score_col="prob",
                    min_score=min_sc,
                    seen=seen_keys,
                    return_doc_ids=True,
                )
                for s, did in lines:
                    rows.append({"text": s, "src": "hplt2", "doc_id": f"hplt_{pq_idx}_{did}"})

    # 3. FineWeb-2 fallback for lat_Latn, srp_Latn, or any low-yield HPLT2 language (e.g. mon_Cyrl)
    if len(rows) < int(target * 0.85):
        fw_code = FINEWEB2_ALIAS.get(label, label)
        fw_url = f"https://huggingface.co/datasets/HuggingFaceFW/fineweb-2/resolve/main/data/{fw_code}/train/000_00000.parquet"
        fw_min = 0.72 if label in ("srp_Latn", "mon_Cyrl") else 0.82
        need = target - len(rows)
        lines = _stream_web_parquet(
            fw_url,
            label,
            need,
            score_col="language_score",
            min_score=fw_min,
            seen=seen_keys,
            return_doc_ids=True,
        )
        for s, did in lines:
            rows.append({"text": s, "src": "fineweb2", "doc_id": f"fw2_{did}"})

    _write_raw_cache(cache_path, rows)
    return label, rows


def _write_jsonl_zst(path: Path, records: list[dict[str, Any]]) -> dict[str, int]:
    path.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=4)
    tmp = path.with_suffix(".tmp")
    with tmp.open("wb") as fh, cctx.stream_writer(fh, closefd=False) as comp:
        for rec in records:
            comp.write((json.dumps(rec, ensure_ascii=False, separators=(",", ":")) + "\n").encode("utf-8"))
    tmp.replace(path)
    return {"count": len(records), "file_bytes": path.stat().st_size}


def _load_jsonl_zst(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    if not path.exists():
        return rows
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _rom_colloquial_jitter(text: str, rng: random.Random) -> str:
    """Apply light realistic phone-keyboard spelling jitter to a colloquial romanization."""
    s = _PUNCT_STRIP_RE.sub("", text).strip().lower()
    if len(s) < 6:
        return s
    # Mild vowel/double-letter variation common on WhatsApp keyboards
    if rng.random() < 0.5:
        s = re.sub(r"([aeiou])\1+", r"\1", s)
    else:
        s = re.sub(r"\b(aa|ee|oo)", lambda m: m.group(1)[0], s)
    return " ".join(s.split())


def split_rows_doc_disjoint(
    clean_rows: list[dict[str, str]],
    *,
    dev_ratio: float = 0.025,
    rng: random.Random,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Split rows into (dev_rows, train_rows) keeping all paragraphs from the same doc_id together.

    Also guards tiny classes (<=50 rows) so train_rows is never left empty.
    """
    n_total = len(clean_rows)
    if n_total == 0:
        return [], []
    if n_total == 1:
        return [], list(clean_rows)

    groups_map: dict[str, list[dict[str, str]]] = {}
    for idx, r in enumerate(clean_rows):
        did = r.get("doc_id")
        gkey = f"doc:{did}" if did else f"row:{idx}"
        groups_map.setdefault(gkey, []).append(r)

    groups = list(groups_map.values())
    rng.shuffle(groups)
    if len(groups) == 1:
        return [], list(clean_rows)

    if n_total <= 50:
        target_dev = max(1, min(n_total - 1, round(n_total * 0.2)))
    else:
        target_dev = max(40, min(1200, int(n_total * dev_ratio)))
        target_dev = min(target_dev, n_total - max(1, int(n_total * 0.5)))
    max_dev = max(1, n_total // 2)

    dev_rows: list[dict[str, str]] = []
    train_rows: list[dict[str, str]] = []
    for gi, grp in enumerate(groups):
        remaining_groups = len(groups) - gi - 1
        if (
            len(dev_rows) < target_dev
            and (len(dev_rows) + len(grp) <= max_dev or len(dev_rows) == 0)
            and (len(train_rows) > 0 or remaining_groups > 0)
        ):
            dev_rows.extend(grp)
        else:
            train_rows.extend(grp)
    return dev_rows, train_rows


def split_dev_select_cal(
    dev_records: list[dict[str, Any]],
    *,
    seed: int = 20261212,
) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Deterministically split dev_records 50/50 stratified by (label, kind) into (val_select, val_cal)."""
    rng = random.Random(seed)
    buckets: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for rec in dev_records:
        key = (str(rec.get("label", "")), str(rec.get("kind", "")))
        buckets.setdefault(key, []).append(rec)
    val_select: list[dict[str, Any]] = []
    val_cal: list[dict[str, Any]] = []
    for key in sorted(buckets):
        grp = list(buckets[key])
        rng.shuffle(grp)
        mid = len(grp) // 2
        if len(grp) == 1:
            val_select.append(grp[0])
        else:
            val_select.extend(grp[:mid])
            val_cal.extend(grp[mid:])
    rng.shuffle(val_select)
    rng.shuffle(val_cal)
    return val_select, val_cal


def build_corpus(
    out_dir: Path,
    *,
    cache_dir: Path = RAW_CACHE_V2_DIR,
    base_target: int = 32000,
    priority_target: int = 52000,
    romanized_target: int = 28000,
    zxx_target: int = 200000,
    und_target: int = 36000,
    short_crop_prob: float = 0.28,
    dev_ratio: float = 0.025,
    workers: int = 10,
    seed: int = 20261212,
    force_refresh: bool = False,
    refresh_labels: set[str] | None = None,
    hard_mined_path: Path | None = None,
    hard_cap_ratio: float = 1.0,
    exclude_cousin_hard: bool = False,
    gemini_dir: Path | None = None,
    gemini_v03_dir: Path | None = None,
    gemini_v04_dir: Path | None = None,
    gemini_v05_dir: Path | None = None,
) -> None:
    t0 = time.perf_counter()
    refresh_set = refresh_labels or set()
    print(
        f"[1/4] Streaming source-disjoint corpora for {len(V1_CORE_NATIVE_LABELS)} native languages "
        f"(base={base_target:,}, priority={priority_target:,}, workers={workers})...",
        flush=True,
    )
    api = HfApi()
    hplt_dirs = _discover_hplt2_dirs(api)
    print(f"  Discovered {len(hplt_dirs)} HPLT2 language buckets in {time.perf_counter() - t0:.1f}s", flush=True)

    raw_by_label: dict[str, list[dict[str, str]]] = {}
    with ThreadPoolExecutor(max_workers=workers) as ex:
        futs = {
            ex.submit(
                fetch_native_language,
                lbl,
                hplt_dirs,
                cache_dir=cache_dir,
                base_target=base_target,
                priority_target=priority_target,
                force_refresh=force_refresh or (lbl in refresh_set),
            ): lbl
            for lbl in V1_CORE_NATIVE_LABELS
        }
        for done, fut in enumerate(as_completed(futs), 1):
            lbl, rows = fut.result()
            raw_by_label[lbl] = rows
            if done % 10 == 0 or done == len(V1_CORE_NATIVE_LABELS) or len(rows) < 8000:
                print(
                    f"  [{done:2d}/{len(V1_CORE_NATIVE_LABELS)}] {lbl:10s}: {len(rows):6,} lines ({time.perf_counter()-t0:.1f}s)",
                    flush=True,
                )

    print(f"[2/4] Loading frozen DecontamIndex from {BENCH_DECONTAM_PATH}...", flush=True)
    t_dc = time.perf_counter()
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)
    print(
        f"  Loaded {len(decontam.exact_hashes):,} exact + {len(decontam.shingle_hashes):,} shingle hashes "
        f"in {time.perf_counter() - t_dc:.1f}s",
        flush=True,
    )

    print("[3/4] Decontaminating raw lines & splitting source-disjoint train/dev pools...", flush=True)
    rng = random.Random(seed)
    train_pool: dict[str, list[dict[str, str]]] = {}
    dev_pool: dict[str, list[dict[str, str]]] = {}
    decontam_dropped_raw = 0
    total_raw_checked = 0

    dirty_exclusions: set[tuple[str, str]] = set()
    for gdir, fname, tag in (
        (gemini_v04_dir, "task_c_audit_dirty_exclusions.jsonl.zst", "v0.4"),
        (gemini_v05_dir, "wave1_audit_dirty_exclusions.jsonl.zst", "v0.5"),
    ):
        if gdir is not None and (gdir / fname).exists():
            before_excl = len(dirty_exclusions)
            for rec in _load_jsonl_zst(gdir / fname):
                dirty_exclusions.add((str(rec["raw_label"]), str(rec["text"]).strip().casefold()))
            print(
                f"  Loaded {len(dirty_exclusions) - before_excl:,} Gemini {tag} audited dirty-label exclusions.",
                flush=True,
            )

    dirty_dropped_raw = 0
    for lbl in sorted(V1_CORE_NATIVE_LABELS):
        rows = raw_by_label.get(lbl, [])
        clean_rows: list[dict[str, str]] = []
        for r in rows:
            total_raw_checked += 1
            if dirty_exclusions and (lbl, r["text"].strip().casefold()) in dirty_exclusions:
                dirty_dropped_raw += 1
                continue
            if decontam.is_contaminated(r["text"]):
                decontam_dropped_raw += 1
                continue
            clean_rows.append(r)
        dev_rows_l, train_rows_l = split_rows_doc_disjoint(clean_rows, dev_ratio=dev_ratio, rng=rng)
        dev_pool[lbl] = dev_rows_l
        train_pool[lbl] = train_rows_l

    print(
        f"  Checked {total_raw_checked:,} raw lines -> dropped {decontam_dropped_raw:,} contaminated "
        f"+ {dirty_dropped_raw:,} audited dirty labels in {time.perf_counter()-t_dc:.1f}s",
        flush=True,
    )

    print(f"[4/4] Building 122-class train & dev splits ({len(V1_CORE_ROMANIZED_LABELS)} romanized targets)...", flush=True)
    t_gen = time.perf_counter()
    decontam_dropped_gen = 0

    # Pre-split Gemini curated datasets strictly 92% train / 8% dev BEFORE generating any multi-scale views
    gemini_a_train: list[dict[str, Any]] = []
    gemini_a_dev: list[dict[str, Any]] = []
    gemini_b_train: list[dict[str, Any]] = []
    gemini_b_dev: list[dict[str, Any]] = []
    gemini_c_train: list[dict[str, Any]] = []
    gemini_c_dev: list[dict[str, Any]] = []
    gemini_v03_cousin_train: list[dict[str, Any]] = []
    gemini_v03_cousin_dev: list[dict[str, Any]] = []
    gemini_v03_code_train: list[dict[str, Any]] = []
    gemini_v03_code_dev: list[dict[str, Any]] = []
    gemini_v04_lex_train: list[dict[str, Any]] = []
    gemini_v04_lex_dev: list[dict[str, Any]] = []
    gemini_v04_gap_train: list[dict[str, Any]] = []
    gemini_v04_gap_dev: list[dict[str, Any]] = []
    gemini_v05_und_train: list[dict[str, Any]] = []
    gemini_v05_und_dev: list[dict[str, Any]] = []
    gemini_v05_ent_train: list[dict[str, Any]] = []
    gemini_v05_ent_dev: list[dict[str, Any]] = []
    gemini_rom_train_counts: Counter[str] = Counter()

    def _split_gemini(rows: list[dict[str, Any]], dev_frac: float = 0.08) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
        by_l: dict[str, list[dict[str, Any]]] = {}
        seen_local: set[str] = set()
        for r in rows:
            s = str(r.get("text", "")).strip()
            lbl_r = r.get("label")
            if lbl_r in LABEL_TO_ID and s:
                k = f"{lbl_r}\t{s.casefold()}"
                if k not in seen_local:
                    seen_local.add(k)
                    by_l.setdefault(lbl_r, []).append(r)
        tr_out: list[dict[str, Any]] = []
        dv_out: list[dict[str, Any]] = []
        for lbl_k in sorted(by_l):
            bucket = by_l[lbl_k]
            rng.shuffle(bucket)
            n_dv = max(4, int(len(bucket) * dev_frac)) if len(bucket) >= 40 else 0
            dv_out.extend(bucket[:n_dv])
            tr_out.extend(bucket[n_dv:])
        return tr_out, dv_out

    rom_combined_raw: list[dict[str, Any]] = []
    adj_combined_raw: list[dict[str, Any]] = []
    if gemini_dir is not None and gemini_dir.exists():
        adj_combined_raw.extend(_load_jsonl_zst(gemini_dir / "task_a_adjudicated.jsonl.zst"))
        rom_combined_raw.extend(_load_jsonl_zst(gemini_dir / "task_b_romanized.jsonl.zst"))
        gemini_c_train, gemini_c_dev = _split_gemini(_load_jsonl_zst(gemini_dir / "task_c_mixed.jsonl.zst"))

    if gemini_v03_dir is not None and gemini_v03_dir.exists():
        rom_combined_raw.extend(_load_jsonl_zst(gemini_v03_dir / "target_a_romanized.jsonl.zst"))
        gemini_v03_cousin_train, gemini_v03_cousin_dev = _split_gemini(
            _load_jsonl_zst(gemini_v03_dir / "target_b_cousins.jsonl.zst")
        )
        gemini_v03_code_train, gemini_v03_code_dev = _split_gemini(
            _load_jsonl_zst(gemini_v03_dir / "target_c_code.jsonl.zst")
        )

    if gemini_v04_dir is not None and gemini_v04_dir.exists():
        if (gemini_v04_dir / "task_a_lexicon.jsonl.zst").exists():
            gemini_v04_lex_train, gemini_v04_lex_dev = _split_gemini(
                _load_jsonl_zst(gemini_v04_dir / "task_a_lexicon.jsonl.zst")
            )
        if (gemini_v04_dir / "task_b_gaps.jsonl.zst").exists():
            gap_latn_raw: list[dict[str, Any]] = []
            for r in _load_jsonl_zst(gemini_v04_dir / "task_b_gaps.jsonl.zst"):
                if r.get("label") in V1_CORE_ROMANIZED_LABELS:
                    rom_combined_raw.append(r)
                else:
                    gap_latn_raw.append(r)
            gemini_v04_gap_train, gemini_v04_gap_dev = _split_gemini(gap_latn_raw)
        if (gemini_v04_dir / "task_c_audit_gold.jsonl.zst").exists():
            adj_combined_raw.extend(_load_jsonl_zst(gemini_v04_dir / "task_c_audit_gold.jsonl.zst"))

    if gemini_v05_dir is not None and gemini_v05_dir.exists():
        if (gemini_v05_dir / "wave1_audit_gold.jsonl.zst").exists():
            adj_combined_raw.extend(_load_jsonl_zst(gemini_v05_dir / "wave1_audit_gold.jsonl.zst"))
        if (gemini_v05_dir / "wave2_romanized.jsonl.zst").exists():
            rom_combined_raw.extend(_load_jsonl_zst(gemini_v05_dir / "wave2_romanized.jsonl.zst"))
        if (gemini_v05_dir / "wave3_lexicon.jsonl.zst").exists():
            v05_lex_tr, v05_lex_dv = _split_gemini(_load_jsonl_zst(gemini_v05_dir / "wave3_lexicon.jsonl.zst"))
            gemini_v04_lex_train.extend(v05_lex_tr)
            gemini_v04_lex_dev.extend(v05_lex_dv)
        if (gemini_v05_dir / "wave4_cousin_ascii.jsonl.zst").exists():
            v05_w4_tr, v05_w4_dv = _split_gemini(_load_jsonl_zst(gemini_v05_dir / "wave4_cousin_ascii.jsonl.zst"))
            gemini_v04_gap_train.extend(v05_w4_tr)
            gemini_v04_gap_dev.extend(v05_w4_dv)
        if (gemini_v05_dir / "wave5_mixed.jsonl.zst").exists():
            v05_w5_tr, v05_w5_dv = _split_gemini(_load_jsonl_zst(gemini_v05_dir / "wave5_mixed.jsonl.zst"))
            gemini_c_train.extend(v05_w5_tr)
            gemini_c_dev.extend(v05_w5_dv)
        if (gemini_v05_dir / "wave6_noise_entities.jsonl.zst").exists():
            w6_raw = _load_jsonl_zst(gemini_v05_dir / "wave6_noise_entities.jsonl.zst")
            w6_zxx = [r for r in w6_raw if r.get("label") == "zxx_Zxxx"]
            w6_und = [r for r in w6_raw if r.get("label") == "und_Zyyy"]
            w6_ent = [r for r in w6_raw if r.get("label") not in ("zxx_Zxxx", "und_Zyyy")]
            if w6_zxx:
                tr_z, dv_z = _split_gemini(w6_zxx)
                gemini_v03_code_train.extend(tr_z)
                gemini_v03_code_dev.extend(dv_z)
            if w6_und:
                tr_u, dv_u = _split_gemini(w6_und)
                gemini_v05_und_train.extend(tr_u)
                gemini_v05_und_dev.extend(dv_u)
            if w6_ent:
                tr_e, dv_e = _split_gemini(w6_ent)
                gemini_v05_ent_train.extend(tr_e)
                gemini_v05_ent_dev.extend(dv_e)

    if adj_combined_raw:
        gemini_a_train, gemini_a_dev = _split_gemini(adj_combined_raw)

    if rom_combined_raw:
        gemini_b_train, gemini_b_dev = _split_gemini(rom_combined_raw)
        gemini_rom_train_counts = Counter(r["label"] for r in gemini_b_train)

    if (
        gemini_a_train
        or gemini_b_train
        or gemini_c_train
        or gemini_v03_cousin_train
        or gemini_v03_code_train
        or gemini_v04_lex_train
        or gemini_v04_gap_train
    ):
        print(
            f"  Loaded Gemini gold sets: "
            f"Adj={len(gemini_a_train)}/{len(gemini_a_dev)}, "
            f"Rom={len(gemini_b_train)}/{len(gemini_b_dev)} ({len(gemini_rom_train_counts)} targets), "
            f"Mix={len(gemini_c_train)}/{len(gemini_c_dev)}, "
            f"ShortCousin={len(gemini_v03_cousin_train)}/{len(gemini_v03_cousin_dev)}, "
            f"Code={len(gemini_v03_code_train)}/{len(gemini_v03_code_dev)}, "
            f"LexV04={len(gemini_v04_lex_train)}/{len(gemini_v04_lex_dev)}, "
            f"GapV04={len(gemini_v04_gap_train)}/{len(gemini_v04_gap_dev)}",
            flush=True,
        )

    def _build_split(pool: dict[str, list[dict[str, str]]], is_dev: bool) -> list[dict[str, Any]]:
        nonlocal decontam_dropped_gen
        records: list[dict[str, Any]] = []
        scale = 0.025 if is_dev else 1.0

        def _maybe_add(text: str, label: str, src: str, kind: str) -> bool:
            nonlocal decontam_dropped_gen
            s = text.strip()
            if not s:
                return False
            if decontam.is_contaminated(s):
                decontam_dropped_gen += 1
                return False
            records.append({"text": s, "label": label, "y": LABEL_TO_ID[label], "src": src, "kind": kind})
            return True

        # Step 4A: Generate romanized samples with 1:1 replacement budget against Gemini authentic rows
        # so total per-class romanized volume stays balanced (~26k) with zero Latin-native prior bloat!
        rom_n_base = max(350, int(romanized_target * scale)) if is_dev else romanized_target
        rom_samples_by_lang: dict[str, list[str]] = {}
        for rom_lbl in V1_CORE_ROMANIZED_LABELS:
            if not is_dev:
                if rom_lbl in ("rus_Latn", "ara_Latn"):
                    target_total = int(rom_n_base * 1.15)
                elif rom_lbl in ("mkd_Latn", "bul_Latn"):
                    target_total = int(rom_n_base * 0.90)
                else:
                    target_total = rom_n_base
                # Each Gemini rom row contributes ~4 multi-scale views on train; replace rule rows 1:1
                gem_views_est = gemini_rom_train_counts.get(rom_lbl, 0) * 4
                rom_n = max(int(target_total * 0.15), target_total - gem_views_est)
            else:
                rom_n = rom_n_base
            src_lbl = ROMANIZE_SOURCE_MAP[rom_lbl]
            src_rows = pool.get(src_lbl, [])
            if not src_rows:
                continue
            spoken_rows = [r for r in src_rows if r["src"] == "opus100" or r["src"].startswith("fineweb2_a")]
            web_rows = [r for r in src_rows if r["src"] != "opus100" and not r["src"].startswith("fineweb2_a")]
            added = 0
            attempts = 0
            max_attempts = rom_n * 3
            rom_bucket: list[str] = []
            while added < rom_n and attempts < max_attempts:
                attempts += 1
                if spoken_rows and (not web_rows or rng.random() < 0.62):
                    base_row = rng.choice(spoken_rows)
                else:
                    base_row = rng.choice(web_rows or src_rows)
                base_txt = base_row["text"]
                if len(base_txt) > 140:
                    base_txt = random_short_crop(base_txt, rng, min_chars=12, max_chars=90)
                elif rng.random() < 0.30 and len(base_txt) > 10:
                    base_txt = random_short_crop(base_txt, rng, min_chars=3, max_chars=16)
                rom_txt = romanize_sample(base_txt, rom_lbl, rng)
                if len(rom_txt) < 3 or not any(c.isalpha() for c in rom_txt):
                    continue
                if _maybe_add(rom_txt, rom_lbl, f"rom_{base_row['src']}", "romanized"):
                    added += 1
                    if len(rom_bucket) < 1500:
                        rom_bucket.append(rom_txt)
            rom_samples_by_lang[rom_lbl] = rom_bucket

        # Build foreign + romanized loanword token pools (strictly train-only / dev-only)
        foreign_pool = [
            r["text"]
            for lbl in ("eng_Latn", "fra_Latn", "deu_Latn", "spa_Latn", "ita_Latn", "jpn_Jpan")
            for r in pool.get(lbl, [])[:500]
        ]
        rom_loan_pool = [
            t
            for rlbl in ("jpn_Latn", "zho_Latn", "kor_Latn", "ara_Latn", "hin_Latn", "rus_Latn")
            for t in rom_samples_by_lang.get(rlbl, [])[:500]
        ]
        eng_pool = [r["text"] for r in pool.get("eng_Latn", [])[:3000]]
        spa_pool = [r["text"] for r in pool.get("spa_Latn", [])[:2000]]
        hin_rom_pool = rom_samples_by_lang.get("hin_Latn", [])

        # Step 4B: Native classes + multi-scale short crops (1-10 & 11-25) + ortho + loanword hard negatives
        for lbl in sorted(V1_CORE_NATIVE_LABELS):
            rows = pool.get(lbl, [])
            if not rows:
                continue
            ortho_prob = 0.15 if lbl in DIACRITIC_HEAVY_LATN else 0.07
            loan_prob = 0.18 if lbl == "eng_Latn" else (0.08 if lbl in ("fra_Latn", "deu_Latn", "spa_Latn", "ita_Latn", "nld_Latn", "por_Latn") else 0.03)
            for r in rows:
                txt = r["text"]
                src = r["src"]
                records.append({"text": txt, "label": lbl, "y": LABEL_TO_ID[lbl], "src": src, "kind": "native"})

                # Multi-scale short crops (3 buckets: 2-10, 11-25, 26-55 chars)
                if len(txt) > 12 and rng.random() < short_crop_prob:
                    u = rng.random()
                    if u < 0.42:
                        crop = random_short_crop(txt, rng, min_chars=2, max_chars=10)
                    elif u < 0.80:
                        crop = random_short_crop(txt, rng, min_chars=11, max_chars=25)
                    else:
                        crop = random_short_crop(txt, rng, min_chars=26, max_chars=55)
                    if crop and crop != txt and passes_native_purity(crop, lbl, strict_web=False):
                        _maybe_add(crop, lbl, src, "short_crop")

                # Orthographic noise for T5 robustness
                if len(txt) >= 10 and rng.random() < ortho_prob:
                    aug = apply_orthography_aug(txt, lbl, rng)
                    if aug and aug != txt:
                        _maybe_add(aug, lbl, src, "ortho_aug")

                # Loanword / foreign / romanized-loanword injection for T6 matrix robustness
                if len(txt) >= 12 and rng.random() < loan_prob:
                    use_pool = rom_loan_pool if (lbl in ("eng_Latn", "fra_Latn", "deu_Latn", "spa_Latn") and rom_loan_pool and rng.random() < 0.65) else foreign_pool
                    if len(txt) > 40 and rng.random() < 0.60:
                        base_mat = random_short_crop(txt, rng, min_chars=12, max_chars=36)
                    else:
                        base_mat = txt
                    mixed = inject_loanword_mix(base_mat, use_pool, rng)
                    if mixed != base_mat:
                        _maybe_add(mixed, lbl, src, "loanword_mix")

        # Step 4C: Synthetic Hinglish (`hin_Latn` <-> `eng_Latn`) & Spanglish (`spa_Latn` <-> `eng_Latn`) CS
        cs_n = max(400, int(18000 * scale)) if is_dev else 18000
        if hin_rom_pool and eng_pool:
            for _ in range(cs_n):
                h_txt = rng.choice(hin_rom_pool)
                e_txt = rng.choice(eng_pool)
                if rng.random() < 0.55:
                    cs = mix_code_switch(h_txt, e_txt, rng)
                    _maybe_add(cs, "hin_Latn", "synth_cs_hineng", "loanword_mix")
                else:
                    cs = mix_code_switch(e_txt, h_txt, rng)
                    _maybe_add(cs, "eng_Latn", "synth_cs_enghin", "loanword_mix")
        if spa_pool and eng_pool:
            for _ in range(cs_n // 2):
                s_txt = rng.choice(spa_pool)
                e_txt = rng.choice(eng_pool)
                if rng.random() < 0.50:
                    cs = mix_code_switch(s_txt, e_txt, rng)
                    _maybe_add(cs, "spa_Latn", "synth_cs_spaeng", "loanword_mix")
                else:
                    cs = mix_code_switch(e_txt, s_txt, rng)
                    _maybe_add(cs, "eng_Latn", "synth_cs_engspa", "loanword_mix")

        # Step 4D: Special classes zxx_Zxxx (code/logs/URLs/bare domains/emails/plates/gibberish) & und_Zyyy
        zxx_word_pool: list[str] = []
        for wlbl in ("eng_Latn", "spa_Latn", "deu_Latn", "fra_Latn", "ces_Latn", "ita_Latn", "pol_Latn", "nld_Latn"):
            for r in pool.get(wlbl, [])[:400]:
                for tok in r["text"].split()[:6]:
                    if 3 <= len(tok) <= 14 and tok.isascii() and tok.isalpha():
                        zxx_word_pool.append(tok.lower())
        for rlbl in ("zho_Latn", "jpn_Latn"):
            for s_rom in rom_samples_by_lang.get(rlbl, [])[:300]:
                for tok in s_rom.split()[:4]:
                    if 3 <= len(tok) <= 14 and tok.isascii() and tok.isalpha():
                        zxx_word_pool.append(tok.lower())

        zxx_n = max(2500, int(zxx_target * scale)) if is_dev else zxx_target
        for _ in range(zxx_n):
            _maybe_add(generate_zxx_sample(rng, word_pool=zxx_word_pool), "zxx_Zxxx", "procedural_zxx", "zxx")

        und_n = max(600, int(und_target * scale)) if is_dev else und_target
        for _ in range(und_n):
            _maybe_add(generate_und_sample(rng), "und_Zyyy", "procedural_und", "und")

        # Step 4E: Inject Gemini v0.2 + v0.3 gold sets (strict train/dev isolation!)
        ga_rows = gemini_a_dev if is_dev else gemini_a_train
        gb_rows = gemini_b_dev if is_dev else gemini_b_train
        gc_rows = gemini_c_dev if is_dev else gemini_c_train
        gcus_rows = gemini_v03_cousin_dev if is_dev else gemini_v03_cousin_train
        gcod_rows = gemini_v03_code_dev if is_dev else gemini_v03_code_train
        glex_rows = gemini_v04_lex_dev if is_dev else gemini_v04_lex_train
        ggap_rows = gemini_v04_gap_dev if is_dev else gemini_v04_gap_train
        gund_rows = gemini_v05_und_dev if is_dev else gemini_v05_und_train
        gent_rows = gemini_v05_ent_dev if is_dev else gemini_v05_ent_train

        for r in ga_rows:
            s = r["text"].strip()
            lbl = r["label"]
            k_kind = "zxx" if lbl == "zxx_Zxxx" else "short_crop"
            _maybe_add(s, lbl, "gemini_adj", k_kind)
            if not is_dev:
                _maybe_add(s, lbl, "gemini_adj_up", k_kind)
                low = s.lower()
                _maybe_add(low if low != s else _PUNCT_STRIP_RE.sub("", s).strip() or s, lbl, "gemini_adj_var", k_kind)

        for r in gb_rows:
            s = r["text"].strip()
            lbl = r["label"]
            _maybe_add(s, lbl, "gemini_rom", "romanized")
            if not is_dev:
                # 3x additional multi-scale colloquial views (4 views total -> matches 1:1 replacement budget)
                v_clean = _PUNCT_STRIP_RE.sub("", s).strip().lower()
                if len(v_clean) >= 3:
                    _maybe_add(v_clean, lbl, "gemini_rom_clean", "romanized")
                if len(s) >= 18:
                    c_med = random_short_crop(s, rng, min_chars=12, max_chars=36)
                    if len(c_med) >= 4:
                        _maybe_add(c_med, lbl, "gemini_rom_med", "romanized")
                else:
                    _maybe_add(s.lower(), lbl, "gemini_rom_low", "romanized")
                v_jit = _rom_colloquial_jitter(s, rng)
                if len(v_jit) >= 4:
                    _maybe_add(v_jit, lbl, "gemini_rom_jit", "romanized")

        for r in gc_rows:
            s = r["text"].strip()
            lbl = r["label"]
            _maybe_add(s, lbl, "gemini_mix", "loanword_mix")
            if not is_dev:
                _maybe_add(s.lower(), lbl, "gemini_mix_low", "loanword_mix")
                v_np = " ".join(_PUNCT_STRIP_RE.sub(" ", s).split())
                _maybe_add(v_np if len(v_np) >= 4 else s, lbl, "gemini_mix_var", "loanword_mix")

        for r in gcus_rows:
            s = r["text"].strip()
            lbl = r["label"]
            _maybe_add(s, lbl, "gemini_cousin", "short_crop")
            if not is_dev:
                _maybe_add(s.lower(), lbl, "gemini_cousin_low", "short_crop")
                if len(s) >= 18:
                    c_sh = random_short_crop(s, rng, min_chars=8, max_chars=22)
                    if len(c_sh) >= 6:
                        _maybe_add(c_sh, lbl, "gemini_cousin_crop", "short_crop")
                else:
                    _maybe_add(s, lbl, "gemini_cousin_up", "short_crop")

        for r in gcod_rows:
            s = r["text"].strip()
            _maybe_add(s, "zxx_Zxxx", "gemini_code", "zxx")
            if not is_dev:
                _maybe_add(s.lower(), "zxx_Zxxx", "gemini_code_low", "zxx")
                _maybe_add(s, "zxx_Zxxx", "gemini_code_up", "zxx")
                if len(s) >= 36:
                    sl = s[: rng.randint(16, min(68, len(s) - 4))].strip()
                    if len(sl) >= 8:
                        _maybe_add(sl, "zxx_Zxxx", "gemini_code_slice", "zxx")

        for r in glex_rows:
            s = r["text"].strip()
            lbl = r["label"]
            _maybe_add(s, lbl, "gemini_lex_v04", "short_crop")
            if not is_dev:
                # 2nd view with alternate casing (lowercase vs capitalized) for 1-3 word lexical recall
                alt = s.lower() if s != s.lower() else s.capitalize()
                _maybe_add(alt, lbl, "gemini_lex_v04_case", "short_crop")

        for r in ggap_rows:
            s = r["text"].strip()
            lbl = r["label"]
            _maybe_add(s, lbl, "gemini_gap_v04", "short_crop")
            if not is_dev:
                _maybe_add(s.lower(), lbl, "gemini_gap_v04_low", "short_crop")
                if len(s) >= 18:
                    c_sh = random_short_crop(s, rng, min_chars=8, max_chars=26)
                    if len(c_sh) >= 6:
                        _maybe_add(c_sh, lbl, "gemini_gap_v04_crop", "short_crop")
                else:
                    _maybe_add(s, lbl, "gemini_gap_v04_up", "short_crop")

        for r in gund_rows:
            s = r["text"].strip()
            _maybe_add(s, "und_Zyyy", "gemini_und_v05", "und")
            if not is_dev:
                _maybe_add(s.lower(), "und_Zyyy", "gemini_und_v05_low", "und")

        for r in gent_rows:
            s = r["text"].strip()
            lbl = r["label"]
            _maybe_add(s, lbl, "gemini_ent_v05", "native")
            if not is_dev:
                _maybe_add(s.lower(), lbl, "gemini_ent_v05_low", "native")

        rng.shuffle(records)
        return records

    train_records = _build_split(train_pool, is_dev=False)
    dev_records = _build_split(dev_pool, is_dev=True)

    hard_mined_added = 0
    hard_mined_skipped_cousin = 0
    hard_mined_capped = 0
    if hard_mined_path is not None and hard_mined_path.exists():
        print(
            f"  Merging Goldilocks hard-mined examples from {hard_mined_path} "
            f"(cap_ratio={hard_cap_ratio:.2%}, exclude_cousins={exclude_cousin_hard})...",
            flush=True,
        )
        base_counts = Counter(r["label"] for r in train_records)
        per_lbl_added: Counter[str] = Counter()
        raw_hard = _load_jsonl_zst(hard_mined_path)
        rng.shuffle(raw_hard)
        for rec in raw_hard:
            txt = str(rec.get("text", "")).strip()
            lbl = str(rec.get("label", ""))
            if not txt or lbl not in LABEL_TO_ID:
                continue
            if exclude_cousin_hard and lbl in COUSIN_EXCLUDE_RAW_HARD:
                hard_mined_skipped_cousin += 1
                continue
            cap_n = int(base_counts[lbl] * hard_cap_ratio)
            if per_lbl_added[lbl] >= cap_n:
                hard_mined_capped += 1
                continue
            if decontam.is_contaminated(txt):
                decontam_dropped_gen += 1
                continue
            train_records.append(
                {
                    "text": txt,
                    "label": lbl,
                    "y": LABEL_TO_ID[lbl],
                    "src": str(rec.get("src", "hard_mined")),
                    "kind": str(rec.get("kind", "short_crop")),
                }
            )
            per_lbl_added[lbl] += 1
            hard_mined_added += 1
        rng.shuffle(train_records)
        print(
            f"  Merged {hard_mined_added:,} symmetrically capped hard examples "
            f"(skipped_cousin={hard_mined_skipped_cousin:,}, capped={hard_mined_capped:,}).",
            flush=True,
        )

    # Final leak guard: verify 0 normalized overlap >= 8 chars between train and dev
    dev_norms = {normalize_text(r["text"]) for r in dev_records if len(normalize_text(r["text"])) >= 8}
    before_train = len(train_records)
    train_records = [r for r in train_records if normalize_text(r["text"]) not in dev_norms]
    cross_dropped = before_train - len(train_records)

    print(f"  Generated {len(train_records):,} train + {len(dev_records):,} dev in {time.perf_counter()-t_gen:.1f}s; writing Zstd JSONL...", flush=True)
    train_stats = _write_jsonl_zst(out_dir / "train.jsonl.zst", train_records)
    dev_stats = _write_jsonl_zst(out_dir / "dev.jsonl.zst", dev_records)
    val_select_records, val_cal_records = split_dev_select_cal(dev_records, seed=seed + 17)
    val_select_stats = _write_jsonl_zst(out_dir / "val_select.jsonl.zst", val_select_records)
    val_cal_stats = _write_jsonl_zst(out_dir / "val_cal.jsonl.zst", val_cal_records)

    label_counts_train = Counter(r["label"] for r in train_records)
    label_counts_dev = Counter(r["label"] for r in dev_records)
    kind_counts_train = Counter(r["kind"] for r in train_records)

    manifest = {
        "name": out_dir.name,
        "seed": seed,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "num_classes_present": len(label_counts_train),
        "train": train_stats,
        "dev": dev_stats,
        "val_select": val_select_stats,
        "val_cal": val_cal_stats,
        "decontam_dropped_raw": decontam_dropped_raw,
        "decontam_dropped_generated": decontam_dropped_gen,
        "hard_mined_added": hard_mined_added,
        "train_dev_cross_dropped": cross_dropped,
        "train_by_kind": dict(sorted(kind_counts_train.items())),
        "min_class_train": min(label_counts_train.items(), key=lambda x: x[1]),
        "max_class_train": max(label_counts_train.items(), key=lambda x: x[1]),
        "train_by_label": dict(sorted(label_counts_train.items())),
        "dev_by_label": dict(sorted(label_counts_dev.items())),
    }
    (out_dir / "MANIFEST.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"Done in {manifest['elapsed_sec']}s! Train: {train_stats['count']:,} ({train_stats['file_bytes']/1e6:.1f} MB) | "
        f"Dev: {dev_stats['count']:,} ({dev_stats['file_bytes']/1e6:.1f} MB) | "
        f"Classes: {manifest['num_classes_present']}/{len(LABEL_TO_ID)} | "
        f"Min class: {manifest['min_class_train']} | Decontam dropped: {decontam_dropped_raw + decontam_dropped_gen:,}",
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Build source-disjoint decontaminated lect corpus.")
    parser.add_argument("--out", type=Path, default=Path(__file__).resolve().parent / "data" / "scale_v4")
    parser.add_argument("--preset", choices=["pilot", "scale_v2", "scale_v2b", "scale_v3", "scale_v4", "scale_v5", "scale_v6"], default="scale_v6")
    parser.add_argument("--cache-dir", type=Path, default=None)
    parser.add_argument("--base-target", type=int, default=None)
    parser.add_argument("--priority-target", type=int, default=None)
    parser.add_argument("--romanized-target", type=int, default=None)
    parser.add_argument("--zxx-target", type=int, default=None)
    parser.add_argument("--und-target", type=int, default=None)
    parser.add_argument("--short-crop-prob", type=float, default=None)
    parser.add_argument("--workers", type=int, default=10)
    parser.add_argument("--force-refresh", action="store_true")
    parser.add_argument("--refresh-labels", nargs="*", default=[])
    parser.add_argument("--hard-mined", type=Path, default=None)
    parser.add_argument("--hard-cap-ratio", type=float, default=0.05)
    parser.add_argument("--exclude-cousin-hard", action="store_true")
    parser.add_argument("--gemini-dir", type=Path, default=None)
    parser.add_argument("--gemini-v03-dir", type=Path, default=None)
    parser.add_argument("--gemini-v04-dir", type=Path, default=None)
    parser.add_argument("--gemini-v05-dir", type=Path, default=None)
    args = parser.parse_args()

    if args.preset == "pilot":
        defaults = {"base_target": 12000, "priority_target": 18000, "romanized_target": 18000, "zxx_target": 36000, "und_target": 10000, "short_crop_prob": 0.28, "cache_dir": RAW_CACHE_V2_DIR}
    elif args.preset == "scale_v2":
        defaults = {"base_target": 30000, "priority_target": 50000, "romanized_target": 28000, "zxx_target": 160000, "und_target": 36000, "short_crop_prob": 0.28, "cache_dir": RAW_CACHE_V2_DIR}
    elif args.preset == "scale_v2b":
        defaults = {"base_target": 30000, "priority_target": 50000, "romanized_target": 28000, "zxx_target": 200000, "und_target": 36000, "short_crop_prob": 0.28, "cache_dir": RAW_CACHE_V2_DIR}
    elif args.preset == "scale_v3":
        defaults = {"base_target": 45000, "priority_target": 68000, "romanized_target": 26000, "zxx_target": 220000, "und_target": 40000, "short_crop_prob": 0.34, "cache_dir": RAW_CACHE_V3_DIR}
    else:
        defaults = {"base_target": 45000, "priority_target": 68000, "romanized_target": 26000, "zxx_target": 220000, "und_target": 40000, "short_crop_prob": 0.36, "cache_dir": RAW_CACHE_V3_DIR}

    build_corpus(
        args.out,
        cache_dir=args.cache_dir or defaults["cache_dir"],
        base_target=args.base_target or defaults["base_target"],
        priority_target=args.priority_target or defaults["priority_target"],
        romanized_target=args.romanized_target or defaults["romanized_target"],
        zxx_target=args.zxx_target or defaults["zxx_target"],
        und_target=args.und_target or defaults["und_target"],
        short_crop_prob=args.short_crop_prob if args.short_crop_prob is not None else defaults["short_crop_prob"],
        workers=args.workers,
        force_refresh=args.force_refresh,
        refresh_labels=set(args.refresh_labels),
        hard_mined_path=args.hard_mined,
        hard_cap_ratio=args.hard_cap_ratio,
        exclude_cousin_hard=args.exclude_cousin_hard or (args.gemini_dir is not None),
        gemini_dir=args.gemini_dir,
        gemini_v03_dir=args.gemini_v03_dir,
        gemini_v04_dir=args.gemini_v04_dir,
        gemini_v05_dir=args.gemini_v05_dir,
    )


if __name__ == "__main__":
    main()
