"""External authoritative LID dataset downloaders and standardized loaders.

All Hugging Face sources pin exact commit revisions for full reproducibility.
Raw archives are cached under `bench/data/raw/` (gitignored) or the local HF cache.
"""

from __future__ import annotations

import csv
import json
import os
import random
import re
import tarfile
import unicodedata
import zipfile
from collections import Counter, defaultdict
from pathlib import Path

import pyarrow.parquet as pq
import requests
from huggingface_hub import hf_hub_download, snapshot_download

from bench.schema import LENGTH_BUCKETS, Sample, compute_length_bucket
from bench.taxonomy import (
    NON_LATIN_NATIVE_LANGS,
    V1_CORE_LABELS,
    canonicalize_general,
    normalize_raw_label,
)

RAW_DIR = Path(__file__).resolve().parent / "data" / "raw"

# Pinned dataset revisions / URLs for reproducibility (LectBench v0.2)
REVISIONS = {
    "flores_plus": ("openlanguagedata/flores_plus", "286d1e920e5ad8cf3a5bbbb5baac111d13d082de"),
    "wili_2018": ("MartinThoma/wili_2018", "12c3a519"),
    "commonlid": ("commoncrawl/CommonLID", "848125552728d584b7adcae253c8b8ceb963cf2e"),
    "chalis": ("michal-tichy/CHALIS", "e4fa744e5aa51f1088573d2e84cb7347c99f62f3"),
    "bhasha": ("ai4bharat/Bhasha-Abhijnaanam", "c54a95d94b76e37760070400fb8dc8f2bb774c04"),
    "udhr": ("cis-lmu/udhr-lid", "194e2dbdb42c444fd452b315be0f15a94c51e5b2"),
    "darija_arabizi": ("elkababi2/Darija-Text-Ar-Arabizi", "787cfc44"),
    "levant_arabizi": ("akhanafer/arabic-to-arabizi", "f554007a"),
    "hsk_pinyin": ("swaption2009/20k-en-zh-translation-pinyin-hsk", "83ae38cb"),
    "lince_hineng": ("HuggMachas/Lince_benchmark_lid_hineng_train_valid", "99f4a26f"),
    "lince_spaeng": ("MateiCv/spa-eng_pos_tagging", "7a9ab548"),
}
TATOEBA_URL = "https://downloads.tatoeba.org/exports/sentences.tar.bz2"

CORE_CANONICAL: frozenset[str] = frozenset(canonicalize_general(x) for x in V1_CORE_LABELS)

# WiLI-2018 originates from Wikipedia subdomain codes, several of which collide with
# ISO 639-3 (notably `als` = Alemannic/Swiss German on Wikipedia, NOT Tosk Albanian!).
WILI_CODE_FIXES: dict[str, str] = {
    "als": "gsw_Latn",
    "zh-yue": "yue_Hant",
    "be-tarask": "bel_Cyrl",
    "nds-nl": "nds_Latn",
    "map-bms": "bms_Latn",
    "roa-tara": "tara_Latn",
    "lzh": "lzh_Hant",
    "cdo": "cdo_Latn",
    "hak": "hak_Latn",
    "nan": "nan_Latn",
    "egl": "egl_Latn",
    "pnb": "pnb_Arab",
    "azb": "azb_Arab",
}

BHASHA_LANG_MAP: dict[str, str] = {
    "Assamese": "asm_Latn",
    "Bangla": "ben_Latn",
    "Bodo": "brx_Latn",
    "Dogri": "doi_Latn",
    "Gujarati": "guj_Latn",
    "Hindi": "hin_Latn",
    "Kannada": "kan_Latn",
    "Kashmiri": "kas_Latn",
    "Konkani": "kok_Latn",
    "Maithili": "mai_Latn",
    "Malayalam": "mal_Latn",
    "Manipuri": "mni_Latn",
    "Marathi": "mar_Latn",
    "Nepali": "nep_Latn",
    "Oriya": "ori_Latn",
    "Punjabi": "pan_Latn",
    "Sanskrit": "san_Latn",
    "Santali": "sat_Latn",
    "Sindhi": "snd_Latn",
    "Tamil": "tam_Latn",
    "Telugu": "tel_Latn",
    "Urdu": "urd_Latn",
}

_PUNCT_SPACE_RE = re.compile(r"\s+([,.;:!?])")


def _dominant_script(text: str) -> tuple[str, float]:
    counts: Counter[str] = Counter()
    for ch in text:
        if not ch.isalpha():
            continue
        name = unicodedata.name(ch, "")
        if "LATIN" in name:
            counts["Latn"] += 1
        elif "CJK" in name or "IDEOGRAPH" in name:
            counts["Hani"] += 1
        elif "HIRAGANA" in name or "KATAKANA" in name:
            counts["Jpan"] += 1
        elif "HANGUL" in name:
            counts["Hang"] += 1
        elif "CYRILLIC" in name:
            counts["Cyrl"] += 1
        elif "ARABIC" in name:
            counts["Arab"] += 1
        elif "HEBREW" in name:
            counts["Hebr"] += 1
        elif "GREEK" in name:
            counts["Grek"] += 1
        elif "DEVANAGARI" in name:
            counts["Deva"] += 1
        elif "THAI" in name:
            counts["Thai"] += 1
        else:
            counts["Other"] += 1
    if not counts:
        return "None", 0.0
    top, cnt = counts.most_common(1)[0]
    return top, cnt / sum(counts.values())


def _download_raw(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=180) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    os.replace(tmp, dest)
    return dest


def _is_core_label(label: str) -> bool:
    return label in V1_CORE_LABELS or canonicalize_general(label) in CORE_CANONICAL


def _stratified_sample_by_length(items: list[Sample], k: int, rng: random.Random) -> list[Sample]:
    """Sample up to k items balanced across length buckets."""
    if len(items) <= k:
        return list(items)
    by_b: dict[str, list[Sample]] = defaultdict(list)
    for it in items:
        by_b[it.length_bucket].append(it)
    for lst in by_b.values():
        rng.shuffle(lst)

    bucket_names = [b[0] for b in LENGTH_BUCKETS if by_b.get(b[0])]
    chosen: list[Sample] = []
    idx_map = {b: 0 for b in bucket_names}
    while len(chosen) < k:
        progressed = False
        for b in bucket_names:
            pos = idx_map[b]
            if pos < len(by_b[b]):
                chosen.append(by_b[b][pos])
                idx_map[b] = pos + 1
                progressed = True
                if len(chosen) >= k:
                    break
        if not progressed:
            break
    return chosen


def load_flores_plus(
    rng: random.Random,
    *,
    core_per_lang: int,
    other_per_lang: int,
) -> tuple[list[Sample], list[str]]:
    """Load FLORES+ devtest (CC BY-SA 4.0) for T1_formal."""
    repo_id, rev = REVISIONS["flores_plus"]
    local_dir = Path(
        snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=rev[:8],
            allow_patterns=["devtest/*.jsonl"],
        )
    )
    devtest_dir = local_dir / "devtest"
    chosen: list[Sample] = []
    all_texts: list[str] = []

    for jsonl_file in sorted(devtest_dir.glob("*.jsonl")):
        stem = jsonl_file.stem
        label = normalize_raw_label(stem)
        if not label:
            continue
        rows: list[Sample] = []
        with jsonl_file.open(encoding="utf-8") as fh:
            for line in fh:
                obj = json.loads(line)
                text = str(obj.get("text", "")).strip()
                if not text:
                    continue
                all_texts.append(text)
                sid = obj.get("id", len(rows))
                rows.append(
                    Sample(
                        id=f"flores:{stem}:{sid}",
                        text=text,
                        label=label,
                        track="T1_formal",
                        subtrack="flores_plus",
                        source="flores_plus",
                        meta={"orig_label": stem, "domain": obj.get("domain", "")},
                    )
                )
        cap = core_per_lang if _is_core_label(label) else other_per_lang
        rng.shuffle(rows)
        chosen.extend(rows[:cap])
    return chosen, all_texts


def load_wili_2018(
    rng: random.Random,
    *,
    core_per_lang: int,
    other_per_lang: int,
) -> tuple[list[Sample], list[str]]:
    """Load WiLI-2018 test split with Wikipedia subdomain code fixes (e.g. als -> gsw_Latn)."""
    repo_id, rev = REVISIONS["wili_2018"]
    pq_path = Path(
        hf_hub_download(
            repo_id,
            "WiLI-2018 dataset/test-00000-of-00001.parquet",
            repo_type="dataset",
            revision=rev[:8],
        )
    )
    table = pq.read_table(pq_path)
    hf_meta = json.loads(table.schema.metadata[b"huggingface"].decode("utf-8"))
    label_names: list[str] = hf_meta["info"]["features"]["label"]["names"]

    sentences = table["sentence"].to_pylist()
    label_ids = table["label"].to_pylist()

    by_lang: dict[str, list[Sample]] = defaultdict(list)
    all_texts: list[str] = []

    for idx, (text_raw, lid) in enumerate(zip(sentences, label_ids)):
        text = str(text_raw or "").strip()
        raw_lang = label_names[int(lid)]
        if not text or not raw_lang:
            continue
        all_texts.append(text)
        label = WILI_CODE_FIXES.get(raw_lang) or normalize_raw_label(raw_lang)
        if not label:
            continue
        by_lang[label].append(
            Sample(
                id=f"wili:{raw_lang}:{idx:06d}",
                text=text,
                label=label,
                track="T1_formal",
                subtrack="wili_2018",
                source="wili_2018",
                meta={"orig_label": raw_lang},
            )
        )

    chosen: list[Sample] = []
    for label in sorted(by_lang):
        rows = by_lang[label]
        cap = core_per_lang if _is_core_label(label) else other_per_lang
        rng.shuffle(rows)
        chosen.extend(rows[:cap])
    return chosen, all_texts


def load_udhr_lid(
    rng: random.Random,
    *,
    per_lang: int,
    core_only: bool = False,
) -> tuple[list[Sample], list[str]]:
    """Load cis-lmu/udhr-lid for T1_formal preserving true ISO 15924 script tags."""
    repo_id, rev = REVISIONS["udhr"]
    csv_path = Path(hf_hub_download(repo_id, "udhr-lid.csv", repo_type="dataset", revision=rev[:8]))
    by_lang: dict[str, list[Sample]] = defaultdict(list)
    all_texts: list[str] = []

    with csv_path.open(encoding="utf-8", newline="") as fh:
        reader = csv.DictReader(fh)
        for idx, row in enumerate(reader):
            text = (row.get("sentence") or "").strip()
            raw_id = (row.get("id") or "").strip()
            if not text or not raw_id:
                continue
            all_texts.append(text)
            label = normalize_raw_label(raw_id)
            if not label:
                continue
            if core_only and not _is_core_label(label):
                continue
            by_lang[label].append(
                Sample(
                    id=f"udhr:{raw_id}:{idx:05d}",
                    text=text,
                    label=label,
                    track="T1_formal",
                    subtrack="udhr_lid",
                    source="udhr_lid",
                    meta={"orig_label": raw_id},
                )
            )

    chosen: list[Sample] = []
    for label in sorted(by_lang):
        rows = by_lang[label]
        rng.shuffle(rows)
        chosen.extend(rows[:per_lang])
    return chosen, all_texts


def load_commonlid(
    rng: random.Random,
    *,
    per_lang: int,
) -> tuple[list[Sample], list[str]]:
    """Load commoncrawl/CommonLID (ACL 2026 noisy web lines) for T2_web."""
    repo_id, rev = REVISIONS["commonlid"]
    local_dir = Path(
        snapshot_download(
            repo_id,
            repo_type="dataset",
            revision=rev[:8],
            allow_patterns=["data/*.jsonl"],
        )
    )
    data_dir = local_dir / "data"
    chosen: list[Sample] = []
    all_texts: list[str] = []

    for jsonl_file in sorted(data_dir.glob("*-commonlid.jsonl")):
        rows: list[Sample] = []
        with jsonl_file.open(encoding="utf-8") as fh:
            for idx, line in enumerate(fh):
                line = line.strip()
                if not line:
                    continue
                obj = json.loads(line)
                text = str(obj.get("text", "")).strip()
                tag = str(obj.get("tag", "")).strip()
                if not text or not tag:
                    continue
                all_texts.append(text)
                if len(text) < 3 or not any(ch.isalpha() for ch in text):
                    continue
                label = normalize_raw_label(tag)
                if not label:
                    continue
                lid = obj.get("line_id") or f"{idx}"
                rows.append(
                    Sample(
                        id=f"commonlid:{tag}:{lid}",
                        text=text,
                        label=label,
                        track="T2_web",
                        subtrack="commonlid",
                        source="commonlid",
                        meta={"orig_label": tag},
                    )
                )
        chosen.extend(_stratified_sample_by_length(rows, per_lang, rng))
    return chosen, all_texts


def load_tatoeba(
    rng: random.Random,
    *,
    per_lang: int,
    max_per_lang_pool: int = 3000,
) -> tuple[list[Sample], list[str]]:
    """Load Tatoeba sentences (CC BY 2.0) for T3_short with native-script purity guard.

    - Dual-script Serbian (`srp`) is tagged accurately as `srp_Latn` or `srp_Cyrl`
      from actual Unicode script content.
    - Non-Latin native languages (including Arabic dialects like `apc`/`arz`/`ary`)
      whose text is >=80% Latin characters are filtered out of T3_short so leaked
      Arabizi or volunteer-mislabeled foreign lines do not corrupt native short eval.
    """
    tar_path = _download_raw(TATOEBA_URL, RAW_DIR / "tatoeba_sentences.tar.bz2")
    reservoirs: dict[tuple[str, str], list[Sample]] = defaultdict(list)
    seen_counts: dict[tuple[str, str], int] = defaultdict(int)
    bucket_cap = max(200, max_per_lang_pool // 4)

    with tarfile.open(tar_path, "r:bz2") as tf:
        member = tf.getmember("sentences.csv")
        fh = tf.extractfile(member)
        assert fh is not None
        for raw_line in fh:
            parts = raw_line.decode("utf-8", errors="replace").rstrip("\r\n").split("\t")
            if len(parts) < 3:
                continue
            sid, lang3, text = parts[0], parts[1].strip(), parts[2].strip()
            if not text or len(text) > 150:
                continue
            label = normalize_raw_label(lang3)
            if not label or not _is_core_label(label):
                continue

            base_lang = label.split("_")[0]
            sc, ratio = _dominant_script(text)
            if base_lang == "srp":
                if sc == "Latn" and ratio >= 0.7:
                    label = "srp_Latn"
                elif sc == "Cyrl" and ratio >= 0.7:
                    label = "srp_Cyrl"
                else:
                    continue
            elif (base_lang in NON_LATIN_NATIVE_LANGS or lang3 in NON_LATIN_NATIVE_LANGS) and sc == "Latn" and ratio >= 0.8:
                # Skip Latin-script romanizations or volunteer mislabels inside native T3_short
                continue

            bucket = compute_length_bucket(text)
            key = (label, bucket)
            seen_counts[key] += 1
            n_seen = seen_counts[key]
            buf = reservoirs[key]
            sample = Sample(
                id=f"tatoeba:{lang3}:{sid}",
                text=text,
                label=label,
                track="T3_short",
                subtrack="tatoeba",
                source="tatoeba",
                meta={"orig_label": lang3},
            )
            if len(buf) < bucket_cap:
                buf.append(sample)
            else:
                j = rng.randrange(n_seen)
                if j < bucket_cap:
                    buf[j] = sample

    by_lang: dict[str, list[Sample]] = defaultdict(list)
    all_texts: list[str] = []
    for (label, _), buf in reservoirs.items():
        for s in buf:
            by_lang[label].append(s)
            all_texts.append(s.text)

    chosen: list[Sample] = []
    for label in sorted(by_lang):
        chosen.extend(_stratified_sample_by_length(by_lang[label], per_lang, rng))
    return chosen, all_texts


def load_bhasha_romanized(
    rng: random.Random,
    *,
    per_lang: int,
) -> tuple[list[Sample], list[str]]:
    """Load real human-romanized Indic sentences from Bhasha-Abhijnaanam (T4_romanized)."""
    repo_id, rev = REVISIONS["bhasha"]
    zip_path = Path(hf_hub_download(repo_id, "bhasha-abhijnaanam.zip", repo_type="dataset", revision=rev[:8]))
    by_lang: dict[str, list[Sample]] = defaultdict(list)
    all_texts: list[str] = []

    with zipfile.ZipFile(zip_path) as zf:
        data = json.load(zf.open("bhasha-abhijnaanam.json"))["data"]

    for idx, row in enumerate(data):
        src = row.get("source", "")
        if src == "Flores-200":
            continue
        rom = (row.get("romanized sentence") or "").strip()
        lang_name = row.get("language", "")
        if not rom or lang_name not in BHASHA_LANG_MAP:
            continue
        all_texts.append(rom)
        label = BHASHA_LANG_MAP[lang_name]
        uid = row.get("unique_identifier") or str(idx)
        by_lang[label].append(
            Sample(
                id=f"bhasha:{label}:{uid}",
                text=rom,
                label=label,
                track="T4_romanized",
                subtrack="bhasha_indic_real",
                source=f"bhasha_{src.lower()}",
                is_synthetic=False,
                meta={"orig_source": src, "language_name": lang_name},
            )
        )

    chosen: list[Sample] = []
    for label in sorted(by_lang):
        rows = by_lang[label]
        rng.shuffle(rows)
        chosen.extend(rows[:per_lang])
    return chosen, all_texts


def load_arabizi_real(
    rng: random.Random,
    *,
    darija_cap: int,
    levant_cap: int,
) -> tuple[list[Sample], list[str]]:
    """Load real human sentence-level Arabizi (Darija + Levantine) for T4_romanized."""
    chosen: list[Sample] = []
    all_texts: list[str] = []

    # 1. Moroccan Darija Arabizi (elkababi2/Darija-Text-Ar-Arabizi)
    repo_d, rev_d = REVISIONS["darija_arabizi"]
    pq_d = Path(
        hf_hub_download(
            repo_d,
            "data/train-00000-of-00005.parquet",
            repo_type="dataset",
            revision=rev_d[:8],
        )
    )
    tbl_d = pq.read_table(pq_d)
    darija_rows: list[Sample] = []
    for idx, raw in enumerate(tbl_d["darija_Latn"].to_pylist()):
        text = str(raw or "").strip()
        if len(text) < 8:
            continue
        sc, ratio = _dominant_script(text)
        if sc != "Latn" or ratio < 0.85:
            continue
        all_texts.append(text)
        darija_rows.append(
            Sample(
                id=f"arabizi_darija:{idx:05d}",
                text=text,
                label="ara_Latn",
                track="T4_romanized",
                subtrack="arabizi_real",
                source="darija_arabizi",
                is_synthetic=False,
            )
        )
    chosen.extend(_stratified_sample_by_length(darija_rows, darija_cap, rng))

    # 2. Levantine Arabizi (akhanafer/arabic-to-arabizi test + train small corpus)
    repo_l, rev_l = REVISIONS["levant_arabizi"]
    levant_rows: list[Sample] = []
    for fname in ("data/test-00000-of-00001.parquet", "data/train-00000-of-00001.parquet"):
        pq_l = Path(hf_hub_download(repo_l, fname, repo_type="dataset", revision=rev_l[:8]))
        tbl_l = pq.read_table(pq_l)
        for idx, raw in enumerate(tbl_l["arabizi"].to_pylist()):
            text = str(raw or "").strip()
            if len(text) < 6:
                continue
            sc, ratio = _dominant_script(text)
            if sc != "Latn" or ratio < 0.85:
                continue
            all_texts.append(text)
            levant_rows.append(
                Sample(
                    id=f"arabizi_levant:{fname[:9]}:{idx:05d}",
                    text=text,
                    label="ara_Latn",
                    track="T4_romanized",
                    subtrack="arabizi_real",
                    source="levant_arabizi",
                    is_synthetic=False,
                )
            )
    chosen.extend(_stratified_sample_by_length(levant_rows, levant_cap, rng))
    return chosen, all_texts


def _to_toneless_pinyin(text: str, rng: random.Random) -> tuple[str, str]:
    """Strip tone marks from HSK pinyin and apply realistic keyboard variants."""
    # Preserve ü -> v before NFD stripping removes diaeresis
    s = (
        text.replace("ǖ", "v")
        .replace("ǘ", "v")
        .replace("ǚ", "v")
        .replace("ǜ", "v")
        .replace("ü", "v")
        .replace("Ǖ", "V")
        .replace("Ǘ", "V")
        .replace("Ǚ", "V")
        .replace("Ǜ", "V")
        .replace("Ü", "V")
    )
    decomposed = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in decomposed if unicodedata.category(ch) != "Mn")
    s = s.replace("。", "").replace("，", ", ").replace("？", "?").replace("！", "!").strip().lower()
    s = re.sub(r"\s+", " ", s)
    # Mix keyboard spacing habits: 50% spaced syllables, 30% merged pairs, 20% compact no-space
    r = rng.random()
    tokens = s.split(" ")
    if r < 0.50 or len(tokens) <= 2:
        return s, "spaced"
    if r < 0.80:
        merged: list[str] = []
        i = 0
        while i < len(tokens):
            if i + 1 < len(tokens) and rng.random() < 0.55:
                merged.append(tokens[i] + tokens[i + 1])
                i += 2
            else:
                merged.append(tokens[i])
                i += 1
        return " ".join(merged), "semi_compact"
    return "".join(tokens), "compact"


def load_hsk_pinyin(
    rng: random.Random,
    *,
    cap: int,
) -> tuple[list[Sample], list[str]]:
    """Load independent HSK sentences converted to realistic toneless keyboard pinyin."""
    repo_id, rev = REVISIONS["hsk_pinyin"]
    txt_path = Path(hf_hub_download(repo_id, "hsk_1_4.txt", repo_type="dataset", revision=rev[:8]))
    rows: list[Sample] = []
    all_texts: list[str] = []
    idx = 0
    with txt_path.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line.startswith("mandarin:"):
                zh = line.removeprefix("mandarin:").strip()
                if zh:
                    all_texts.append(zh)
            elif line.startswith("pinyin:"):
                raw_py = line.removeprefix("pinyin:").strip()
                if not raw_py:
                    continue
                variant, style = _to_toneless_pinyin(raw_py, rng)
                if len(variant) < 6:
                    continue
                all_texts.append(variant)
                rows.append(
                    Sample(
                        id=f"hsk_pinyin:{idx:05d}",
                        text=variant,
                        label="zho_Latn",
                        track="T4_romanized",
                        subtrack="hsk_pinyin_variant",
                        source="hsk_pinyin",
                        is_synthetic=True,
                        meta={"style": style},
                    )
                )
                idx += 1
    chosen = _stratified_sample_by_length(rows, cap, rng)
    return chosen, all_texts


def _join_tokens(tokens: list[str]) -> str:
    txt = " ".join(tokens)
    txt = _PUNCT_SPACE_RE.sub(r"\1", txt)
    return re.sub(r"\s+", " ", txt).strip()


def load_lince_code_switching(
    rng: random.Random,
    *,
    hineng_cap: int,
    spaeng_cap: int,
) -> tuple[list[Sample], list[str]]:
    """Load real human code-switched tweets from LinCE (Hin-Eng & Spa-Eng) for T6_mixed.

    Only retains genuinely code-switched utterances containing >=2 tokens from BOTH
    languages. Sentences where one language accounts for >=70% of linguistic tokens
    require predicting that matrix language; balanced 30%-70% mixes accept either.
    """
    chosen: list[Sample] = []
    all_texts: list[str] = []

    # 1. LinCE Hinglish-English dev split
    repo_h, rev_h = REVISIONS["lince_hineng"]
    pq_h = Path(hf_hub_download(repo_h, "data/dev-00000-of-00001.parquet", repo_type="dataset", revision=rev_h[:8]))
    tbl_h = pq.read_table(pq_h)
    hin_rows: list[Sample] = []
    for idx, (toks, lbls) in enumerate(zip(tbl_h["sentence"].to_pylist(), tbl_h["labels"].to_pylist())):
        # Drop URLs from both tokens and labels so URL tokens do not skew matrix language ratios
        clean_pairs = [
            (str(t), lbl)
            for t, lbl in zip(toks, lbls, strict=False)
            if not str(t).startswith(("http://", "https://"))
        ]
        clean_toks = [t for t, _ in clean_pairs]
        clean_lbls = [lbl for _, lbl in clean_pairs]
        text = _join_tokens(clean_toks)
        if len(text) < 10:
            continue
        all_texts.append(text)
        c1 = sum(1 for x in clean_lbls if x == "lang1")  # English
        c2 = sum(1 for x in clean_lbls if x == "lang2")  # Romanized Hindi
        if c1 < 2 or c2 < 2:
            continue
        total = c1 + c2
        r1 = c1 / total
        if r1 >= 0.70:
            primary, accepted = "eng_Latn", ["eng_Latn"]
        elif r1 <= 0.30:
            primary, accepted = "hin_Latn", ["hin_Latn"]
        else:
            primary = "eng_Latn" if c1 >= c2 else "hin_Latn"
            accepted = ["eng_Latn", "hin_Latn"]
        hin_rows.append(
            Sample(
                id=f"lince:hineng:{idx:04d}",
                text=text,
                label=primary,
                accepted_labels=accepted,
                track="T6_mixed",
                subtrack="lince_hineng_cs",
                source="lince_hineng",
                meta={"en_tokens": c1, "hi_tokens": c2},
            )
        )
    rng.shuffle(hin_rows)
    chosen.extend(hin_rows[:hineng_cap])

    # 2. LinCE Spanish-English dev.conll
    repo_s, rev_s = REVISIONS["lince_spaeng"]
    conll_p = Path(hf_hub_download(repo_s, "dev.conll", repo_type="dataset", revision=rev_s[:8]))
    spa_rows: list[Sample] = []
    cur_toks: list[str] = []
    cur_langs: list[str] = []
    sent_idx = 0

    def _flush_spa() -> None:
        nonlocal sent_idx
        if not cur_toks:
            return
        clean_pairs = [
            (t, lg)
            for t, lg in zip(cur_toks, cur_langs, strict=False)
            if not t.startswith(("http://", "https://"))
        ]
        text = _join_tokens([t for t, _ in clean_pairs])
        if len(text) >= 10:
            all_texts.append(text)
            c_en = sum(1 for _, x in clean_pairs if x == "eng")
            c_es = sum(1 for _, x in clean_pairs if x == "spa")
            if c_en >= 2 and c_es >= 2:
                tot = c_en + c_es
                r_en = c_en / tot
                if r_en >= 0.70:
                    primary, accepted = "eng_Latn", ["eng_Latn"]
                elif r_en <= 0.30:
                    primary, accepted = "spa_Latn", ["spa_Latn"]
                else:
                    primary = "eng_Latn" if c_en >= c_es else "spa_Latn"
                    accepted = ["eng_Latn", "spa_Latn"]
                spa_rows.append(
                    Sample(
                        id=f"lince:spaeng:{sent_idx:04d}",
                        text=text,
                        label=primary,
                        accepted_labels=accepted,
                        track="T6_mixed",
                        subtrack="lince_spaeng_cs",
                        source="lince_spaeng",
                        meta={"en_tokens": c_en, "es_tokens": c_es},
                    )
                )
        sent_idx += 1
        cur_toks.clear()
        cur_langs.clear()

    with conll_p.open(encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if not line:
                _flush_spa()
                continue
            if line.startswith("#"):
                continue
            parts = line.split("\t")
            if len(parts) >= 2:
                cur_toks.append(parts[0])
                cur_langs.append(parts[1])
    _flush_spa()

    rng.shuffle(spa_rows)
    chosen.extend(spa_rows[:spaeng_cap])
    return chosen, all_texts


def load_chalis(
    rng: random.Random,
    *,
    single_cap: int,
    joint_cap: int,
    cyrilic_per_lang: int,
    noise_per_sub: int,
    non_lang_cap: int,
) -> tuple[list[Sample], list[str]]:
    """Load michal-tichy/CHALIS (ACL 2026 WAC) across T4, T5, and T7."""
    repo_id, rev = REVISIONS["chalis"]
    json_path = Path(hf_hub_download(repo_id, "dataset.json", repo_type="dataset", revision=rev[:8]))
    with json_path.open(encoding="utf-8") as fh:
        ch = json.load(fh)

    chosen: list[Sample] = []
    all_texts: list[str] = []

    # 1. Cousin single-label sentences -> T5_orthography
    single_by_lang: dict[str, list[Sample]] = defaultdict(list)
    for idx, row in enumerate(ch.get("single", [])):
        text = str(row.get("text", "")).strip()
        lbls = row.get("label") or []
        if not text or not lbls:
            continue
        all_texts.append(text)
        nl = normalize_raw_label(lbls[0])
        if not nl:
            continue
        single_by_lang[nl].append(
            Sample(
                id=f"chalis:single:{idx:05d}",
                text=text,
                label=nl,
                track="T5_orthography",
                subtrack="chalis_cousin_single",
                source="chalis",
            )
        )
    per_single = max(1, single_cap // max(1, len(single_by_lang)))
    rem_single: list[Sample] = []
    picked_single: list[Sample] = []
    for lbl in sorted(single_by_lang):
        rows = single_by_lang[lbl]
        rng.shuffle(rows)
        picked_single.extend(rows[:per_single])
        rem_single.extend(rows[per_single:])
    if len(picked_single) < single_cap and rem_single:
        rng.shuffle(rem_single)
        picked_single.extend(rem_single[: single_cap - len(picked_single)])
    chosen.extend(picked_single[:single_cap])

    # 2. Cousin joint (multi-label) sentences -> T5_orthography
    joint_by_pair: dict[tuple[str, ...], list[Sample]] = defaultdict(list)
    for idx, row in enumerate(ch.get("joint", [])):
        text = str(row.get("text", "")).strip()
        raw_lbls = row.get("label") or []
        if not text or not raw_lbls:
            continue
        all_texts.append(text)
        nls = [x for x in (normalize_raw_label(r) for r in raw_lbls) if x]
        if not nls:
            continue
        pair_key = tuple(sorted(nls))
        joint_by_pair[pair_key].append(
            Sample(
                id=f"chalis:joint:{idx:05d}",
                text=text,
                label=nls[0],
                accepted_labels=nls,
                track="T5_orthography",
                subtrack="chalis_cousin_joint",
                source="chalis",
            )
        )
    per_pair = max(1, joint_cap // max(1, len(joint_by_pair)))
    for pk in sorted(joint_by_pair):
        rows = joint_by_pair[pk]
        rng.shuffle(rows)
        chosen.extend(rows[:per_pair])

    # 3. Cyrillic -> English Latin transliteration -> T4_romanized (controlled synthetic)
    cyr_by_lang: dict[str, list[Sample]] = defaultdict(list)
    for idx, row in enumerate(ch.get("cyrilic_to_english", [])):
        text = str(row.get("text", "")).strip()
        raw_lbls = row.get("label") or []
        if not text or not raw_lbls:
            continue
        all_texts.append(text)
        base = raw_lbls[0].split("_")[0].lower()
        lbl = f"{base}_Latn"
        cyr_by_lang[lbl].append(
            Sample(
                id=f"chalis:cyr_latn:{idx:05d}",
                text=text,
                label=lbl,
                track="T4_romanized",
                subtrack="chalis_cyrillic_romanized",
                source="chalis",
                is_synthetic=True,
                meta={"orig_label": raw_lbls[0]},
            )
        )
    for lbl in sorted(cyr_by_lang):
        rows = cyr_by_lang[lbl]
        rng.shuffle(rows)
        chosen.extend(rows[:cyrilic_per_lang])

    # 4. Orthographic noise: diacritics / leet / homoglyphs / antspeak -> T5_orthography
    for sec, subname in (
        ("diacritics", "chalis_no_diacritics"),
        ("leet", "chalis_leetspeak"),
        ("homoglyphs", "chalis_homoglyphs"),
        ("antspeak", "chalis_antspeak"),
    ):
        sec_by_lang: dict[str, list[Sample]] = defaultdict(list)
        for idx, row in enumerate(ch.get(sec, [])):
            text = str(row.get("text", "")).strip()
            raw_lbls = row.get("label") or []
            if not text or not raw_lbls:
                continue
            all_texts.append(text)
            nl = normalize_raw_label(raw_lbls[0])
            if not nl:
                continue
            sec_by_lang[nl].append(
                Sample(
                    id=f"chalis:{sec}:{idx:05d}",
                    text=text,
                    label=nl,
                    track="T5_orthography",
                    subtrack=subname,
                    source="chalis",
                    is_synthetic=True,
                )
            )
        per_l = max(1, noise_per_sub // max(1, len(sec_by_lang)))
        for lbl in sorted(sec_by_lang):
            rows = sec_by_lang[lbl]
            rng.shuffle(rows)
            chosen.extend(rows[:per_l])

    # 5. Non-language -> T7_noise
    non_lang: list[Sample] = []
    for idx, row in enumerate(ch.get("non-language", [])):
        text = str(row.get("text", "")).strip()
        if not text:
            continue
        all_texts.append(text)
        non_lang.append(
            Sample(
                id=f"chalis:nonlang:{idx:05d}",
                text=text,
                label="zxx_Zxxx",
                accepted_labels=["zxx_Zxxx", "und_Zyyy"],
                track="T7_noise",
                subtrack="chalis_non_language",
                source="chalis",
            )
        )
    rng.shuffle(non_lang)
    chosen.extend(non_lang[:non_lang_cap])

    return chosen, all_texts
