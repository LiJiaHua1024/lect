"""Build and freeze LectBench-Full, LectBench-Fast, manifest, and decontam index."""

from __future__ import annotations

import json
import random
from collections import Counter
from pathlib import Path
from typing import Any

from bench.curated_build import build_curated_samples, export_curated_bundle
from bench.datasets import (
    REVISIONS,
    TATOEBA_URL,
    load_arabizi_real,
    load_bhasha_romanized,
    load_chalis,
    load_commonlid,
    load_flores_plus,
    load_hsk_pinyin,
    load_lince_code_switching,
    load_tatoeba,
    load_udhr_lid,
    load_wili_2018,
)
from bench.decontam import DecontamIndex
from bench.schema import CANARY_STRING, TRACK_ORDER, Sample, write_jsonl_zst
from bench.taxonomy import V1_CORE_LABELS

BENCH_DIR = Path(__file__).resolve().parent
FROZEN_DIR = BENCH_DIR / "data" / "frozen"
CURATED_DIR = BENCH_DIR / "curated"

SEED_FULL = 20261211
SEED_FAST = 20261212

# Realistic regional/domain prior groups for auto-augmented T8_prior evaluation
PRIOR_GROUPS: list[list[str]] = [
    ["eng_Latn", "deu_Latn", "fra_Latn", "spa_Latn", "ita_Latn"],
    ["eng_Latn", "nld_Latn", "swe_Latn", "dan_Latn", "nob_Latn"],
    ["eng_Latn", "pol_Latn", "ces_Latn", "slk_Latn", "hun_Latn"],
    ["eng_Latn", "por_Latn", "spa_Latn", "cat_Latn", "glg_Latn"],
    ["eng_Latn", "zho_Hans", "jpn_Jpan", "kor_Hang", "vie_Latn"],
    ["eng_Latn", "zho_Latn", "jpn_Latn", "kor_Latn", "vie_Latn"],
    ["eng_Latn", "rus_Cyrl", "ukr_Cyrl", "bul_Cyrl", "srp_Cyrl"],
    ["eng_Latn", "ind_Latn", "msa_Latn", "tgl_Latn", "vie_Latn"],
    ["eng_Latn", "ara_Arab", "fas_Arab", "urd_Arab", "tur_Latn"],
    ["eng_Latn", "hin_Latn", "urd_Latn", "ben_Latn", "tam_Latn"],
]


def _augment_prior_track(
    t3_samples: list[Sample],
    t4_samples: list[Sample],
    rng: random.Random,
    *,
    target_n: int,
) -> list[Sample]:
    """Create realistic caller-prior disambiguation pairs from short T3 & T4 samples."""
    pool_by_lbl: dict[str, list[Sample]] = {}
    for s in t3_samples:
        if len(s.text.strip()) <= 20:
            pool_by_lbl.setdefault(s.label, []).append(s)
    for s in t4_samples:
        if len(s.text.strip()) <= 35:
            pool_by_lbl.setdefault(s.label, []).append(s)

    out: list[Sample] = []
    per_group = max(1, target_n // len(PRIOR_GROUPS))
    for g_idx, group in enumerate(PRIOR_GROUPS):
        candidates: list[Sample] = []
        for lbl in group:
            candidates.extend(pool_by_lbl.get(lbl, []))
        rng.shuffle(candidates)
        for j, src in enumerate(candidates[:per_group]):
            out.append(
                Sample(
                    id=f"prior:g{g_idx}:{j:04d}:{src.id}",
                    text=src.text,
                    label=src.label,
                    accepted_labels=list(src.accepted_labels),
                    track="T8_prior",
                    subtrack="short_prior_subset",
                    source=src.source,
                    is_synthetic=src.is_synthetic,
                    prior_candidates=list(group),
                    meta={"origin_track": src.track, "origin_id": src.id},
                )
            )
    return out[:target_n]


def _summarize(samples: list[Sample]) -> dict[str, Any]:
    by_track = Counter(s.track for s in samples)
    by_subtrack = Counter(s.subtrack for s in samples)
    by_bucket = Counter(s.length_bucket for s in samples)
    by_synth = Counter("synthetic" if s.is_synthetic else "real" for s in samples)
    unique_labels = len({s.label for s in samples})
    return {
        "total": len(samples),
        "unique_labels": unique_labels,
        "by_track": {t: by_track.get(t, 0) for t in TRACK_ORDER},
        "by_subtrack": dict(sorted(by_subtrack.items())),
        "by_length_bucket": dict(sorted(by_bucket.items())),
        "by_origin_type": dict(by_synth),
    }


def _dedup_samples(samples: list[Sample]) -> list[Sample]:
    seen_ids: set[str] = set()
    out: list[Sample] = []
    for s in samples:
        if s.id in seen_ids:
            continue
        seen_ids.add(s.id)
        out.append(s)
    return out


def build_all() -> dict[str, Any]:
    FROZEN_DIR.mkdir(parents=True, exist_ok=True)
    curated_meta = export_curated_bundle(CURATED_DIR)
    curated_samples = build_curated_samples()

    rng_full = random.Random(SEED_FULL)
    rng_fast = random.Random(SEED_FAST)

    decontam = DecontamIndex()
    decontam.add_samples(curated_samples)

    print("[1/10] Loading FLORES+ devtest...")
    flores_full, flores_all_txt = load_flores_plus(rng_full, core_per_lang=100, other_per_lang=20)
    for t in flores_all_txt:
        decontam.add_text(t)

    print("[2/10] Loading WiLI-2018 test (with Wikipedia code fixes)...")
    wili_full, wili_all_txt = load_wili_2018(rng_full, core_per_lang=60, other_per_lang=15)
    for t in wili_all_txt:
        decontam.add_text(t)

    print("[3/10] Loading UDHR-LID...")
    udhr_full, udhr_all_txt = load_udhr_lid(rng_full, per_lang=15)
    for t in udhr_all_txt:
        decontam.add_text(t)

    print("[4/10] Loading CommonLID (ACL 2026 web domain)...")
    clid_full, clid_all_txt = load_commonlid(rng_full, per_lang=200)
    for t in clid_all_txt:
        decontam.add_text(t)

    print("[5/10] Loading Tatoeba (short & conversational, script-guarded)...")
    tatoeba_full, tat_all_txt = load_tatoeba(rng_full, per_lang=150)
    for t in tat_all_txt:
        decontam.add_text(t)

    print("[6/10] Loading Bhasha-Abhijnaanam (human romanized Indic)...")
    bhasha_full, ba_all_txt = load_bhasha_romanized(rng_full, per_lang=200)
    for t in ba_all_txt:
        decontam.add_text(t)

    print("[7/10] Loading real human Arabizi (Darija + Levantine)...")
    arabizi_full, ar_all_txt = load_arabizi_real(rng_full, darija_cap=200, levant_cap=100)
    for t in ar_all_txt:
        decontam.add_text(t)

    print("[8/10] Loading independent HSK toneless pinyin variants...")
    hsk_py_full, hsk_all_txt = load_hsk_pinyin(rng_full, cap=300)
    for t in hsk_all_txt:
        decontam.add_text(t)

    print("[9/10] Loading LinCE real code-switching tweets (Hin-Eng & Spa-Eng)...")
    lince_full, lince_all_txt = load_lince_code_switching(rng_full, hineng_cap=200, spaeng_cap=200)
    for t in lince_all_txt:
        decontam.add_text(t)

    print("[10/10] Loading CHALIS (cousins, orthography noise, non-language)...")
    chalis_full, ch_all_txt = load_chalis(
        rng_full,
        single_cap=1200,
        joint_cap=800,
        cyrilic_per_lang=200,
        noise_per_sub=400,
        non_lang_cap=1000,
    )
    for t in ch_all_txt:
        decontam.add_text(t)

    # Assemble Full split
    t4_for_prior = [s for s in (curated_samples + bhasha_full + arabizi_full + hsk_py_full) if s.track == "T4_romanized"]
    prior_aug_full = _augment_prior_track(tatoeba_full, t4_for_prior, rng_full, target_n=450)

    full_samples = _dedup_samples(
        flores_full
        + wili_full
        + udhr_full
        + clid_full
        + tatoeba_full
        + bhasha_full
        + arabizi_full
        + hsk_py_full
        + lince_full
        + chalis_full
        + curated_samples
        + prior_aug_full
    )

    # Build deterministic stratified Fast subset directly from Full (strict subset!)
    fast_samples: list[Sample] = []
    by_sub_lang: dict[tuple[str, str], list[Sample]] = {}
    for s in full_samples:
        by_sub_lang.setdefault((s.subtrack, s.label), []).append(s)

    fast_caps_by_subtrack: dict[str, int] = {
        "flores_plus": 12,
        "wili_2018": 8,
        "udhr_lid": 4,
        "commonlid": 18,
        "tatoeba": 18,
        "bhasha_indic_real": 25,
        "arabizi_real": 80,
        "hsk_pinyin_variant": 80,
        "lince_hineng_cs": 80,
        "lince_spaeng_cs": 80,
        "chalis_cyrillic_romanized": 40,
        "chalis_cousin_single": 35,
        "chalis_cousin_joint": 35,
        "chalis_no_diacritics": 25,
        "chalis_leetspeak": 60,
        "chalis_homoglyphs": 25,
        "chalis_antspeak": 60,
        "chalis_non_language": 200,
        "short_prior_subset": 15,
    }
    for (sub, lbl), items in sorted(by_sub_lang.items()):
        if sub.startswith("curated_"):
            fast_samples.extend(items)
            continue
        cap = fast_caps_by_subtrack.get(sub, 15)
        if sub in ("flores_plus", "wili_2018", "udhr_lid") and lbl not in V1_CORE_LABELS:
            cap = max(2, cap // 4)
        pool = list(items)
        rng_fast.shuffle(pool)
        fast_samples.extend(pool[:cap])

    fast_samples = _dedup_samples(fast_samples)

    print(f"Writing LectBench-Full ({len(full_samples)} samples) and LectBench-Fast ({len(fast_samples)} samples)...")
    full_file = write_jsonl_zst(FROZEN_DIR / "lectbench_full.jsonl.zst", full_samples)
    fast_file = write_jsonl_zst(FROZEN_DIR / "lectbench_fast.jsonl.zst", fast_samples)

    print("Saving cross-source decontamination index...")
    decontam_stats = decontam.save(FROZEN_DIR / "decontam_index.json.zst")

    manifest = {
        "name": "LectBench",
        "version": "0.2.0",
        "canary": CANARY_STRING,
        "seeds": {"full": SEED_FULL, "fast": SEED_FAST},
        "v1_core_label_count": len(V1_CORE_LABELS),
        "sources": {
            "hf_pinned": {k: {"repo": v[0], "revision": v[1]} for k, v in REVISIONS.items()},
            "tatoeba": TATOEBA_URL,
            "curated": curated_meta["archive"],
        },
        "splits": {
            "full": {
                "file": {k: v for k, v in full_file.items() if k != "path"},
                "summary": _summarize(full_samples),
            },
            "fast": {
                "file": {k: v for k, v in fast_file.items() if k != "path"},
                "summary": _summarize(fast_samples),
            },
        },
        "decontam_index": decontam_stats,
    }
    (FROZEN_DIR / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    # Also export a public, lightweight manifest summary in bench/MANIFEST_SCHEMA.json (without local paths)
    (BENCH_DIR / "MANIFEST.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False) + "\n",
        encoding="utf-8",
    )
    return manifest


if __name__ == "__main__":
    m = build_all()
    print("\n=== LectBench Frozen Summary ===")
    print("FULL:", json.dumps(m["splits"]["full"]["summary"], indent=2, ensure_ascii=False))
    print("FAST:", json.dumps(m["splits"]["fast"]["summary"], indent=2, ensure_ascii=False))
    print("DECONTAM:", json.dumps(m["decontam_index"], indent=2, ensure_ascii=False))
