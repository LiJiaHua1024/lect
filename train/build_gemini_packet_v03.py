"""Build <=4.5 MB 10-specialist-subagent ZIP packet for `lect v0.3.0` three-target data distillation.

Targets the exact three remaining gaps diagnosed on `LectBench-Full v0.2` (69,605 samples):

  Target A (`shards_rom_v03/rom_00..06.jsonl`, 7 subagents, 21,000 NEW unseen rows):
      Fresh multi-word conversational/dialectal native utterances from `raw_cache_v3`
      (strictly disjoint from v0.2's packet and 100% DecontamIndex-filtered) for authentic
      WhatsApp/phone keyboard romanization across 14 South Asian languages, balanced
      numeric+non-numeric Dialectal Arabizi, Pinglish, Greeklish, Thai, and Cyrillic-to-Latin.

  Target B (`task_b_cousin_spec.json`, 2 subagents `cus_00..01`, 6,000 unique rows):
      Ultra-short (6-38 char) unmistakable contrastive daily/chat utterances targeting the exact
      Top-8 T3 Short Shared-54 confusion families (BCMS+Slovenian, Czech/Slovak, East/South
      Slavic Cyrillic, Azeri/Turkish, Dutch/Afrikaans, Bokmål/Danish/Nynorsk, Ind/Malay, Spa/Cat).

  Target C (`task_c_code_spec.json`, 1 subagent `cod_00`, 3,500 unique `zxx_Zxxx` rows):
      Realistic short code snippets, SQL queries, CLI/Git/Docker/K8s commands, JSON/YAML/ENV
      configs, regexes, HTML/CSS tags, and stack traces containing natural English keywords
      to lift out-of-the-box `curated_code_snippet` accuracy from 65% -> 92%+.

Usage:
    uv run --group bench python -m train.build_gemini_packet_v03
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import zstandard as zstd

from bench.decontam import DecontamIndex
from train.augment import random_short_crop
from train.data_pipeline import BENCH_DECONTAM_PATH, RAW_CACHE_V3_DIR
from train.script_guard import V1_LABELS_ORDERED, passes_native_purity

V02_PACK_ZIP = Path(__file__).resolve().parent / "data" / "gemini_pack_v02" / "lect_v02_gemini_pack.zip"
DEFAULT_OUT_ZIP = Path(__file__).resolve().parent / "data" / "gemini_pack_v03" / "lect_v03_gemini_pack.zip"

# 7 family-specialized Target A shards (3,000 rows each = 21,000 NEW colloquial romanizations)
TARGET_A_SHARDS: dict[str, tuple[tuple[str, str, int], ...]] = {
    "rom_00": (
        ("hin_Latn", "hin_Deva", 1500),
        ("urd_Latn", "urd_Arab", 1500),
    ),
    "rom_01": (
        ("mar_Latn", "mar_Deva", 1000),
        ("guj_Latn", "guj_Gujr", 1000),
        ("pan_Latn", "pan_Guru", 1000),
    ),
    "rom_02": (
        ("tam_Latn", "tam_Taml", 1500),
        ("tel_Latn", "tel_Telu", 1500),
    ),
    "rom_03": (
        ("kan_Latn", "kan_Knda", 1100),
        ("mal_Latn", "mal_Mlym", 1100),
        ("sin_Latn", "sin_Sinh", 800),
    ),
    "rom_04": (
        ("ben_Latn", "ben_Beng", 900),
        ("nep_Latn", "nep_Deva", 700),
        ("ori_Latn", "ori_Orya", 700),
        ("asm_Latn", "asm_Beng", 700),
    ),
    "rom_05": (
        ("ara_Latn", "ara_Arab", 2200),
        ("fas_Latn", "fas_Arab", 800),
    ),
    "rom_06": (
        ("rus_Latn", "rus_Cyrl", 900),
        ("ukr_Latn", "ukr_Cyrl", 700),
        ("bul_Latn", "bul_Cyrl", 500),
        ("mkd_Latn", "mkd_Cyrl", 500),
        ("ell_Latn", "ell_Grek", 200),
        ("tha_Latn", "tha_Thai", 200),
    ),
}

VERIFY_SCRIPT_V03 = r'''#!/usr/bin/env python3
"""Closed-loop validator for Gemini Work v0.3.0 10-specialist-subagent outputs.

Run after all 10 subagents finish writing outputs:
    python3 verify.py --in-dir . --out-dir outputs
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ARABIZI_DIGIT_RE = re.compile(r"[235789]")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")
CODE_SIGNAL_RE = re.compile(r"[=(){}\[\];:<>/\\|$@`\"'_~^*+-]|\b(SELECT|FROM|WHERE|INSERT|UPDATE|DELETE|CREATE|ALTER|DROP|JOIN|def|class|import|return|const|let|var|fn|pub|struct|impl|async|await|try|catch|git|docker|kubectl|curl|chmod|grep|awk|sed|npm|pip|uv|cargo|http|null|true|false)\b", re.IGNORECASE)


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno} invalid JSON: {e}") from e
    return rows


def check_target_a(in_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    in_shards = sorted((in_dir / "shards_rom_v03").glob("rom_*.jsonl"))
    total_in = 0
    total_out = 0
    ara_total = 0
    ara_digits = 0
    for sp in in_shards:
        in_rows = _read_jsonl(sp)
        total_in += len(in_rows)
        in_map = {r["id"]: (r["target_label"], r["text"]) for r in in_rows}
        out_p = out_dir / "romanize" / sp.name
        if not out_p.exists():
            errors.append(f"[Target A] Missing output shard: {out_p}")
            continue
        try:
            out_rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(f"[Target A] {e}")
            continue
        seen: set[str] = set()
        seen_texts: set[str] = set()
        non_ascii = 0
        empty = 0
        wrong_lbl = 0
        bad_ratio = 0
        for r in out_rows:
            rid = r.get("id")
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if rid not in in_map:
                errors.append(f"[Target A] {sp.name}: unknown id {rid!r}")
                break
            if rid in seen:
                errors.append(f"[Target A] {sp.name}: duplicate id {rid!r}")
                break
            seen.add(rid)
            tgt_lbl, src_txt = in_map[rid]
            if lbl != tgt_lbl:
                wrong_lbl += 1
            if len(txt) < 3 or not any(c.isascii() and c.isalpha() for c in txt):
                empty += 1
            elif not txt.isascii():
                non_ascii += 1
            ratio = len(txt) / max(len(src_txt), 1)
            if not (0.20 <= ratio <= 5.0):
                bad_ratio += 1
            seen_texts.add(txt.casefold())
            if tgt_lbl == "ara_Latn":
                ara_total += 1
                if ARABIZI_DIGIT_RE.search(txt):
                    ara_digits += 1
        missing = len(in_map) - len(seen)
        if missing > 0:
            errors.append(f"[Target A] {sp.name}: missing {missing}/{len(in_map)} ids")
        if wrong_lbl > 0:
            errors.append(f"[Target A] {sp.name}: {wrong_lbl} rows mismatched target_label")
        if empty > 0:
            errors.append(f"[Target A] {sp.name}: {empty} rows empty or missing ASCII letters")
        if non_ascii > int(len(in_map) * 0.01):
            errors.append(f"[Target A] {sp.name}: {non_ascii} rows contain non-ASCII chars/diacritics (must be plain ASCII)")
        if bad_ratio > int(len(in_map) * 0.05):
            errors.append(f"[Target A] {sp.name}: {bad_ratio} rows have abnormal romanization length ratio")
        if len(seen) > 100 and len(seen_texts) < int(len(seen) * 0.94):
            errors.append(f"[Target A] {sp.name}: low output uniqueness ({len(seen_texts)}/{len(seen)})")
        total_out += len(seen)
    if ara_total >= 100:
        dr = ara_digits / ara_total
        if not (0.30 <= dr <= 0.85):
            errors.append(
                f"[Target A] ara_Latn Arabizi numeral rate {dr:.1%} outside balanced 30%..85% target "
                "(include both numeral Arabizi like 3/7/2/5/8/9 and plain-letter colloquial Arabic chat)"
            )
    return {
        "in": total_in,
        "out": total_out,
        "ara_digit_rate": round(ara_digits / max(1, ara_total), 3),
    }


def check_target_b(in_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    spec = json.loads((in_dir / "task_b_cousin_spec.json").read_text(encoding="utf-8"))
    total = 0
    seen_texts: set[str] = set()
    dup_count = 0
    by_lbl: Counter[str] = Counter()

    for shard_name, cfg in spec["shards"].items():
        out_p = out_dir / "cousins" / f"{shard_name}.jsonl"
        if not out_p.exists():
            errors.append(f"[Target B] Missing output shard: {out_p}")
            continue
        try:
            rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(f"[Target B] {e}")
            continue
        if len(rows) < int(cfg["min_rows"]):
            errors.append(f"[Target B] {out_p.name}: only {len(rows)} rows (need >= {cfg['min_rows']})")

        allowed = set(cfg["label_targets"].keys())
        min_len, max_len = cfg["length_chars_range"]
        shard_lbl: Counter[str] = Counter()
        bad_lbl = 0
        bad_len = 0
        bad_script = 0
        prefix_counts: dict[str, Counter[str]] = {}

        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl not in allowed:
                bad_lbl += 1
                continue
            if not (min_len <= len(txt) <= max_len):
                bad_len += 1
            if lbl.endswith("_Cyrl") and not CYRILLIC_RE.search(txt):
                bad_script += 1
            if lbl.endswith("_Latn") and CYRILLIC_RE.search(txt):
                bad_script += 1
            k = txt.casefold()
            if k in seen_texts:
                dup_count += 1
            else:
                seen_texts.add(k)
                by_lbl[lbl] += 1
                shard_lbl[lbl] += 1
                toks = k.split()
                pref = " ".join(toks[:2]) if len(toks) >= 3 else k[:7]
                prefix_counts.setdefault(lbl, Counter())[pref] += 1
            total += 1

        if bad_lbl > 0:
            errors.append(f"[Target B] {out_p.name}: {bad_lbl} invalid labels")
        if bad_len > int(max(1, len(rows)) * 0.04):
            errors.append(f"[Target B] {out_p.name}: {bad_len} rows outside {min_len}..{max_len} char bounds")
        if bad_script > int(max(1, len(rows)) * 0.01):
            errors.append(f"[Target B] {out_p.name}: {bad_script} rows have wrong script (Cyrl vs Latn)")
        for lbl, tgt_n in cfg["label_targets"].items():
            min_n = int(tgt_n * 0.90)
            if shard_lbl[lbl] < min_n:
                errors.append(f"[Target B] {out_p.name}: {lbl} has {shard_lbl[lbl]} unique rows (need >= {min_n})")
            pc = prefix_counts.get(lbl)
            if pc and shard_lbl[lbl] >= 80:
                top_pref, top_c = pc.most_common(1)[0]
                if top_c > max(12, int(shard_lbl[lbl] * 0.05)):
                    errors.append(
                        f"[Target B] {out_p.name}: template repetition in {lbl} "
                        f"(prefix {top_pref!r} appears {top_c}/{shard_lbl[lbl]} times)"
                    )

    if dup_count > int(max(1, total) * 0.03):
        errors.append(f"[Target B] Too many duplicates across shards: {dup_count}/{total}")
    return {"total": total, "unique": len(seen_texts), "by_label": dict(sorted(by_lbl.items()))}


def check_target_c(in_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    spec = json.loads((in_dir / "task_c_code_spec.json").read_text(encoding="utf-8"))
    out_p = out_dir / "code" / "cod_00.jsonl"
    if not out_p.exists():
        errors.append(f"[Target C] Missing output shard: {out_p}")
        return {"total": 0, "unique": 0}
    try:
        rows = _read_jsonl(out_p)
    except ValueError as e:
        errors.append(f"[Target C] {e}")
        return {"total": 0, "unique": 0}

    min_rows = int(spec["min_rows"])
    min_len, max_len = spec["length_chars_range"]
    if len(rows) < min_rows:
        errors.append(f"[Target C] cod_00.jsonl: only {len(rows)} rows (need >= {min_rows})")

    seen: set[str] = set()
    bad_lbl = 0
    bad_len = 0
    no_code_sig = 0
    pref_cnt: Counter[str] = Counter()
    cats: Counter[str] = Counter()

    for r in rows:
        txt = str(r.get("text", "")).strip()
        lbl = r.get("label")
        cat = str(r.get("category", "unknown"))
        if lbl != "zxx_Zxxx":
            bad_lbl += 1
            continue
        if not (min_len <= len(txt) <= max_len):
            bad_len += 1
        if not CODE_SIGNAL_RE.search(txt):
            no_code_sig += 1
        k = txt.casefold()
        if k not in seen:
            seen.add(k)
            cats[cat] += 1
            pref_cnt[k[:14]] += 1

    if bad_lbl > 0:
        errors.append(f"[Target C] cod_00.jsonl: {bad_lbl} rows do not have label='zxx_Zxxx'")
    if bad_len > int(max(1, len(rows)) * 0.04):
        errors.append(f"[Target C] cod_00.jsonl: {bad_len} rows outside {min_len}..{max_len} char bounds")
    if no_code_sig > int(max(1, len(rows)) * 0.03):
        errors.append(f"[Target C] cod_00.jsonl: {no_code_sig} rows lack code/CLI/config syntax signals")
    if len(seen) < int(len(rows) * 0.96):
        errors.append(f"[Target C] cod_00.jsonl: low uniqueness ({len(seen)}/{len(rows)})")
    if pref_cnt:
        tp, tc = pref_cnt.most_common(1)[0]
        if tc > max(35, int(len(seen) * 0.025)):
            errors.append(f"[Target C] cod_00.jsonl: template repetition (prefix {tp!r} appears {tc}/{len(seen)} times)")
    return {"total": len(rows), "unique": len(seen), "categories": dict(sorted(cats.items()))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    errors: list[str] = []
    sa = check_target_a(args.in_dir, args.out_dir, errors)
    sb = check_target_b(args.in_dir, args.out_dir, errors)
    sc = check_target_c(args.in_dir, args.out_dir, errors)
    print(json.dumps({"target_a_rom": sa, "target_b_cousins": sb, "target_c_code": sc, "error_count": len(errors)}, indent=2, ensure_ascii=False))
    if errors:
        print("\nFAILED CHECKS:")
        for e in errors[:40]:
            print("  -", e)
        return 1
    print("\nALL CHECKS PASSED! Ready to package outputs/ into lect_v03_gemini_outputs.zip.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _iter_jsonl_zst(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            if line.strip():
                rows.append(json.loads(line))
    return rows


def _load_v02_used_texts(v02_zip: Path) -> set[str]:
    used: set[str] = set()
    if not v02_zip.exists():
        return used
    with zipfile.ZipFile(v02_zip, "r") as zf:
        for name in zf.namelist():
            if name.startswith("shards_romanize/") and name.endswith(".jsonl"):
                for line in zf.read(name).decode("utf-8").splitlines():
                    if line.strip():
                        used.add(json.loads(line)["text"].strip().casefold())
    return used


def build_packet_v03(out_zip: Path = DEFAULT_OUT_ZIP, *, seed: int = 20261213) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    print("[1/3] Loading frozen DecontamIndex & v0.2 already-romanized exclusion set...", flush=True)
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)
    v02_used = _load_v02_used_texts(V02_PACK_ZIP)
    print(f"  Excluding {len(v02_used):,} texts already romanized in v0.2.", flush=True)

    # ------------------------------------------------------------------
    # Target A: 21,000 fresh conversational/dialectal sentences across 7 shards
    # ------------------------------------------------------------------
    print(f"[2/3] Sampling 21,000 fresh sentences from {RAW_CACHE_V3_DIR} for Target A...", flush=True)
    target_a_shards: dict[str, list[dict[str, Any]]] = {sn: [] for sn in TARGET_A_SHARDS}
    a_counts: Counter[str] = Counter()
    seen_global = set(v02_used)

    src_pool_cache: dict[str, list[str]] = {}
    src_cursor: dict[str, int] = {}

    def _get_pool(src_lbl: str) -> list[str]:
        if src_lbl in src_pool_cache:
            return src_pool_cache[src_lbl]
        p = RAW_CACHE_V3_DIR / f"{src_lbl}.jsonl.zst"
        if not p.exists():
            src_pool_cache[src_lbl] = []
            src_cursor[src_lbl] = 0
            return []
        raw_rows = _iter_jsonl_zst(p)
        tier0 = [r["text"] for r in raw_rows if str(r.get("src", "")).startswith("fineweb2_a")]
        tier1 = [r["text"] for r in raw_rows if r.get("src") == "opus100"]
        tier2 = [
            r["text"]
            for r in raw_rows
            if r.get("src") != "opus100" and not str(r.get("src", "")).startswith("fineweb2_a")
        ]
        rng.shuffle(tier0)
        rng.shuffle(tier1)
        rng.shuffle(tier2)
        if src_lbl == "ara_Arab":
            ordered = tier0[:1800] + tier1 + tier0[1800:] + tier2
        else:
            ordered = tier1 + tier2
        src_pool_cache[src_lbl] = ordered
        src_cursor[src_lbl] = 0
        return ordered

    idx_a = 0
    for shard_name, quotas in TARGET_A_SHARDS.items():
        for rom_lbl, src_lbl, quota in quotas:
            pool = _get_pool(src_lbl)
            cur = src_cursor[src_lbl]
            taken = 0
            while cur < len(pool) and taken < quota:
                s = pool[cur].strip()
                cur += 1
                if len(s) > 75:
                    s = random_short_crop(s, rng, min_chars=20, max_chars=62)
                if src_lbl == "tha_Thai":
                    if not (16 <= len(s) <= 75):
                        continue
                else:
                    if not (18 <= len(s) <= 75) or len(s.split()) < 3:
                        continue
                if "/" in s or s.startswith(("...", '"', "'", "[", "(")):
                    continue
                if not passes_native_purity(s, src_lbl, strict_web=False):
                    continue
                k = s.casefold()
                if k in seen_global or decontam.is_contaminated(s):
                    continue
                seen_global.add(k)
                target_a_shards[shard_name].append(
                    {
                        "id": f"r3_{idx_a:05d}",
                        "source_label": src_lbl,
                        "target_label": rom_lbl,
                        "text": s,
                    }
                )
                idx_a += 1
                taken += 1
                a_counts[rom_lbl] += 1
            src_cursor[src_lbl] = cur
        rng.shuffle(target_a_shards[shard_name])

    total_a = sum(len(v) for v in target_a_shards.values())
    print(
        f"  Target A ready: {total_a:,} fresh items across 7 shards "
        f"({', '.join(f'{k}={len(v)}' for k, v in target_a_shards.items())})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Target B: 6,000 Ultra-Short Diagnostic Close-Cousin Utterances (2 shards)
    # ------------------------------------------------------------------
    task_b_cousin_spec: dict[str, Any] = {
        "total_target": 6000,
        "shards": {
            "cus_00": {
                "role": "Short (6-38 char) unmistakable daily/chat/news utterances for Slavic Latin & Cyrillic close cousins",
                "target_rows": 3000,
                "min_rows": 2900,
                "length_chars_range": [6, 42],
                "label_targets": {
                    "srp_Latn": 550,
                    "hrv_Latn": 550,
                    "bos_Latn": 450,
                    "slv_Latn": 300,
                    "ces_Latn": 300,
                    "slk_Latn": 300,
                    "ukr_Cyrl": 200,
                    "bel_Cyrl": 150,
                    "bul_Cyrl": 100,
                    "mkd_Cyrl": 100,
                },
                "diagnostic_cues": {
                    "srp_Latn": "Must use clear Ekavian Serbian lexicon/grammar (mleko, vreme, dete, gde, lepo, reka, hleb, voz, hiljada, opština, nedelja, pozorište, treba da + present, januar/februar/mart).",
                    "hrv_Latn": "Must use clear Ijekavian Croatian lexicon/grammar (mlijeko, vrijeme, dijete, gdje, lijepo, rijeka, kruh, vlak, tisuća, općina, tjedan, kazalište, zrak, siječanj/veljača/ožujak/svibanj/kolovoz, infinitive after trebati).",
                    "bos_Latn": "Must use clear Bosnian Ijekavian + Bosnian lexical markers (kahva, lahak, lahko, mahala, avlija, komšija, sedmica, hiljada, općina, hljeb, voz, voziti, amidža, daidža, ćevapi, čaršija, baščaršija, halaliti, merhaba, bujrum).",
                    "slv_Latn": "Must use clear Slovenian lexicon/forms (jaz, sem, kaj, zakaj, hiša, ljudje, včeraj, jutri, prosim, hvala lepa, čeprav, torej, zelo, kje, kdaj, lahko, grem).",
                    "ces_Latn": "Must use Czech-specific letters/words (ř, ě, ů; jsem, protože, děkuji, vůbec, teď, včera, kdyby, pořád, český).",
                    "slk_Latn": "Must use Slovak-specific letters/words (ľ, ĺ, ŕ, ô, ä; som, pretože, ďakujem, veľmi, teraz, včera, tiež, vôbec, pekný).",
                    "ukr_Cyrl": "Must use Ukrainian-specific letters/words (і, ї, є, ґ; дякую, будь ласка, зараз, сьогодні, щось, немає, привіт, дуже).",
                    "bel_Cyrl": "Must use Belarusian-specific letters/words (ў, і; дзякуй, калі ласка, сёння, зараз, вельмі, добра, прывітанне).",
                    "bul_Cyrl": "Must use Bulgarian-specific grammar/lexicon (ъ, postposed definite articles -ът/-та/-то/-те, благодаря, защо, къде, какво, добре, много).",
                    "mkd_Cyrl": "Must use Macedonian-specific letters/lexicon (ќ, ѓ, ѕ, љ, њ, џ; благодарам, зошто, каде, што, денеска, утре, многу, здраво).",
                },
            },
            "cus_01": {
                "role": "Short (6-38 char) unmistakable daily/chat/news utterances for Turkic, Germanic, Austronesian & Iberian close cousins",
                "target_rows": 3000,
                "min_rows": 2900,
                "length_chars_range": [6, 42],
                "label_targets": {
                    "aze_Latn": 450,
                    "tur_Latn": 350,
                    "nld_Latn": 350,
                    "afr_Latn": 350,
                    "nob_Latn": 300,
                    "dan_Latn": 300,
                    "nno_Latn": 250,
                    "ind_Latn": 225,
                    "msa_Latn": 225,
                    "spa_Latn": 100,
                    "cat_Latn": 100,
                },
                "diagnostic_cues": {
                    "aze_Latn": "Must use Azerbaijani orthography/lexicon (ə, x, q; mən, sən, çox, yaxşı, salam, necəsən, gedirəm, təşəkkür, bəli, xeyr, indi, sabah).",
                    "tur_Latn": "Must use Turkish-specific lexicon/morphology (ben, sen, çok, iyi, merhaba, nasılsın, gidiyorum, teşekkür, şimdi, yarın, değil, -iyor).",
                    "nld_Latn": "Must use Dutch-specific articles/verbs/orthography (ik heb, wij zijn, het huis, niet, omdat, morgen, graag, eigenlijk, ij/oe/ui, gezellig).",
                    "afr_Latn": "Must use Afrikaans-specific grammar/orthography (ek het, ons is, die huis, double negation nie...nie, môre, baie, lekker, vandag, verstaan, gister).",
                    "nob_Latn": "Must use Bokmål-specific spelling/lexicon (jeg, ikke, kjøpe, kjære, hva, hvorfor, hvordan, veldig, mye, sammen, kanskje, hyggelig).",
                    "dan_Latn": "Must use Danish-specific spelling/lexicon (jeg, ikke, købe, kære, hvad, hvorfor, hvordan, meget, også, lige, måske, rigtig, selvfølgelig, b/d/g lenition like mad/gode/uge).",
                    "nno_Latn": "Must use Nynorsk-specific forms (eg, ikkje, kva, kvifor, korleis, mykje, framleis, berre, noko, nokon, å kjøpa/kjøpe, veit, seier).",
                    "ind_Latn": "Must use distinctly Indonesian daily words (tidak, bisa, banget, ngapain, mobil, rumah sakit, kantor, uang, gratis, kemarin, minggu, banget, dong, sih).",
                    "msa_Latn": "Must use distinctly Malaysian Malay words (tak, boleh, sangat, kereta, hospital, pejabat, duit, percuma, semalam, seronok, awak, korang, lah, jom).",
                    "spa_Latn": "Must use distinctly Spanish daily phrases (mañana, también, porque, ahora, gracias, verdad, aquí, ñ/¿/¡).",
                    "cat_Latn": "Must use distinctly Catalan orthography/words (això, amb, també, perquè, ara, gràcies, molt, l·l, ny, ç, avui, demà, bon dia).",
                },
            },
        },
    }

    # ------------------------------------------------------------------
    # Target C: 3,500 Realistic Short Code / SQL / CLI / Config / Log Snippets (1 shard)
    # ------------------------------------------------------------------
    task_c_code_spec: dict[str, Any] = {
        "total_target": 3500,
        "min_rows": 3350,
        "label": "zxx_Zxxx",
        "length_chars_range": [8, 150],
        "category_targets": {
            "python_js_ts": 750,
            "rust_go_cpp_java": 500,
            "sql_queries": 400,
            "shell_git_docker_k8s": 600,
            "json_yaml_toml_env": 400,
            "html_css_regex": 300,
            "logs_errors_stacktraces": 350,
            "urls_paths_emails_ids": 200,
        },
        "design_goal": (
            "Every snippet MUST look like real production code, CLI commands, queries, configs, or logs "
            "containing realistic English identifiers/keywords (e.g. user_id, response, status, error, "
            "timeout, deploy, select, where, import, return, async) while still being unmistakably "
            "machine syntax (`zxx_Zxxx`), NOT prose explanations."
        ),
    }

    # ------------------------------------------------------------------
    # Package <=4.5 MB ZIP
    # ------------------------------------------------------------------
    print(f"[3/3] Packaging v0.3 10-specialist ZIP -> {out_zip}...", flush=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".tmp")

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for shard_name, rows in sorted(target_a_shards.items()):
            body = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n"
            zf.writestr(f"shards_rom_v03/{shard_name}.jsonl", body.encode("utf-8"))
        zf.writestr("task_b_cousin_spec.json", json.dumps(task_b_cousin_spec, indent=2, ensure_ascii=False).encode("utf-8"))
        zf.writestr("task_c_code_spec.json", json.dumps(task_c_code_spec, indent=2, ensure_ascii=False).encode("utf-8"))
        zf.writestr("valid_labels.json", json.dumps(list(V1_LABELS_ORDERED), indent=2).encode("utf-8"))
        zf.writestr("verify.py", VERIFY_SCRIPT_V03.encode("utf-8"))

    tmp_zip.replace(out_zip)
    size_mb = out_zip.stat().st_size / (1024 * 1024)

    manifest = {
        "zip_path": str(out_zip),
        "zip_bytes": out_zip.stat().st_size,
        "zip_mb": round(size_mb, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "target_a_total": total_a,
        "target_a_shards": {k: len(v) for k, v in sorted(target_a_shards.items())},
        "target_a_by_label": dict(sorted(a_counts.items())),
        "target_b_cousins_target": task_b_cousin_spec["total_target"],
        "target_c_code_target": task_c_code_spec["total_target"],
    }
    out_zip.with_name("PACKET_MANIFEST_V03.json").write_text(
        json.dumps(manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Done in {manifest['elapsed_sec']}s! Built {out_zip} ({size_mb:.2f} MB) | "
        f"Target A={total_a:,} (7 shards), Target B={task_b_cousin_spec['total_target']:,} (2 shards), "
        f"Target C={task_c_code_spec['total_target']:,} (1 shard)",
        flush=True,
    )
    return manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build <=5MB Gemini Work v0.3.0 10-specialist ZIP.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_ZIP)
    args = ap.parse_args()
    build_packet_v03(args.out)


if __name__ == "__main__":
    main()
