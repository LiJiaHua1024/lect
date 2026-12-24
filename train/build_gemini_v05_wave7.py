"""Build local-disk Gemini Work v0.5 Wave 7 workspace (10 shards, 40,000 surgical rows).

Writes directly to `E:/lect/train/data/gemini_v05/wave7/`:
  - `in/spec.json`: exact shard quotas, length/word/case/script rules
  - `in/prior_hashes.json`: blake2b-64 dedup hashes across ALL v0.2-v0.4 + v0.5 Waves 2-6 rows
  - `out/`: target directory for `w7_00.jsonl` .. `w7_09.jsonl`
  - `verify.py`: standalone closed-loop validator (exit code 0 == Wave 7 complete)

Usage:
    uv run --no-sync --group bench python -m train.build_gemini_v05_wave7
"""

from __future__ import annotations

import hashlib
import io
import json
import time
from pathlib import Path
from typing import Any

import zstandard as zstd

from train.script_guard import V1_LABELS_ORDERED

DATA_ROOT = Path(__file__).resolve().parent / "data"
WAVE7_DIR = DATA_ROOT / "gemini_v05" / "wave7"

PRIOR_ZST_PATHS = (
    DATA_ROOT / "gemini_v02_clean" / "task_b_romanized.jsonl.zst",
    DATA_ROOT / "gemini_v03_clean" / "target_a_romanized.jsonl.zst",
    DATA_ROOT / "gemini_v04_clean" / "task_a_lexicon.jsonl.zst",
    DATA_ROOT / "gemini_v04_clean" / "task_b_gaps.jsonl.zst",
    DATA_ROOT / "gemini_v05_clean" / "wave2_romanized.jsonl.zst",
    DATA_ROOT / "gemini_v05_clean" / "wave3_lexicon.jsonl.zst",
    DATA_ROOT / "gemini_v05_clean" / "wave4_cousin_ascii.jsonl.zst",
    DATA_ROOT / "gemini_v05_clean" / "wave5_mixed.jsonl.zst",
    DATA_ROOT / "gemini_v05_clean" / "wave6_noise_entities.jsonl.zst",
)


def _h64(s: str) -> str:
    return hashlib.blake2b(s.strip().casefold().encode("utf-8"), digest_size=8).hexdigest()


def _collect_prior_hashes() -> list[str]:
    hashes: set[str] = set()
    dctx = zstd.ZstdDecompressor()
    for p in PRIOR_ZST_PATHS:
        if not p.exists():
            continue
        with p.open("rb") as fh, dctx.stream_reader(fh) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8"):
                if not line.strip():
                    continue
                obj = json.loads(line)
                txt = str(obj.get("text", "")).strip()
                if txt:
                    hashes.add(_h64(txt))
    return sorted(hashes)


WAVE7_SPEC: dict[str, Any] = {
    "wave": "wave7_short_targeted",
    "total_target_rows": 40000,
    "shards": {
        "w7_00": {
            "theme": "Colloquial dialectal Arabic (Egyptian/Levantine/Gulf/Iraqi/Maghrebi -> ara_Arab) vs Persian/Urdu/Sorani short contrast",
            "min_rows": 3840,
            "length_chars_range": [3, 55],
            "max_words": 7,
            "label_targets": {
                "ara_Arab": 2800,
                "fas_Arab": 600,
                "urd_Arab": 400,
                "kur_Arab": 200,
            },
            "guidance": (
                "ara_Arab (2800): short colloquial spoken Arabic replies & micro-sentences (4-45 chars, >=45% <=14 chars) "
                "balanced across Egyptian (ايه ده، معرفش، ازيك، وحشتني، مفيش، عايز), Levantine (شو اخبارك، بدي روح، ما بعرف، كتير منيح، هيك), "
                "Gulf (شلونك، وش السالفة، ما ادري، ابشر), Iraqi (شكو ماكو، شلونج، هاي فلوسي، ماكو شي), Maghrebi (شنو كاين، لاباس، بزاف، عافاك). "
                "fas_Arab (600): unmistakable Persian using پ/چ/ژ/گ/می/نمی/است/هستم/خوبم/چطور. "
                "urd_Arab (400): unmistakable Urdu using ٹ/ڈ/ڑ/ں/ے/ہوں/ہے/نہیں/کیا/کیسے. "
                "kur_Arab (200): unmistakable Sorani Kurdish using ێ/ۆ/ڕ/ڵ/ڤ/چ/گ."
            ),
        },
        "w7_01": {
            "theme": "Dialectal Arabizi (heavy Levantine + Egyptian/Gulf/Maghrebi) vs Finglish & Roman Urdu",
            "min_rows": 3840,
            "length_chars_range": [4, 70],
            "max_words": 10,
            "ascii_only": True,
            "arabizi_digit_range": [0.35, 0.65],
            "label_targets": {
                "ara_Latn": 3000,
                "fas_Latn": 600,
                "urd_Latn": 400,
            },
            "guidance": (
                "Pure ASCII keyboard text only. ara_Latn (3000): 45% Levantine (sho/shu/bdi/bdk/bdha/kifak/mnih/kteer/r2yk/al... vowel-dropped), "
                "20% Egyptian, 15% Gulf, 20% Maghrebi Darija. Include BOTH Arabizi numeral forms (2/3/5/7/8/9, 35%-65% of ara_Latn rows) "
                "AND numeral-free vowel-dropped Levantine/Maghrebi chat (35%-65%, e.g. 'sho asmk?', 'bdk nrouh nshrb qhoua?', 'alsyara bdha ghsyl'). "
                "At least 35% of rows should be short 1-4 word replies (4-24 chars). "
                "fas_Latn (600): unmistakable Finglish (shode/bood/kheili/chetori/mikhastam/nafahmidam/dorost). "
                "urd_Latn (400): unmistakable Roman Urdu (kya haal hai/nahi pata/theek hoon/kal milte hain)."
            ),
        },
        "w7_02": {
            "theme": "Title Case song, album, book, movie, and article titles across 16 languages",
            "min_rows": 3840,
            "length_chars_range": [6, 55],
            "max_words": 6,
            "require_title_case_latin": True,
            "label_targets": {
                "eng_Latn": 1200,
                "fra_Latn": 350,
                "deu_Latn": 350,
                "spa_Latn": 350,
                "ita_Latn": 250,
                "por_Latn": 250,
                "nld_Latn": 200,
                "swe_Latn": 150,
                "nob_Latn": 150,
                "dan_Latn": 150,
                "pol_Latn": 150,
                "tur_Latn": 150,
                "rus_Cyrl": 100,
                "jpn_Jpan": 100,
                "kor_Hang": 50,
                "zho_Hans": 50,
            },
            "guidance": (
                "Natural 2-5 word song, album, book, movie, podcast, or article titles. "
                "For ALL Latin-script languages, write in Title Case (capitalizing content words, e.g. 'Midnight Over Glass Harbor', "
                "'Les Ombres du Matin', 'Schatten im Winterwald', 'Caminos del Silencio'). "
                "Avoid bare ambiguous person/city names alone (e.g. 'Maria Silva'); include real lexical words unmistakable to the target language."
            ),
        },
        "w7_03": {
            "theme": "Ultra-short 2-14 char micro-utterances: Nordic + West Germanic + Romance",
            "min_rows": 3840,
            "length_chars_range": [2, 14],
            "max_words": 4,
            "max_10char_min_ratio": 0.60,
            "label_targets": {
                "nob_Latn": 550,
                "dan_Latn": 550,
                "swe_Latn": 500,
                "nno_Latn": 400,
                "isl_Latn": 250,
                "deu_Latn": 350,
                "nld_Latn": 350,
                "afr_Latn": 250,
                "spa_Latn": 200,
                "por_Latn": 200,
                "ita_Latn": 200,
                "fra_Latn": 200,
            },
            "guidance": (
                "Strict 2-14 characters (>=60% must be <=10 characters!). Everyday 1-3 word micro-sentences, replies, questions, imperatives, "
                "with unmistakable shibboleths separating nob/nno/dan/swe (e.g. nno 'Eg kjem', 'Ikkje no', 'Kva skjer'; nob 'Jeg vet', 'Hva skjer?'; "
                "dan 'Jeg ved', 'Hvordan?', 'Hvad så?'; swe 'Jag vet', 'Vad gör du', 'Är du här') and nld/afr/deu and spa/por/ita/fra. "
                "Mix ~55% sentence-case, ~45% lowercase."
            ),
        },
        "w7_04": {
            "theme": "Ultra-short 2-14 char micro-utterances: Slavic cousins (Latin + Cyrillic)",
            "min_rows": 3840,
            "length_chars_range": [2, 14],
            "max_words": 4,
            "max_10char_min_ratio": 0.60,
            "label_targets": {
                "hrv_Latn": 450,
                "srp_Latn": 450,
                "bos_Latn": 350,
                "slv_Latn": 300,
                "ces_Latn": 400,
                "slk_Latn": 400,
                "pol_Latn": 250,
                "ukr_Cyrl": 350,
                "rus_Cyrl": 300,
                "bel_Cyrl": 250,
                "bul_Cyrl": 250,
                "mkd_Cyrl": 250,
            },
            "guidance": (
                "Strict 2-14 characters (>=60% must be <=10 characters!). Every item must contain a genuine morphological, orthographic, "
                "or lexical shibboleth separating close Slavic cousins (hrv Ijekavian/tisuća/vlak/kruh vs srp Ekavian/hleb/mleko/gde/šta vs "
                "bos kahva/lahko/baš vs slv kje/zakaj/hvala/nimam; ces ř/ě/ů/nechci vs slk ô/ä/ľ/ŕ/nie/chcem; ukr і/ї/є/ґ/дякую vs "
                "bel ў/і/дзякуй vs rus ы/э/ё/привет vs bul ъ/ще/къде vs mkd ѓ/ќ/ѕ/каде/нешто)."
            ),
        },
        "w7_05": {
            "theme": "Ultra-short 2-14 char micro-utterances: Turkic + Austronesian + Baltic + Uralic",
            "min_rows": 3840,
            "length_chars_range": [2, 14],
            "max_words": 4,
            "max_10char_min_ratio": 0.60,
            "label_targets": {
                "aze_Latn": 550,
                "tur_Latn": 450,
                "uzb_Latn": 250,
                "msa_Latn": 500,
                "ind_Latn": 500,
                "jav_Latn": 250,
                "tgl_Latn": 250,
                "ceb_Latn": 250,
                "lav_Latn": 250,
                "lit_Latn": 250,
                "est_Latn": 250,
                "fin_Latn": 250,
            },
            "guidance": (
                "Strict 2-14 characters (>=60% must be <=10 characters!). Unmistakable cousin markers: "
                "aze_Latn (ə/x/q/mən/sən/nə/yox/hə/harda/necəsən) vs tur_Latn (ben/sen/hayır/nerede/nasılsın/şey/değil); "
                "msa_Latn (tak/nak/jom/dah/awak/kereta/pejabat/seronok) vs ind_Latn (gak/nggak/udah/banget/gue/kamu/bikin/dong); "
                "jav_Latn vs tgl_Latn vs ceb_Latn; lav_Latn (ā/ē/ī/ū/ķ/ļ/ņ) vs lit_Latn (ą/č/ę/ė/į/š/ų/ū/ž); est_Latn (õ/ü/ei tea) vs fin_Latn."
            ),
        },
        "w7_06": {
            "theme": "Ultra-short 2-14 char micro-utterances: South Asian shared scripts (Deva/Beng) + CJK",
            "min_rows": 3840,
            "length_chars_range": [2, 14],
            "max_words": 4,
            "max_10char_min_ratio": 0.60,
            "label_targets": {
                "hin_Deva": 600,
                "mar_Deva": 600,
                "nep_Deva": 600,
                "ben_Beng": 600,
                "asm_Beng": 500,
                "zho_Hans": 300,
                "zho_Hant": 300,
                "yue_Hant": 250,
                "jpn_Jpan": 250,
            },
            "guidance": (
                "Strict 2-14 characters (>=60% must be <=10 characters!). Strictly target native script. "
                "hin_Deva (है/हूँ/नहीं/क्या/कैसे/ठीक/अच्छा) vs mar_Deva (ळ/आहे/नाही/तुम्ही/काय/खूप/छान/झाले/कसे) vs "
                "nep_Deva (छ/छन्/होइन/तिमी/कस्तो/गर्नु/राम्रो/कहाँ); "
                "ben_Beng (র/ব/আছি/নেই/কি/কেমন/করে/ভালো/এখন) vs asm_Beng (ৰ/ৱ/আছে/নাই/কেনে/মই/তুমি/ভাল/আজি); "
                "zho_Hans (simplified chars), zho_Hant (traditional standard Mandarin), yue_Hant (Cantonese markers 係/唔/佢/咗/嘅/冇/咩/點解), "
                "jpn_Jpan (must include hiragana or katakana)."
            ),
        },
        "w7_07": {
            "theme": "Exact 2-word everyday colloquial pairs across 20 major European & Slavic languages",
            "min_rows": 3840,
            "length_chars_range": [4, 26],
            "exact_words": 2,
            "label_targets": {
                "eng_Latn": 250,
                "fra_Latn": 250,
                "deu_Latn": 250,
                "spa_Latn": 250,
                "ita_Latn": 200,
                "por_Latn": 200,
                "nld_Latn": 200,
                "pol_Latn": 200,
                "ron_Latn": 200,
                "hun_Latn": 200,
                "fin_Latn": 200,
                "swe_Latn": 200,
                "dan_Latn": 200,
                "nob_Latn": 200,
                "ces_Latn": 200,
                "slk_Latn": 200,
                "tur_Latn": 150,
                "vie_Latn": 150,
                "rus_Cyrl": 150,
                "ukr_Cyrl": 150,
            },
            "guidance": (
                "EXACTLY 2 whitespace-separated words (4-26 chars) per row. Natural verb+object, adj+noun, pron+verb, prep+noun pairs "
                "(e.g. 'cold coffee', 'porte ouverte', 'kaltes Wasser', 'buen viaje'). Avoid international cognates ('hotel central'). "
                "Mix ~55% lowercase, ~30% sentence-case, ~15% Title Case."
            ),
        },
        "w7_08": {
            "theme": "Exact 2-word everyday colloquial pairs across 20 secondary/Celtic/African/Balkan languages",
            "min_rows": 3840,
            "length_chars_range": [4, 28],
            "exact_words": 2,
            "label_targets": {
                "cat_Latn": 200,
                "glg_Latn": 200,
                "eus_Latn": 200,
                "cym_Latn": 200,
                "gle_Latn": 200,
                "lat_Latn": 200,
                "epo_Latn": 200,
                "sqi_Latn": 200,
                "mlt_Latn": 200,
                "swa_Latn": 200,
                "hau_Latn": 200,
                "yor_Latn": 200,
                "som_Latn": 200,
                "zul_Latn": 200,
                "xho_Latn": 200,
                "sot_Latn": 200,
                "tsn_Latn": 200,
                "sna_Latn": 200,
                "lug_Latn": 200,
                "mri_Latn": 200,
            },
            "guidance": (
                "EXACTLY 2 whitespace-separated words (4-28 chars) per row. Natural everyday 2-word phrases unmistakable to each language "
                "(avoid English loanwords). Mix ~60% lowercase, ~25% sentence-case, ~15% Title Case."
            ),
        },
        "w7_09": {
            "theme": "Food ingredient snippets (with percentages), product specs, and short web UI labels across 16 languages",
            "min_rows": 3840,
            "length_chars_range": [4, 80],
            "max_words": 14,
            "label_targets": {
                "eng_Latn": 400,
                "fra_Latn": 450,
                "deu_Latn": 450,
                "spa_Latn": 350,
                "ita_Latn": 300,
                "por_Latn": 300,
                "nld_Latn": 300,
                "pol_Latn": 250,
                "ces_Latn": 200,
                "swe_Latn": 200,
                "dan_Latn": 150,
                "nob_Latn": 150,
                "rus_Cyrl": 150,
                "tur_Latn": 150,
                "jpn_Jpan": 100,
                "zho_Hans": 100,
            },
            "guidance": (
                "50% realistic comma-separated food/cosmetic ingredient lists with optional percentages/allergens "
                "(e.g. 'fraise (12%), framboise (10%), sucre de canne', 'Zucker, Kakaobutter (22%), Vollmilchpulver, Salz'); "
                "50% realistic short web/app UI labels, buttons, menu items, and catalog headers (1-4 words, e.g. 'Anmelden', "
                "'In den Warenkorb', 'Se connecter', 'Mot de passe oublié', 'Añadir al carrito', 'Accedi al conto', 'Logga in')."
            ),
        },
    },
}


VERIFY_WAVE7_PY = r'''"""Standalone closed-loop validator for Gemini Work Wave 7 (10 shards, 40,000 rows)."""

from __future__ import annotations

import argparse
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

ARABIZI_DIGIT_RE = re.compile(r"[a-zA-Z][235789]|[235789][a-zA-Z]")

SCRIPT_RE: dict[str, re.Pattern[str]] = {
    "Latn": re.compile(r"[A-Za-zÀ-ÖØ-öø-ÿĀ-žḀ-ỿ]"),
    "Cyrl": re.compile(r"[\u0400-\u052F]"),
    "Arab": re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]"),
    "Deva": re.compile(r"[\u0900-\u097F]"),
    "Beng": re.compile(r"[\u0980-\u09FF]"),
    "Hans": re.compile(r"[\u4E00-\u9FFF]"),
    "Hant": re.compile(r"[\u4E00-\u9FFF]"),
    "Jpan": re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]"),
    "Hang": re.compile(r"[\uAC00-\uD7AF]"),
}
NON_LATIN_RE = re.compile(r"[\u0400-\u052F\u0600-\u06FF\u0900-\u09FF\u3040-\u30FF\u4E00-\u9FFF\uAC00-\uD7AF]")
JP_KANA_RE = re.compile(r"[\u3040-\u30FF]")


def _h64(s: str) -> str:
    return hashlib.blake2b(s.strip().casefold().encode("utf-8"), digest_size=8).hexdigest()


def _script_ok(txt: str, lbl: str) -> bool:
    sc = lbl.split("_", 1)[1]
    if sc == "Latn":
        return bool(SCRIPT_RE["Latn"].search(txt)) and not bool(NON_LATIN_RE.search(txt))
    pat = SCRIPT_RE.get(sc)
    if pat is None:
        return True
    if not pat.search(txt):
        return False
    if lbl == "jpn_Jpan" and not JP_KANA_RE.search(txt):
        return False
    return True


def _is_title_case_latin(txt: str) -> bool:
    words = [w.strip(".,!?;:\"'()[]{}«»—–-¡¿") for w in txt.split()]
    alpha_words = [w for w in words if any(ch.isalpha() for ch in w)]
    if not alpha_words:
        return False
    first = next((ch for ch in alpha_words[0] if ch.isalpha()), "")
    if not first.isupper():
        return False
    cap_cnt = sum(1 for w in alpha_words if next((ch for ch in w if ch.isalpha()), "").isupper())
    return cap_cnt >= max(1, (len(alpha_words) + 1) // 2)


def _read_jsonl(path: Path) -> list[dict]:
    rows: list[dict] = []
    for idx, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path.name}:{idx}: invalid JSON ({exc})") from exc
        if not isinstance(obj, dict):
            raise ValueError(f"{path.name}:{idx}: expected JSON object")
        rows.append(obj)
    return rows


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("in"))
    ap.add_argument("--out-dir", type=Path, default=Path("out"))
    args = ap.parse_args()

    spec = json.loads((args.in_dir / "spec.json").read_text(encoding="utf-8"))
    prior_path = args.in_dir / "prior_hashes.json"
    prior_hashes = set(json.loads(prior_path.read_text(encoding="utf-8"))) if prior_path.exists() else set()

    errors: list[str] = []
    global_seen: set[str] = set()
    total = dups = prior_dups = 0
    stats: dict[str, dict] = {}

    for shard_name, cfg in spec["shards"].items():
        out_p = args.out_dir / f"{shard_name}.jsonl"
        if not out_p.exists():
            errors.append(f"Missing output shard: {out_p}")
            continue
        try:
            rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(str(e))
            continue

        if len(rows) < int(cfg["min_rows"]):
            errors.append(f"{out_p.name}: only {len(rows)} rows (need >= {cfg['min_rows']})")

        allowed = set(cfg["label_targets"].keys())
        min_len, max_len = cfg["length_chars_range"]
        max_words = cfg.get("max_words")
        exact_words = cfg.get("exact_words")
        ascii_only = bool(cfg.get("ascii_only", False))
        req_tc = bool(cfg.get("require_title_case_latin", False))
        min_10_ratio = cfg.get("max_10char_min_ratio")
        ara_dig_rng = cfg.get("arabizi_digit_range")

        shard_lbl: Counter[str] = Counter()
        bad_lbl = bad_len = bad_script = bad_ascii = bad_tc = le10_cnt = 0
        ara_dig = ara_tot = tc_tot = 0
        prefix_counts: dict[str, Counter[str]] = {}

        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl not in allowed:
                bad_lbl += 1
                continue
            nw = len(txt.split())
            if not (min_len <= len(txt) <= max_len):
                bad_len += 1
            elif exact_words is not None and nw != int(exact_words):
                bad_len += 1
            elif max_words is not None and nw > int(max_words):
                bad_len += 1
            if len(txt) <= 10:
                le10_cnt += 1
            if not _script_ok(txt, lbl):
                bad_script += 1
            if ascii_only and not txt.isascii():
                bad_ascii += 1
            if req_tc and lbl.endswith("_Latn"):
                tc_tot += 1
                if not _is_title_case_latin(txt):
                    bad_tc += 1
            if lbl == "ara_Latn" and ara_dig_rng is not None:
                ara_tot += 1
                if ARABIZI_DIGIT_RE.search(txt):
                    ara_dig += 1

            h = _h64(txt)
            if h in prior_hashes:
                prior_dups += 1
            elif h in global_seen:
                dups += 1
            else:
                global_seen.add(h)
                shard_lbl[lbl] += 1
                k = txt.casefold()
                toks = k.split()
                pref = " ".join(toks[:2]) if len(toks) >= 3 else k[:8]
                prefix_counts.setdefault(lbl, Counter())[pref] += 1
            total += 1

        n_r = max(1, len(rows))
        if bad_lbl > 0:
            errors.append(f"{out_p.name}: {bad_lbl} invalid labels")
        if bad_len > int(n_r * 0.04):
            errors.append(f"{out_p.name}: {bad_len} rows outside length/word bounds")
        if bad_script > int(n_r * 0.02):
            errors.append(f"{out_p.name}: {bad_script} rows failed script check")
        if ascii_only and bad_ascii > int(n_r * 0.02):
            errors.append(f"{out_p.name}: {bad_ascii} non-ASCII rows")
        if req_tc and tc_tot >= 100 and (bad_tc / tc_tot) > 0.08:
            errors.append(f"{out_p.name}: {bad_tc}/{tc_tot} Latin titles not Title Case")
        if min_10_ratio is not None and (le10_cnt / n_r) < float(min_10_ratio):
            errors.append(f"{out_p.name}: <=10-char ratio {le10_cnt/n_r:.1%} < {float(min_10_ratio):.0%}")
        if ara_dig_rng is not None and ara_tot >= 200:
            r_dig = ara_dig / ara_tot
            if not (ara_dig_rng[0] <= r_dig <= ara_dig_rng[1]):
                errors.append(f"{out_p.name}: ara_Latn digit ratio {r_dig:.1%} outside {ara_dig_rng}")

        for lbl, tgt_n in cfg["label_targets"].items():
            min_n = int(tgt_n * 0.90)
            if shard_lbl[lbl] < min_n:
                errors.append(f"{out_p.name}: {lbl} has {shard_lbl[lbl]} unique new rows (need >= {min_n})")
            pc = prefix_counts.get(lbl)
            if pc and shard_lbl[lbl] >= 120:
                top_p, top_c = pc.most_common(1)[0]
                if top_c > max(15, int(shard_lbl[lbl] * 0.07)):
                    errors.append(
                        f"{out_p.name}: repetition in {lbl} (prefix {top_p!r} appears {top_c}/{shard_lbl[lbl]})"
                    )

        stats[shard_name] = {
            "rows": len(rows),
            "unique_new": sum(shard_lbl.values()),
            **({"le10_pct": round(le10_cnt / n_r, 3)} if min_10_ratio is not None else {}),
            **({"ara_digit_pct": round(ara_dig / max(1, ara_tot), 3)} if ara_tot else {}),
        }

    if dups > int(max(1, total) * 0.04):
        errors.append(f"Too many intra-wave duplicates: {dups}/{total}")
    if prior_dups > int(max(1, total) * 0.05):
        errors.append(f"Too many duplicates overlapping prior waves: {prior_dups}/{total}")

    print(
        json.dumps(
            {
                "wave": spec["wave"],
                "total": total,
                "unique_new": len(global_seen),
                "dups": dups,
                "prior_dups": prior_dups,
                "shards": stats,
                "error_count": len(errors),
            },
            indent=2,
            ensure_ascii=False,
        )
    )
    if errors:
        print("\nFAILED CHECKS:")
        for e in errors[:50]:
            print("  -", e)
        return 1
    print("\nWAVE7_SHORT_TARGETED ALL CHECKS PASSED.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def main() -> None:
    t0 = time.perf_counter()
    valid_set = set(V1_LABELS_ORDERED)
    for sh, cfg in WAVE7_SPEC["shards"].items():
        for lbl in cfg["label_targets"]:
            assert lbl in valid_set, f"Invalid label {lbl} in {sh}"
        assert sum(cfg["label_targets"].values()) == 4000, f"Shard {sh} target sum != 4000"

    in_dir = WAVE7_DIR / "in"
    out_dir = WAVE7_DIR / "out"
    in_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    prior_hashes = _collect_prior_hashes()
    (in_dir / "spec.json").write_text(json.dumps(WAVE7_SPEC, indent=2, ensure_ascii=False), encoding="utf-8")
    (in_dir / "prior_hashes.json").write_text(json.dumps(prior_hashes), encoding="utf-8")
    (WAVE7_DIR / "verify.py").write_text(VERIFY_WAVE7_PY, encoding="utf-8")

    print(
        f"[Wave 7] Built {WAVE7_DIR} (10 shards x 4,000 = 40,000 rows, "
        f"{len(prior_hashes):,} prior dedup hashes) in {time.perf_counter()-t0:.2f}s"
    )


if __name__ == "__main__":
    main()
