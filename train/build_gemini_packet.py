"""Build a self-contained <=4.5 MB ZIP packet for Gemini Work 10-specialist-subagent data curation.

Partitions work across 10 cleanly isolated specialist subagents (zero cross-task context pollution,
realistic ~2,500-3,000 items per subagent so 100% of outputs come from native LLM linguistic
judgment rather than Python heuristics or template loops):

  Task A (`shards_adjudicate/adj_00..03.jsonl`, 4 specialist subagents, ~10,000 items):
      High-value QBC Stage-1 vs Stage-2 disagreement / low-confidence close-cousin short utterances,
      grouped by language family (`adj_00` Germanic+Romance, `adj_01` Slavic Latin+Cyrillic,
      `adj_02` Austronesian+Turkic+Baltic/Uralic+Nguni, `adj_03` Arabic+Indic+Bengali+CJK),
      with 20 hidden unambiguous canary checks (5 per shard) saved ONLY in the local private manifest.

  Task B (`shards_romanize/rom_00..03.jsonl`, 4 specialist subagents, 10,000 items):
      Clean short conversational/dialectal native utterances grouped by family (`rom_00` North
      Indo-Aryan, `rom_01` Dravidian+East/Island South Asian, `rom_02` Dialectal Arabizi+Pinglish+
      Greeklish+Thai, `rom_03` Cyrillic Translit+High-Gap Indic) for authentic WhatsApp/keyboard
      romanization.

  Task C (`task_c_spec.json`, 2 specialist subagents, 6,000 unique utterances):
      - `mix_00` (3,000): Short non-Latin dev/chat sentences (CJK/Kana/Hangul/Cyrl/Arab) containing
        1-2 natural ASCII English/tech/brand words.
      - `mix_01` (3,000): Short Latin-script sentences with foreign loanwords (`eng/fra/deu/spa/ita`)
        and authentic Hinglish (`hin_Latn`) / Spanglish (`spa_Latn`) code-switching.

Usage:
    uv run --group bench python -m train.build_gemini_packet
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
from lect import Detector
from train.augment import random_short_crop
from train.data_pipeline import BENCH_DECONTAM_PATH, RAW_CACHE_V2_DIR
from train.script_guard import V1_LABELS_ORDERED, passes_native_purity

HARD_MINED_PATH = Path(__file__).resolve().parent / "data" / "hard_mined_v2b" / "hard.jsonl.zst"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "lect_v2b.lect"
DEFAULT_OUT_ZIP = Path(__file__).resolve().parent / "data" / "gemini_pack_v02" / "lect_v02_gemini_pack.zip"

# Close-cousin groups -> assigned to 4 family-specialized Task A shards (adj_00..03)
COUSIN_SHARD_GROUPS: tuple[tuple[str, tuple[tuple[str, ...], ...]], ...] = (
    (
        "adj_00",
        (
            ("nld_Latn", "afr_Latn", "deu_Latn"),
            ("nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "isl_Latn"),
            ("spa_Latn", "por_Latn", "cat_Latn", "glg_Latn", "ita_Latn"),
        ),
    ),
    (
        "adj_01",
        (
            ("bos_Latn", "hrv_Latn", "srp_Latn", "slv_Latn"),
            ("ces_Latn", "slk_Latn", "pol_Latn"),
            ("rus_Cyrl", "ukr_Cyrl", "bel_Cyrl", "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl"),
        ),
    ),
    (
        "adj_02",
        (
            ("ind_Latn", "msa_Latn", "tgl_Latn"),
            ("tur_Latn", "aze_Latn", "uzb_Latn"),
            ("lav_Latn", "lit_Latn", "est_Latn", "fin_Latn"),
            ("xho_Latn", "zul_Latn"),
        ),
    ),
    (
        "adj_03",
        (
            ("ara_Arab", "fas_Arab", "urd_Arab", "kur_Arab"),
            ("hin_Deva", "mar_Deva", "nep_Deva"),
            ("ben_Beng", "asm_Beng"),
            ("zho_Hans", "zho_Hant", "yue_Hant"),
        ),
    ),
)

# Per-class Task A quotas (~2,500 per shard -> ~10,000 total, weighted toward top error pairs)
TASK_A_QUOTAS: dict[str, int] = {
    # adj_00 (target ~2,500)
    "nld_Latn": 260,
    "afr_Latn": 260,
    "deu_Latn": 130,
    "nob_Latn": 250,
    "nno_Latn": 220,
    "dan_Latn": 250,
    "swe_Latn": 150,
    "isl_Latn": 100,
    "spa_Latn": 210,
    "por_Latn": 180,
    "cat_Latn": 210,
    "glg_Latn": 180,
    "ita_Latn": 100,
    # adj_01 (target ~2,500)
    "bos_Latn": 250,
    "hrv_Latn": 250,
    "srp_Latn": 250,
    "slv_Latn": 180,
    "ces_Latn": 230,
    "slk_Latn": 230,
    "pol_Latn": 120,
    "rus_Cyrl": 220,
    "ukr_Cyrl": 220,
    "bel_Cyrl": 140,
    "bul_Cyrl": 140,
    "mkd_Cyrl": 140,
    "srp_Cyrl": 130,
    # adj_02 (target ~2,500)
    "ind_Latn": 280,
    "msa_Latn": 280,
    "tgl_Latn": 140,
    "tur_Latn": 210,
    "aze_Latn": 220,
    "uzb_Latn": 210,
    "lav_Latn": 190,
    "lit_Latn": 190,
    "est_Latn": 210,
    "fin_Latn": 190,
    "xho_Latn": 190,
    "zul_Latn": 190,
    # adj_03 (target ~2,500)
    "ara_Arab": 230,
    "fas_Arab": 230,
    "urd_Arab": 210,
    "kur_Arab": 180,
    "hin_Deva": 220,
    "mar_Deva": 220,
    "nep_Deva": 200,
    "ben_Beng": 180,
    "asm_Beng": 180,
    "zho_Hans": 220,
    "zho_Hant": 210,
    "yue_Hant": 220,
}

# 20 fixed unambiguous canary checks (5 per Task A shard) for post-return automated quality audit.
# Gold answers are NEVER written into the ZIP; they stay in local PACKET_MANIFEST_PRIVATE.json.
CANARY_CHECKS_BY_SHARD: dict[str, tuple[tuple[str, list[str], str], ...]] = {
    "adj_00": (
        ("Ik ga morgen naar Amsterdam met de trein.", ["nld_Latn", "afr_Latn", "deu_Latn"], "nld_Latn"),
        ("Ek gaan môre kaapstad toe met my kar.", ["nld_Latn", "afr_Latn", "deu_Latn"], "afr_Latn"),
        ("Jeg skal kjøpe nye sko i Oslo i morgen.", ["nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "isl_Latn"], "nob_Latn"),
        ("Jeg skal købe nye sko i København i morgen.", ["nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "isl_Latn"], "dan_Latn"),
        ("https://api.example.com/v2/status?ok=1", ["spa_Latn", "por_Latn", "cat_Latn", "glg_Latn", "ita_Latn"], "zxx_Zxxx"),
    ),
    "adj_01": (
        ("Привет, как у тебя сегодня дела на работе?", ["rus_Cyrl", "ukr_Cyrl", "bel_Cyrl", "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl"], "rus_Cyrl"),
        ("Привіт, як у тебе сьогодні справи на роботі?", ["rus_Cyrl", "ukr_Cyrl", "bel_Cyrl", "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl"], "ukr_Cyrl"),
        ("Děkuji moc, uvidíme se zítra v Praze.", ["ces_Latn", "slk_Latn", "pol_Latn"], "ces_Latn"),
        ("Ďakujem veľmi pekne, vidíme sa zajtra v Bratislave.", ["ces_Latn", "slk_Latn", "pol_Latn"], "slk_Latn"),
        ("ERR_TIMEOUT_504 #88412", ["bos_Latn", "hrv_Latn", "srp_Latn", "slv_Latn"], "zxx_Zxxx"),
    ),
    "adj_02": (
        ("Saya mau beli nasi goreng di Jakarta malam ini.", ["ind_Latn", "msa_Latn", "tgl_Latn"], "ind_Latn"),
        ("Kereta api dari Kuala Lumpur ke Johor Bahru lewat sikit.", ["ind_Latn", "msa_Latn", "tgl_Latn"], "msa_Latn"),
        ("Yarın İstanbul'da hava çok güneşli olacak.", ["tur_Latn", "aze_Latn", "uzb_Latn"], "tur_Latn"),
        ("Sabah Bakıda hava çox günəşli olacaq.", ["tur_Latn", "aze_Latn", "uzb_Latn"], "aze_Latn"),
        ("Ngiyabonga kakhulu ngosizo lwakho namhlanje.", ["xho_Latn", "zul_Latn"], "zul_Latn"),
    ),
    "adj_03": (
        ("你今日食咗飯未呀？我哋陣間去飲茶。", ["zho_Hans", "zho_Hant", "yue_Hant"], "yue_Hant"),
        ("今天天气真不错，我们晚上去吃火锅吧。", ["zho_Hans", "zho_Hant", "yue_Hant"], "zho_Hans"),
        ("請問這班列車有沒有停靠台北車站？", ["zho_Hans", "zho_Hant", "yue_Hant"], "zho_Hant"),
        ("امروز هوا در تهران خیلی خوب و آفتابی است.", ["ara_Arab", "fas_Arab", "urd_Arab", "kur_Arab"], "fas_Arab"),
        ("आज मुंबई में बहुत तेज़ बारिश हो रही है।", ["hin_Deva", "mar_Deva", "nep_Deva"], "hin_Deva"),
    ),
}

# Family-specialized Task B shards (rom_00..03, 2,500 items each = 10,000 total)
TASK_B_SHARDS: dict[str, tuple[tuple[str, str, int], ...]] = {
    "rom_00": (
        # North Indo-Aryan WhatsApp/SMS romanization
        ("hin_Latn", "hin_Deva", 550),
        ("urd_Latn", "urd_Arab", 500),
        ("mar_Latn", "mar_Deva", 400),
        ("guj_Latn", "guj_Gujr", 350),
        ("pan_Latn", "pan_Guru", 350),
        ("nep_Latn", "nep_Deva", 350),
    ),
    "rom_01": (
        # Dravidian + East/Island South Asian WhatsApp/SMS romanization
        ("ben_Latn", "ben_Beng", 400),
        ("tam_Latn", "tam_Taml", 400),
        ("tel_Latn", "tel_Telu", 400),
        ("kan_Latn", "kan_Knda", 300),
        ("mal_Latn", "mal_Mlym", 300),
        ("ori_Latn", "ori_Orya", 250),
        ("asm_Latn", "asm_Beng", 225),
        ("sin_Latn", "sin_Sinh", 225),
    ),
    "rom_02": (
        # Arabizi (dialectal!) + Pinglish + Greeklish + Karaoke Thai
        ("ara_Latn", "ara_Arab", 1200),
        ("fas_Latn", "fas_Arab", 500),
        ("ell_Latn", "ell_Grek", 400),
        ("tha_Latn", "tha_Thai", 400),
    ),
    "rom_03": (
        # Cyrillic Informal Translit + Extra High-Gap South Asian
        ("rus_Latn", "rus_Cyrl", 600),
        ("ukr_Latn", "ukr_Cyrl", 400),
        ("bul_Latn", "bul_Cyrl", 300),
        ("mkd_Latn", "mkd_Cyrl", 300),
        ("hin_Latn", "hin_Deva", 225),
        ("urd_Latn", "urd_Arab", 225),
        ("tam_Latn", "tam_Taml", 225),
        ("tel_Latn", "tel_Telu", 225),
    ),
}

VERIFY_SCRIPT = r'''#!/usr/bin/env python3
"""Closed-loop validator for Gemini Work v0.2.0 10-specialist-subagent outputs.

Run after all 10 subagents finish writing outputs:
    python3 verify.py --in-dir . --out-dir outputs
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

VALID_TASK_A_SPECIAL = {"und_Zyyy", "zxx_Zxxx", "drop"}
ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")
ARABIZI_DIGIT_RE = re.compile(r"[235789]")

# Script regexes for Task C mix_00 dual-script verification
SCRIPT_PATTERNS = {
    "zho_Hans": re.compile(r"[\u4e00-\u9fff]"),
    "zho_Hant": re.compile(r"[\u4e00-\u9fff]"),
    "yue_Hant": re.compile(r"[\u4e00-\u9fff]"),
    "jpn_Jpan": re.compile(r"[\u3040-\u30ff]"),  # Require at least one Hiragana or Katakana char
    "kor_Hang": re.compile(r"[\uac00-\ud7af]"),
    "rus_Cyrl": re.compile(r"[\u0400-\u04ff]"),
    "ara_Arab": re.compile(r"[\u0600-\u06ff]"),
}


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


def check_task_a(in_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    in_shards = sorted((in_dir / "shards_adjudicate").glob("adj_*.jsonl"))
    total_in = 0
    total_out = 0
    lbl_counts: Counter[str] = Counter()
    for sp in in_shards:
        in_rows = _read_jsonl(sp)
        total_in += len(in_rows)
        in_map = {r["id"]: set(r["candidates"]) | VALID_TASK_A_SPECIAL for r in in_rows}
        out_p = out_dir / "adjudicate" / sp.name
        if not out_p.exists():
            errors.append(f"[Task A] Missing output shard: {out_p}")
            continue
        try:
            out_rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(f"[Task A] {e}")
            continue
        seen: set[str] = set()
        shard_counts: Counter[str] = Counter()
        bad_lbl = 0
        for r in out_rows:
            rid = r.get("id")
            lbl = r.get("label")
            if rid not in in_map:
                errors.append(f"[Task A] {sp.name}: unknown id {rid!r}")
                break
            if rid in seen:
                errors.append(f"[Task A] {sp.name}: duplicate id {rid!r}")
                break
            seen.add(rid)
            if lbl not in in_map[rid]:
                bad_lbl += 1
            else:
                lbl_counts[lbl] += 1
                shard_counts[lbl] += 1
        missing = len(in_map) - len(seen)
        if missing > 0:
            errors.append(f"[Task A] {sp.name}: missing {missing}/{len(in_map)} ids")
        if bad_lbl > 0:
            errors.append(f"[Task A] {sp.name}: {bad_lbl} rows have label outside allowed candidates/special")
        if len(seen) > 0:
            drop_und = shard_counts["drop"] + shard_counts["und_Zyyy"]
            if drop_und > int(len(seen) * 0.30):
                errors.append(f"[Task A] {sp.name}: excessive drop+und_Zyyy ({drop_und}/{len(seen)} > 30%)")
            top_lbl, top_cnt = shard_counts.most_common(1)[0]
            if top_cnt > int(len(seen) * 0.50):
                errors.append(f"[Task A] {sp.name}: degenerate single-label collapse ({top_lbl}: {top_cnt}/{len(seen)})")
        total_out += len(seen)
    return {
        "in": total_in,
        "out": total_out,
        "drop": lbl_counts["drop"],
        "zxx_Zxxx": lbl_counts["zxx_Zxxx"],
        "und_Zyyy": lbl_counts["und_Zyyy"],
    }


def check_task_b(in_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    in_shards = sorted((in_dir / "shards_romanize").glob("rom_*.jsonl"))
    total_in = 0
    total_out = 0
    ara_total = 0
    ara_with_digits = 0
    for sp in in_shards:
        in_rows = _read_jsonl(sp)
        total_in += len(in_rows)
        in_map = {r["id"]: (r["target_label"], r["text"]) for r in in_rows}
        out_p = out_dir / "romanize" / sp.name
        if not out_p.exists():
            errors.append(f"[Task B] Missing output shard: {out_p}")
            continue
        try:
            out_rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(f"[Task B] {e}")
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
                errors.append(f"[Task B] {sp.name}: unknown id {rid!r}")
                break
            if rid in seen:
                errors.append(f"[Task B] {sp.name}: duplicate id {rid!r}")
                break
            seen.add(rid)
            tgt_lbl, src_txt = in_map[rid]
            if lbl != tgt_lbl:
                wrong_lbl += 1
            if len(txt) < 2 or not any(c.isascii() and c.isalpha() for c in txt):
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
                    ara_with_digits += 1
        missing = len(in_map) - len(seen)
        if missing > 0:
            errors.append(f"[Task B] {sp.name}: missing {missing}/{len(in_map)} ids")
        if wrong_lbl > 0:
            errors.append(f"[Task B] {sp.name}: {wrong_lbl} rows mismatched target_label")
        if empty > 0:
            errors.append(f"[Task B] {sp.name}: {empty} rows empty or missing ASCII letters")
        if non_ascii > int(len(in_map) * 0.01):
            errors.append(f"[Task B] {sp.name}: {non_ascii} rows contain non-ASCII chars/diacritics (must be plain ASCII)")
        if bad_ratio > int(len(in_map) * 0.05):
            errors.append(f"[Task B] {sp.name}: {bad_ratio} rows have abnormal romanization length ratio")
        if len(seen) > 100 and len(seen_texts) < int(len(seen) * 0.94):
            errors.append(f"[Task B] {sp.name}: low output uniqueness ({len(seen_texts)}/{len(seen)})")
        total_out += len(seen)
    if ara_total >= 100:
        digit_rate = ara_with_digits / ara_total
        if digit_rate < 0.20:
            errors.append(
                f"[Task B] ara_Latn Arabizi numeral rate too low ({digit_rate:.1%} < 20%): "
                "must use authentic chat numerals (3, 7, 2, 5, 8, 9), not stiff mechanical transliteration"
            )
    return {
        "in": total_in,
        "out": total_out,
        "ara_arabizi_digit_rate": round(ara_with_digits / max(1, ara_total), 3),
    }


def check_task_c(in_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    spec = json.loads((in_dir / "task_c_spec.json").read_text(encoding="utf-8"))
    total = 0
    seen_texts: set[str] = set()
    dup_count = 0
    by_lbl: Counter[str] = Counter()

    for shard_name, shard_cfg in spec["shards"].items():
        out_p = out_dir / "mixed" / f"{shard_name}.jsonl"
        if not out_p.exists():
            errors.append(f"[Task C] Missing output shard: {out_p}")
            continue
        try:
            rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(f"[Task C] {e}")
            continue
        min_rows = int(shard_cfg["min_rows"])
        if len(rows) < min_rows:
            errors.append(f"[Task C] {out_p.name}: only {len(rows)} rows (need >= {min_rows})")

        allowed = set(shard_cfg["label_targets"].keys())
        min_len, max_len = shard_cfg["length_chars_range"]
        require_dual = bool(shard_cfg.get("require_dual_script", False))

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
            if require_dual:
                pat = SCRIPT_PATTERNS.get(lbl)
                if (pat is not None and not pat.search(txt)) or not ASCII_WORD_RE.search(txt):
                    bad_script += 1
            k = txt.casefold()
            if k in seen_texts:
                dup_count += 1
            else:
                seen_texts.add(k)
                by_lbl[lbl] += 1
                shard_lbl[lbl] += 1
                # Track 2-word / 6-char prefix diversity to catch combinatorial template loops
                toks = k.split()
                pref = " ".join(toks[:2]) if len(toks) >= 3 else k[:6]
                prefix_counts.setdefault(lbl, Counter())[pref] += 1
            total += 1

        if bad_lbl > 0:
            errors.append(f"[Task C] {out_p.name}: {bad_lbl} invalid labels")
        if bad_len > int(max(1, len(rows)) * 0.03):
            errors.append(f"[Task C] {out_p.name}: {bad_len} rows outside {min_len}..{max_len} char bounds")
        if require_dual and bad_script > int(max(1, len(rows)) * 0.02):
            errors.append(f"[Task C] {out_p.name}: {bad_script} rows missing required native script + ASCII word pair")
        for lbl, target_n in shard_cfg["label_targets"].items():
            min_lbl = int(target_n * 0.90)
            if shard_lbl[lbl] < min_lbl:
                errors.append(f"[Task C] {out_p.name}: label {lbl} has {shard_lbl[lbl]} unique rows (need >= {min_lbl})")
            pc = prefix_counts.get(lbl)
            if pc and shard_lbl[lbl] >= 100:
                top_pref, top_c = pc.most_common(1)[0]
                if top_c > max(12, int(shard_lbl[lbl] * 0.04)):
                    errors.append(
                        f"[Task C] {out_p.name}: template repetition in {lbl} "
                        f"(prefix {top_pref!r} appears {top_c}/{shard_lbl[lbl]} times)"
                    )

    if dup_count > int(max(1, total) * 0.03):
        errors.append(f"[Task C] Too many duplicates across shards: {dup_count}/{total}")
    return {"total": total, "unique": len(seen_texts), "by_label": dict(sorted(by_lbl.items()))}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    errors: list[str] = []
    sa = check_task_a(args.in_dir, args.out_dir, errors)
    sb = check_task_b(args.in_dir, args.out_dir, errors)
    sc = check_task_c(args.in_dir, args.out_dir, errors)
    print(json.dumps({"task_a": sa, "task_b": sb, "task_c": sc, "error_count": len(errors)}, indent=2, ensure_ascii=False))
    if errors:
        print("\nFAILED CHECKS:")
        for e in errors[:40]:
            print("  -", e)
        return 1
    print("\nALL CHECKS PASSED! Ready to package outputs/ into lect_v02_gemini_outputs.zip.")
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


def build_packet(
    out_zip: Path,
    *,
    model_path: Path = DEFAULT_MODEL_PATH,
    seed: int = 20261212,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    print(f"[1/4] Loading native Rust detector ({model_path.name}) and DecontamIndex...", flush=True)
    det = Detector(model_path)
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)

    label_to_cousins: dict[str, list[str]] = {}
    label_to_shard: dict[str, str] = {}
    for shard_name, groups in COUSIN_SHARD_GROUPS:
        for grp in groups:
            for lbl in grp:
                label_to_cousins[lbl] = list(grp)
                label_to_shard[lbl] = shard_name

    # ------------------------------------------------------------------
    # Task A: Family-Sharded QBC Stage-1 vs Stage-2 Disagreement Adjudication
    # ------------------------------------------------------------------
    print(f"[2/4] Selecting QBC Stage-1/Stage-2 disagreement cousin rows from {HARD_MINED_PATH.name}...", flush=True)
    hard_rows = _iter_jsonl_zst(HARD_MINED_PATH)
    rng.shuffle(hard_rows)

    # bucket[lbl] holds tuples: (prio, txt, s1_lbl, s2_lbl, src)
    by_lbl_pool: dict[str, list[tuple[int, str, str, str, str]]] = {}
    scored = 0
    for rec in hard_rows:
        lbl = rec["label"]
        if lbl not in TASK_A_QUOTAS:
            continue
        quota = TASK_A_QUOTAS[lbl]
        bucket = by_lbl_pool.setdefault(lbl, [])
        if len(bucket) >= quota * 3:
            continue
        txt = rec["text"].strip()
        is_cjk = lbl in {"zho_Hans", "zho_Hant", "yue_Hant"}
        if is_cjk:
            if not (4 <= len(txt) <= 70):
                continue
        else:
            if not (12 <= len(txt) <= 75) or len(txt.split()) < 2:
                continue
        if decontam.is_contaminated(txt):
            continue
        r1 = det.detect(txt, mode="fast", top_k=2)
        r2 = det.detect(txt, mode="stage2", top_k=2)
        scored += 1
        if r1.label != r2.label:
            prio = 0
        elif r1.label != lbl or r1.prob < 0.65 or r2.prob < 0.65:
            prio = 1
        else:
            continue
        bucket.append((prio, txt, r1.label, r2.label, "hard_mined_v2b"))

    # Fallback to raw_cache_v2 for any cousin label under quota (e.g., xho_Latn, zul_Latn)
    for lbl, quota in sorted(TASK_A_QUOTAS.items()):
        bucket = by_lbl_pool.setdefault(lbl, [])
        if len(bucket) >= quota:
            continue
        cache_p = RAW_CACHE_V2_DIR / f"{lbl}.jsonl.zst"
        if not cache_p.exists():
            continue
        raw_rows = _iter_jsonl_zst(cache_p)
        rng.shuffle(raw_rows)
        for rec in raw_rows:
            if len(bucket) >= quota * 2:
                break
            txt = rec["text"].strip()
            is_cjk = lbl in {"zho_Hans", "zho_Hant", "yue_Hant"}
            if len(txt) > 70:
                txt = random_short_crop(txt, rng, min_chars=14 if not is_cjk else 6, max_chars=58)
            if is_cjk:
                if not (4 <= len(txt) <= 70):
                    continue
            else:
                if not (12 <= len(txt) <= 75) or len(txt.split()) < 2:
                    continue
            if decontam.is_contaminated(txt):
                continue
            r1 = det.detect(txt, mode="fast", top_k=2)
            scored += 1
            # Skip easy obvious prose before invoking Stage-2 (20x faster fallback scan)
            if r1.label == lbl and r1.prob >= 0.88:
                continue
            r2 = det.detect(txt, mode="stage2", top_k=2)
            if r1.label != r2.label:
                prio = 0
            elif r1.label != lbl or r1.prob < 0.72 or r2.prob < 0.72:
                prio = 1
            else:
                continue
            bucket.append((prio, txt, r1.label, r2.label, f"raw_cache_v2:{rec.get('src', '?')}"))

    task_a_shards: dict[str, list[dict[str, Any]]] = {sn: [] for sn, _ in COUSIN_SHARD_GROUPS}
    seen_a: set[str] = set()
    canary_meta: list[dict[str, Any]] = []
    private_a_meta: dict[str, dict[str, str]] = {}

    for shard_name, checks in CANARY_CHECKS_BY_SHARD.items():
        for c_i, (c_txt, c_cands, c_gold) in enumerate(checks):
            cid = f"{shard_name}_c{c_i:02d}"
            task_a_shards[shard_name].append({"id": cid, "text": c_txt, "candidates": c_cands})
            canary_meta.append({"id": cid, "shard": shard_name, "gold": c_gold})
            seen_a.add(c_txt.casefold())

    a_counts: Counter[str] = Counter()
    idx_a = 0
    for lbl, quota in sorted(TASK_A_QUOTAS.items()):
        shard_name = label_to_shard[lbl]
        cands = label_to_cousins[lbl]
        items = by_lbl_pool.get(lbl, [])
        items.sort(key=lambda x: x[0])
        taken = 0
        for _, txt, s1_lbl, s2_lbl, src in items:
            if taken >= quota:
                break
            k = txt.casefold()
            if k in seen_a:
                continue
            seen_a.add(k)
            rid = f"adj_{idx_a:05d}"
            task_a_shards[shard_name].append({"id": rid, "text": txt, "candidates": cands})
            private_a_meta[rid] = {
                "upstream_label": lbl,
                "s1_pred": s1_lbl,
                "s2_pred": s2_lbl,
                "src": src,
            }
            idx_a += 1
            taken += 1
            a_counts[lbl] += 1

    for shard_rows in task_a_shards.values():
        rng.shuffle(shard_rows)
    total_a = sum(len(v) for v in task_a_shards.values())
    print(
        f"  Task A ready: {total_a:,} items across 4 family shards "
        f"({', '.join(f'{k}={len(v)}' for k, v in task_a_shards.items())}; scored {scored:,})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Task B: Family-Sharded Colloquial Keyboard Romanization
    # ------------------------------------------------------------------
    print("[3/4] Sampling clean conversational/dialectal native sentences for Task B...", flush=True)
    task_b_shards: dict[str, list[dict[str, Any]]] = {sn: [] for sn in TASK_B_SHARDS}
    b_counts: Counter[str] = Counter()
    seen_b_global: set[str] = set()
    # Cache shuffled source pools so split quotas (e.g. hin_Latn in rom_00 & rom_03) never repeat rows
    src_pool_cache: dict[str, list[str]] = {}
    src_cursor: dict[str, int] = {}

    def _get_source_pool(src_lbl: str) -> list[str]:
        if src_lbl in src_pool_cache:
            return src_pool_cache[src_lbl]
        cache_p = RAW_CACHE_V2_DIR / f"{src_lbl}.jsonl.zst"
        if not cache_p.exists():
            src_pool_cache[src_lbl] = []
            src_cursor[src_lbl] = 0
            return []
        raw_rows = _iter_jsonl_zst(cache_p)
        # Tier 0: dialectal Arabic (fineweb2_arz/apc/ary/ars) for real Arabizi
        tier0 = [r["text"] for r in raw_rows if str(r.get("src", "")).startswith("fineweb2_a")]
        # Tier 1: conversational movie/subtitle lines (opus100)
        tier1 = [r["text"] for r in raw_rows if r.get("src") == "opus100"]
        # Tier 2: general web prose
        tier2 = [
            r["text"]
            for r in raw_rows
            if r.get("src") != "opus100" and not str(r.get("src", "")).startswith("fineweb2_a")
        ]
        rng.shuffle(tier0)
        rng.shuffle(tier1)
        rng.shuffle(tier2)
        if src_lbl == "ara_Arab":
            # Mix 70% dialectal Arabic + 30% conversational opus100 at the front
            ordered = tier0[:900] + tier1 + tier0[900:] + tier2
        else:
            ordered = tier1 + tier2
        src_pool_cache[src_lbl] = ordered
        src_cursor[src_lbl] = 0
        return ordered

    idx_b = 0
    for shard_name, quotas in TASK_B_SHARDS.items():
        for rom_lbl, src_lbl, quota in quotas:
            pool = _get_source_pool(src_lbl)
            cur = src_cursor[src_lbl]
            taken = 0
            while cur < len(pool) and taken < quota:
                s = pool[cur].strip()
                cur += 1
                if len(s) > 75:
                    s = random_short_crop(s, rng, min_chars=20, max_chars=60)
                if src_lbl == "tha_Thai":
                    if not (16 <= len(s) <= 75):
                        continue
                else:
                    if not (18 <= len(s) <= 75) or len(s.split()) < 3:
                        continue
                if "/" in s or s.startswith(("...", '"')):
                    continue
                if not passes_native_purity(s, src_lbl, strict_web=False):
                    continue
                k = s.casefold()
                if k in seen_b_global or decontam.is_contaminated(s):
                    continue
                seen_b_global.add(k)
                task_b_shards[shard_name].append(
                    {
                        "id": f"rom_{idx_b:05d}",
                        "source_label": src_lbl,
                        "target_label": rom_lbl,
                        "text": s,
                    }
                )
                idx_b += 1
                taken += 1
                b_counts[rom_lbl] += 1
            src_cursor[src_lbl] = cur
        rng.shuffle(task_b_shards[shard_name])

    total_b = sum(len(v) for v in task_b_shards.values())
    print(
        f"  Task B ready: {total_b:,} items across 4 family shards "
        f"({', '.join(f'{k}={len(v)}' for k, v in task_b_shards.items())})",
        flush=True,
    )

    # ------------------------------------------------------------------
    # Task C: 2 Specialist Synthesizer Shards (mix_00 & mix_01, 6,000 total)
    # ------------------------------------------------------------------
    task_c_spec: dict[str, Any] = {
        "total_target": 6000,
        "shards": {
            "mix_00": {
                "role": "Short non-Latin dev/chat/daily utterances containing 1-2 natural ASCII English/tech/brand words",
                "target_rows": 3000,
                "min_rows": 2900,
                "length_chars_range": [4, 42],
                "require_dual_script": True,
                "label_targets": {
                    "zho_Hans": 800,
                    "zho_Hant": 400,
                    "yue_Hant": 400,
                    "jpn_Jpan": 500,
                    "kor_Hang": 400,
                    "rus_Cyrl": 250,
                    "ara_Arab": 250,
                },
                "domain_mix": [
                    "software engineering / devops (PR, merge, deploy, bug, API, Docker, Redis, cache, log, timeout, GPU, OOM, CI, branch, commit)",
                    "workplace / office chat (PPT, Excel, PDF, Zoom, Slack, KPI, deadline, email, HR, sync)",
                    "daily life / food / entertainment / shopping (coffee, sushi, VIP, size, app, WiFi, GPS, DJ, live, concert, movie)",
                ],
            },
            "mix_01": {
                "role": "Short Latin-script sentences containing foreign loanwords + authentic Hinglish/Spanglish code-switching",
                "target_rows": 3000,
                "min_rows": 2900,
                "length_chars_range": [6, 72],
                "require_dual_script": False,
                "label_targets": {
                    "eng_Latn": 1400,
                    "fra_Latn": 200,
                    "deu_Latn": 200,
                    "spa_Latn": 600,
                    "ita_Latn": 200,
                    "hin_Latn": 400,
                },
                "sub_quotas": {
                    "eng_Latn": "1,400 casual 2-6 word English sentences containing 1-2 Japanese/Chinese/German/French/Spanish/Hindi/Korean/Arabic loanwords (ramen, sushi, anime, karaoke, manga, ninja, tsunami, origami, dim sum, kung fu, tofu, feng shui, schadenfreude, zeitgeist, kindergarten, wanderlust, deja vu, rendezvous, croissant, cafe, fiesta, siesta, karma, guru, yoga, chai, kimchi, kpop, safari, hummus) where English grammar is strictly the matrix language",
                    "fra_Latn": "200 casual 3-7 word French sentences with 1 English/Japanese loanword",
                    "deu_Latn": "200 casual 3-7 word German sentences with 1 English/Japanese loanword",
                    "ita_Latn": "200 casual 3-7 word Italian sentences with 1 English/Japanese loanword",
                    "spa_Latn": "200 casual Spanish with 1 foreign loanword + 400 authentic 3-10 word Spanglish (Spanish matrix grammar + 1-3 English nouns/verbs)",
                    "hin_Latn": "400 authentic 3-10 word Hinglish (plain ASCII Hindi matrix grammar + 1-3 English nouns/verbs, WhatsApp chat style)",
                },
            },
        },
    }

    # ------------------------------------------------------------------
    # Package into compressed ZIP (<5 MB)
    # ------------------------------------------------------------------
    print(f"[4/4] Packaging 10-specialist ZIP -> {out_zip}...", flush=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".tmp")

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        for shard_name, rows in sorted(task_a_shards.items()):
            body = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n"
            zf.writestr(f"shards_adjudicate/{shard_name}.jsonl", body.encode("utf-8"))
        for shard_name, rows in sorted(task_b_shards.items()):
            body = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n"
            zf.writestr(f"shards_romanize/{shard_name}.jsonl", body.encode("utf-8"))
        zf.writestr("task_c_spec.json", json.dumps(task_c_spec, indent=2, ensure_ascii=False).encode("utf-8"))
        zf.writestr("valid_labels.json", json.dumps(list(V1_LABELS_ORDERED), indent=2).encode("utf-8"))
        zf.writestr("verify.py", VERIFY_SCRIPT.encode("utf-8"))

    tmp_zip.replace(out_zip)
    size_mb = out_zip.stat().st_size / (1024 * 1024)

    # Save private local manifest + canary answers + Task A upstream metadata OUTSIDE the ZIP!
    local_meta = {
        "zip_path": str(out_zip),
        "zip_bytes": out_zip.stat().st_size,
        "zip_mb": round(size_mb, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "task_a_total": total_a,
        "task_a_shards": {k: len(v) for k, v in sorted(task_a_shards.items())},
        "task_a_by_source_label": dict(sorted(a_counts.items())),
        "task_b_total": total_b,
        "task_b_shards": {k: len(v) for k, v in sorted(task_b_shards.items())},
        "task_b_by_target_label": dict(sorted(b_counts.items())),
        "task_c_target": task_c_spec["total_target"],
        "canary_answers": canary_meta,
    }
    out_zip.with_name("PACKET_MANIFEST_PRIVATE.json").write_text(
        json.dumps(local_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    out_zip.with_name("TASK_A_UPSTREAM_PRIVATE.json").write_text(
        json.dumps(private_a_meta, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Done in {local_meta['elapsed_sec']}s! Built {out_zip} ({size_mb:.2f} MB) | "
        f"Task A={total_a:,} (4 shards), Task B={total_b:,} (4 shards), Task C={task_c_spec['total_target']:,} (2 shards)",
        flush=True,
    )
    if size_mb > 4.8:
        print(f"WARNING: ZIP size {size_mb:.2f} MB approaches 5 MB limit!", flush=True)
    return local_meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Build <=5MB Gemini Work 10-specialist-subagent ZIP.")
    parser.add_argument("--out", type=Path, default=DEFAULT_OUT_ZIP)
    parser.add_argument("--model", type=Path, default=DEFAULT_MODEL_PATH)
    args = parser.parse_args()
    build_packet(args.out, model_path=args.model)


if __name__ == "__main__":
    main()
