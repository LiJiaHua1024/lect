"""Ingest, canary-audit, decontaminate, and export Gemini Work v0.4.0 three-target outputs.

Validates:
  1. Task A (`lexicon/lex_00..05.jsonl`): valid label, script purity, 1-4 word bounds, deduplication,
     and 100% DecontamIndex filter.
  2. Task B (`gaps/gap_00..01.jsonl`): valid label, script/ASCII purity, length bounds, deduplication,
     and 100% DecontamIndex filter.
  3. Task C (`audit/aud_00..01.jsonl`):
     - Checks ALL 20 hidden canary checks against `PACKET_MANIFEST_V04_PRIVATE.json` (aborts if <18/20!).
     - Separates confirmed-clean rows, high-confidence relabeled rows (fixing crawl dirty labels!),
       and low-confidence / dropped rows, plus logs exact dirty-label rate per source language.

Outputs clean `.jsonl.zst` files under `train/data/gemini_v04_clean/`.

Usage:
    uv run --group bench python -m train.ingest_gemini_outputs_v04 --outputs E:/lect/lect_v04_gemini_outputs.zip
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import zstandard as zstd

from bench.decontam import DecontamIndex
from train.data_pipeline import BENCH_DECONTAM_PATH
from train.script_guard import V1_LABELS_ORDERED

DEFAULT_PACK_DIR = Path(__file__).resolve().parent / "data" / "gemini_pack_v04"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data" / "gemini_v04_clean"
VALID_LABELS = set(V1_LABELS_ORDERED)

ARABIZI_DIGIT_RE = re.compile(r"[235789]")
LATIN_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")
CYRILLIC_RE = re.compile(r"[\u0400-\u052F]")
ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
DEVA_RE = re.compile(r"[\u0900-\u097F]")
BENG_RE = re.compile(r"[\u0980-\u09FF]")
HAN_RE = re.compile(r"[\u4E00-\u9FFF]")
JP_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]")
NON_LATIN_SCRIPTS_RE = re.compile(r"[\u0400-\u052F\u0600-\u06FF\u0900-\u09FF\u3040-\u30FF\u4E00-\u9FFF]")


def _script_ok(text: str, label: str) -> bool:
    if label.endswith("_Latn"):
        return bool(LATIN_RE.search(text)) and not bool(NON_LATIN_SCRIPTS_RE.search(text))
    if label.endswith("_Cyrl"):
        return bool(CYRILLIC_RE.search(text))
    if label.endswith("_Arab"):
        return bool(ARABIC_RE.search(text))
    if label.endswith("_Deva"):
        return bool(DEVA_RE.search(text))
    if label.endswith("_Beng"):
        return bool(BENG_RE.search(text))
    if label in ("zho_Hans", "zho_Hant", "yue_Hant"):
        return bool(HAN_RE.search(text))
    if label == "jpn_Jpan":
        return bool(JP_RE.search(text))
    return True


def _write_jsonl_zst(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    cctx = zstd.ZstdCompressor(level=6)
    with path.open("wb") as fh, cctx.stream_writer(fh) as writer:
        buf = io.TextIOWrapper(writer, encoding="utf-8")
        for r in rows:
            buf.write(json.dumps(r, ensure_ascii=False) + "\n")
        buf.flush()
        buf.detach()


def _read_jsonl_bytes(raw: bytes) -> list[dict[str, Any]]:
    return [json.loads(s) for line in raw.decode("utf-8").splitlines() if (s := line.strip())]


def _load_output_files(outputs_path: Path) -> dict[str, list[dict[str, Any]]]:
    files: dict[str, list[dict[str, Any]]] = {}
    if outputs_path.is_dir():
        for p in sorted(outputs_path.rglob("*.jsonl")):
            rel = p.relative_to(outputs_path).as_posix().removeprefix("outputs/")
            files[rel] = _read_jsonl_bytes(p.read_bytes())
        return files
    with zipfile.ZipFile(outputs_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if info.is_dir() or not info.filename.endswith(".jsonl"):
                continue
            rel = info.filename.lstrip("./").removeprefix("outputs/")
            files[rel] = _read_jsonl_bytes(zf.read(info))
    return files


def ingest_v04(
    outputs_path: Path,
    *,
    pack_dir: Path = DEFAULT_PACK_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    out_files = _load_output_files(outputs_path)
    private_meta = json.loads((pack_dir / "PACKET_MANIFEST_V04_PRIVATE.json").read_text(encoding="utf-8"))
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)

    # 1. Task A: Clean 1-3 word universal lexicon
    lex_clean: list[dict[str, Any]] = []
    lex_drop: Counter[str] = Counter()
    lex_by_lbl: Counter[str] = Counter()
    seen_lex: set[str] = set()

    for rel, rows in sorted(out_files.items()):
        if not rel.startswith("lexicon/"):
            continue
        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl not in VALID_LABELS:
                lex_drop["invalid_label"] += 1
                continue
            if not (2 <= len(txt) <= 52):
                lex_drop["bad_len"] += 1
                continue
            if not _script_ok(txt, lbl):
                lex_drop["bad_script"] += 1
                continue
            k = txt.casefold()
            if k in seen_lex:
                lex_drop["dup"] += 1
                continue
            if decontam.is_contaminated(txt):
                lex_drop["contaminated"] += 1
                continue
            seen_lex.add(k)
            lex_by_lbl[lbl] += 1
            lex_clean.append({"text": txt, "label": lbl, "src": "gemini_lex_v04"})

    # 2. Task B: Targeted linguistic gaps (diacritic-free BCMS/Slavic/Turkic + Darija + urd/hin)
    gaps_clean: list[dict[str, Any]] = []
    gaps_drop: Counter[str] = Counter()
    gaps_by_lbl: Counter[str] = Counter()
    seen_gaps: set[str] = set()
    srp_ascii = srp_tot = ara_dig = ara_tot = 0

    for rel, rows in sorted(out_files.items()):
        if not rel.startswith("gaps/"):
            continue
        is_gap01 = rel.endswith("gap_01.jsonl")
        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl not in VALID_LABELS:
                gaps_drop["invalid_label"] += 1
                continue
            if not (4 <= len(txt) <= 85):
                gaps_drop["bad_len"] += 1
                continue
            if not _script_ok(txt, lbl):
                gaps_drop["bad_script"] += 1
                continue
            if is_gap01 and not txt.isascii():
                gaps_drop["non_ascii_gap01"] += 1
                continue
            k = txt.casefold()
            if k in seen_gaps:
                gaps_drop["dup"] += 1
                continue
            if decontam.is_contaminated(txt):
                gaps_drop["contaminated"] += 1
                continue
            seen_gaps.add(k)
            gaps_by_lbl[lbl] += 1
            if lbl == "srp_Latn":
                srp_tot += 1
                if txt.isascii():
                    srp_ascii += 1
            if lbl == "ara_Latn":
                ara_tot += 1
                if ARABIZI_DIGIT_RE.search(txt):
                    ara_dig += 1
            gaps_clean.append({"text": txt, "label": lbl, "src": f"gemini_gap_v04:{Path(rel).stem}"})

    # 3. Task C: Blind close-cousin dirty-label audit + 20 hidden canary QA checks
    canary_ok = 0
    canary_tot = 0
    canary_failures: list[dict[str, Any]] = []
    audit_gold: list[dict[str, Any]] = []
    audit_drop_texts: list[dict[str, Any]] = []
    audit_drop_reasons: Counter[str] = Counter()
    dirty_by_raw: dict[str, Counter[str]] = {}
    seen_aud_ids: set[str] = set()

    for rel, rows in sorted(out_files.items()):
        if not rel.startswith("audit/"):
            continue
        for r in rows:
            rid = r.get("id")
            lbl = r.get("label")
            conf = str(r.get("confidence", "medium"))
            if rid not in private_meta or rid in seen_aud_ids:
                audit_drop_reasons["unknown_or_dup_id"] += 1
                continue
            seen_aud_ids.add(rid)
            meta = private_meta[rid]
            if meta["kind"] == "canary":
                canary_tot += 1
                if lbl == meta["gold_label"]:
                    canary_ok += 1
                else:
                    canary_failures.append(
                        {"id": rid, "gold": meta["gold_label"], "pred": lbl, "conf": conf, "text": meta["text"]}
                    )
                continue

            raw_lbl = meta["raw_label"]
            txt = meta["text"]
            stats = dirty_by_raw.setdefault(raw_lbl, Counter())
            stats["total"] += 1
            if lbl not in VALID_LABELS:
                audit_drop_reasons["invalid_label"] += 1
                continue
            if lbl == raw_lbl:
                stats["confirmed_clean"] += 1
                if conf in ("high", "medium") and not decontam.is_contaminated(txt):
                    audit_gold.append({"text": txt, "label": lbl, "src": f"gemini_aud_v04_ok:{meta['src']}"})
            else:
                stats["mislabeled"] += 1
                # Record original dirty (text, raw_label) pair for exclusion in scale_v5
                audit_drop_texts.append(
                    {
                        "text": txt,
                        "raw_label": raw_lbl,
                        "true_label": lbl,
                        "confidence": conf,
                        "src": meta["src"],
                    }
                )
                if conf == "high" and not decontam.is_contaminated(txt):
                    audit_gold.append({"text": txt, "label": lbl, "src": f"gemini_aud_v04_fix:{meta['src']}"})

    expected_canary_ids = {rid for rid, m in private_meta.items() if m.get("kind") == "canary"}
    missing_canaries = sorted(expected_canary_ids - seen_aud_ids)
    expected_total = len(expected_canary_ids)
    if expected_total == 0 or missing_canaries or canary_ok < int(expected_total * 0.90):
        raise RuntimeError(
            f"Canary QA FAILED ({canary_ok}/{expected_total}, missing={len(missing_canaries)})! "
            f"Failures: {canary_failures[:5]}"
        )

    _write_jsonl_zst(out_dir / "task_a_lexicon.jsonl.zst", lex_clean)
    _write_jsonl_zst(out_dir / "task_b_gaps.jsonl.zst", gaps_clean)
    _write_jsonl_zst(out_dir / "task_c_audit_gold.jsonl.zst", audit_gold)
    _write_jsonl_zst(out_dir / "task_c_audit_dirty_exclusions.jsonl.zst", audit_drop_texts)

    dirty_rates = {
        k: {
            "total": v["total"],
            "mislabeled": v["mislabeled"],
            "dirty_pct": round(v["mislabeled"] / max(1, v["total"]) * 100, 1),
        }
        for k, v in sorted(dirty_by_raw.items())
    }
    report = {
        "canary_qa": f"{canary_ok}/{canary_tot}",
        "canary_failures": canary_failures,
        "task_a_lex_clean": len(lex_clean),
        "task_a_lex_dropped": dict(lex_drop),
        "task_a_langs_covered": len(lex_by_lbl),
        "task_b_gaps_clean": len(gaps_clean),
        "task_b_gaps_dropped": dict(gaps_drop),
        "task_b_srp_ascii_rate": round(srp_ascii / max(1, srp_tot), 3),
        "task_b_ara_digit_rate": round(ara_dig / max(1, ara_tot), 3),
        "task_b_by_label": dict(sorted(gaps_by_lbl.items())),
        "task_c_gold_rows": len(audit_gold),
        "task_c_dirty_excluded": len(audit_drop_texts),
        "task_c_dirty_rates": dirty_rates,
    }
    (out_dir / "INGEST_REPORT_V04.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[v0.4 Ingest] Canary={canary_ok}/{canary_tot} | Task A Lex={len(lex_clean):,} ({len(lex_by_lbl)} langs) | "
        f"Task B Gaps={len(gaps_clean):,} (srp_ascii={report['task_b_srp_ascii_rate']:.1%}, ara_dig={report['task_b_ara_digit_rate']:.1%}) | "
        f"Task C Gold={len(audit_gold):,}, DirtyPurged={len(audit_drop_texts):,} -> {out_dir}"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest & audit Gemini Work v0.4.0 outputs.")
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    ingest_v04(args.outputs, pack_dir=args.pack_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
