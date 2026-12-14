"""Ingest, audit, decontaminate, and export Gemini Work v0.3.0 three-target outputs.

Validates:
  1. Target A (`romanize/rom_00..06.jsonl`): exact ID match against `lect_v03_gemini_pack.zip`,
     plain ASCII purity, balanced Arabizi numeral ratio, deduplication, and 100% DecontamIndex filter.
  2. Target B (`cousins/cus_00..01.jsonl`): valid cousin label, script purity (Cyrl vs Latn),
     length bounds, deduplication, and 100% DecontamIndex filter.
  3. Target C (`code/cod_00.jsonl`): `zxx_Zxxx` label, length bounds, deduplication, and
     100% DecontamIndex filter.

Outputs clean `.jsonl.zst` files under `train/data/gemini_v03_clean/`.

Usage:
    uv run --group bench python -m train.ingest_gemini_outputs_v03 --outputs E:/lect/lect_v03_gemini_outputs.zip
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

DEFAULT_PACK_DIR = Path(__file__).resolve().parent / "data" / "gemini_pack_v03"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data" / "gemini_v03_clean"
VALID_LABELS = set(V1_LABELS_ORDERED)
ARABIZI_DIGIT_RE = re.compile(r"[235789]")
CYRILLIC_RE = re.compile(r"[\u0400-\u04ff]")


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


def _load_rom_input_map(pack_zip: Path) -> dict[str, str]:
    in_map: dict[str, str] = {}
    with zipfile.ZipFile(pack_zip, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.startswith("shards_rom_v03/") and name.endswith(".jsonl"):
                for r in _read_jsonl_bytes(zf.read(name)):
                    in_map[r["id"]] = r["target_label"]
    return in_map


def ingest_v03(
    outputs_path: Path,
    *,
    pack_dir: Path = DEFAULT_PACK_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    rom_in = _load_rom_input_map(pack_dir / "lect_v03_gemini_pack.zip")
    out_files = _load_output_files(outputs_path)
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)

    # Target A: Colloquial romanizations
    rom_clean: list[dict[str, Any]] = []
    rom_drop: Counter[str] = Counter()
    rom_by_lbl: Counter[str] = Counter()
    seen_rom: set[str] = set()
    ara_tot = ara_dig = 0

    for rel, rows in sorted(out_files.items()):
        if not rel.startswith("romanize/"):
            continue
        for r in rows:
            rid = r.get("id")
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if rid not in rom_in:
                rom_drop["unknown_id"] += 1
                continue
            if lbl != rom_in[rid] or lbl not in VALID_LABELS:
                rom_drop["wrong_label"] += 1
                continue
            if len(txt) < 3 or not txt.isascii() or not any(c.isalpha() for c in txt):
                rom_drop["bad_ascii"] += 1
                continue
            k = txt.casefold()
            if k in seen_rom:
                rom_drop["dup"] += 1
                continue
            if decontam.is_contaminated(txt):
                rom_drop["contaminated"] += 1
                continue
            seen_rom.add(k)
            rom_by_lbl[lbl] += 1
            if lbl == "ara_Latn":
                ara_tot += 1
                if ARABIZI_DIGIT_RE.search(txt):
                    ara_dig += 1
            rom_clean.append({"text": txt, "label": lbl, "src": "gemini_rom_v03"})

    # Target B: Short contrastive close cousins
    cus_clean: list[dict[str, Any]] = []
    cus_drop: Counter[str] = Counter()
    cus_by_lbl: Counter[str] = Counter()
    seen_cus: set[str] = set()

    for rel, rows in sorted(out_files.items()):
        if not rel.startswith("cousins/"):
            continue
        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl not in VALID_LABELS:
                cus_drop["invalid_label"] += 1
                continue
            if not (4 <= len(txt) <= 60):
                cus_drop["bad_len"] += 1
                continue
            if lbl.endswith("_Cyrl") and not CYRILLIC_RE.search(txt):
                cus_drop["bad_script"] += 1
                continue
            if lbl.endswith("_Latn") and CYRILLIC_RE.search(txt):
                cus_drop["bad_script"] += 1
                continue
            k = txt.casefold()
            if k in seen_cus:
                cus_drop["dup"] += 1
                continue
            if decontam.is_contaminated(txt):
                cus_drop["contaminated"] += 1
                continue
            seen_cus.add(k)
            cus_by_lbl[lbl] += 1
            cus_clean.append({"text": txt, "label": lbl, "src": "gemini_cousin_v03"})

    # Target C: Realistic short code / CLI / SQL / config snippets (`zxx_Zxxx`)
    code_clean: list[dict[str, Any]] = []
    code_drop: Counter[str] = Counter()
    code_cats: Counter[str] = Counter()
    seen_code: set[str] = set()

    for rel, rows in sorted(out_files.items()):
        if not rel.startswith("code/"):
            continue
        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl != "zxx_Zxxx":
                code_drop["invalid_label"] += 1
                continue
            if not (6 <= len(txt) <= 180):
                code_drop["bad_len"] += 1
                continue
            k = txt.casefold()
            if k in seen_code:
                code_drop["dup"] += 1
                continue
            if decontam.is_contaminated(txt):
                code_drop["contaminated"] += 1
                continue
            seen_code.add(k)
            cat = str(r.get("category", "code"))
            code_cats[cat] += 1
            code_clean.append({"text": txt, "label": "zxx_Zxxx", "src": f"gemini_code_v03:{cat}"})

    _write_jsonl_zst(out_dir / "target_a_romanized.jsonl.zst", rom_clean)
    _write_jsonl_zst(out_dir / "target_b_cousins.jsonl.zst", cus_clean)
    _write_jsonl_zst(out_dir / "target_c_code.jsonl.zst", code_clean)

    report = {
        "target_a_rom_clean": len(rom_clean),
        "target_a_rom_dropped": dict(rom_drop),
        "target_a_ara_digit_rate": round(ara_dig / max(1, ara_tot), 3),
        "target_a_by_label": dict(sorted(rom_by_lbl.items())),
        "target_b_cousins_clean": len(cus_clean),
        "target_b_cousins_dropped": dict(cus_drop),
        "target_b_by_label": dict(sorted(cus_by_lbl.items())),
        "target_c_code_clean": len(code_clean),
        "target_c_code_dropped": dict(code_drop),
        "target_c_by_category": dict(sorted(code_cats.items())),
    }
    (out_dir / "INGEST_REPORT_V03.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[v0.3 Ingest] Target A Rom={len(rom_clean):,} (Arabizi digits {report['target_a_ara_digit_rate']:.1%}) | "
        f"Target B Cousins={len(cus_clean):,} | Target C Code={len(code_clean):,} -> {out_dir}"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest & audit Gemini Work v0.3.0 outputs.")
    ap.add_argument("--outputs", type=Path, required=True)
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    ingest_v03(args.outputs, pack_dir=args.pack_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
