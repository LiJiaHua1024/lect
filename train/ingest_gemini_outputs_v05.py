"""Ingest, canary-audit, decontaminate, and export all 6 Gemini Work v0.5.0 Waves.

Supports both:
  - Local-disk 6-Wave directory (`E:/lect/train/data/gemini_v05/wave{1..6}/out/*.jsonl`)
  - Bounded streaming ZIP archives (guards against zip-bomb / oversized entry memory exhaustion)

Security and rigor guarantees:
  1. Full 27-script purity validation via `train.script_guard.passes_native_purity` (with dedicated
     mixed-language loanword/CS and `zxx_Zxxx`/`und_Zyyy` checks).
  2. Strict fail-closed canary QA gate on Wave 1 against ALL expected canaries in
     `E:/lect/train/data/gemini_v05_private/wave1_private_manifest.json`:
     - Missing canaries count as failures (never `N/N` when canaries are dropped).
     - Aborts BEFORE writing any output files if any canary is missing or pass rate < 90%.
  3. Full DecontamIndex v2 filtering (exact >=6 chars + space-folded >=8 chars + anchored shingles)
     and cross-wave deduplication.

Usage:
    uv run --group bench python -m train.ingest_gemini_outputs_v05 --work-root train/data/gemini_v05
"""

from __future__ import annotations

import argparse
import io
import json
import math
import re
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import zstandard as zstd

from bench.decontam import DecontamIndex
from bench.taxonomy import V1_CORE_ROMANIZED_LABELS
from train.data_pipeline import BENCH_DECONTAM_PATH
from train.script_guard import SCRIPT_TAG_TO_IDX, V1_LABELS_ORDERED, passes_native_purity, script_counts_quick

DEFAULT_WORK_ROOT = Path(__file__).resolve().parent / "data" / "gemini_v05"
DEFAULT_PRIVATE_ROOT = Path(__file__).resolve().parent / "data" / "gemini_v05_private"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data" / "gemini_v05_clean"
VALID_LABELS = set(V1_LABELS_ORDERED)
ROMANIZED_SET = set(V1_CORE_ROMANIZED_LABELS)

MAX_ENTRY_BYTES = 64 * 1024 * 1024
MAX_TOTAL_BYTES = 512 * 1024 * 1024
ARABIZI_DIGIT_RE = re.compile(r"[235789]")


def _script_ok_v05(text: str, label: str, *, allow_mixed: bool = False) -> bool:
    """Validate script purity across all 27 scripts via `train.script_guard`."""
    if label in ("zxx_Zxxx", "und_Zyyy"):
        return bool(text.strip())
    if label in ROMANIZED_SET:
        return passes_native_purity(text, label, strict_web=False)
    if allow_mixed and not label.endswith("_Latn"):
        counts, total_letters, _ = script_counts_quick(text)
        if total_letters < 2:
            return False
        _, script = label.split("_", 1)
        if label in ("zho_Hans", "zho_Hant", "yue_Hant"):
            return counts[2] >= 2
        if script == "Jpan":
            return (counts[2] + counts[3] + counts[4]) >= 2
        idx = SCRIPT_TAG_TO_IDX.get(script)
        if idx is not None:
            return counts[idx] >= 2
    return passes_native_purity(text, label, strict_web=False)


def _write_jsonl_zst(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    cctx = zstd.ZstdCompressor(level=6)
    with tmp.open("wb") as fh, cctx.stream_writer(fh, closefd=False) as writer:
        buf = io.TextIOWrapper(writer, encoding="utf-8")
        for r in rows:
            buf.write(json.dumps(r, ensure_ascii=False) + "\n")
        buf.flush()
        buf.detach()
    tmp.replace(path)


def _read_jsonl_bytes(raw: bytes, *, source_name: str = "<bytes>") -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    for lineno, line in enumerate(raw.decode("utf-8").splitlines(), 1):
        s = line.strip()
        if not s:
            continue
        try:
            obj = json.loads(s)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{source_name}:{lineno} invalid JSON: {exc}") from exc
        if isinstance(obj, dict):
            rows.append(obj)
    return rows


def _read_bounded_stream(stream: io.BufferedIOBase, *, max_bytes: int, name: str) -> bytes:
    chunks: list[bytes] = []
    total = 0
    while True:
        chunk = stream.read(65536)
        if not chunk:
            break
        total += len(chunk)
        if total > max_bytes:
            raise ValueError(f"Entry {name!r} exceeds max uncompressed size ({max_bytes} bytes)")
        chunks.append(chunk)
    return b"".join(chunks)


def _load_wave_jsonl_files(
    source_path: Path,
    *,
    max_entry_bytes: int = MAX_ENTRY_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
) -> dict[str, list[dict[str, Any]]]:
    """Load JSONL files from either a local `gemini_v05/` directory or a ZIP archive."""
    files: dict[str, list[dict[str, Any]]] = {}
    total_read = 0
    if source_path.is_dir():
        for p in sorted(source_path.rglob("*.jsonl")):
            rel = p.relative_to(source_path).as_posix()
            # Only load outputs (`wave*/out/*.jsonl` or `out/*.jsonl`), never raw inputs (`*/in/*`)
            if "/in/" in f"/{rel}":
                continue
            size = p.stat().st_size
            if size > max_entry_bytes or (total_read + size) > max_total_bytes:
                raise ValueError(f"Output file {p} exceeds size limit")
            raw = p.read_bytes()
            total_read += len(raw)
            files[rel] = _read_jsonl_bytes(raw, source_name=rel)
        return files

    with zipfile.ZipFile(source_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if info.is_dir() or not info.filename.endswith(".jsonl"):
                continue
            if info.file_size > max_entry_bytes:
                raise ValueError(f"ZIP entry {info.filename!r} declared size exceeds limit ({max_entry_bytes} bytes)")
            rem = max_total_bytes - total_read
            if rem <= 0:
                raise ValueError(f"Total uncompressed ZIP size exceeds limit ({max_total_bytes} bytes)")
            with zf.open(info, "r") as member:
                raw = _read_bounded_stream(member, max_bytes=min(max_entry_bytes, rem), name=info.filename)
            total_read += len(raw)
            rel = info.filename.lstrip("./").removeprefix("outputs/")
            files[rel] = _read_jsonl_bytes(raw, source_name=rel)
    return files


def _classify_rel(rel: str) -> str:
    low = rel.lower()
    if low.startswith(("wave1/", "audit/")):
        return "wave1"
    if low.startswith(("wave2/", "romanized/")):
        return "wave2"
    if low.startswith(("wave3/", "lexicon/")):
        return "wave3"
    if low.startswith("wave4/"):
        return "wave4"
    if low.startswith("wave5/"):
        return "wave5"
    if low.startswith("wave6/"):
        return "wave6"
    return "unknown"


def ingest_v05(
    work_root: Path = DEFAULT_WORK_ROOT,
    *,
    private_root: Path = DEFAULT_PRIVATE_ROOT,
    out_dir: Path = DEFAULT_OUT_DIR,
    decontam_path: Path = BENCH_DECONTAM_PATH,
    waves: set[str] | None = None,
    max_entry_bytes: int = MAX_ENTRY_BYTES,
    max_total_bytes: int = MAX_TOTAL_BYTES,
    min_canary_pass_rate: float = 0.90,
) -> dict[str, Any]:
    out_files = _load_wave_jsonl_files(
        work_root,
        max_entry_bytes=max_entry_bytes,
        max_total_bytes=max_total_bytes,
    )
    decontam = DecontamIndex.load(decontam_path)
    present_waves = {_classify_rel(r) for r in out_files} - {"unknown"}
    active_waves = (waves & present_waves) if waves is not None else present_waves

    # 1. Wave 1: Blind 50-language dirty-label audit + strict fail-closed canary QA
    audit_gold: list[dict[str, Any]] = []
    audit_drop_texts: list[dict[str, Any]] = []
    audit_drop_reasons: Counter[str] = Counter()
    dirty_by_raw: dict[str, Counter[str]] = {}
    canary_summary: dict[str, Any] = {"checked": False}

    if "wave1" in active_waves:
        priv_path = private_root / "wave1_private_manifest.json"
        if not priv_path.exists():
            raise FileNotFoundError(f"Missing private manifest: {priv_path}")
        private_meta = json.loads(priv_path.read_text(encoding="utf-8"))
        expected_canary_ids = {rid for rid, m in private_meta.items() if m.get("kind") == "canary"}
        if not expected_canary_ids:
            raise RuntimeError("Wave 1 private manifest has zero canaries; refusing fail-open ingest.")

        seen_canaries: set[str] = set()
        canary_ok = 0
        canary_failures: list[dict[str, Any]] = []
        seen_aud_ids: set[str] = set()

        for rel, rows in sorted(out_files.items()):
            if _classify_rel(rel) != "wave1":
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
                    seen_canaries.add(rid)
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
                        audit_gold.append({"text": txt, "label": lbl, "src": f"gemini_w1_ok:{meta['src']}"})
                else:
                    stats["mislabeled"] += 1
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
                        audit_gold.append({"text": txt, "label": lbl, "src": f"gemini_w1_fix:{meta['src']}"})

        missing_canaries = sorted(expected_canary_ids - seen_canaries)
        for mid in missing_canaries:
            meta = private_meta[mid]
            canary_failures.append(
                {"id": mid, "gold": meta["gold_label"], "pred": None, "conf": "missing", "text": meta["text"]}
            )
        expected_total = len(expected_canary_ids)
        min_needed = math.ceil(expected_total * min_canary_pass_rate)
        if missing_canaries or canary_ok < min_needed:
            raise RuntimeError(
                f"Canary QA FAILED ({canary_ok}/{expected_total}, missing={len(missing_canaries)}, "
                f"need >= {min_needed}/{expected_total} with 0 missing). Aborting BEFORE writing outputs! "
                f"First failures: {canary_failures[:5]}"
            )
        canary_summary = {
            "checked": True,
            "qa": f"{canary_ok}/{expected_total}",
            "missing": 0,
            "failures": canary_failures,
        }

    # Global dedup across generative waves 2..6
    seen_gen: set[str] = set()

    def _filter_gen_wave(
        wave_key: str,
        *,
        allowed_labels: set[str],
        min_len: int,
        max_len: int,
        src_prefix: str,
        allow_mixed_fn: Any = None,
    ) -> tuple[list[dict[str, Any]], Counter[str], Counter[str]]:
        clean: list[dict[str, Any]] = []
        drop: Counter[str] = Counter()
        by_lbl: Counter[str] = Counter()
        if wave_key not in active_waves:
            return clean, drop, by_lbl
        for rel, rows in sorted(out_files.items()):
            if _classify_rel(rel) != wave_key:
                continue
            stem = Path(rel).stem
            allow_mixed = bool(allow_mixed_fn(stem)) if allow_mixed_fn is not None else False
            for r in rows:
                txt = str(r.get("text", "")).strip()
                lbl = r.get("label")
                if lbl not in allowed_labels:
                    drop["invalid_label"] += 1
                    continue
                if not (min_len <= len(txt) <= max_len):
                    drop["bad_len"] += 1
                    continue
                if not _script_ok_v05(txt, lbl, allow_mixed=allow_mixed):
                    drop["bad_script"] += 1
                    continue
                k = f"{lbl}\t{txt.casefold()}"
                if k in seen_gen:
                    drop["dup"] += 1
                    continue
                if decontam.is_contaminated(txt):
                    drop["contaminated"] += 1
                    continue
                seen_gen.add(k)
                by_lbl[lbl] += 1
                clean.append({"text": txt, "label": lbl, "src": f"{src_prefix}:{stem}"})
        return clean, drop, by_lbl

    w2_clean, w2_drop, w2_by = _filter_gen_wave(
        "wave2", allowed_labels=ROMANIZED_SET, min_len=3, max_len=120, src_prefix="gemini_v05_w2"
    )
    w3_clean, w3_drop, w3_by = _filter_gen_wave(
        "wave3", allowed_labels=VALID_LABELS - {"zxx_Zxxx", "und_Zyyy"}, min_len=2, max_len=56, src_prefix="gemini_v05_w3"
    )
    w4_clean, w4_drop, w4_by = _filter_gen_wave(
        "wave4", allowed_labels=VALID_LABELS - {"zxx_Zxxx", "und_Zyyy"}, min_len=2, max_len=105, src_prefix="gemini_v05_w4"
    )
    w5_clean, w5_drop, w5_by = _filter_gen_wave(
        "wave5",
        allowed_labels=VALID_LABELS - {"zxx_Zxxx", "und_Zyyy"},
        min_len=8,
        max_len=140,
        src_prefix="gemini_v05_w5",
        allow_mixed_fn=lambda _stem: True,
    )
    w6_clean, w6_drop, w6_by = _filter_gen_wave(
        "wave6",
        allowed_labels=VALID_LABELS,
        min_len=2,
        max_len=160,
        src_prefix="gemini_v05_w6",
        allow_mixed_fn=lambda stem: stem.startswith("clean_ent"),
    )

    # Write outputs ONLY after all QA gates succeed
    if "wave1" in active_waves:
        _write_jsonl_zst(out_dir / "wave1_audit_gold.jsonl.zst", audit_gold)
        _write_jsonl_zst(out_dir / "wave1_audit_dirty_exclusions.jsonl.zst", audit_drop_texts)
    if "wave2" in active_waves:
        _write_jsonl_zst(out_dir / "wave2_romanized.jsonl.zst", w2_clean)
    if "wave3" in active_waves:
        _write_jsonl_zst(out_dir / "wave3_lexicon.jsonl.zst", w3_clean)
    if "wave4" in active_waves:
        _write_jsonl_zst(out_dir / "wave4_cousin_ascii.jsonl.zst", w4_clean)
    if "wave5" in active_waves:
        _write_jsonl_zst(out_dir / "wave5_mixed.jsonl.zst", w5_clean)
    if "wave6" in active_waves:
        _write_jsonl_zst(out_dir / "wave6_noise_entities.jsonl.zst", w6_clean)

    dirty_rates = {
        k: {"total": v["total"], "mislabeled": v["mislabeled"], "dirty_pct": round(v["mislabeled"] / max(1, v["total"]) * 100, 1)}
        for k, v in sorted(dirty_by_raw.items())
    }
    report = {
        "active_waves": sorted(active_waves),
        "wave1_canary": canary_summary,
        "wave1_gold_rows": len(audit_gold),
        "wave1_dirty_excluded": len(audit_drop_texts),
        "wave1_dirty_rates": dirty_rates,
        "wave2_rom_clean": len(w2_clean),
        "wave2_rom_dropped": dict(w2_drop),
        "wave2_by_label": dict(sorted(w2_by.items())),
        "wave3_lex_clean": len(w3_clean),
        "wave3_lex_dropped": dict(w3_drop),
        "wave3_langs": len(w3_by),
        "wave4_clean": len(w4_clean),
        "wave4_dropped": dict(w4_drop),
        "wave4_langs": len(w4_by),
        "wave5_mixed_clean": len(w5_clean),
        "wave5_mixed_dropped": dict(w5_drop),
        "wave5_langs": len(w5_by),
        "wave6_clean": len(w6_clean),
        "wave6_dropped": dict(w6_drop),
        "wave6_by_label": dict(sorted(w6_by.items())),
    }
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "INGEST_REPORT_V05.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"[v0.5 Ingest] Waves={sorted(active_waves)} | Canary={canary_summary.get('qa', 'n/a')} | "
        f"W1={len(audit_gold):,}(-{len(audit_drop_texts):,} dirty) W2={len(w2_clean):,} W3={len(w3_clean):,} "
        f"W4={len(w4_clean):,} W5={len(w5_clean):,} W6={len(w6_clean):,} -> {out_dir}"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest & audit Gemini Work v0.5.0 Waves 1..6.")
    ap.add_argument("--work-root", type=Path, default=DEFAULT_WORK_ROOT)
    ap.add_argument("--private-root", type=Path, default=DEFAULT_PRIVATE_ROOT)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    ap.add_argument("--waves", nargs="*", default=None, help="Optional subset, e.g. wave1 wave2")
    args = ap.parse_args()
    ingest_v05(
        args.work_root,
        private_root=args.private_root,
        out_dir=args.out_dir,
        waves=set(args.waves) if args.waves else None,
    )


if __name__ == "__main__":
    main()
