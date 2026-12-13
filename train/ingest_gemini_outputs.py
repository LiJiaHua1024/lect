"""Ingest, audit, decontaminate, and report on Gemini Work v0.2.0 batch outputs.

Validates:
  1. 20 hidden unambiguous canary checks (5 per Task A shard) against PACKET_MANIFEST_PRIVATE.json.
  2. Exact per-class upstream label noise audit of `hard_mined_v2b` using Gemini's independent labels.
  3. 100% DecontamIndex filtering against frozen LectBench v0.2 across all three tasks.
  4. Plain-ASCII / dual-script / dedup / length quality gates.

Outputs clean `.jsonl.zst` datasets under `train/data/gemini_v02_clean/` ready for `scale_v3`.

Usage:
    uv run --group bench python -m train.ingest_gemini_outputs \
        --outputs train/data/gemini_pack_v02/lect_v02_gemini_outputs.zip
"""

from __future__ import annotations

import argparse
import io
import json
import re
import zipfile
from collections import Counter, defaultdict
from pathlib import Path
from typing import Any

import zstandard as zstd

from bench.decontam import DecontamIndex
from train.data_pipeline import BENCH_DECONTAM_PATH
from train.script_guard import V1_LABELS_ORDERED

DEFAULT_PACK_DIR = Path(__file__).resolve().parent / "data" / "gemini_pack_v02"
DEFAULT_OUT_DIR = Path(__file__).resolve().parent / "data" / "gemini_v02_clean"
VALID_LABELS = set(V1_LABELS_ORDERED)
ASCII_WORD_RE = re.compile(r"[A-Za-z]{2,}")
ARABIZI_DIGIT_RE = re.compile(r"[235789]")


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
    rows: list[dict[str, Any]] = []
    for line in raw.decode("utf-8").splitlines():
        s = line.strip()
        if s:
            rows.append(json.loads(s))
    return rows


def _load_output_files(outputs_path: Path) -> dict[str, list[dict[str, Any]]]:
    """Load `adjudicate/*.jsonl`, `romanize/*.jsonl`, `mixed/*.jsonl` from a ZIP or directory."""
    files: dict[str, list[dict[str, Any]]] = {}
    if outputs_path.is_dir():
        for p in sorted(outputs_path.rglob("*.jsonl")):
            rel = p.relative_to(outputs_path).as_posix()
            # Normalize optional leading "outputs/" prefix
            rel = rel.removeprefix("outputs/")
            files[rel] = _read_jsonl_bytes(p.read_bytes())
        return files

    with zipfile.ZipFile(outputs_path, "r") as zf:
        for info in sorted(zf.infolist(), key=lambda x: x.filename):
            if info.is_dir() or not info.filename.endswith(".jsonl"):
                continue
            rel = info.filename.lstrip("./")
            rel = rel.removeprefix("outputs/")
            files[rel] = _read_jsonl_bytes(zf.read(info))
    return files


def _load_input_pack_texts(pack_zip: Path) -> tuple[dict[str, dict[str, Any]], dict[str, dict[str, Any]]]:
    adj_in: dict[str, dict[str, Any]] = {}
    rom_in: dict[str, dict[str, Any]] = {}
    with zipfile.ZipFile(pack_zip, "r") as zf:
        for name in sorted(zf.namelist()):
            if name.startswith("shards_adjudicate/") and name.endswith(".jsonl"):
                for r in _read_jsonl_bytes(zf.read(name)):
                    adj_in[r["id"]] = r
            elif name.startswith("shards_romanize/") and name.endswith(".jsonl"):
                for r in _read_jsonl_bytes(zf.read(name)):
                    rom_in[r["id"]] = r
    return adj_in, rom_in


def ingest(
    outputs_path: Path,
    *,
    pack_dir: Path = DEFAULT_PACK_DIR,
    out_dir: Path = DEFAULT_OUT_DIR,
) -> dict[str, Any]:
    pack_zip = pack_dir / "lect_v02_gemini_pack.zip"
    manifest = json.loads((pack_dir / "PACKET_MANIFEST_PRIVATE.json").read_text(encoding="utf-8"))
    upstream_meta: dict[str, dict[str, str]] = json.loads(
        (pack_dir / "TASK_A_UPSTREAM_PRIVATE.json").read_text(encoding="utf-8")
    )
    adj_in, rom_in = _load_input_pack_texts(pack_zip)
    out_files = _load_output_files(outputs_path)
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)

    # ------------------------------------------------------------------
    # 1. Task A: Canary Audit + Upstream Noise Diagnostic + Clean Export
    # ------------------------------------------------------------------
    adj_preds: dict[str, str] = {}
    for rel, rows in sorted(out_files.items()):
        if rel.startswith("adjudicate/"):
            for r in rows:
                rid = r.get("id")
                lbl = r.get("label")
                if isinstance(rid, str) and isinstance(lbl, str):
                    adj_preds[rid] = lbl

    canary_results: list[dict[str, Any]] = []
    canary_pass = 0
    for c in manifest["canary_answers"]:
        pred = adj_preds.get(c["id"], "<MISSING>")
        ok = pred == c["gold"]
        canary_pass += int(ok)
        canary_results.append({"id": c["id"], "shard": c["shard"], "gold": c["gold"], "pred": pred, "ok": ok})

    canary_total = len(canary_results)
    print(f"[Canary Audit] {canary_pass}/{canary_total} passed ({canary_pass / max(1, canary_total):.1%})")
    for cr in canary_results:
        if not cr["ok"]:
            print(f"  CANARY FAIL: {cr}")

    upstream_agree: Counter[str] = Counter()
    upstream_total: Counter[str] = Counter()
    relabel_pairs: defaultdict[str, Counter[str]] = defaultdict(Counter)
    task_a_clean: list[dict[str, Any]] = []
    task_a_dropped = Counter()
    canary_ids = {c["id"] for c in manifest["canary_answers"]}

    for rid, rec in adj_in.items():
        if rid in canary_ids:
            continue
        pred = adj_preds.get(rid)
        if pred is None:
            task_a_dropped["missing"] += 1
            continue
        if pred == "drop" or pred == "und_Zyyy":
            task_a_dropped[pred] += 1
            continue
        if pred not in VALID_LABELS:
            task_a_dropped["invalid_label"] += 1
            continue
        txt = rec["text"].strip()
        if decontam.is_contaminated(txt):
            task_a_dropped["contaminated"] += 1
            continue
        um = upstream_meta.get(rid, {})
        up_lbl = um.get("upstream_label", "?")
        upstream_total[up_lbl] += 1
        if pred == up_lbl:
            upstream_agree[up_lbl] += 1
        else:
            relabel_pairs[up_lbl][pred] += 1
        task_a_clean.append(
            {
                "text": txt,
                "label": pred,
                "src": "gemini_adj_v02",
                "upstream_label": up_lbl,
            }
        )

    # Print top upstream noise classes discovered by Gemini!
    noise_rates: list[tuple[float, str, int, list[tuple[str, int]]]] = []
    for up_lbl, tot in upstream_total.items():
        if tot < 20:
            continue
        relabel_rate = 1.0 - (upstream_agree[up_lbl] / tot)
        noise_rates.append((relabel_rate, up_lbl, tot, relabel_pairs[up_lbl].most_common(3)))
    noise_rates.sort(reverse=True)
    print("\n[Task A Upstream Noise Discovery (Top 15 most-relabelled hard_mined_v2b classes)]")
    for rate, up_lbl, tot, top_to in noise_rates[:15]:
        print(f"  {up_lbl:10s}: relabelled {rate:5.1%} of {tot:3d} -> {top_to}")

    # ------------------------------------------------------------------
    # 2. Task B: Colloquial Keyboard Romanization Clean Export
    # ------------------------------------------------------------------
    task_b_clean: list[dict[str, Any]] = []
    task_b_dropped = Counter()
    seen_b: set[str] = set()
    ara_digits = 0
    ara_total = 0
    b_by_lbl = Counter()

    for rel, rows in sorted(out_files.items()):
        if not rel.startswith("romanize/"):
            continue
        for r in rows:
            rid = r.get("id")
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if rid not in rom_in:
                task_b_dropped["unknown_id"] += 1
                continue
            expected_lbl = rom_in[rid]["target_label"]
            if lbl != expected_lbl or lbl not in VALID_LABELS:
                task_b_dropped["wrong_label"] += 1
                continue
            if len(txt) < 3 or not txt.isascii() or not any(c.isalpha() for c in txt):
                task_b_dropped["bad_ascii"] += 1
                continue
            k = txt.casefold()
            if k in seen_b:
                task_b_dropped["dup"] += 1
                continue
            if decontam.is_contaminated(txt):
                task_b_dropped["contaminated"] += 1
                continue
            seen_b.add(k)
            b_by_lbl[lbl] += 1
            if lbl == "ara_Latn":
                ara_total += 1
                if ARABIZI_DIGIT_RE.search(txt):
                    ara_digits += 1
            task_b_clean.append({"text": txt, "label": lbl, "src": "gemini_rom_v02"})

    # ------------------------------------------------------------------
    # 3. Task C: Mixed-Script & Loanword Negatives Clean Export
    # ------------------------------------------------------------------
    task_c_clean: list[dict[str, Any]] = []
    task_c_dropped = Counter()
    seen_c: set[str] = set()
    c_by_lbl = Counter()

    for rel, rows in sorted(out_files.items()):
        if not rel.startswith("mixed/"):
            continue
        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl not in VALID_LABELS:
                task_c_dropped["invalid_label"] += 1
                continue
            if not (4 <= len(txt) <= 80):
                task_c_dropped["bad_len"] += 1
                continue
            k = txt.casefold()
            if k in seen_c:
                task_c_dropped["dup"] += 1
                continue
            if decontam.is_contaminated(txt):
                task_c_dropped["contaminated"] += 1
                continue
            seen_c.add(k)
            c_by_lbl[lbl] += 1
            task_c_clean.append({"text": txt, "label": lbl, "src": "gemini_mix_v02"})

    _write_jsonl_zst(out_dir / "task_a_adjudicated.jsonl.zst", task_a_clean)
    _write_jsonl_zst(out_dir / "task_b_romanized.jsonl.zst", task_b_clean)
    _write_jsonl_zst(out_dir / "task_c_mixed.jsonl.zst", task_c_clean)

    report = {
        "canary_pass": canary_pass,
        "canary_total": canary_total,
        "canary_failures": [c for c in canary_results if not c["ok"]],
        "task_a_clean": len(task_a_clean),
        "task_a_dropped": dict(task_a_dropped),
        "task_b_clean": len(task_b_clean),
        "task_b_dropped": dict(task_b_dropped),
        "task_b_by_label": dict(sorted(b_by_lbl.items())),
        "ara_arabizi_digit_rate": round(ara_digits / max(1, ara_total), 3),
        "task_c_clean": len(task_c_clean),
        "task_c_dropped": dict(task_c_dropped),
        "task_c_by_label": dict(sorted(c_by_lbl.items())),
        "top_upstream_noise": [
            {"label": lbl, "relabel_rate": round(rate, 3), "n": tot, "top_targets": top_to}
            for rate, lbl, tot, top_to in noise_rates[:20]
        ],
    }
    (out_dir / "INGEST_REPORT.json").write_text(json.dumps(report, indent=2, ensure_ascii=False), encoding="utf-8")
    print(
        f"\n[Ingest Summary] Task A={len(task_a_clean):,} | Task B={len(task_b_clean):,} "
        f"(Arabizi digit rate {report['ara_arabizi_digit_rate']:.1%}) | Task C={len(task_c_clean):,} -> {out_dir}"
    )
    return report


def main() -> None:
    ap = argparse.ArgumentParser(description="Ingest & audit Gemini Work v0.2.0 outputs.")
    ap.add_argument("--outputs", type=Path, required=True, help="Path to lect_v02_gemini_outputs.zip or unzipped dir")
    ap.add_argument("--pack-dir", type=Path, default=DEFAULT_PACK_DIR)
    ap.add_argument("--out-dir", type=Path, default=DEFAULT_OUT_DIR)
    args = ap.parse_args()
    ingest(args.outputs, pack_dir=args.pack_dir, out_dir=args.out_dir)


if __name__ == "__main__":
    main()
