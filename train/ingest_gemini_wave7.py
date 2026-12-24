"""Ingest, verify, and decontaminate Gemini Work v0.5 Wave 7 outputs into `gemini_v05_clean/`.

Reads `E:/lect/train/data/gemini_v05/wave7/out/w7_00.jsonl .. w7_09.jsonl`, validates every row
against `V1_LABELS_ORDERED`, runs `DecontamIndex v2`, deduplicates against Waves 2-6, and writes:
  - `E:/lect/train/data/gemini_v05_clean/wave7_short_targeted.jsonl.zst`
  - `E:/lect/train/data/gemini_v05_clean/wave7_ingest_summary.json`

Usage:
    uv run --no-sync --group bench python -m train.ingest_gemini_wave7
"""

from __future__ import annotations

import argparse
import io
import json
import subprocess
import sys
from collections import Counter
from pathlib import Path

import zstandard as zstd

from bench.decontam import DecontamIndex
from train.data_pipeline import BENCH_DECONTAM_PATH
from train.script_guard import LABEL_TO_ID

DATA_ROOT = Path(__file__).resolve().parent / "data"
WAVE7_DIR = DATA_ROOT / "gemini_v05" / "wave7"
CLEAN_DIR = DATA_ROOT / "gemini_v05_clean"


def _load_prior_clean_texts() -> set[str]:
    seen: set[str] = set()
    dctx = zstd.ZstdDecompressor()
    for name in (
        "wave2_romanized.jsonl.zst",
        "wave3_lexicon.jsonl.zst",
        "wave4_cousin_ascii.jsonl.zst",
        "wave5_mixed.jsonl.zst",
        "wave6_noise_entities.jsonl.zst",
    ):
        p = CLEAN_DIR / name
        if not p.exists():
            continue
        with p.open("rb") as fh, dctx.stream_reader(fh) as r:
            for line in io.TextIOWrapper(r, encoding="utf-8"):
                if not line.strip():
                    continue
                txt = str(json.loads(line).get("text", "")).strip().casefold()
                if txt:
                    seen.add(txt)
    return seen


def main() -> int:
    ap = argparse.ArgumentParser(description="Ingest & decontaminate Wave 7 outputs.")
    ap.add_argument("--wave-dir", type=Path, default=WAVE7_DIR)
    ap.add_argument("--clean-dir", type=Path, default=CLEAN_DIR)
    ap.add_argument("--skip-verify", action="store_true")
    args = ap.parse_args()

    if not args.skip_verify:
        rc = subprocess.run(
            [sys.executable, str(args.wave_dir / "verify.py"), "--in-dir", str(args.wave_dir / "in"), "--out-dir", str(args.wave_dir / "out")],
            check=False,
        ).returncode
        if rc != 0:
            print(f"[ingest-w7] verify.py failed with code {rc}; aborting.", file=sys.stderr)
            return rc

    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)
    prior_seen = _load_prior_clean_texts()
    spec = json.loads((args.wave_dir / "in" / "spec.json").read_text(encoding="utf-8"))

    seen: set[str] = set(prior_seen)
    kept_rows: list[dict] = []
    by_shard: Counter[str] = Counter()
    by_label: Counter[str] = Counter()
    dropped_decontam = 0
    dropped_dup = 0
    dropped_invalid = 0

    for shard_name in sorted(spec["shards"]):
        p = args.wave_dir / "out" / f"{shard_name}.jsonl"
        for line in p.read_text(encoding="utf-8").splitlines():
            s = line.strip()
            if not s:
                continue
            obj = json.loads(s)
            txt = str(obj.get("text", "")).strip()
            lbl = str(obj.get("label", ""))
            if not txt or lbl not in LABEL_TO_ID:
                dropped_invalid += 1
                continue
            k = txt.casefold()
            if k in seen:
                dropped_dup += 1
                continue
            if decontam.is_contaminated(txt):
                dropped_decontam += 1
                continue
            seen.add(k)
            kind = "romanized" if shard_name == "w7_01" else ("short_crop" if len(txt) <= 28 else "native")
            kept_rows.append(
                {
                    "text": txt,
                    "label": lbl,
                    "y": LABEL_TO_ID[lbl],
                    "kind": kind,
                    "src": f"gemini_v05_w7_{shard_name}",
                }
            )
            by_shard[shard_name] += 1
            by_label[lbl] += 1

    args.clean_dir.mkdir(parents=True, exist_ok=True)
    out_zst = args.clean_dir / "wave7_short_targeted.jsonl.zst"
    cctx = zstd.ZstdCompressor(level=6)
    with out_zst.open("wb") as fh, cctx.stream_writer(fh, closefd=False) as wfh:
        for r in kept_rows:
            wfh.write((json.dumps(r, ensure_ascii=False) + "\n").encode("utf-8"))

    summary = {
        "total_kept": len(kept_rows),
        "dropped_decontam": dropped_decontam,
        "dropped_dup": dropped_dup,
        "dropped_invalid": dropped_invalid,
        "by_shard": dict(sorted(by_shard.items())),
        "num_labels": len(by_label),
        "top_labels": by_label.most_common(20),
    }
    (args.clean_dir / "wave7_ingest_summary.json").write_text(
        json.dumps(summary, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    print(f"[ingest-w7] Wrote {out_zst} ({out_zst.stat().st_size/1e6:.2f} MB)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
