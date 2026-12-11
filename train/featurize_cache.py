"""Pre-extract multi-granularity features from JSONL.zst splits into compact NumPy arrays.

Eliminates CPU tokenization/hashing bottlenecks during GPU architecture ablations
while keeping train/inference feature extraction 100% identical (`train.features`).

Usage:
    uv run --group bench --group train python -m train.featurize_cache --data-dir train/data/pilot_v1
"""

from __future__ import annotations

import argparse
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import zstandard as zstd

from train.features import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_HASHES,
    DEFAULT_NUM_BUCKETS,
    extract_hash_ids,
    extract_struct_features,
)
from train.script_guard import D_STRUCT

KIND_TO_ID: dict[str, int] = {
    "native": 0,
    "short_crop": 1,
    "ortho_aug": 2,
    "loanword_mix": 3,
    "romanized": 4,
    "zxx": 5,
    "und": 6,
}
ID_TO_KIND: dict[int, str] = {v: k for k, v in KIND_TO_ID.items()}


def _featurize_chunk(
    chunk: list[tuple[str, int, int]],
    num_buckets: int,
    max_hashes: int,
    max_bytes: int,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(chunk)
    hash_lists: list[list[int]] = []
    hash_lens = np.empty(n, dtype=np.int32)
    byte_arr = np.zeros((n, max_bytes), dtype=np.uint8)
    byte_lens = np.empty(n, dtype=np.uint16)
    struct_arr = np.empty((n, D_STRUCT), dtype=np.float16)
    labels = np.empty(n, dtype=np.int16)
    kinds = np.empty(n, dtype=np.uint8)

    head_cap = (max_bytes * 3) // 4
    tail_cap = max_bytes - head_cap

    for i, (text, y, kind_id) in enumerate(chunk):
        hids = extract_hash_ids(text, num_buckets=num_buckets, max_features=max_hashes)
        hash_lists.append(hids)
        hash_lens[i] = len(hids)

        raw = text.encode("utf-8", errors="ignore")
        bl = len(raw)
        if bl == 0:
            byte_lens[i] = 0
        elif bl <= max_bytes:
            byte_arr[i, :bl] = np.frombuffer(raw, dtype=np.uint8)
            byte_lens[i] = bl
        else:
            byte_arr[i, :head_cap] = np.frombuffer(raw[:head_cap], dtype=np.uint8)
            byte_arr[i, head_cap:] = np.frombuffer(raw[-tail_cap:], dtype=np.uint8)
            byte_lens[i] = max_bytes

        struct_arr[i] = extract_struct_features(text).astype(np.float16)
        labels[i] = y
        kinds[i] = kind_id

    flat_hashes = np.fromiter((h for hl in hash_lists for h in hl), dtype=np.int32, count=int(hash_lens.sum()))
    return flat_hashes, hash_lens, byte_arr, byte_lens, struct_arr, labels, kinds


def _worker_star(args: tuple[list[tuple[str, int, int]], int, int, int]) -> tuple[np.ndarray, ...]:
    return _featurize_chunk(*args)


def featurize_split(
    jsonl_zst: Path,
    out_dir: Path,
    split_name: str,
    *,
    num_buckets: int = DEFAULT_NUM_BUCKETS,
    max_hashes: int = DEFAULT_MAX_HASHES,
    max_bytes: int = DEFAULT_MAX_BYTES,
    workers: int = 8,
    chunk_size: int = 8192,
) -> dict[str, int]:
    t0 = time.perf_counter()
    print(f"[{split_name}] Reading {jsonl_zst}...", flush=True)
    chunks: list[list[tuple[str, int, int]]] = []
    cur: list[tuple[str, int, int]] = []
    dctx = zstd.ZstdDecompressor()
    with jsonl_zst.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            if not line.strip():
                continue
            obj = json.loads(line)
            cur.append((obj["text"], int(obj["y"]), KIND_TO_ID.get(obj.get("kind", "native"), 0)))
            if len(cur) >= chunk_size:
                chunks.append(cur)
                cur = []
    if cur:
        chunks.append(cur)

    total_n = sum(len(c) for c in chunks)
    print(f"[{split_name}] Featurizing {total_n:,} samples across {len(chunks)} chunks ({workers} workers)...", flush=True)

    all_hashes: list[np.ndarray] = []
    all_hlens: list[np.ndarray] = []
    all_bytes: list[np.ndarray] = []
    all_blens: list[np.ndarray] = []
    all_structs: list[np.ndarray] = []
    all_labels: list[np.ndarray] = []
    all_kinds: list[np.ndarray] = []

    work_items = [(c, num_buckets, max_hashes, max_bytes) for c in chunks]
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for done_idx, res in enumerate(ex.map(_worker_star, work_items), 1):
            fh_arr, hl_arr, b_arr, bl_arr, st_arr, y_arr, k_arr = res
            all_hashes.append(fh_arr)
            all_hlens.append(hl_arr)
            all_bytes.append(b_arr)
            all_blens.append(bl_arr)
            all_structs.append(st_arr)
            all_labels.append(y_arr)
            all_kinds.append(k_arr)
            if done_idx % 40 == 0 or done_idx == len(chunks):
                print(f"  [{split_name}] {done_idx}/{len(chunks)} chunks ({time.perf_counter() - t0:.1f}s)", flush=True)

    out_dir.mkdir(parents=True, exist_ok=True)
    flat_hashes = np.concatenate(all_hashes)
    hlens = np.concatenate(all_hlens)
    offsets = np.empty(len(hlens) + 1, dtype=np.int64)
    offsets[0] = 0
    np.cumsum(hlens, out=offsets[1:])

    np.save(out_dir / f"{split_name}_hash_ids.npy", flat_hashes)
    np.save(out_dir / f"{split_name}_hash_offsets.npy", offsets)
    np.save(out_dir / f"{split_name}_byte_ids.npy", np.concatenate(all_bytes, axis=0))
    np.save(out_dir / f"{split_name}_byte_lens.npy", np.concatenate(all_blens))
    np.save(out_dir / f"{split_name}_struct.npy", np.concatenate(all_structs, axis=0))
    np.save(out_dir / f"{split_name}_labels.npy", np.concatenate(all_labels))
    np.save(out_dir / f"{split_name}_kinds.npy", np.concatenate(all_kinds))

    meta = {
        "n": int(total_n),
        "total_hash_entries": len(flat_hashes),
        "avg_hashes_per_sample": round(float(len(flat_hashes) / max(1, total_n)), 2),
        "num_buckets": num_buckets,
        "max_hashes": max_hashes,
        "max_bytes": max_bytes,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[{split_name}] Saved binary cache in {meta['elapsed_sec']}s: {meta}", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-extract binary feature cache for GPU training.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "pilot_v1")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    cache_dir = args.data_dir / "cache"
    train_meta = featurize_split(args.data_dir / "train.jsonl.zst", cache_dir, "train", workers=args.workers)
    dev_meta = featurize_split(args.data_dir / "dev.jsonl.zst", cache_dir, "dev", workers=args.workers)
    (cache_dir / "meta.json").write_text(
        json.dumps({"train": train_meta, "dev": dev_meta}, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
