"""Pre-extract multi-granularity features from JSONL.zst splits into compact NumPy arrays.

Uses streaming memmap writes so even 10M+ sample corpora featurize with low peak RAM
while keeping train/inference feature extraction 100% identical (`train.features`).

Usage:
    uv run --group bench --group train python -m train.featurize_cache --data-dir train/data/scale_v2
"""

from __future__ import annotations

import argparse
import io
import json
import time
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
from typing import Any

import numpy as np
import zstandard as zstd
from numpy.lib.format import open_memmap

from train.features import (
    DEFAULT_MAX_BYTES,
    DEFAULT_MAX_HASHES,
    DEFAULT_NUM_BUCKETS,
    extract_hash_ids,
    extract_struct_features,
    normalize_bytes_text,
    normalize_homoglyphs,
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
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    n = len(chunk)
    hash_lists: list[list[int]] = []
    hash_lens = np.empty(n, dtype=np.int32)
    byte_arr = np.zeros((n, max_bytes), dtype=np.uint8)
    byte_lens = np.empty(n, dtype=np.uint16)
    char_lens = np.empty(n, dtype=np.uint16)
    struct_arr = np.empty((n, D_STRUCT), dtype=np.float16)
    labels = np.empty(n, dtype=np.int16)
    kinds = np.empty(n, dtype=np.uint8)

    head_cap = (max_bytes * 3) // 4
    tail_cap = max_bytes - head_cap

    for i, (text, y, kind_id) in enumerate(chunk):
        clean_text = normalize_homoglyphs(text)
        char_lens[i] = min(65535, len(clean_text))
        hids = extract_hash_ids(clean_text, num_buckets=num_buckets, max_features=max_hashes)
        hash_lists.append(hids)
        hash_lens[i] = len(hids)

        raw = normalize_bytes_text(clean_text).encode("utf-8", errors="ignore")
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

        struct_arr[i] = extract_struct_features(clean_text).astype(np.float16)
        labels[i] = y
        kinds[i] = kind_id

    flat_hashes = np.fromiter((h for hl in hash_lists for h in hl), dtype=np.int32, count=int(hash_lens.sum()))
    return flat_hashes, hash_lens, byte_arr, byte_lens, char_lens, struct_arr, labels, kinds


def _worker_star(args: tuple[list[tuple[str, int, int]], int, int, int]) -> tuple[np.ndarray, ...]:
    return _featurize_chunk(*args)


def _count_jsonl_zst(path: Path) -> int:
    count = 0
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.BufferedReader(reader, buffer_size=1 << 20):
            if line.strip():
                count += 1
    return count


def _iter_chunks(path: Path, chunk_size: int):
    cur: list[tuple[str, int, int]] = []
    dctx = zstd.ZstdDecompressor()
    with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            if not line.strip():
                continue
            obj = json.loads(line)
            cur.append((obj["text"], int(obj["y"]), KIND_TO_ID.get(obj.get("kind", "native"), 0)))
            if len(cur) >= chunk_size:
                yield cur
                cur = []
    if cur:
        yield cur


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
) -> dict[str, int | float]:
    if num_buckets <= 0 or (num_buckets & (num_buckets - 1)) != 0:
        raise ValueError(f"num_buckets must be a positive power of two, got {num_buckets}")
    t0 = time.perf_counter()
    out_dir.mkdir(parents=True, exist_ok=True)
    total_n = _count_jsonl_zst(jsonl_zst)
    print(f"[{split_name}] Featurizing {total_n:,} samples into memmap cache ({workers} workers)...", flush=True)

    byte_mm = open_memmap(out_dir / f"{split_name}_byte_ids.npy", mode="w+", dtype=np.uint8, shape=(total_n, max_bytes))
    blen_mm = open_memmap(out_dir / f"{split_name}_byte_lens.npy", mode="w+", dtype=np.uint16, shape=(total_n,))
    clen_mm = open_memmap(out_dir / f"{split_name}_char_lens.npy", mode="w+", dtype=np.uint16, shape=(total_n,))
    struct_mm = open_memmap(out_dir / f"{split_name}_struct.npy", mode="w+", dtype=np.float16, shape=(total_n, D_STRUCT))
    label_mm = open_memmap(out_dir / f"{split_name}_labels.npy", mode="w+", dtype=np.int16, shape=(total_n,))
    kind_mm = open_memmap(out_dir / f"{split_name}_kinds.npy", mode="w+", dtype=np.uint8, shape=(total_n,))
    offsets_mm = open_memmap(out_dir / f"{split_name}_hash_offsets.npy", mode="w+", dtype=np.int64, shape=(total_n + 1,))
    offsets_mm[0] = 0

    raw_hash_bin = out_dir / f"{split_name}_hash_ids.raw.tmp"
    row_cursor = 0
    hash_cursor = 0

    def _work_gen():
        for chunk in _iter_chunks(jsonl_zst, chunk_size):
            yield (chunk, num_buckets, max_hashes, max_bytes)

    with raw_hash_bin.open("wb") as h_fh, ProcessPoolExecutor(max_workers=workers) as ex:
        # Bounded pipeline: submit batches of 24 chunks at a time to cap RAM cleanly
        pending: list[tuple[list[tuple[str, int, int]], int, int, int]] = []
        done_chunks = 0
        it = _work_gen()
        exhausted = False
        while not exhausted:
            while len(pending) < workers * 3:
                try:
                    pending.append(next(it))
                except StopIteration:
                    exhausted = True
                    break
            if not pending:
                break
            for fh_arr, hl_arr, b_arr, bl_arr, cl_arr, st_arr, y_arr, k_arr in ex.map(_worker_star, pending):
                m = len(y_arr)
                byte_mm[row_cursor : row_cursor + m] = b_arr
                blen_mm[row_cursor : row_cursor + m] = bl_arr
                clen_mm[row_cursor : row_cursor + m] = cl_arr
                struct_mm[row_cursor : row_cursor + m] = st_arr
                label_mm[row_cursor : row_cursor + m] = y_arr
                kind_mm[row_cursor : row_cursor + m] = k_arr
                csum = np.cumsum(hl_arr, dtype=np.int64)
                offsets_mm[row_cursor + 1 : row_cursor + m + 1] = hash_cursor + csum
                h_fh.write(fh_arr.tobytes())
                row_cursor += m
                hash_cursor += len(fh_arr)
                done_chunks += 1
                if done_chunks % 50 == 0:
                    print(
                        f"  [{split_name}] {row_cursor:,}/{total_n:,} ({row_cursor/max(1,total_n)*100:.1f}%, {time.perf_counter()-t0:.1f}s)",
                        flush=True,
                    )
            pending.clear()

    byte_mm.flush()
    blen_mm.flush()
    clen_mm.flush()
    struct_mm.flush()
    label_mm.flush()
    kind_mm.flush()
    offsets_mm.flush()
    del byte_mm, blen_mm, clen_mm, struct_mm, label_mm, kind_mm, offsets_mm

    # Convert raw int32 hash stream into standard .npy with a single header write
    hash_mm = open_memmap(out_dir / f"{split_name}_hash_ids.npy", mode="w+", dtype=np.int32, shape=(hash_cursor,))
    buf_elems = 4 * 1024 * 1024
    pos = 0
    with raw_hash_bin.open("rb") as h_in:
        while pos < hash_cursor:
            take = min(buf_elems, hash_cursor - pos)
            data = np.frombuffer(h_in.read(take * 4), dtype=np.int32)
            hash_mm[pos : pos + len(data)] = data
            pos += len(data)
    del hash_mm
    raw_hash_bin.unlink(missing_ok=True)

    meta: dict[str, int | float] = {
        "n": row_cursor,
        "total_hash_entries": hash_cursor,
        "avg_hashes_per_sample": round(float(hash_cursor / max(1, row_cursor)), 2),
        "num_buckets": num_buckets,
        "max_hashes": max_hashes,
        "max_bytes": max_bytes,
        "struct_dim": D_STRUCT,
        "elapsed_sec": round(time.perf_counter() - t0, 1),
    }
    print(f"[{split_name}] Saved memmap binary cache in {meta['elapsed_sec']}s: {meta}", flush=True)
    return meta


def main() -> None:
    parser = argparse.ArgumentParser(description="Pre-extract binary feature cache for GPU training.")
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "scale_v2")
    parser.add_argument("--num-buckets", type=int, default=DEFAULT_NUM_BUCKETS)
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    cache_dir = args.data_dir / "cache"
    train_meta = featurize_split(
        args.data_dir / "train.jsonl.zst",
        cache_dir,
        "train",
        num_buckets=args.num_buckets,
        workers=args.workers,
    )
    dev_meta = featurize_split(
        args.data_dir / "dev.jsonl.zst",
        cache_dir,
        "dev",
        num_buckets=args.num_buckets,
        workers=args.workers,
    )
    meta_out: dict[str, Any] = {"train": train_meta, "dev": dev_meta}
    for extra_split in ("val_select", "val_cal"):
        sp_path = args.data_dir / f"{extra_split}.jsonl.zst"
        if sp_path.exists():
            meta_out[extra_split] = featurize_split(
                sp_path,
                cache_dir,
                extra_split,
                num_buckets=args.num_buckets,
                workers=args.workers,
            )
    (cache_dir / "meta.json").write_text(
        json.dumps(meta_out, indent=2),
        encoding="utf-8",
    )


if __name__ == "__main__":
    main()
