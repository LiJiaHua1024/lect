"""Unified multi-granularity feature extraction (hashed n-grams, raw UTF-8 bytes, struct vector).

Uses standard IEEE 802.3 CRC32 (`zlib.crc32`) for deterministic hashing that
reproduces bit-for-bit in Python, C, and Rust.
"""

from __future__ import annotations

import re
import zlib

import numpy as np

from train.script_guard import D_STRUCT, extract_struct_features

DEFAULT_NUM_BUCKETS = 524_288  # 2^19; mask = 0x7FFFF
DEFAULT_MAX_HASHES = 384
DEFAULT_MAX_BYTES = 192
BYTE_PAD_ID = 256

_WS_RE = re.compile(r"\s+")


def _crc_bucket(s: str, mask: int) -> int:
    return zlib.crc32(s.encode("utf-8")) & mask


def extract_hash_ids(
    text: str,
    *,
    num_buckets: int = DEFAULT_NUM_BUCKETS,
    max_features: int = DEFAULT_MAX_HASHES,
) -> list[int]:
    """Extract bounded multi-granularity hashed feature IDs.

    Includes:
    - Boundary-padded character 2, 3, 4, 5-grams on casefolded normalized text
    - Word unigrams (`w:<tok>`) for lexical memorization on short strings & close cousins
    - Non-ASCII character unigrams (`u:<ch>`) for CJK Hans/Hant/Yue & diacritic scripts
    - Auto-collapsed char 2..4-grams (`c:<ng>`) when input exhibits antspeak spacing
    """
    mask = num_buckets - 1
    norm = _WS_RE.sub(" ", text.casefold()).strip()
    if not norm:
        return [0]

    # Cap length symmetrically (head + tail) for O(1) bounded inference on huge docs
    if len(norm) > 280:
        norm = norm[:200] + " " + norm[-79:]

    padded = f" {norm} "
    plen = len(padded)
    crc32 = zlib.crc32
    ids: list[int] = []
    append = ids.append

    # 1. Word unigrams & bigrams (high value for 1-25 char phrases, loanwords, close cousins)
    tokens = norm.split(" ")
    single_toks = 0
    valid_words: list[str] = []
    for tok in tokens[:48]:
        tl = len(tok)
        if tl == 1:
            single_toks += 1
        elif 2 <= tl <= 20:
            append(crc32(("w:" + tok).encode("utf-8")) & mask)
            valid_words.append(tok)
    if 2 <= len(valid_words) <= 18:
        for i in range(len(valid_words) - 1):
            append(crc32(("b:" + valid_words[i] + "_" + valid_words[i + 1]).encode("utf-8")) & mask)

    # 2. Non-ASCII character unigrams (critical for zho_Hans/zho_Hant/yue_Hant/jpn/vie)
    for ch in norm[:160]:
        if ord(ch) >= 128:
            append(crc32(("u:" + ch).encode("utf-8")) & mask)

    # 3. Character 2..4-grams (+ 5-grams on shorter strings)
    # Use small stride only when padded text is long so feature count stays bounded
    n_limit = 5 if plen <= 96 else 4
    for n in range(2, n_limit + 1):
        end = plen - n + 1
        if end <= 0:
            continue
        stride = 1 if end <= 120 else 2
        for i in range(0, end, stride):
            append(crc32(padded[i : i + n].encode("utf-8")) & mask)
            if len(ids) >= max_features - 32:
                break
        if len(ids) >= max_features - 32:
            break

    # 4. Antspeak auto-collapse: if >=55% of tokens are 1-char and >=4 tokens
    if len(tokens) >= 4 and (single_toks / len(tokens)) >= 0.55:
        collapsed = "".join(tokens)[:96]
        clen = len(collapsed)
        for n in (2, 3, 4):
            for i in range(max(0, clen - n + 1)):
                append(crc32(("c:" + collapsed[i : i + n]).encode("utf-8")) & mask)
                if len(ids) >= max_features:
                    break
            if len(ids) >= max_features:
                break

    if not ids:
        return [0]
    return ids[:max_features]


def normalize_bytes_text(text: str) -> str:
    """Collapse single-character antspeak spacing for Stage-2 ByteCNN while leaving normal prose untouched.

    Bit-exact mirror of `rust/src/features.rs::normalize_bytes_text_into`:
    - Fast O(1) skip when fewer than 3 ASCII spaces appear.
    - Triggers only when >=4 space-separated tokens exist AND >=55% (and >=4) of the first 48 tokens
      are single-character ASCII letters or non-ASCII characters (never mangles math/code like `1 + 2 = 3`).
    - Collapses single `' '` while preserving runs of 2+ spaces as a single word-boundary `' '`.
    """
    if text.count(" ") < 3:
        return text
    check_n = 0
    alpha_single = 0
    for tok in text.split(" "):
        if not tok:
            continue
        if check_n < 48:
            if len(tok) == 1:
                cp = ord(tok)
                if cp >= 128 or (65 <= cp <= 90) or (97 <= cp <= 122):
                    alpha_single += 1
            check_n += 1
        else:
            break
    if check_n < 4 or alpha_single < 4 or (alpha_single / check_n) < 0.65:
        return text

    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        if text[i] == " ":
            j = i + 1
            while j < n and text[j] == " ":
                j += 1
            if j - i >= 2:
                out.append(" ")
            i = j
        else:
            out.append(text[i])
            i += 1
    return "".join(out)


def extract_byte_ids(text: str, *, max_bytes: int = DEFAULT_MAX_BYTES) -> np.ndarray:
    """Encode raw UTF-8 bytes (with antspeak auto-collapse) into fixed-length uint16 array."""
    arr = np.full(max_bytes, BYTE_PAD_ID, dtype=np.uint16)
    raw = normalize_bytes_text(text).encode("utf-8", errors="ignore")
    n = len(raw)
    if n == 0:
        return arr
    if n <= max_bytes:
        arr[:n] = np.frombuffer(raw, dtype=np.uint8)
    else:
        head = (max_bytes * 3) // 4
        tail = max_bytes - head
        arr[:head] = np.frombuffer(raw[:head], dtype=np.uint8)
        arr[head:] = np.frombuffer(raw[-tail:], dtype=np.uint8)
    return arr


def extract_all_features(
    text: str,
    *,
    num_buckets: int = DEFAULT_NUM_BUCKETS,
    max_hashes: int = DEFAULT_MAX_HASHES,
    max_bytes: int = DEFAULT_MAX_BYTES,
) -> tuple[list[int], np.ndarray, np.ndarray]:
    """Return (hash_ids, byte_ids[max_bytes], struct_feats[40])."""
    return (
        extract_hash_ids(text, num_buckets=num_buckets, max_features=max_hashes),
        extract_byte_ids(text, max_bytes=max_bytes),
        extract_struct_features(text),
    )


__all__ = [
    "BYTE_PAD_ID",
    "DEFAULT_MAX_BYTES",
    "DEFAULT_MAX_HASHES",
    "DEFAULT_NUM_BUCKETS",
    "D_STRUCT",
    "extract_all_features",
    "extract_byte_ids",
    "extract_hash_ids",
    "extract_struct_features",
    "normalize_bytes_text",
]
