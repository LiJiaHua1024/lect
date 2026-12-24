"""Unified multi-granularity feature extraction (hashed n-grams, raw UTF-8 bytes, struct vector).

Uses standard IEEE 802.3 CRC32 (`zlib.crc32`) for deterministic hashing that
reproduces bit-for-bit in Python, C, and Rust.
"""

from __future__ import annotations

import re
import zlib

import numpy as np

from train.script_guard import D_STRUCT
from train.script_guard import extract_struct_features as _raw_extract_struct_features

DEFAULT_NUM_BUCKETS = 524_288  # 2^19; mask = 0x7FFFF
DEFAULT_MAX_HASHES = 384
DEFAULT_MAX_BYTES = 192
BYTE_PAD_ID = 256

_WS_RE = re.compile(r"\s+")

_INVISIBLE_NOISE = frozenset({0x00AD, 0x200B, 0x2060, 0xFEFF})

_BMP_MATH_FOLD: dict[int, str] = {
    0x2102: "C",
    0x210A: "g",
    0x210B: "H",
    0x210C: "H",
    0x210D: "H",
    0x210E: "h",
    0x2110: "I",
    0x2111: "I",
    0x2112: "l",
    0x2113: "l",
    0x2115: "N",
    0x2119: "P",
    0x211A: "Q",
    0x211B: "R",
    0x211C: "R",
    0x211D: "R",
    0x2124: "Z",
    0x212C: "B",
    0x212D: "C",
    0x212F: "e",
    0x2130: "E",
    0x2131: "F",
    0x2133: "M",
    0x2134: "o",
}

_CYRL_OR_GREK_TO_LATN: dict[str, str] = {
    # Lowercase Cyrillic -> Latin
    "\u0430": "a",
    "\u0435": "e",
    "\u0451": "e",
    "\u043E": "o",
    "\u0440": "p",
    "\u0441": "c",
    "\u0443": "y",
    "\u0445": "x",
    "\u0456": "i",
    "\u0457": "i",
    "\u0458": "j",
    "\u0455": "s",
    "\u0501": "d",
    "\u051B": "q",
    "\u051D": "w",
    "\u04BB": "h",
    "\u04CF": "l",
    "\u0475": "v",
    # Uppercase Cyrillic -> Latin
    "\u0410": "A",
    "\u0412": "B",
    "\u0415": "E",
    "\u0401": "E",
    "\u041A": "K",
    "\u041C": "M",
    "\u041D": "H",
    "\u041E": "O",
    "\u0420": "P",
    "\u0421": "C",
    "\u0422": "T",
    "\u0425": "X",
    "\u0406": "I",
    "\u0407": "I",
    "\u0408": "J",
    "\u0405": "S",
    "\u04AE": "Y",
    "\u04C0": "I",
    # Lowercase Greek -> Latin
    "\u03B1": "a",
    "\u03B2": "b",
    "\u03B5": "e",
    "\u03B9": "i",
    "\u03BA": "k",
    "\u03BD": "v",
    "\u03BF": "o",
    "\u03C1": "p",
    "\u03C2": "c",
    "\u03C4": "t",
    "\u03C5": "u",
    "\u03C7": "x",
    # Uppercase Greek -> Latin
    "\u0391": "A",
    "\u0392": "B",
    "\u0395": "E",
    "\u0396": "Z",
    "\u0397": "H",
    "\u0399": "I",
    "\u039A": "K",
    "\u039C": "M",
    "\u039D": "N",
    "\u039F": "O",
    "\u03A1": "P",
    "\u03A4": "T",
    "\u03A5": "Y",
    "\u03A7": "X",
}

_LATN_TO_CYRL: dict[str, str] = {
    "a": "\u0430",
    "c": "\u0441",
    "e": "\u0435",
    "i": "\u0456",
    "j": "\u0458",
    "o": "\u043E",
    "p": "\u0440",
    "s": "\u0455",
    "x": "\u0445",
    "y": "\u0443",
    "A": "\u0410",
    "B": "\u0412",
    "C": "\u0421",
    "E": "\u0415",
    "H": "\u041D",
    "I": "\u0406",
    "J": "\u0408",
    "K": "\u041A",
    "M": "\u041C",
    "O": "\u041E",
    "P": "\u0420",
    "S": "\u0405",
    "T": "\u0422",
    "X": "\u0425",
    "Y": "\u04AE",
}


def _fold_stylistic_ascii(c: str) -> str | None:
    cp = ord(c)
    if 0xFF10 <= cp <= 0xFF19:
        return chr(cp - 0xFF10 + 0x30)
    if 0xFF21 <= cp <= 0xFF3A:
        return chr(cp - 0xFF21 + 0x41)
    if 0xFF41 <= cp <= 0xFF5A:
        return chr(cp - 0xFF41 + 0x61)
    m = _BMP_MATH_FOLD.get(cp)
    if m is not None:
        return m
    if 0x1D400 <= cp <= 0x1D6A3:
        off = (cp - 0x1D400) % 52
        return chr(0x41 + off) if off < 26 else chr(0x61 + (off - 26))
    if cp == 0x1D6A4:
        return "i"
    if cp == 0x1D6A5:
        return "j"
    if 0x1D7CE <= cp <= 0x1D7FF:
        return chr(0x30 + ((cp - 0x1D7CE) % 10))
    return None


def _run_script(c: str) -> int:
    cp = ord(c)
    if cp < 128:
        return 1 if (65 <= cp <= 90 or 97 <= cp <= 122) else 0
    if 0x00C0 <= cp <= 0x024F or 0x1E00 <= cp <= 0x1EFF:
        return 1
    if 0x0400 <= cp <= 0x052F:
        return 2
    if 0x0370 <= cp <= 0x03FF or 0x1F00 <= cp <= 0x1FFF:
        return 3
    return 0


def normalize_homoglyphs(text: str) -> str:
    """Bit-exact Python mirror of `crates/lect/src/normalize.rs::normalize_homoglyphs_into`."""
    if text.isascii():
        return text

    has_latn = False
    has_cyrl_or_grek = False
    has_stylistic_or_zw = False
    for c in text:
        cp = ord(c)
        if cp < 128:
            if 65 <= cp <= 90 or 97 <= cp <= 122:
                has_latn = True
            continue
        if cp in _INVISIBLE_NOISE or _fold_stylistic_ascii(c) is not None:
            has_stylistic_or_zw = True
            continue
        sc = _run_script(c)
        if sc == 1:
            has_latn = True
        elif sc in (2, 3):
            has_cyrl_or_grek = True

    if not has_stylistic_or_zw and not (has_latn and has_cyrl_or_grek):
        return text

    chars: list[str] = []
    post_latn = False
    post_cyrl_or_grek = False
    for c in text:
        if ord(c) in _INVISIBLE_NOISE:
            continue
        folded = _fold_stylistic_ascii(c)
        out_c = folded if folded is not None else c
        sc = _run_script(out_c)
        if sc == 1:
            post_latn = True
        elif sc in (2, 3):
            post_cyrl_or_grek = True
        chars.append(out_c)

    if post_latn and post_cyrl_or_grek:
        n = len(chars)
        runs: list[tuple[int, int, int, int, int, int, int, bool, bool]] = []
        total_latn_uniq = 0
        total_cyrl_uniq = 0
        latn_mixed_runs = 0
        cyrl_mixed_runs = 0
        i = 0
        while i < n:
            if _run_script(chars[i]) == 0:
                i += 1
                continue
            start = i
            latn_n = cyrl_n = grek_n = latn_uniq = cyrl_uniq = 0
            all_to_latn = True
            all_to_cyrl = True
            while i < n:
                c = chars[i]
                sc = _run_script(c)
                if sc == 0:
                    break
                if sc == 1:
                    latn_n += 1
                    if c not in _LATN_TO_CYRL:
                        latn_uniq += 1
                        all_to_cyrl = False
                    all_to_latn = False
                elif sc == 2:
                    cyrl_n += 1
                    if c not in _CYRL_OR_GREK_TO_LATN:
                        cyrl_uniq += 1
                        all_to_latn = False
                    all_to_cyrl = False
                elif sc == 3:
                    grek_n += 1
                    if c not in _CYRL_OR_GREK_TO_LATN:
                        all_to_latn = False
                    all_to_cyrl = False
                i += 1

            total_latn_uniq += latn_uniq
            total_cyrl_uniq += cyrl_uniq
            if latn_n > 0 and (cyrl_n > 0 or grek_n > 0):
                is_cyrl_dom = cyrl_n > 0 and grek_n == 0 and (
                    cyrl_uniq > latn_uniq or (cyrl_uniq == latn_uniq and cyrl_n > latn_n)
                )
                if is_cyrl_dom:
                    cyrl_mixed_runs += 1
                else:
                    latn_mixed_runs += 1
            runs.append((start, i, latn_n, cyrl_n, grek_n, latn_uniq, cyrl_uniq, all_to_latn, all_to_cyrl))

        if latn_mixed_runs == 0 and cyrl_mixed_runs == 0 and not has_stylistic_or_zw:
            return text

        restore_pure_to_latn = latn_mixed_runs >= 1 and total_latn_uniq > total_cyrl_uniq
        restore_pure_to_cyrl = cyrl_mixed_runs >= 1 and total_cyrl_uniq > total_latn_uniq

        for start, end, latn_n, cyrl_n, grek_n, latn_uniq, cyrl_uniq, all_to_latn, all_to_cyrl in runs:
            if latn_n > 0 and (cyrl_n > 0 or grek_n > 0):
                is_cyrl_dom = cyrl_n > 0 and grek_n == 0 and (
                    cyrl_uniq > latn_uniq or (cyrl_uniq == latn_uniq and cyrl_n > latn_n)
                )
                if is_cyrl_dom:
                    for k in range(start, end):
                        m = _LATN_TO_CYRL.get(chars[k])
                        if m is not None:
                            chars[k] = m
                else:
                    for k in range(start, end):
                        m = _CYRL_OR_GREK_TO_LATN.get(chars[k])
                        if m is not None:
                            chars[k] = m
            elif restore_pure_to_latn and latn_n == 0 and (cyrl_n > 0 or grek_n > 0) and all_to_latn:
                for k in range(start, end):
                    m = _CYRL_OR_GREK_TO_LATN.get(chars[k])
                    if m is not None:
                        chars[k] = m
            elif restore_pure_to_cyrl and latn_n > 0 and cyrl_n == 0 and grek_n == 0 and all_to_cyrl:
                for k in range(start, end):
                    m = _LATN_TO_CYRL.get(chars[k])
                    if m is not None:
                        chars[k] = m

    return "".join(chars)


def normalize_bytes_text(text: str) -> str:
    """Collapse single-character antspeak spacing (shared by Stage-1 and Stage-2).

    Bit-exact mirror of `crates/lect/src/normalize.rs::normalize_antspeak_into`:
    - Fast O(1) skip when fewer than 3 ASCII spaces appear.
    - Triggers only when >=4 space-separated tokens exist AND >=65% (and >=4) of the first 48 tokens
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


def extract_struct_features(text: str) -> np.ndarray:
    """Extract 50-dim dense script/structural vector after UTS #39 homoglyph restoration."""
    return _raw_extract_struct_features(normalize_homoglyphs(text))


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
    - UTS #39 mixed-script homoglyph restoration + unified antspeak collapse
    - Boundary-padded character 2, 3, 4, 5-grams on casefolded normalized text
    - Word unigrams (`w:<tok>`) and bigrams (`b:<w1>_<w2>`) for lexical memorization
    - Non-ASCII character unigrams (`u:<ch>`) for CJK Hans/Hant/Yue & diacritic scripts
    - Auto-collapsed char 2..4-grams (`c:<ng>`) in borderline 55%-65% spacing band
    """
    if num_buckets <= 0 or (num_buckets & (num_buckets - 1)) != 0:
        raise ValueError(f"num_buckets must be a positive power of two, got {num_buckets}")
    mask = num_buckets - 1
    clean_text = normalize_homoglyphs(text)
    if "  " in clean_text:
        clean_text = normalize_bytes_text(clean_text)
    norm = _WS_RE.sub(" ", clean_text.casefold()).strip()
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

    # 4. Borderline antspeak auto-collapse: if >=55% of tokens are 1-char and >=4 tokens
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


def extract_byte_ids(text: str, *, max_bytes: int = DEFAULT_MAX_BYTES) -> np.ndarray:
    """Encode raw UTF-8 bytes (with homoglyph restoration + antspeak collapse) into uint16 array."""
    arr = np.full(max_bytes, BYTE_PAD_ID, dtype=np.uint16)
    raw = normalize_bytes_text(normalize_homoglyphs(text)).encode("utf-8", errors="ignore")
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
    """Return (hash_ids, byte_ids[max_bytes], struct_feats[50])."""
    clean = normalize_homoglyphs(text)
    return (
        extract_hash_ids(clean, num_buckets=num_buckets, max_features=max_hashes),
        extract_byte_ids(clean, max_bytes=max_bytes),
        _raw_extract_struct_features(clean),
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
    "normalize_homoglyphs",
]
