"""Cross-source decontamination index built from frozen evaluation splits.

Designed to be loaded by future training data pipelines so that any training
document matching or quoting an evaluation sample (e.g. UDHR quotes in news,
Wikipedia excerpts in web crawls, or duplicated Tatoeba sentences) is dropped
before entering the training set.
"""

from __future__ import annotations

import hashlib
import io
import json
import re
import unicodedata
from collections.abc import Iterable
from pathlib import Path

import zstandard as zstd

from bench.schema import Sample

_WS_RE = re.compile(r"\s+")
_PUNCT_RE = re.compile(r"[^\w\s]", flags=re.UNICODE)

MIN_EXACT_LEN = 6
MIN_COMPACT_LEN = 8
SHINGLE_CHARS = 30
SHINGLE_STRIDE = 10


def normalize_text(text: str) -> str:
    s = unicodedata.normalize("NFKC", text).casefold()
    s = _PUNCT_RE.sub(" ", s)
    s = _WS_RE.sub(" ", s).strip()
    return s


def _hash64(s: str) -> str:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=8).hexdigest()


class DecontamIndex:
    """Fast exact + space-folded + character-shingle decontamination index."""

    def __init__(
        self,
        exact_hashes: set[str] | None = None,
        shingle_hashes: set[str] | None = None,
        compact_hashes: set[str] | None = None,
        *,
        min_exact_len: int = MIN_EXACT_LEN,
        min_compact_len: int = MIN_COMPACT_LEN,
        shingle_chars: int = SHINGLE_CHARS,
        shingle_stride: int = SHINGLE_STRIDE,
    ) -> None:
        self.exact_hashes: set[str] = exact_hashes if exact_hashes is not None else set()
        self.shingle_hashes: set[str] = shingle_hashes if shingle_hashes is not None else set()
        self.compact_hashes: set[str] = compact_hashes if compact_hashes is not None else set()
        self.min_exact_len = min_exact_len
        self.min_compact_len = min_compact_len
        self.shingle_chars = shingle_chars
        self.shingle_stride = shingle_stride

    def add_text(self, text: str) -> None:
        norm = normalize_text(text)
        n = len(norm)
        if n >= self.min_exact_len:
            self.exact_hashes.add(_hash64(norm))
        compact = norm.replace(" ", "")
        if len(compact) >= self.min_compact_len:
            self.compact_hashes.add(_hash64(compact))
        if n >= self.shingle_chars:
            for start in range(0, n - self.shingle_chars + 1, self.shingle_stride):
                self.shingle_hashes.add(_hash64(norm[start : start + self.shingle_chars]))
            tail = norm[-self.shingle_chars :]
            self.shingle_hashes.add(_hash64(tail))

    def add_samples(self, samples: Iterable[Sample]) -> int:
        count = 0
        for sample in samples:
            self.add_text(sample.text)
            count += 1
        return count

    def is_contaminated(self, text: str) -> bool:
        """Return True if text matches an evaluation sentence or embeds an eval quote.

        Indexing uses `shingle_stride` anchors while lookup slides with stride=1 so any
        embedded substring of length >= (shingle_chars + shingle_stride - 1) is guaranteed
        to align with an indexed anchor regardless of prefix offset. Space-folded compact
        matching catches spaced vs. compact romanization duplicates (e.g. `ni zai gan ma`
        vs. `nizaiganma`).
        """
        norm = normalize_text(text)
        n = len(norm)
        if n >= self.min_exact_len and _hash64(norm) in self.exact_hashes:
            return True
        if self.compact_hashes:
            compact = norm.replace(" ", "")
            if len(compact) >= self.min_compact_len and _hash64(compact) in self.compact_hashes:
                return True
        if n >= self.shingle_chars:
            w = self.shingle_chars
            shingles = self.shingle_hashes
            for start in range(n - w + 1):
                if _hash64(norm[start : start + w]) in shingles:
                    return True
        return False

    def save(self, path: Path) -> dict[str, int]:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "version": 2,
            "min_exact_len": self.min_exact_len,
            "min_compact_len": self.min_compact_len,
            "shingle_chars": self.shingle_chars,
            "shingle_stride": self.shingle_stride,
            "exact_hashes": sorted(self.exact_hashes),
            "compact_hashes": sorted(self.compact_hashes),
            "shingle_hashes": sorted(self.shingle_hashes),
        }
        cctx = zstd.ZstdCompressor(level=9)
        with path.open("wb") as fh, cctx.stream_writer(fh, closefd=False) as comp:
            comp.write(json.dumps(payload, separators=(",", ":")).encode("utf-8"))
        return {
            "exact_hashes": len(self.exact_hashes),
            "compact_hashes": len(self.compact_hashes),
            "shingle_hashes": len(self.shingle_hashes),
            "file_bytes": path.stat().st_size,
        }

    @classmethod
    def load(cls, path: Path) -> DecontamIndex:
        dctx = zstd.ZstdDecompressor()
        with path.open("rb") as fh, dctx.stream_reader(fh) as reader:
            data = json.loads(io.TextIOWrapper(reader, encoding="utf-8").read())
        return cls(
            exact_hashes=set(data["exact_hashes"]),
            shingle_hashes=set(data["shingle_hashes"]),
            compact_hashes=set(data.get("compact_hashes", ())),
            min_exact_len=int(data["min_exact_len"]),
            min_compact_len=int(data.get("min_compact_len", MIN_COMPACT_LEN)),
            shingle_chars=int(data["shingle_chars"]),
            shingle_stride=int(data["shingle_stride"]),
        )
