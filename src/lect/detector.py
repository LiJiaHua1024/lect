"""High-level zero-dependency `Detector` class and module-level convenience functions."""

from __future__ import annotations

import math
import os
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from lect._core import NativeEngine
from lect.aliases import LabelResolver
from lect.download import (
    MODEL_SPECS,
    ModelVariant,
    _verify_file_integrity,
    cache_dir,
    download_model,
)
from lect.types import Candidate, Detection, Mode, Segment

DEFAULT_MODEL_FILENAME = MODEL_SPECS["default"].filename
_DEFAULT_LOCK = threading.Lock()
_DEFAULT_DETECTOR: Detector | None = None


def resolve_model_path(
    model_path: str | os.PathLike[str] | None = None,
    *,
    variant: ModelVariant = "default",
    auto_download: bool = True,
    verify: bool = True,
    expected_sha256: str | None = None,
) -> Path:
    """Locate a `.lect` model bundle across explicit arg, env var, package dir, and cache.

    Auto-discovered official bundles (package dir and `cache_dir()`) are verified against the
    pinned SHA-256 digest and byte size when `verify=True` (default). Passing `expected_sha256`
    always enforces SHA-256 verification on both explicit and auto-discovered paths. Ambient
    current working directory discovery (`./models/`) is intentionally disabled.
    """
    if variant not in MODEL_SPECS:
        raise ValueError(f"Unknown model variant {variant!r}; expected one of {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[variant]

    if model_path is not None:
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(f"lect model bundle not found: {p}")
        if expected_sha256 is not None:
            _verify_file_integrity(p, expected_sha256=expected_sha256)
        return p

    env_path = os.environ.get("LECT_MODEL_PATH")
    if env_path:
        p = Path(env_path)
        if not p.is_file():
            raise FileNotFoundError(f"LECT_MODEL_PATH points to missing file: {p}")
        if expected_sha256 is not None:
            _verify_file_integrity(p, expected_sha256=expected_sha256)
        return p

    fname = spec.filename
    pkg_dir = Path(__file__).resolve().parent
    search_list: list[Path] = [pkg_dir / "models" / fname]
    if pkg_dir.parent.name == "src":
        search_list.append(pkg_dir.parents[1] / "models" / fname)
    search_list.append(cache_dir() / fname)

    should_verify = verify or (expected_sha256 is not None)
    target_sha = expected_sha256 or spec.sha256
    target_size = None if expected_sha256 is not None else spec.size_bytes
    integrity_errors: list[str] = []

    for cand in search_list:
        if not cand.is_file():
            continue
        if not should_verify:
            return cand
        try:
            _verify_file_integrity(cand, expected_sha256=target_sha, expected_size=target_size)
            return cand
        except ValueError as exc:
            integrity_errors.append(f"{cand}: {exc}")

    if auto_download and expected_sha256 is None:
        return download_model(variant, verify=verify, show_progress=False)

    if integrity_errors:
        detail = "\n  - ".join(integrity_errors)
        raise ValueError(
            f"Found existing model bundle(s) for '{fname}', but integrity verification failed:\n  - {detail}"
        )

    searched = "\n  - ".join(str(c) for c in search_list)
    raise FileNotFoundError(
        f"Could not find lect model bundle '{fname}'.\n"
        f"Searched:\n  - {searched}\n"
        "Run `lect download`, pass auto_download=True, or set LECT_MODEL_PATH=/path/to/lect_v05.lect."
    )


def _auto_search_paths(fname: str) -> list[Path]:
    pkg_dir = Path(__file__).resolve().parent
    search_list: list[Path] = [pkg_dir / "models" / fname]
    if pkg_dir.parent.name == "src":
        search_list.append(pkg_dir.parents[1] / "models" / fname)
    search_list.append(cache_dir() / fname)
    return search_list


def _open_engine_verified(
    model_path: str | os.PathLike[str] | None,
    *,
    variant: ModelVariant,
    auto_download: bool,
    verify: bool,
    expected_sha256: str | None,
) -> tuple[Path, NativeEngine]:
    """Locate and load a `.lect` bundle using single-handle Rust SHA-256 verification (zero TOCTOU)."""
    if variant not in MODEL_SPECS:
        raise ValueError(f"Unknown model variant {variant!r}; expected one of {sorted(MODEL_SPECS)}")
    spec = MODEL_SPECS[variant]

    if model_path is not None:
        p = Path(model_path)
        if not p.is_file():
            raise FileNotFoundError(f"lect model bundle not found: {p}")
        return p, NativeEngine(p, expected_sha256=expected_sha256)

    env_path = os.environ.get("LECT_MODEL_PATH")
    if env_path:
        p = Path(env_path)
        if not p.is_file():
            raise FileNotFoundError(f"LECT_MODEL_PATH points to missing file: {p}")
        return p, NativeEngine(p, expected_sha256=expected_sha256)

    fname = spec.filename
    search_list = _auto_search_paths(fname)
    should_verify = verify or (expected_sha256 is not None)
    target_sha = (expected_sha256 or spec.sha256) if should_verify else None
    integrity_errors: list[str] = []

    for cand in search_list:
        if not cand.is_file():
            continue
        if not should_verify:
            return cand, NativeEngine(cand)
        try:
            return cand, NativeEngine(cand, expected_sha256=target_sha)
        except ValueError as exc:
            integrity_errors.append(f"{cand}: {exc}")

    if auto_download and expected_sha256 is None:
        p = download_model(variant, verify=verify, show_progress=False)
        return p, NativeEngine(p, expected_sha256=target_sha)

    if integrity_errors:
        detail = "\n  - ".join(integrity_errors)
        raise ValueError(
            f"Found existing model bundle(s) for '{fname}', but integrity verification failed:\n  - {detail}"
        )

    searched = "\n  - ".join(str(c) for c in search_list)
    raise FileNotFoundError(
        f"Could not find lect model bundle '{fname}'.\n"
        f"Searched:\n  - {searched}\n"
        "Run `lect download`, pass auto_download=True, or set LECT_MODEL_PATH=/path/to/lect_v05.lect."
    )


class Detector:
    """Zero-dependency native Rust language detector backed by a verified `.lect` bundle."""

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        *,
        variant: ModelVariant = "default",
        mode: Mode = "auto",
        auto_download: bool = True,
        verify: bool = True,
        expected_sha256: str | None = None,
    ) -> None:
        self._path, self._engine = _open_engine_verified(
            model_path,
            variant=variant,
            auto_download=auto_download,
            verify=verify,
            expected_sha256=expected_sha256,
        )
        self._default_mode: Mode = mode
        self._labels: tuple[str, ...] = tuple(self._engine.labels)
        self._resolver = LabelResolver(self._labels)

    @property
    def model_path(self) -> Path:
        return self._path

    @property
    def model_name(self) -> str:
        return str(self._engine.model_name)

    @property
    def has_stage2(self) -> bool:
        return bool(self._engine.has_stage2)

    @property
    def labels(self) -> tuple[str, ...]:
        return self._labels

    @property
    def total_calls(self) -> int:
        return int(self._engine.total_calls)

    @property
    def stage2_calls(self) -> int:
        return int(self._engine.stage2_calls)

    @property
    def stage2_rate(self) -> float:
        tot = self.total_calls
        return (self.stage2_calls / tot) if tot > 0 else 0.0

    def _prepare_constraints(
        self,
        candidates: Sequence[str] | None,
        priors: Mapping[str, float] | None,
    ) -> tuple[list[str] | None, dict[str, float] | None]:
        cands: list[str] | None = None
        if candidates is not None:
            cand_list = list(candidates)
            if not cand_list:
                raise ValueError("candidates must be non-empty when specified; pass None for unrestricted detection")
            cands = self._resolver.resolve_candidates(cand_list)
            if not cands:
                raise ValueError(
                    f"None of the provided candidates matched supported model labels: {cand_list!r}"
                )
        pr = self._resolver.resolve_priors(priors) if priors is not None else None
        return cands, pr

    def detect(
        self,
        text: str,
        *,
        mode: Mode | None = None,
        top_k: int = 5,
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
    ) -> Detection:
        """Identify the language/script of `text`.

        When `candidates` is provided, prediction is restricted to that closed set (raise
        `ValueError` if empty or no candidate resolves). Include `"zxx_Zxxx"` or `"und_Zyyy"`
        in `candidates` if you also want noise abstention within a restricted candidate set.
        """
        m = mode or self._default_mode
        if candidates is None and priors is None:
            return self._engine.detect_obj(text, m, top_k)
        cands, pr = self._prepare_constraints(candidates, priors)
        return self._engine.detect_obj(text, m, top_k, cands, pr)

    def detect_top_k(
        self,
        text: str,
        k: int = 5,
        *,
        mode: Mode | None = None,
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
    ) -> list[Candidate]:
        """Return the top-k calibrated language candidates for `text`."""
        return list(self.detect(text, mode=mode, top_k=k, candidates=candidates, priors=priors).top_k)

    def detect_batch(
        self,
        texts: Iterable[str],
        *,
        mode: Mode | None = None,
        top_k: int = 5,
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
    ) -> list[Detection]:
        """Identify languages for a batch of strings in native Rust with multi-core Rayon & GIL released."""
        m = mode or self._default_mode
        if candidates is None and priors is None:
            return self._engine.detect_batch_obj(texts, m, top_k)
        cands, pr = self._prepare_constraints(candidates, priors)
        return self._engine.detect_batch_obj(texts, m, top_k, cands, pr)

    def detect_segments(
        self,
        text: str,
        *,
        mode: Mode | None = None,
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
        min_segment_chars: int = 12,
        switch_penalty: float = 1.8,
    ) -> list[Segment]:
        """Segment a multilingual document into contiguous language spans in native Rust.

        Each returned `Segment` provides exact Python `str` character offsets so
        `text[seg.start:seg.end] == seg.text`.
        """
        if min_segment_chars < 1:
            raise ValueError(f"min_segment_chars must be >= 1, got {min_segment_chars}")
        if not math.isfinite(switch_penalty) or switch_penalty < 0.0:
            raise ValueError(f"switch_penalty must be finite and >= 0, got {switch_penalty}")
        m = mode or self._default_mode
        if candidates is None and priors is None:
            return self._engine.detect_segments_obj(text, m, None, None, min_segment_chars, switch_penalty)
        cands, pr = self._prepare_constraints(candidates, priors)
        return self._engine.detect_segments_obj(text, m, cands, pr, min_segment_chars, switch_penalty)


def default_detector() -> Detector:
    """Return the lazily initialized process-wide default `Detector` singleton."""
    global _DEFAULT_DETECTOR
    if _DEFAULT_DETECTOR is None:
        with _DEFAULT_LOCK:
            if _DEFAULT_DETECTOR is None:
                _DEFAULT_DETECTOR = Detector()
    return _DEFAULT_DETECTOR


def detect(
    text: str,
    *,
    mode: Mode = "auto",
    top_k: int = 5,
    candidates: Sequence[str] | None = None,
    priors: Mapping[str, float] | None = None,
) -> Detection:
    """Identify the language/script of `text` using the default `lect` detector."""
    return default_detector().detect(text, mode=mode, top_k=top_k, candidates=candidates, priors=priors)


def detect_top_k(
    text: str,
    k: int = 5,
    *,
    mode: Mode = "auto",
    candidates: Sequence[str] | None = None,
    priors: Mapping[str, float] | None = None,
) -> list[Candidate]:
    """Return the top-k calibrated language candidates for `text`."""
    return default_detector().detect_top_k(text, k=k, mode=mode, candidates=candidates, priors=priors)


def detect_batch(
    texts: Iterable[str],
    *,
    mode: Mode = "auto",
    top_k: int = 5,
    candidates: Sequence[str] | None = None,
    priors: Mapping[str, float] | None = None,
) -> list[Detection]:
    """Batch-identify languages for `texts` in native Rust with the GIL released."""
    return default_detector().detect_batch(texts, mode=mode, top_k=top_k, candidates=candidates, priors=priors)


def detect_segments(
    text: str,
    *,
    mode: Mode = "auto",
    candidates: Sequence[str] | None = None,
    priors: Mapping[str, float] | None = None,
    min_segment_chars: int = 12,
    switch_penalty: float = 1.8,
) -> list[Segment]:
    """Segment a multilingual string into contiguous language spans using the default `lect` detector."""
    return default_detector().detect_segments(
        text,
        mode=mode,
        candidates=candidates,
        priors=priors,
        min_segment_chars=min_segment_chars,
        switch_penalty=switch_penalty,
    )


def supported_labels() -> tuple[str, ...]:
    """Return all canonical `lang_Script` labels supported by the default model."""
    return default_detector().labels
