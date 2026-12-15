"""High-level zero-dependency `Detector` class and module-level convenience functions."""

from __future__ import annotations

import os
import threading
from collections.abc import Iterable, Mapping, Sequence
from pathlib import Path

from lect._core import NativeEngine
from lect.aliases import LabelResolver
from lect.download import MODEL_SPECS, ModelVariant, cache_dir, download_model
from lect.types import Candidate, Detection, Mode

DEFAULT_MODEL_FILENAME = MODEL_SPECS["default"].filename
_DEFAULT_LOCK = threading.Lock()
_DEFAULT_DETECTOR: Detector | None = None


def resolve_model_path(
    model_path: str | os.PathLike[str] | None = None,
    *,
    variant: ModelVariant = "default",
    auto_download: bool = True,
) -> Path:
    """Locate a `.lect` model bundle across explicit arg, env var, package dir, repo, and cache.

    When `auto_download=True` (default), automatically downloads and SHA-256 verifies the
    official bundle into `cache_dir()` if no local copy is found.
    """
    if model_path is not None:
        p = Path(model_path)
        if not p.exists():
            raise FileNotFoundError(f"lect model bundle not found: {p}")
        return p

    env_path = os.environ.get("LECT_MODEL_PATH")
    if env_path:
        p = Path(env_path)
        if p.exists():
            return p
        raise FileNotFoundError(f"LECT_MODEL_PATH points to missing file: {p}")

    fname = MODEL_SPECS[variant].filename
    pkg_dir = Path(__file__).resolve().parent
    search_paths = (
        pkg_dir / "models" / fname,
        pkg_dir.parents[1] / "models" / fname,
        Path.cwd() / "models" / fname,
        cache_dir() / fname,
    )
    for cand in search_paths:
        if cand.exists():
            return cand

    if auto_download:
        return download_model(variant, show_progress=False)

    searched = "\n  - ".join(str(c) for c in search_paths)
    raise FileNotFoundError(
        f"Could not find lect model bundle '{fname}'.\n"
        f"Searched:\n  - {searched}\n"
        "Run `lect download`, pass auto_download=True, or set LECT_MODEL_PATH=/path/to/lect_v04.lect."
    )


class Detector:
    """Zero-dependency native Rust language detector backed by a memory-mapped `.lect` bundle."""

    def __init__(
        self,
        model_path: str | os.PathLike[str] | None = None,
        *,
        mode: Mode = "auto",
        auto_download: bool = True,
    ) -> None:
        self._path = resolve_model_path(model_path, auto_download=auto_download)
        self._engine = NativeEngine(self._path)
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

    def detect(
        self,
        text: str,
        *,
        mode: Mode | None = None,
        top_k: int = 5,
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
    ) -> Detection:
        """Identify the language/script of `text`."""
        m = mode or self._default_mode
        if candidates is None and priors is None:
            return self._engine.detect_obj(text, m, top_k)
        cands = self._resolver.resolve_candidates(candidates) if candidates is not None else None
        pr = self._resolver.resolve_priors(priors) if priors is not None else None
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
        cands = self._resolver.resolve_candidates(candidates) if candidates is not None else None
        pr = self._resolver.resolve_priors(priors) if priors is not None else None
        return self._engine.detect_batch_obj(texts, m, top_k, cands, pr)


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


def supported_labels() -> tuple[str, ...]:
    """Return all canonical `lang_Script` labels supported by the default model."""
    return default_detector().labels
