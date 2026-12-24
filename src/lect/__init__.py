"""lect: Fast, accurate, zero-dependency language identification powered by native Rust."""

from __future__ import annotations

from lect._version import __version__
from lect.detector import (
    Detector,
    default_detector,
    detect,
    detect_batch,
    detect_segments,
    detect_top_k,
    resolve_model_path,
    supported_labels,
)
from lect.download import ModelVariant, cache_dir, download_model
from lect.types import Candidate, Detection, Mode, Segment

__all__ = [
    "Candidate",
    "Detection",
    "Detector",
    "Mode",
    "ModelVariant",
    "Segment",
    "__version__",
    "cache_dir",
    "default_detector",
    "detect",
    "detect_batch",
    "detect_segments",
    "detect_top_k",
    "download_model",
    "resolve_model_path",
    "supported_labels",
]
