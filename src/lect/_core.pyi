"""Type stubs for the native Rust PyO3 extension `lect._core`."""

import os
from collections.abc import Iterable, Mapping, Sequence

class Candidate:
    def __init__(
        self,
        label: str,
        language: str,
        script: str,
        prob: float,
        iso639_1: str | None = None,
        is_romanized: bool = False,
    ) -> None: ...
    @classmethod
    def from_raw(cls, label: str, prob: float) -> Candidate: ...
    @property
    def label(self) -> str: ...
    @property
    def language(self) -> str: ...
    @property
    def script(self) -> str: ...
    @property
    def prob(self) -> float: ...
    @property
    def iso639_1(self) -> str | None: ...
    @property
    def is_romanized(self) -> bool: ...

class Detection:
    def __init__(
        self,
        label: str,
        language: str,
        script: str,
        prob: float,
        is_reliable: bool,
        iso639_1: str | None,
        is_romanized: bool,
        is_noise: bool,
        used_stage2: bool,
        top_k: Sequence[Candidate],
    ) -> None: ...
    @classmethod
    def from_core(
        cls,
        raw: tuple[str, float, bool, bool, list[tuple[str, float]]],
    ) -> Detection: ...
    @property
    def label(self) -> str: ...
    @property
    def language(self) -> str: ...
    @property
    def script(self) -> str: ...
    @property
    def prob(self) -> float: ...
    @property
    def is_reliable(self) -> bool: ...
    @property
    def iso639_1(self) -> str | None: ...
    @property
    def is_romanized(self) -> bool: ...
    @property
    def is_noise(self) -> bool: ...
    @property
    def used_stage2(self) -> bool: ...
    @property
    def top_k(self) -> tuple[Candidate, ...]: ...

class Segment:
    def __init__(
        self,
        start: int,
        end: int,
        text: str,
        label: str,
        language: str,
        script: str,
        prob: float,
        is_reliable: bool,
        iso639_1: str | None = None,
        is_romanized: bool = False,
        is_noise: bool = False,
    ) -> None: ...
    @property
    def start(self) -> int: ...
    @property
    def end(self) -> int: ...
    @property
    def text(self) -> str: ...
    @property
    def label(self) -> str: ...
    @property
    def language(self) -> str: ...
    @property
    def script(self) -> str: ...
    @property
    def prob(self) -> float: ...
    @property
    def is_reliable(self) -> bool: ...
    @property
    def iso639_1(self) -> str | None: ...
    @property
    def is_romanized(self) -> bool: ...
    @property
    def is_noise(self) -> bool: ...

class NativeEngine:
    def __init__(
        self,
        bundle_path: str | os.PathLike[str],
        expected_sha256: str | None = None,
    ) -> None: ...
    @property
    def model_name(self) -> str: ...
    @property
    def has_stage2(self) -> bool: ...
    @property
    def labels(self) -> list[str]: ...
    @property
    def total_calls(self) -> int: ...
    @property
    def stage2_calls(self) -> int: ...
    def detect_obj(
        self,
        text: str,
        mode: str = "auto",
        top_k: int = 5,
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
    ) -> Detection: ...
    def detect_batch_obj(
        self,
        texts: Iterable[str],
        mode: str = "auto",
        top_k: int = 5,
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
    ) -> list[Detection]: ...
    def detect(
        self,
        text: str,
        mode: str = "auto",
        top_k: int = 5,
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
    ) -> tuple[str, float, bool, bool, list[tuple[str, float]]]: ...
    def detect_batch(
        self,
        texts: Iterable[str],
        mode: str = "auto",
        top_k: int = 5,
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
    ) -> list[tuple[str, float, bool, bool, list[tuple[str, float]]]]: ...
    def detect_segments_obj(
        self,
        text: str,
        mode: str = "auto",
        candidates: Sequence[str] | None = None,
        priors: Mapping[str, float] | None = None,
        min_segment_chars: int = 12,
        switch_penalty: float = 1.8,
    ) -> list[Segment]: ...
    def debug_features(self, text: str) -> tuple[list[int], list[float], list[int]]: ...
    def debug_logits(self, text: str) -> tuple[list[float], list[float] | None, float | None]: ...

def casefold_py(text: str) -> str: ...
def normalize_homoglyphs_py(text: str) -> str: ...
def extract_struct_batch_py(texts: Sequence[str]) -> list[list[float]]: ...
