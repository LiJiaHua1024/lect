"""Public data types and ISO language metadata for `lect`."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Literal

Mode = Literal["auto", "fast", "accurate", "stage2"]

SPECIAL_LABELS: frozenset[str] = frozenset({"zxx_Zxxx", "und_Zyyy"})

ROMANIZED_LABELS: frozenset[str] = frozenset(
    {
        "ara_Latn",
        "asm_Latn",
        "ben_Latn",
        "bul_Latn",
        "ell_Latn",
        "fas_Latn",
        "guj_Latn",
        "hin_Latn",
        "jpn_Latn",
        "kan_Latn",
        "kor_Latn",
        "mal_Latn",
        "mar_Latn",
        "mkd_Latn",
        "nep_Latn",
        "ori_Latn",
        "pan_Latn",
        "rus_Latn",
        "sin_Latn",
        "tam_Latn",
        "tel_Latn",
        "tha_Latn",
        "ukr_Latn",
        "urd_Latn",
        "zho_Latn",
    }
)

ISO639_3_TO_1: dict[str, str] = {
    "afr": "af",
    "amh": "am",
    "ara": "ar",
    "asm": "as",
    "aze": "az",
    "bel": "be",
    "ben": "bn",
    "bos": "bs",
    "bul": "bg",
    "cat": "ca",
    "ces": "cs",
    "cym": "cy",
    "dan": "da",
    "deu": "de",
    "ell": "el",
    "eng": "en",
    "epo": "eo",
    "est": "et",
    "eus": "eu",
    "fas": "fa",
    "fin": "fi",
    "fra": "fr",
    "gle": "ga",
    "glg": "gl",
    "guj": "gu",
    "hau": "ha",
    "heb": "he",
    "hin": "hi",
    "hrv": "hr",
    "hun": "hu",
    "hye": "hy",
    "ind": "id",
    "isl": "is",
    "ita": "it",
    "jpn": "ja",
    "kan": "kn",
    "kat": "ka",
    "kaz": "kk",
    "khm": "km",
    "kor": "ko",
    "kur": "ku",
    "lao": "lo",
    "lat": "la",
    "lav": "lv",
    "lit": "lt",
    "lug": "lg",
    "mal": "ml",
    "mar": "mr",
    "mkd": "mk",
    "mlt": "mt",
    "mon": "mn",
    "mri": "mi",
    "msa": "ms",
    "mya": "my",
    "nep": "ne",
    "nld": "nl",
    "nno": "nn",
    "nob": "nb",
    "nya": "ny",
    "ori": "or",
    "pan": "pa",
    "pol": "pl",
    "por": "pt",
    "ron": "ro",
    "rus": "ru",
    "sin": "si",
    "slk": "sk",
    "slv": "sl",
    "sna": "sn",
    "som": "so",
    "sot": "st",
    "spa": "es",
    "sqi": "sq",
    "srp": "sr",
    "swa": "sw",
    "swe": "sv",
    "tam": "ta",
    "tel": "te",
    "tgl": "tl",
    "tha": "th",
    "tsn": "tn",
    "tur": "tr",
    "ukr": "uk",
    "urd": "ur",
    "uzb": "uz",
    "vie": "vi",
    "xho": "xh",
    "yor": "yo",
    "zho": "zh",
    "zul": "zu",
}


def split_label(label: str) -> tuple[str, str]:
    if "_" in label:
        lang, script = label.split("_", 1)
        return lang, script
    return label, "Zyyy"


@dataclass(frozen=True, slots=True)
class Candidate:
    """Single ranked language candidate with calibrated probability."""

    label: str
    language: str
    script: str
    prob: float
    iso639_1: str | None = None
    is_romanized: bool = False

    @classmethod
    def from_raw(cls, label: str, prob: float) -> Candidate:
        lang, script = split_label(label)
        return cls(
            label=label,
            language=lang,
            script=script,
            prob=float(prob),
            iso639_1=ISO639_3_TO_1.get(lang),
            is_romanized=label in ROMANIZED_LABELS,
        )


@dataclass(frozen=True, slots=True)
class Detection:
    """Structured language identification result."""

    label: str
    language: str
    script: str
    prob: float
    is_reliable: bool
    iso639_1: str | None
    is_romanized: bool
    is_noise: bool
    used_stage2: bool
    top_k: tuple[Candidate, ...]

    @classmethod
    def from_core(cls, raw: tuple[str, float, bool, bool, list[tuple[str, float]]]) -> Detection:
        label, prob, is_reliable, used_stage2, top_raw = raw
        lang, script = split_label(label)
        return cls(
            label=label,
            language=lang,
            script=script,
            prob=float(prob),
            is_reliable=bool(is_reliable),
            iso639_1=ISO639_3_TO_1.get(lang),
            is_romanized=label in ROMANIZED_LABELS,
            is_noise=label in SPECIAL_LABELS,
            used_stage2=bool(used_stage2),
            top_k=tuple(Candidate.from_raw(lbl, p) for lbl, p in top_raw),
        )
