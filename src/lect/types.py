"""Public data types and ISO language metadata for `lect`."""

from __future__ import annotations

from typing import Literal

from lect._core import Candidate, Detection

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
    "jav": "jv",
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
    "tso": "ts",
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


__all__ = [
    "ISO639_3_TO_1",
    "ROMANIZED_LABELS",
    "SPECIAL_LABELS",
    "Candidate",
    "Detection",
    "Mode",
    "split_label",
]
