"""Zero-dependency language identifier & alias resolution for caller candidates/priors."""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping

from lect.types import ISO639_3_TO_1, ROMANIZED_LABELS

_ISO1_TO_3: dict[str, str] = {v: k for k, v in ISO639_3_TO_1.items()}

# Friendly aliases & BCP-47 / macro-code expansions
_FRIENDLY_ALIASES: dict[str, tuple[str, ...]] = {
    "zh": ("zho_Hans", "zho_Hant"),
    "zh-cn": ("zho_Hans",),
    "zh-sg": ("zho_Hans",),
    "zh-hans": ("zho_Hans",),
    "zh-tw": ("zho_Hant",),
    "zh-hk": ("zho_Hant", "yue_Hant"),
    "zh-hant": ("zho_Hant",),
    "cmn": ("zho_Hans", "zho_Hant"),
    "cmn_hans": ("zho_Hans",),
    "cmn_hant": ("zho_Hant",),
    "pinyin": ("zho_Latn",),
    "zh-latn": ("zho_Latn",),
    "romaji": ("jpn_Latn",),
    "ja-latn": ("jpn_Latn",),
    "hinglish": ("hin_Latn",),
    "arabizi": ("ara_Latn",),
    "greeklish": ("ell_Latn",),
    "finglish": ("fas_Latn",),
    "zsm": ("msa_Latn",),
    "zsm_latn": ("msa_Latn",),
    "arb": ("ara_Arab",),
    "arb_arab": ("ara_Arab",),
    "pes": ("fas_Arab",),
    "pes_arab": ("fas_Arab",),
    "no": ("nob_Latn", "nno_Latn"),
    "nor": ("nob_Latn", "nno_Latn"),
    "sr": ("srp_Cyrl", "srp_Latn"),
    "srp": ("srp_Cyrl", "srp_Latn"),
    "fil": ("tgl_Latn",),
    "tl": ("tgl_Latn",),
    "iw": ("heb_Hebr",),
    "in": ("ind_Latn",),
    "jw": ("jav_Latn",),
}

_PRIMARY_ALIASES: dict[str, str] = {
    "cmn": "zho",
    "arb": "ara",
    "pes": "fas",
    "zsm": "msa",
    "fil": "tgl",
    "iw": "heb",
    "in": "ind",
    "jw": "jav",
}


def _primary_to_lang3(primary: str) -> str:
    if primary in _PRIMARY_ALIASES:
        return _PRIMARY_ALIASES[primary]
    return _ISO1_TO_3.get(primary, primary)


def _is_valid_bcp47_tail(parts: list[str]) -> bool:
    for p in parts:
        n = len(p)
        if not p.isascii():
            return False
        if (
            (n == 2 and p.isalpha())
            or (n == 3 and p.isdigit())
            or (n == 4 and p.isalpha())
            or (5 <= n <= 8 and p.isalnum())
        ):
            continue
        return False
    return True


class LabelResolver:
    """Maps ISO-639-1, ISO-639-3, BCP-47, and canonical `lang_Script` keys to supported model labels."""

    def __init__(self, supported_labels: Iterable[str]) -> None:
        self._exact: dict[str, str] = {}
        self._by_lang3: dict[str, list[str]] = {}
        self._native_by_lang3: dict[str, list[str]] = {}
        for lbl in supported_labels:
            self._exact[lbl.lower()] = lbl
            lang3 = lbl.split("_", 1)[0]
            self._by_lang3.setdefault(lang3, []).append(lbl)
            if lbl not in ROMANIZED_LABELS:
                self._native_by_lang3.setdefault(lang3, []).append(lbl)

    def resolve_one(self, key: str) -> list[str]:
        trimmed = key.strip()
        if not trimmed:
            return []
        norm = trimmed.replace("-", "_")
        low = norm.lower()
        if low in self._exact:
            return [self._exact[low]]
        bcp = trimmed.lower().replace("_", "-")
        if bcp in _FRIENDLY_ALIASES:
            return [x for x in _FRIENDLY_ALIASES[bcp] if x.lower() in self._exact]
        if low in _FRIENDLY_ALIASES:
            return [x for x in _FRIENDLY_ALIASES[low] if x.lower() in self._exact]
        # General BCP-47 subtag resolution (e.g. "en-US", "pt-BR", "sr-Latn", "zh-Hant-TW", "ja-JP")
        if "-" in bcp:
            parts = bcp.split("-")
            if len(parts) >= 2 and _is_valid_bcp47_tail(parts[1:]):
                primary = parts[0]
                lang3 = _primary_to_lang3(primary)
                if len(parts[1]) == 4 and parts[1].isalpha():
                    exact_key = f"{lang3}_{parts[1]}"
                    if exact_key in self._exact:
                        return [self._exact[exact_key]]
                    return []
                pair = f"{primary}-{parts[1]}"
                if pair in _FRIENDLY_ALIASES:
                    return [x for x in _FRIENDLY_ALIASES[pair] if x.lower() in self._exact]
                if primary in _FRIENDLY_ALIASES:
                    return [x for x in _FRIENDLY_ALIASES[primary] if x.lower() in self._exact]
                if lang3 in self._native_by_lang3:
                    return list(self._native_by_lang3[lang3])
                if lang3 in self._by_lang3:
                    return list(self._by_lang3[lang3])
            return []
        lang3 = _primary_to_lang3(low)
        if lang3 in self._native_by_lang3:
            return list(self._native_by_lang3[lang3])
        if lang3 in self._by_lang3:
            return list(self._by_lang3[lang3])
        return []

    def resolve_candidates(self, candidates: Iterable[str]) -> list[str]:
        out: list[str] = []
        seen: set[str] = set()
        for c in candidates:
            for lbl in self.resolve_one(c):
                if lbl not in seen:
                    seen.add(lbl)
                    out.append(lbl)
        return out

    def resolve_priors(self, priors: Mapping[str, float]) -> dict[str, float]:
        out: dict[str, float] = {}
        for k, v in priors.items():
            fv = float(v)
            if not math.isfinite(fv):
                raise ValueError(f"Prior weight for {k!r} must be finite, got {v!r}")
            if fv <= 0.0:
                continue
            targets = self.resolve_one(k)
            if not targets:
                continue
            share = fv / len(targets)
            for lbl in targets:
                total = out.get(lbl, 0.0) + share
                if not math.isfinite(total):
                    raise ValueError(f"Accumulated prior weight for {lbl!r} overflowed")
                out[lbl] = total
        return out
