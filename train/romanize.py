"""Stochastic forward informal romanization for all 15 V1_CORE_ROMANIZED_LABELS.

Follows Benton et al. (EMNLP 2025, 'Improving Informally Romanized Language
Identification'): sampling natural spelling, vowel, and spacing variations
dramatically improves out-of-domain generalization to real keyboard chat
compared with rigid 1-best deterministic transliteration.
"""

from __future__ import annotations

import random
import re
import unicodedata

from indic_transliteration import sanscript
from pykakasi import kakasi as _make_kakasi
from pypinyin import Style, lazy_pinyin

_KAKASI = _make_kakasi()
_WS_RE = re.compile(r"\s+")
_LATIN_CLEAN_RE = re.compile(r"[^a-zA-Z0-9\s'.,!?-]")

# ---------------------------------------------------------------------------
# 1. Chinese Pinyin (zho_Latn)
# ---------------------------------------------------------------------------

def romanize_zho(text: str, rng: random.Random) -> str:
    # Keep Han + basic spaces/digits; drop CJK punctuation for realistic chat feel
    syllables = lazy_pinyin(text, style=Style.NORMAL, errors="ignore", v_to_u=False)
    clean_syls: list[str] = []
    for s in syllables:
        s = s.strip().lower()
        if not s or not s.isalpha():
            continue
        # Stochastic ü -> v (55%) vs u (45%)
        if "v" in s and rng.random() < 0.45:
            s = s.replace("v", "u")
        # Occasional casual southern/typo variants (~7%)
        if rng.random() < 0.07:
            if s.startswith(("zh", "ch", "sh")):
                s = s[0] + s[2:]
            elif s.endswith("ng") and len(s) >= 4:
                s = s[:-1]
        clean_syls.append(s)
    if not clean_syls:
        return ""

    mode = rng.random()
    if mode < 0.45:
        # Space-separated syllables: "ni zai gan ma"
        out = " ".join(clean_syls)
    elif mode < 0.75:
        # Word-like chunks (1-3 syllables joined): "nizai ganma"
        chunks: list[str] = []
        i = 0
        while i < len(clean_syls):
            step = rng.choices([1, 2, 3], weights=[0.25, 0.55, 0.20])[0]
            chunks.append("".join(clean_syls[i : i + step]))
            i += step
        out = " ".join(chunks)
    else:
        # Fully compact keyboard pinyin: "nizaiganma"
        # Cap compact run length to realistic chat phrase (<= 14 syllables)
        if len(clean_syls) > 14:
            split_at = rng.randint(4, 10)
            out = "".join(clean_syls[:split_at]) + " " + "".join(clean_syls[split_at:])
        else:
            out = "".join(clean_syls)

    if rng.random() < 0.12:
        out = out.capitalize()
    return out.strip()


# ---------------------------------------------------------------------------
# 2. Japanese Romaji (jpn_Latn)
# ---------------------------------------------------------------------------

def romanize_jpn(text: str, rng: random.Random) -> str:
    items = _KAKASI.convert(text)
    use_kunrei = rng.random() < 0.20
    drop_ou = rng.random() < 0.50
    drop_uu = rng.random() < 0.40
    drop_oo = rng.random() < 0.30
    wo_to_o = rng.random() < 0.70

    tokens: list[str] = []
    for it in items:
        tok = (it.get("kunrei") if use_kunrei else it.get("hepburn")) or ""
        tok = tok.strip().lower()
        tok = re.sub(r"[^a-z'-]", "", tok)
        if not tok:
            continue
        if tok == "wo" and wo_to_o:
            tok = "o"
        if drop_ou:
            tok = tok.replace("ou", "o")
        if drop_uu:
            tok = tok.replace("uu", "u")
        if drop_oo:
            tok = tok.replace("oo", "o")
        tok = tok.replace("n'", "n")
        tokens.append(tok)

    if not tokens:
        return ""

    mode = rng.random()
    if mode < 0.60:
        out = " ".join(tokens)
    elif mode < 0.85:
        chunks: list[str] = []
        i = 0
        while i < len(tokens):
            step = 2 if (i + 1 < len(tokens) and rng.random() < 0.45) else 1
            chunks.append("".join(tokens[i : i + step]))
            i += step
        out = " ".join(chunks)
    else:
        out = "".join(tokens[:10])
    if rng.random() < 0.15:
        out = out.capitalize()
    return _WS_RE.sub(" ", out).strip()


# ---------------------------------------------------------------------------
# 3. Korean Romanization (kor_Latn) — pure Hangul Unicode decomposition
# ---------------------------------------------------------------------------

_KO_L_STD = [
    "g", "kk", "n", "d", "tt", "r", "m", "b", "pp", "s", "ss", "",
    "j", "jj", "ch", "k", "t", "p", "h",
]
_KO_L_ALT = [
    "k", "kk", "n", "t", "tt", "l", "m", "p", "pp", "s", "ss", "",
    "ch", "jj", "ch", "k", "t", "p", "h",
]
_KO_V_STD = [
    "a", "ae", "ya", "yae", "eo", "e", "yeo", "ye", "o", "wa", "wae",
    "oe", "yo", "u", "wo", "we", "wi", "yu", "eu", "ui", "i",
]
_KO_V_ALT = [
    "a", "e", "ya", "ye", "u", "e", "yo", "ye", "o", "wa", "we",
    "we", "yo", "oo", "wo", "we", "wi", "yu", "u", "ui", "i",
]
_KO_T_STD = [
    "", "k", "k", "k", "n", "n", "n", "t", "l", "k", "m", "l",
    "l", "l", "l", "l", "m", "p", "p", "t", "t", "ng", "t", "t",
    "k", "t", "p", "t",
]


def romanize_kor(text: str, rng: random.Random) -> str:
    use_alt_v = rng.random() < 0.30
    use_alt_l = rng.random() < 0.20
    shi_rule = rng.random() < 0.50
    L_tbl = _KO_L_ALT if use_alt_l else _KO_L_STD
    V_tbl = _KO_V_ALT if use_alt_v else _KO_V_STD

    out_chars: list[str] = []
    for ch in text:
        cp = ord(ch)
        if 0xAC00 <= cp <= 0xD7A3:
            idx = cp - 0xAC00
            l_i = idx // 588
            v_i = (idx % 588) // 28
            t_i = idx % 28
            ini = L_tbl[l_i]
            vow = V_tbl[v_i]
            if shi_rule and ini == "s" and vow.startswith("i"):
                ini = "sh"
            out_chars.append(ini + vow + _KO_T_STD[t_i])
        elif ch.isspace():
            out_chars.append(" ")
        elif ch.isascii() and (ch.isalnum() or ch in "?!.,'-"):
            out_chars.append(ch.lower())
    out = _WS_RE.sub(" ", "".join(out_chars)).strip()
    # Occasional hyphenation or slight contraction
    if rng.random() < 0.15:
        out = out.capitalize()
    return out


# ---------------------------------------------------------------------------
# 4. Cyrillic Romanizations (rus_Latn, ukr_Latn, bul_Latn)
# ---------------------------------------------------------------------------

_RUS_MAP: dict[str, tuple[str, ...]] = {
    "а": ("a",), "б": ("b",), "в": ("v", "w"), "г": ("g",), "д": ("d",),
    "е": ("e", "ye"), "ё": ("yo", "e", "jo"), "ж": ("zh", "j"), "з": ("z",),
    "и": ("i",), "й": ("y", "j", "i"), "к": ("k",), "л": ("l",), "м": ("m",),
    "н": ("n",), "о": ("o",), "п": ("p",), "р": ("r",), "с": ("s",), "т": ("t",),
    "у": ("u",), "ф": ("f",), "х": ("kh", "h", "x"), "ц": ("ts", "c"),
    "ч": ("ch", "4"), "ш": ("sh",), "щ": ("shch", "sch"), "ъ": ("", "'"),
    "ы": ("y", "i"), "ь": ("", "'"), "э": ("e",), "ю": ("yu", "ju"), "я": ("ya", "ja"),
}

_UKR_MAP: dict[str, tuple[str, ...]] = {
    "а": ("a",), "б": ("b",), "в": ("v", "w"), "г": ("h", "g"), "ґ": ("g",),
    "д": ("d",), "е": ("e",), "є": ("ye", "ie"), "ж": ("zh",), "з": ("z",),
    "и": ("y", "i"), "і": ("i",), "ї": ("yi", "i"), "й": ("y", "j", "i"),
    "к": ("k",), "л": ("l",), "м": ("m",), "н": ("n",), "о": ("o",), "п": ("p",),
    "р": ("r",), "с": ("s",), "т": ("t",), "у": ("u",), "ф": ("f",),
    "х": ("kh", "h"), "ц": ("ts", "c"), "ч": ("ch",), "ш": ("sh",),
    "щ": ("shch", "sch"), "ь": ("", "'"), "ю": ("yu", "iu"), "я": ("ya", "ia"),
    "'": ("", "'"),
}

_BUL_MAP: dict[str, tuple[str, ...]] = {
    "а": ("a",), "б": ("b",), "в": ("v",), "г": ("g",), "д": ("d",),
    "е": ("e",), "ж": ("zh", "j"), "з": ("z",), "и": ("i",), "й": ("y", "j", "i"),
    "к": ("k",), "л": ("l",), "м": ("m",), "н": ("n",), "о": ("o",), "п": ("p",),
    "р": ("r",), "с": ("s",), "т": ("t",), "у": ("u",), "ф": ("f",),
    "х": ("h", "kh"), "ц": ("ts", "c"), "ч": ("ch", "4"), "ш": ("sh", "6"),
    "щ": ("sht", "6t"), "ъ": ("a", "u"), "ь": ("y", ""), "ю": ("yu", "iu"), "я": ("ya", "q"),
}


def _romanize_table(text: str, table: dict[str, tuple[str, ...]], rng: random.Random) -> str:
    # Choose consistent per-sentence scheme (picks 1st choice 65%, random choice 35%)
    chosen: dict[str, str] = {}
    for k, opts in table.items():
        if len(opts) == 1 or rng.random() < 0.65:
            chosen[k] = opts[0]
        else:
            chosen[k] = rng.choice(opts)
    out: list[str] = []
    for ch in text:
        low = ch.lower()
        if low in chosen:
            rep = chosen[low]
            out.append(rep.capitalize() if (ch.isupper() and rep and rng.random() < 0.4) else rep)
        elif ch.isascii() and (ch.isalnum() or ch.isspace() or ch in "?!.,'-"):
            out.append(ch)
    return _WS_RE.sub(" ", "".join(out)).strip()


def romanize_rus(text: str, rng: random.Random) -> str:
    return _romanize_table(text, _RUS_MAP, rng)


def romanize_ukr(text: str, rng: random.Random) -> str:
    return _romanize_table(text, _UKR_MAP, rng)


def romanize_bul(text: str, rng: random.Random) -> str:
    return _romanize_table(text, _BUL_MAP, rng)


# ---------------------------------------------------------------------------
# 5. Arabic Arabizi (ara_Latn) & Persian Finglish (fas_Latn) & Urdu (urd_Latn)
# ---------------------------------------------------------------------------

_ARA_NUM_MAP: dict[str, tuple[str, ...]] = {
    "ا": ("a", "e"), "أ": ("a", "2a", "e"), "إ": ("i", "2i", "e"), "آ": ("aa", "a"),
    "ب": ("b",), "ت": ("t",), "ث": ("th", "t", "s"), "ج": ("j", "g"),
    "ح": ("7", "7", "h"), "خ": ("5", "kh", "7'"), "د": ("d",), "ذ": ("dh", "z", "d"),
    "ر": ("r",), "ز": ("z",), "س": ("s",), "ش": ("sh", "ch"),
    "ص": ("s", "9"), "ض": ("d", "9'"), "ط": ("t", "6"), "ظ": ("z", "6'"),
    "ع": ("3", "3", "a"), "غ": ("gh", "3'"), "ف": ("f",), "ق": ("9", "q", "2", "g"),
    "ك": ("k",), "ل": ("l",), "م": ("m",), "ن": ("n",), "ه": ("h", "a"),
    "ة": ("a", "e", "t"), "و": ("w", "o", "oo", "u"), "ي": ("y", "i", "ee"),
    "ى": ("a", "e"), "ئ": ("2", "e"), "ؤ": ("2", "o"), "ء": ("2", ""),
}

_ARA_ALPHA_MAP: dict[str, tuple[str, ...]] = {
    **{k: v for k, v in _ARA_NUM_MAP.items()},
    "ح": ("h",), "خ": ("kh",), "ص": ("s",), "ض": ("d",), "ط": ("t",),
    "ظ": ("z", "dh"), "ع": ("a", "'a", "e"), "غ": ("gh",), "ق": ("q", "k", "g"),
    "أ": ("a", "e"), "إ": ("i", "e"), "ئ": ("i", "e"), "ؤ": ("o",), "ء": ("'", ""),
}

_FAS_MAP: dict[str, tuple[str, ...]] = {
    "ا": ("a", "o"), "آ": ("a", "aa"), "ب": ("b",), "پ": ("p",), "ت": ("t",),
    "ث": ("s",), "ج": ("j",), "چ": ("ch",), "ح": ("h",), "خ": ("kh",),
    "د": ("d",), "ذ": ("z",), "ر": ("r",), "ز": ("z",), "ژ": ("zh", "j"),
    "س": ("s",), "ش": ("sh",), "ص": ("s",), "ض": ("z",), "ط": ("t",),
    "ظ": ("z",), "ع": ("a", "e", "'"), "غ": ("gh", "q"), "ف": ("f",),
    "ق": ("gh", "q"), "ک": ("k",), "ك": ("k",), "گ": ("g",), "ل": ("l",),
    "م": ("m",), "ن": ("n",), "و": ("v", "o", "oo", "u"), "ه": ("h", "e"),
    "ی": ("y", "i", "ee"), "ي": ("y", "i", "ee"), "ئ": ("i", "y"), "ة": ("h", "e"),
}

_URD_MAP: dict[str, tuple[str, ...]] = {
    "ا": ("a",), "آ": ("aa", "a"), "ب": ("b",), "پ": ("p",), "ت": ("t",),
    "ٹ": ("t",), "ث": ("s",), "ج": ("j",), "چ": ("ch",), "ح": ("h",),
    "خ": ("kh",), "د": ("d",), "ڈ": ("d",), "ذ": ("z",), "ر": ("r",),
    "ڑ": ("r", "rh"), "ز": ("z",), "ژ": ("zh",), "س": ("s",), "ش": ("sh",),
    "ص": ("s",), "ض": ("z",), "ط": ("t",), "ظ": ("z",), "ع": ("a", "e"),
    "غ": ("gh",), "ف": ("f",), "ق": ("q", "k"), "ک": ("k",), "ك": ("k",),
    "گ": ("g",), "ل": ("l",), "م": ("m",), "ن": ("n",), "ں": ("n",),
    "و": ("o", "w", "oo", "u"), "ہ": ("h", "a"), "ھ": ("h",),
    "ئ": ("i", "y"), "ی": ("i", "y", "ee"), "ي": ("i", "y"), "ے": ("e", "ay"),
}

_VOWELS = frozenset("aeiou")


def _romanize_abjad(
    text: str,
    table: dict[str, tuple[str, ...]],
    rng: random.Random,
    *,
    short_vowels: tuple[str, ...] = ("a", "e", "i", "o"),
    al_prefix: bool = False,
    persian_glide: bool = False,
) -> str:
    chosen = {k: (opts[0] if len(opts) == 1 or rng.random() < 0.65 else rng.choice(opts)) for k, opts in table.items()}
    al_form = rng.choice(("el ", "al ", "el", "al", "l")) if al_prefix else ""

    words_out: list[str] = []
    for raw_tok in text.split():
        # Strip Arabic diacritics
        tok = "".join(ch for ch in raw_tok if not (0x064B <= ord(ch) <= 0x065F or ord(ch) == 0x0670))
        if not tok:
            continue
        prefix = ""
        if al_prefix and tok.startswith("ال") and len(tok) > 3:
            prefix = al_form
            tok = tok[2:]

        pieces: list[str] = []
        cons_run = 0
        tlen = len(tok)
        for idx, ch in enumerate(tok):
            if ch in chosen:
                if persian_glide and ch == "و":
                    rep = "v" if idx == 0 else rng.choice(("oo", "u", "o"))
                elif persian_glide and ch in ("ی", "ي"):
                    rep = "y" if idx == 0 else ("i" if idx == tlen - 1 else rng.choice(("i", "ee", "y")))
                elif ch == "و" and idx > 0:
                    rep = rng.choice(("o", "oo", "u", "w"))
                elif ch in ("ي", "ی") and idx > 0:
                    rep = rng.choice(("i", "ee", "y"))
                else:
                    rep = chosen[ch]
                # Insert stochastic short vowel between bare consonant clusters
                if rep and rep[0] not in _VOWELS and cons_run >= 1 and rng.random() < 0.52:
                    pieces.append(rng.choice(short_vowels))
                    cons_run = 0
                pieces.append(rep)
                if any(v in rep for v in _VOWELS):
                    cons_run = 0
                else:
                    cons_run += 1
            elif ch.isascii() and (ch.isalnum() or ch in "?!.,'-"):
                pieces.append(ch.lower())
        w = prefix + "".join(pieces)
        if w:
            words_out.append(w)
    return _WS_RE.sub(" ", " ".join(words_out)).strip()


_MKD_MAP: dict[str, tuple[str, ...]] = {
    "а": ("a",), "б": ("b",), "в": ("v",), "г": ("g",), "д": ("d",),
    "ѓ": ("gj", "g"), "е": ("e",), "ж": ("zh", "z"), "з": ("z",), "ѕ": ("dz",),
    "и": ("i",), "ј": ("j",), "к": ("k",), "л": ("l",), "љ": ("lj",),
    "м": ("m",), "н": ("n",), "њ": ("nj",), "о": ("o",), "п": ("p",),
    "р": ("r",), "с": ("s",), "т": ("t",), "ќ": ("kj", "k"), "у": ("u",),
    "ф": ("f",), "х": ("h", "kh"), "ц": ("c", "ts"), "ч": ("ch", "c"),
    "џ": ("dzh", "dz"), "ш": ("sh", "s"),
}


def romanize_mkd(text: str, rng: random.Random) -> str:
    return _romanize_table(text, _MKD_MAP, rng)


_ARA_DARIJA_MAP: dict[str, tuple[str, ...]] = {
    **{k: v for k, v in _ARA_NUM_MAP.items()},
    "ش": ("ch", "sh"), "و": ("ou", "w", "o"), "ق": ("9", "q", "k"),
    "ح": ("7",), "ع": ("3",), "خ": ("5", "kh"), "غ": ("gh",),
    "ه": ("h", "8"), "أ": ("a", "2a"), "ج": ("j", "g"),
}


def romanize_ara(text: str, rng: random.Random) -> str:
    r = rng.random()
    if r < 0.45:
        return _romanize_abjad(text, _ARA_NUM_MAP, rng, short_vowels=("a", "i", "e", "o", "u"), al_prefix=True)
    if r < 0.75:
        # Darija / Maghrebi French-influenced Arabizi (more consonant clusters, ch/ou/9/7/3)
        return _romanize_abjad(text, _ARA_DARIJA_MAP, rng, short_vowels=("a", "i", "e", "o"), al_prefix=True)
    return _romanize_abjad(text, _ARA_ALPHA_MAP, rng, short_vowels=("a", "i", "e", "o", "u"), al_prefix=True)


def romanize_fas(text: str, rng: random.Random) -> str:
    return _romanize_abjad(text, _FAS_MAP, rng, short_vowels=("a", "e", "o"), al_prefix=False, persian_glide=True)


def romanize_urd(text: str, rng: random.Random) -> str:
    return _romanize_abjad(text, _URD_MAP, rng, short_vowels=("a", "i", "u", "e"), al_prefix=False)


# ---------------------------------------------------------------------------
# 6. Greeklish (ell_Latn)
# ---------------------------------------------------------------------------

_ELL_DIGRAPHS: tuple[tuple[str, tuple[str, ...]], ...] = (
    ("ου", ("ou", "u")),
    ("αι", ("ai", "e")),
    ("ει", ("ei", "i")),
    ("οι", ("oi", "i")),
    ("μπ", ("b", "mp")),
    ("ντ", ("d", "nt")),
    ("γκ", ("g", "gk")),
    ("γγ", ("g", "ng")),
    ("αυ", ("av", "af", "au")),
    ("ευ", ("ev", "ef", "eu")),
)
_ELL_SINGLE: dict[str, tuple[str, ...]] = {
    "α": ("a",), "β": ("v", "b"), "γ": ("g", "y"), "δ": ("d", "dh"),
    "ε": ("e",), "ζ": ("z",), "η": ("i", "h"), "θ": ("th", "8"),
    "ι": ("i",), "κ": ("k",), "λ": ("l",), "μ": ("m",), "ν": ("n",),
    "ξ": ("ks", "x"), "ο": ("o",), "π": ("p",), "ρ": ("r",),
    "σ": ("s",), "ς": ("s",), "τ": ("t",), "υ": ("i", "u", "y"),
    "φ": ("f", "ph"), "χ": ("ch", "x", "h"), "ψ": ("ps",), "ω": ("o", "w"),
}


def romanize_ell(text: str, rng: random.Random) -> str:
    # Strip Greek tonos/dialytika accents first
    nfd = unicodedata.normalize("NFD", text.lower())
    s = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")
    d_map = {k: (opts[0] if rng.random() < 0.6 else rng.choice(opts)) for k, opts in _ELL_DIGRAPHS}
    s_map = {k: (opts[0] if len(opts) == 1 or rng.random() < 0.65 else rng.choice(opts)) for k, opts in _ELL_SINGLE.items()}

    out: list[str] = []
    i = 0
    n = len(s)
    while i < n:
        if i + 1 < n and s[i : i + 2] in d_map:
            out.append(d_map[s[i : i + 2]])
            i += 2
        elif s[i] in s_map:
            out.append(s_map[s[i]])
            i += 1
        elif s[i].isascii() and (s[i].isalnum() or s[i].isspace() or s[i] in "?!.,'-"):
            out.append(s[i])
            i += 1
        else:
            i += 1
    return _WS_RE.sub(" ", "".join(out)).strip()


# ---------------------------------------------------------------------------
# 7. Roman Thai (tha_Latn)
# ---------------------------------------------------------------------------

_THA_LEAD_VOWELS: dict[str, tuple[str, ...]] = {
    "เ": ("e", "ae"), "แ": ("ae", "e"), "โ": ("o",), "ไ": ("ai", "ay"), "ใ": ("ai", "ay"),
}
_THA_CONS: dict[str, tuple[str, ...]] = {
    "ก": ("k", "g"), "ข": ("kh", "k"), "ฃ": ("kh",), "ค": ("kh", "k"), "ฅ": ("kh",), "ฆ": ("kh", "k"),
    "ง": ("ng",), "จ": ("ch", "j"), "ฉ": ("ch",), "ช": ("ch",), "ซ": ("s",), "ฌ": ("ch",),
    "ญ": ("y", "n"), "ฎ": ("d",), "ฏ": ("t",), "ฐ": ("th", "t"), "ฑ": ("th", "d"), "ฒ": ("th",),
    "ณ": ("n",), "ด": ("d",), "ต": ("t",), "ถ": ("th", "t"), "ท": ("th", "t"), "ธ": ("th", "t"),
    "น": ("n",), "บ": ("b", "p"), "ป": ("p",), "ผ": ("ph", "p"), "ฝ": ("f",), "พ": ("ph", "p"),
    "ฟ": ("f",), "ภ": ("ph", "p"), "ม": ("m",), "ย": ("y",), "ร": ("r",), "ล": ("l",),
    "ว": ("w",), "ศ": ("s",), "ษ": ("s",), "ส": ("s",), "ห": ("h",), "ฬ": ("l",),
    "อ": ("o", "a"), "ฮ": ("h",),
}
_THA_VOWELS: dict[str, tuple[str, ...]] = {
    "ะ": ("a",), "ั": ("a",), "า": ("a", "aa"), "ำ": ("am",), "ิ": ("i",), "ี": ("ee", "i"),
    "ึ": ("ue", "u"), "ื": ("ue", "eu"), "ุ": ("u",), "ู": ("oo", "u"), "ฤ": ("ri", "rue"),
    "ๅ": ("a",), "ๆ": ("",), "็": ("",), "์": ("",),
}


def romanize_tha(text: str, rng: random.Random) -> str:
    c_map = {k: (v[0] if len(v) == 1 or rng.random() < 0.72 else rng.choice(v)) for k, v in _THA_CONS.items()}
    v_map = {k: (v[0] if len(v) == 1 or rng.random() < 0.65 else rng.choice(v)) for k, v in _THA_VOWELS.items()}
    l_map = {k: (v[0] if len(v) == 1 or rng.random() < 0.65 else rng.choice(v)) for k, v in _THA_LEAD_VOWELS.items()}

    out: list[str] = []
    i = 0
    n = len(text)
    syl_count = 0
    while i < n:
        ch = text[i]
        cp = ord(ch)
        if 0x0E48 <= cp <= 0x0E4E:
            i += 1
            continue
        if ch in l_map and i + 1 < n and text[i + 1] in c_map:
            if syl_count > 0 and rng.random() < 0.65:
                out.append(" ")
            out.append(c_map[text[i + 1]] + l_map[ch])
            syl_count += 1
            i += 2
            continue
        if ch in c_map:
            out.append(c_map[ch])
            next_ch = text[i + 1] if i + 1 < n else ""
            # Only add implicit vowel if next char is consonant and NOT followed by explicit vowel sign
            next2_ch = text[i + 2] if i + 2 < n else ""
            if next_ch in c_map and next2_ch not in v_map and ch not in ("ง", "น", "ม", "ย", "ว") and rng.random() < 0.55:
                out.append("a")
            syl_count += 1
        elif ch in v_map:
            out.append(v_map[ch])
            if syl_count >= 2 and i + 1 < n and text[i + 1] in c_map and rng.random() < 0.35:
                out.append(" ")
        elif ch.isspace():
            out.append(" ")
        elif ch.isascii() and (ch.isalnum() or ch in "?!.,'-"):
            out.append(ch.lower())
        i += 1
    return _WS_RE.sub(" ", "".join(out)).strip()


# ---------------------------------------------------------------------------
# 8. Indic Informal Romanization (hin_Latn, ben_Latn, tam_Latn, tel_Latn)
# ---------------------------------------------------------------------------

_TAM_VOWELS = {
    "அ": "a", "ஆ": "aa", "இ": "i", "ஈ": "ee", "உ": "u", "ஊ": "oo",
    "எ": "e", "ஏ": "e", "ஐ": "ai", "ஒ": "o", "ஓ": "o", "ஔ": "au",
}
_TAM_MATRAS = {
    "ா": ("a", "aa"), "ி": ("i",), "ீ": ("ee", "i"), "ு": ("u",), "ூ": ("oo", "u"),
    "ெ": ("e",), "ே": ("e", "ae"), "ை": ("ai", "ei"), "ொ": ("o",), "ோ": ("o", "oo"),
    "ௌ": ("au", "ow"),
}
_TAM_CONS = {
    "க": ("k", "g"), "ங": ("ng",), "ச": ("ch", "s"), "ஞ": ("nj", "ny"),
    "ட": ("t", "d"), "ண": ("n",), "த": ("th", "t", "d"), "ந": ("n",),
    "ன": ("n",), "ப": ("p", "b"), "ம": ("m",), "ய": ("y",), "ர": ("r",),
    "ற": ("r", "tr"), "ல": ("l",), "ள": ("l",), "ழ": ("zh", "l"),
    "வ": ("v", "w"), "ஜ": ("j",), "ஷ": ("sh",), "ஸ": ("s",), "ஹ": ("h",),
}


def romanize_tam(text: str, rng: random.Random) -> str:
    """Clean direct Tamil abugida -> informal Roman Tamil transliterator."""
    use_voiced = rng.random() < 0.65
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _TAM_VOWELS:
            v = _TAM_VOWELS[ch]
            out.append(v[0] if (len(v) == 2 and rng.random() < 0.5) else v)
            i += 1
        elif ch in _TAM_CONS:
            opts = _TAM_CONS[ch]
            prev_is_vowel = bool(out) and out[-1][-1:] in "aeiou"
            next_ch = text[i + 1] if i + 1 < n else ""
            # Intervocalic voicing (single consonant between vowels, not geminated)
            if use_voiced and prev_is_vowel and next_ch != "்" and len(opts) > 1 and ch in ("க", "ட", "த", "ப"):
                rep = opts[-1]
            else:
                rep = opts[0]
            if next_ch == "்":
                # Virama (pulli) suppresses inherent 'a'
                out.append(opts[0])
                i += 2
            elif next_ch in _TAM_MATRAS:
                m_opts = _TAM_MATRAS[next_ch]
                m = m_opts[0] if len(m_opts) == 1 or rng.random() < 0.65 else rng.choice(m_opts)
                out.append(rep + m)
                i += 2
            else:
                out.append(rep + "a")
                i += 1
        elif ch.isspace():
            out.append(" ")
            i += 1
        elif ch.isascii() and (ch.isalnum() or ch in "?!.,'-"):
            out.append(ch.lower())
            i += 1
        else:
            i += 1
    return _WS_RE.sub(" ", "".join(out)).strip()


_SIN_VOWELS = {
    "අ": "a", "ආ": "aa", "ඇ": "ae", "ඈ": "ae", "ඉ": "i", "ඊ": "ee",
    "උ": "u", "ඌ": "oo", "එ": "e", "ඒ": "e", "ඓ": "ai", "ඔ": "o", "ඕ": "o", "ඖ": "au",
}
_SIN_MATRAS = {
    "ා": ("a", "aa"), "ැ": ("ae", "a"), "ෑ": ("ae", "aa"), "ි": ("i",),
    "ී": ("ee", "i"), "ු": ("u",), "ූ": ("oo", "u"), "ෙ": ("e",),
    "ේ": ("e",), "ෛ": ("ai",), "ො": ("o",), "ෝ": ("o", "oo"),
    "ෞ": ("au", "ow"), "ං": ("ng", "n"), "ඃ": ("h",),
}
_SIN_CONS = {
    "ක": "k", "ඛ": "kh", "ග": "g", "ඝ": "gh", "ඞ": "ng", "ඟ": "ng",
    "ච": "ch", "ඡ": "chh", "ජ": "j", "ඣ": "jh", "ඤ": "ny",
    "ට": "t", "ඨ": "th", "ඩ": "d", "ඪ": "dh", "ණ": "n", "ඬ": "nd",
    "ත": "th", "ථ": "th", "ද": "d", "ධ": "dh", "න": "n", "ඳ": "nd",
    "ප": "p", "ඵ": "ph", "බ": "b", "භ": "bh", "ම": "m", "ඹ": "mb",
    "ය": "y", "ර": "r", "ල": "l", "ව": "w", "ශ": "sh", "ෂ": "sh",
    "ස": "s", "හ": "h", "ළ": "l", "ෆ": "f",
}


def romanize_sin(text: str, rng: random.Random) -> str:
    """Direct Sinhala abugida -> informal Singlish transliterator."""
    use_v = rng.random() < 0.35
    out: list[str] = []
    i = 0
    n = len(text)
    while i < n:
        ch = text[i]
        if ch in _SIN_VOWELS:
            v = _SIN_VOWELS[ch]
            out.append(v[0] if (len(v) == 2 and rng.random() < 0.5) else v)
            i += 1
        elif ch in _SIN_CONS:
            c = _SIN_CONS[ch]
            if c == "w" and use_v:
                c = "v"
            nxt = text[i + 1] if i + 1 < n else ""
            if nxt == "්":  # Al-lakuna (virama)
                out.append(c)
                i += 2
            elif nxt in _SIN_MATRAS:
                m_opts = _SIN_MATRAS[nxt]
                m = m_opts[0] if len(m_opts) == 1 or rng.random() < 0.65 else rng.choice(m_opts)
                out.append(c + m)
                i += 2
            else:
                out.append(c + "a")
                i += 1
        elif ch in ("ං", "ඃ"):
            out.append("n" if ch == "ං" else "h")
            i += 1
        elif ch.isspace():
            out.append(" ")
            i += 1
        elif ch.isascii() and (ch.isalnum() or ch in "?!.,'-"):
            out.append(ch.lower())
            i += 1
        else:
            i += 1
    return _WS_RE.sub(" ", "".join(out)).strip()


_INDIC_SCHEMES = {
    "hin_Latn": sanscript.DEVANAGARI,
    "mar_Latn": sanscript.DEVANAGARI,
    "nep_Latn": sanscript.DEVANAGARI,
    "ben_Latn": sanscript.BENGALI,
    "asm_Latn": sanscript.BENGALI,
    "tel_Latn": sanscript.TELUGU,
    "guj_Latn": sanscript.GUJARATI,
    "kan_Latn": sanscript.KANNADA,
    "mal_Latn": sanscript.MALAYALAM,
    "pan_Latn": sanscript.GURMUKHI,
    "ori_Latn": sanscript.ORIYA,
}

_SCHWA_DROP_INDIC = frozenset(
    {"hin_Latn", "ben_Latn", "mar_Latn", "nep_Latn", "guj_Latn", "pan_Latn", "ori_Latn", "asm_Latn"}
)

_MAL_CHILLU_TRANS = str.maketrans({"ൺ": "ണ്", "ൻ": "ന്", "ർ": "ര്", "ൽ": "ല്", "ൾ": "ള്", "ൿ": "ക്"})
_ASM_TRANS = str.maketrans({"ৰ": "র", "ৱ": "ব"})


def _romanize_indic(text: str, target_label: str, rng: random.Random) -> str:
    src_scheme = _INDIC_SCHEMES[target_label]
    clean_in = text
    if target_label == "mal_Latn":
        clean_in = clean_in.translate(_MAL_CHILLU_TRANS)
    elif target_label == "asm_Latn":
        clean_in = clean_in.translate(_ASM_TRANS)
    raw = sanscript.transliterate(clean_in, src_scheme, sanscript.IAST)

    # Convert IAST diacritics to realistic informal keyboard Latin with natural variation
    s = raw.lower()
    s = s.replace("ā", "aa" if rng.random() < 0.35 else "a")
    s = s.replace("ī", "ee" if rng.random() < 0.55 else "i")
    s = s.replace("ū", "oo" if rng.random() < 0.55 else "u")
    s = s.replace("ē", "e").replace("ō", "o")
    s = s.replace("ṛ", "ri").replace("ṝ", "ri")
    s = s.replace("ś", "sh" if rng.random() < 0.85 else "s")
    s = s.replace("ṣ", "sh" if rng.random() < 0.85 else "s")
    s = s.replace("ṅ", "ng" if target_label in ("mal_Latn", "kan_Latn") else "n")
    s = s.replace("ñ", "ny" if target_label in ("mal_Latn", "tel_Latn", "kan_Latn") else "n")
    s = s.replace("ḻ", "zh" if rng.random() < 0.65 else "l")
    s = s.replace("ṃ", "n" if rng.random() < 0.70 else "m")
    s = s.replace("ṁ", "n" if rng.random() < 0.70 else "m")
    s = s.replace("ḥ", "h")
    nfd = unicodedata.normalize("NFD", s)
    s = "".join(ch for ch in nfd if unicodedata.category(ch) != "Mn")

    # Informal consonant chat variants
    s = s.replace("c", "ch")
    s = s.replace("chh", "chh" if rng.random() < 0.5 else "ch")
    if rng.random() < 0.35:
        s = s.replace("v", "w")
    if rng.random() < 0.30:
        s = s.replace("ph", "f")
    if target_label in ("ben_Latn", "ori_Latn", "asm_Latn") and rng.random() < 0.50:
        s = re.sub(r"(?<=[bcdfghjklmnpqrstvwxyz])a(?=[bcdfghjklmnpqrstvwxyz])", "o", s)

    # Word-final schwa deletion for Indo-Aryan languages
    if target_label in _SCHWA_DROP_INDIC:
        words = []
        for w in s.split():
            if len(w) >= 4 and w.endswith("a") and not w.endswith(("aa", "ia", "ea", "oa", "ua", "ya")) and rng.random() < 0.80:
                w = w[:-1]
            words.append(w)
        s = " ".join(words)

    s = _LATIN_CLEAN_RE.sub(" ", s)
    return _WS_RE.sub(" ", s).strip()


# ---------------------------------------------------------------------------
# Unified Dispatch (25 Romanized Targets)
# ---------------------------------------------------------------------------

ROMANIZE_SOURCE_MAP: dict[str, str] = {
    "zho_Latn": "zho_Hans",
    "jpn_Latn": "jpn_Jpan",
    "kor_Latn": "kor_Hang",
    "tha_Latn": "tha_Thai",
    "hin_Latn": "hin_Deva",
    "urd_Latn": "urd_Arab",
    "ben_Latn": "ben_Beng",
    "tam_Latn": "tam_Taml",
    "tel_Latn": "tel_Telu",
    "mar_Latn": "mar_Deva",
    "guj_Latn": "guj_Gujr",
    "kan_Latn": "kan_Knda",
    "mal_Latn": "mal_Mlym",
    "pan_Latn": "pan_Guru",
    "nep_Latn": "nep_Deva",
    "ori_Latn": "ori_Orya",
    "asm_Latn": "asm_Beng",
    "sin_Latn": "sin_Sinh",
    "ara_Latn": "ara_Arab",
    "fas_Latn": "fas_Arab",
    "ell_Latn": "ell_Grek",
    "rus_Latn": "rus_Cyrl",
    "ukr_Latn": "ukr_Cyrl",
    "bul_Latn": "bul_Cyrl",
    "mkd_Latn": "mkd_Cyrl",
}


def romanize_sample(text: str, target_label: str, rng: random.Random) -> str:
    """Stochastically convert native-script text into target_label informal romanization."""
    if target_label == "zho_Latn":
        return romanize_zho(text, rng)
    if target_label == "jpn_Latn":
        return romanize_jpn(text, rng)
    if target_label == "kor_Latn":
        return romanize_kor(text, rng)
    if target_label == "rus_Latn":
        return romanize_rus(text, rng)
    if target_label == "ukr_Latn":
        return romanize_ukr(text, rng)
    if target_label == "bul_Latn":
        return romanize_bul(text, rng)
    if target_label == "mkd_Latn":
        return romanize_mkd(text, rng)
    if target_label == "ara_Latn":
        return romanize_ara(text, rng)
    if target_label == "fas_Latn":
        return romanize_fas(text, rng)
    if target_label == "urd_Latn":
        return romanize_urd(text, rng)
    if target_label == "ell_Latn":
        return romanize_ell(text, rng)
    if target_label == "tha_Latn":
        return romanize_tha(text, rng)
    if target_label == "tam_Latn":
        return romanize_tam(text, rng)
    if target_label == "sin_Latn":
        return romanize_sin(text, rng)
    if target_label in _INDIC_SCHEMES:
        return _romanize_indic(text, target_label, rng)
    raise ValueError(f"Unsupported romanization target: {target_label}")
