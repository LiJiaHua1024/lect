"""Unified label taxonomy (ISO 639-3 + ISO 15924 Script) and canonical mappings."""

from __future__ import annotations

# ISO 639-1 (and legacy tags like zh-cn / zh-tw / sh) -> ISO 639-3 + default native script
ISO1_TO_LABEL: dict[str, str] = {
    "af": "afr_Latn",
    "am": "amh_Ethi",
    "ar": "ara_Arab",
    "as": "asm_Beng",
    "az": "aze_Latn",
    "be": "bel_Cyrl",
    "bg": "bul_Cyrl",
    "bn": "ben_Beng",
    "bo": "bod_Tibt",
    "br": "bre_Latn",
    "bs": "bos_Latn",
    "ca": "cat_Latn",
    "cs": "ces_Latn",
    "cy": "cym_Latn",
    "da": "dan_Latn",
    "de": "deu_Latn",
    "dv": "div_Thaa",
    "dz": "dzo_Tibt",
    "el": "ell_Grek",
    "en": "eng_Latn",
    "eo": "epo_Latn",
    "es": "spa_Latn",
    "et": "est_Latn",
    "eu": "eus_Latn",
    "fa": "fas_Arab",
    "fi": "fin_Latn",
    "fo": "fao_Latn",
    "fr": "fra_Latn",
    "fy": "fry_Latn",
    "ga": "gle_Latn",
    "gd": "gla_Latn",
    "gl": "glg_Latn",
    "gn": "grn_Latn",
    "gu": "guj_Gujr",
    "ha": "hau_Latn",
    "he": "heb_Hebr",
    "hi": "hin_Deva",
    "hr": "hrv_Latn",
    "ht": "hat_Latn",
    "hu": "hun_Latn",
    "hy": "hye_Armn",
    "ia": "ina_Latn",
    "id": "ind_Latn",
    "ie": "ile_Latn",
    "ig": "ibo_Latn",
    "is": "isl_Latn",
    "it": "ita_Latn",
    "iw": "heb_Hebr",
    "ja": "jpn_Jpan",
    "jv": "jav_Latn",
    "ka": "kat_Geor",
    "kk": "kaz_Cyrl",
    "km": "khm_Khmr",
    "kn": "kan_Knda",
    "ko": "kor_Hang",
    "ku": "kur_Arab",
    "ky": "kir_Cyrl",
    "la": "lat_Latn",
    "lb": "ltz_Latn",
    "lg": "lug_Latn",
    "ln": "lin_Latn",
    "lo": "lao_Laoo",
    "lt": "lit_Latn",
    "lv": "lav_Latn",
    "mg": "mlg_Latn",
    "mi": "mri_Latn",
    "mk": "mkd_Cyrl",
    "ml": "mal_Mlym",
    "mn": "mon_Cyrl",
    "mr": "mar_Deva",
    "ms": "msa_Latn",
    "mt": "mlt_Latn",
    "my": "mya_Mymr",
    "nb": "nob_Latn",
    "ne": "nep_Deva",
    "nl": "nld_Latn",
    "nn": "nno_Latn",
    "no": "nor_Latn",
    "ny": "nya_Latn",
    "oc": "oci_Latn",
    "or": "ori_Orya",
    "pa": "pan_Guru",
    "pl": "pol_Latn",
    "ps": "pus_Arab",
    "pt": "por_Latn",
    "qu": "que_Latn",
    "rm": "roh_Latn",
    "ro": "ron_Latn",
    "ru": "rus_Cyrl",
    "rw": "kin_Latn",
    "sa": "san_Deva",
    "sd": "snd_Arab",
    "sh": "hbs_Latn",
    "si": "sin_Sinh",
    "sk": "slk_Latn",
    "sl": "slv_Latn",
    "sn": "sna_Latn",
    "so": "som_Latn",
    "sq": "sqi_Latn",
    "sr": "srp_Cyrl",
    "st": "sot_Latn",
    "su": "sun_Latn",
    "sv": "swe_Latn",
    "sw": "swa_Latn",
    "ta": "tam_Taml",
    "te": "tel_Telu",
    "tg": "tgk_Cyrl",
    "th": "tha_Thai",
    "ti": "tir_Ethi",
    "tk": "tuk_Latn",
    "tl": "tgl_Latn",
    "tn": "tsn_Latn",
    "tr": "tur_Latn",
    "ts": "tso_Latn",
    "tt": "tat_Cyrl",
    "ug": "uig_Arab",
    "uk": "ukr_Cyrl",
    "ur": "urd_Arab",
    "uz": "uzb_Latn",
    "vi": "vie_Latn",
    "wa": "wln_Latn",
    "xh": "xho_Latn",
    "yi": "yid_Hebr",
    "yo": "yor_Latn",
    "zh": "zho_Hans",
    "zh-cn": "zho_Hans",
    "zh-hans": "zho_Hans",
    "zh-tw": "zho_Hant",
    "zh-hk": "zho_Hant",
    "zh-hant": "zho_Hant",
    "zu": "zul_Latn",
    "und": "und_Zyyy",
    "zxx": "zxx_Zxxx",
}

# ISO 639-3 bare code -> default native script (for datasets/models without script tags)
ISO3_DEFAULT_SCRIPT: dict[str, str] = {
    v.split("_")[0]: v.split("_")[1]
    for v in ISO1_TO_LABEL.values()
    if "_" in v
}
ISO3_DEFAULT_SCRIPT["zho"] = "Hans"
ISO3_DEFAULT_SCRIPT.update(
    {
        "ace": "Latn",
        "acf": "Latn",
        "aeb": "Arab",
        "als": "Latn",
        "apc": "Arab",
        "apd": "Arab",
        "arb": "Arab",
        "arg": "Latn",
        "ars": "Arab",
        "ary": "Arab",
        "arz": "Arab",
        "ast": "Latn",
        "awa": "Deva",
        "azb": "Arab",
        "azj": "Latn",
        "bak": "Cyrl",
        "bam": "Latn",
        "ban": "Latn",
        "bcl": "Latn",
        "bho": "Deva",
        "bik": "Latn",
        "bjn": "Latn",
        "brx": "Deva",
        "bug": "Latn",
        "ceb": "Latn",
        "ckb": "Arab",
        "cmn": "Hans",
        "crh": "Latn",
        "diq": "Latn",
        "doi": "Deva",
        "ekk": "Latn",
        "ext": "Latn",
        "fil": "Latn",
        "fro": "Latn",
        "fur": "Latn",
        "fuv": "Latn",
        "gaz": "Latn",
        "gcf": "Latn",
        "gcr": "Latn",
        "gom": "Deva",
        "grc": "Grek",
        "gug": "Latn",
        "guw": "Latn",
        "hbo": "Hebr",
        "hne": "Deva",
        "ilo": "Latn",
        "kab": "Latn",
        "kas": "Arab",
        "khk": "Cyrl",
        "kik": "Latn",
        "kmr": "Latn",
        "kok": "Deva",
        "lij": "Latn",
        "lim": "Latn",
        "lmo": "Latn",
        "ltg": "Latn",
        "lvs": "Latn",
        "mag": "Deva",
        "mai": "Deva",
        "min": "Latn",
        "mni": "Beng",
        "nds": "Latn",
        "npi": "Deva",
        "nso": "Latn",
        "nyn": "Latn",
        "orm": "Latn",
        "ory": "Orya",
        "pag": "Latn",
        "pam": "Latn",
        "pap": "Latn",
        "pbt": "Arab",
        "pcm": "Latn",
        "pes": "Arab",
        "plt": "Latn",
        "pms": "Latn",
        "pnb": "Arab",
        "prs": "Arab",
        "quy": "Latn",
        "rcf": "Latn",
        "scn": "Latn",
        "sco": "Latn",
        "srd": "Latn",
        "swh": "Latn",
        "szl": "Latn",
        "tpi": "Latn",
        "uzn": "Latn",
        "uzs": "Arab",
        "vec": "Latn",
        "war": "Latn",
        "wol": "Latn",
        "wuu": "Hans",
        "ydd": "Hebr",
        "yue": "Hant",
        "zsm": "Latn",
        "und": "Zyyy",
        "zxx": "Zxxx",
    }
)

# Languages whose NATIVE script is non-Latin; when written in `Latn`, they MUST keep `_Latn`
# so informal romanization (e.g. zho_Latn, jpn_Latn, hin_Latn, ara_Latn) is never conflated
# with native script predictions.
NON_LATIN_NATIVE_LANGS: frozenset[str] = frozenset(
    {
        "amh",
        "ara",
        "arb",
        "arz",
        "apc",
        "ary",
        "aeb",
        "apd",
        "ars",
        "acm",
        "acq",
        "asm",
        "bel",
        "ben",
        "bho",
        "bod",
        "brx",
        "bul",
        "cmn",
        "doi",
        "dzo",
        "ell",
        "fas",
        "gom",
        "guj",
        "heb",
        "hin",
        "hye",
        "jpn",
        "kan",
        "kas",
        "kat",
        "kaz",
        "khk",
        "khm",
        "kir",
        "kok",
        "kor",
        "lao",
        "mai",
        "mal",
        "mar",
        "mkd",
        "mni",
        "mon",
        "mya",
        "nep",
        "npi",
        "ori",
        "ory",
        "pan",
        "pbt",
        "pes",
        "prs",
        "pus",
        "rus",
        "san",
        "sin",
        "snd",
        "srp",
        "tam",
        "tat",
        "tel",
        "tgk",
        "tha",
        "tir",
        "uig",
        "ukr",
        "urd",
        "wuu",
        "yid",
        "ydd",
        "yue",
        "zho",
    }
)

# Macrolanguage / variety canonicalization map for fair cross-detector evaluation on
# general tracks (T1, T2, T3, T6, T8). On T4 (romanized) and T5 (close varieties),
# evaluators can run with strict_script=True to preserve script/variety distinctions.
MACRO_LANG_MAP: dict[str, str] = {
    # Chinese varieties
    "cmn": "zho",
    # Arabic macro-language
    "arb": "ara",
    "arz": "ara",
    "apc": "ara",
    "ajp": "ara",
    "ary": "ara",
    "aeb": "ara",
    "apd": "ara",
    "ars": "ara",
    "acm": "ara",
    "acq": "ara",
    # Persian / Dari
    "pes": "fas",
    "prs": "fas",
    # Norwegian
    "nob": "nor",
    "nno": "nor",
    # Malay macro-language (Indonesian kept separate except where explicit)
    "zsm": "msa",
    # Azerbaijani (only Latin North Azerbaijani merges into Latin macro aze; azb_Arab stays script-distinct)
    "azj": "aze",
    # Albanian
    "als": "sqi",
    # Estonian / Latvian
    "ekk": "est",
    "lvs": "lav",
    # Swahili / Mongolian / Filipino / Uzbek / Nepali / Odia / Malagasy / Kurdish / Pashto / Yiddish / Oromo / Konkani
    "swh": "swa",
    "khk": "mon",
    "fil": "tgl",
    "uzn": "uzb",
    "npi": "nep",
    "ory": "ori",
    "plt": "mlg",
    "kmr": "kur",
    "ckb": "kur",
    "pbt": "pus",
    "ydd": "yid",
    "gaz": "orm",
    "gom": "kok",
    "que": "quy",
    "grn": "gug",
}

# v1 Core target label set (Plan A): superset of eldc (60) + lingua (75) + key global
# languages + 15 high-frequency informal romanizations + zxx/und (~110 classes total).
V1_CORE_NATIVE_LABELS: tuple[str, ...] = (
    # Superset of eldc + lingua (80+ native languages, splitting zho_Hans/zho_Hant)
    "afr_Latn", "amh_Ethi", "ara_Arab", "asm_Beng", "aze_Latn",
    "bel_Cyrl", "ben_Beng", "bos_Latn", "bul_Cyrl", "cat_Latn",
    "ceb_Latn", "ces_Latn", "cym_Latn", "dan_Latn", "deu_Latn",
    "ell_Grek", "eng_Latn", "epo_Latn", "est_Latn", "eus_Latn",
    "fas_Arab", "fin_Latn", "fra_Latn", "gle_Latn", "glg_Latn",
    "guj_Gujr", "hau_Latn", "heb_Hebr", "hin_Deva", "hrv_Latn",
    "hun_Latn", "hye_Armn", "ind_Latn", "isl_Latn", "ita_Latn",
    "jav_Latn", "jpn_Jpan", "kan_Knda", "kat_Geor", "kaz_Cyrl",
    "khm_Khmr", "kor_Hang", "kur_Arab", "lao_Laoo", "lat_Latn",
    "lav_Latn", "lit_Latn", "lug_Latn", "mal_Mlym", "mar_Deva",
    "mkd_Cyrl", "mlt_Latn", "mon_Cyrl", "mri_Latn", "msa_Latn",
    "mya_Mymr", "nep_Deva", "nld_Latn", "nno_Latn", "nob_Latn",
    "ori_Orya", "pan_Guru", "pol_Latn", "por_Latn", "ron_Latn",
    "rus_Cyrl", "sin_Sinh", "slk_Latn", "slv_Latn", "sna_Latn",
    "som_Latn", "sot_Latn", "spa_Latn", "sqi_Latn", "srp_Cyrl",
    "srp_Latn", "swa_Latn", "swe_Latn", "tam_Taml", "tel_Telu",
    "tgl_Latn", "tha_Thai", "tsn_Latn", "tso_Latn", "tur_Latn",
    "ukr_Cyrl", "urd_Arab", "uzb_Latn", "vie_Latn", "xho_Latn",
    "yor_Latn", "yue_Hant", "zho_Hans", "zho_Hant", "zul_Latn",
)

V1_CORE_ROMANIZED_LABELS: tuple[str, ...] = (
    # East & Southeast Asian
    "zho_Latn",  # Toneless Pinyin
    "jpn_Latn",  # Romaji
    "kor_Latn",  # Romanized Korean
    "tha_Latn",  # Roman Thai
    # South Asian (14 major languages covering >96% of South Asian internet speakers)
    "hin_Latn",  # Hinglish / Roman Hindi
    "urd_Latn",  # Roman Urdu
    "ben_Latn",  # Roman Bengali
    "tam_Latn",  # Roman Tamil
    "tel_Latn",  # Roman Telugu
    "mar_Latn",  # Roman Marathi
    "guj_Latn",  # Roman Gujarati
    "kan_Latn",  # Roman Kannada
    "mal_Latn",  # Roman Malayalam
    "pan_Latn",  # Roman Punjabi
    "nep_Latn",  # Roman Nepali
    "ori_Latn",  # Roman Odia
    "asm_Latn",  # Roman Assamese
    "sin_Latn",  # Roman Sinhala
    # Middle Eastern & European Cyrillic/Greek
    "ara_Latn",  # Arabizi
    "fas_Latn",  # Finglish
    "ell_Latn",  # Greeklish
    "rus_Latn",  # Translit Russian
    "ukr_Latn",  # Translit Ukrainian
    "bul_Latn",  # Roman Bulgarian
    "mkd_Latn",  # Roman Macedonian
)

V1_SPECIAL_LABELS: tuple[str, ...] = ("zxx_Zxxx", "und_Zyyy")

V1_CORE_LABELS: frozenset[str] = frozenset(
    V1_CORE_NATIVE_LABELS + V1_CORE_ROMANIZED_LABELS + V1_SPECIAL_LABELS
)

# 54 major languages supported in common by eldc, lingua, fastText-176, OpenLID-v3, GlotLID-v4, and py3langid
# Used for apples-to-apples denominator-matched comparison on native tracks.
SHARED_54_CANONICAL: frozenset[str] = frozenset(
    {
        "ara", "aze", "bel", "ben", "bul", "cat", "ces", "dan", "deu", "ell",
        "eng", "est", "eus", "fas", "fin", "fra", "guj", "heb", "hin", "hrv",
        "hun", "hye", "isl", "ita", "jpn", "kat", "kor", "lav", "lit", "mar",
        "msa", "nld", "nor", "pan", "pol", "por", "ron", "rus", "slk", "slv",
        "spa", "sqi", "srp", "swe", "tam", "tel", "tgl", "tha", "tur", "ukr",
        "urd", "vie", "yor", "zho",
    }
)


def normalize_raw_label(raw: str | None) -> str | None:
    """Convert raw detector/dataset label to standardized `iso639_3_Script`."""
    if not raw:
        return None
    s = raw.strip()
    s = s.removeprefix("__label__")
    if not s:
        return None
    low = s.lower().replace("-", "_")

    if low in ("und", "unknown", "none", "un", "und_zyyy") or low.startswith("und_"):
        return "und_Zyyy"
    if low in ("zxx", "zxx_zxxx", "noise", "non_linguistic", "nolang") or low.startswith("zxx_"):
        return "zxx_Zxxx"

    # Direct zh variants
    if low in ("zh_cn", "zh_hans", "cmn_hans", "zho_hans"):
        return "zho_Hans"
    if low in ("zh_tw", "zh_hk", "zh_hant", "cmn_hant", "zho_hant"):
        return "zho_Hant"
    if low in ("zh_latn", "cmn_latn", "zho_latn"):
        return "zho_Latn"
    if low in ("ja_latn", "jpn_latn"):
        return "jpn_Latn"

    # Already `xxx_Xxxx` format?
    if "_" in s:
        parts = s.split("_")
        lang = parts[0].lower()
        script = parts[1].capitalize()
        if lang in ISO1_TO_LABEL:
            lang = ISO1_TO_LABEL[lang].split("_")[0]
        if lang == "cmn":
            lang = "zho"
        if lang == "ory":
            lang = "ori"
        if lang == "npi":
            lang = "nep"
        if lang == "fil":
            lang = "tgl"
        if lang == "zsm":
            lang = "zsm"
        return f"{lang}_{script}"

    # Check ISO 639-1 map
    hyphen_low = s.lower().replace("_", "-")
    if hyphen_low in ISO1_TO_LABEL:
        return ISO1_TO_LABEL[hyphen_low]

    # Bare ISO 639-3 code
    if low in ISO3_DEFAULT_SCRIPT:
        lang = "zho" if low == "cmn" else low
        return f"{lang}_{ISO3_DEFAULT_SCRIPT[low]}"

    return f"{low}_Zyyy"


def canonicalize_general(label: str) -> str:
    """Canonical label for general native-text tracks (macro-language aligned).

    Preserves `_Latn` for non-Latin native languages (so romanization is never
    collapsed into native script), preserves historical/minority scripts (such as
    Baybayin `tgl_Tglg` or Perso-Arabic `azb_Arab` / `pnb_Arab` / `uzs_Arab`),
    and keeps `zxx_Zxxx` / `und_Zyyy` intact.
    """
    if label in ("zxx_Zxxx", "und_Zyyy"):
        return label
    if "_" in label:
        lang, script = label.split("_", 1)
    else:
        lang, script = label, ""

    # Keep rare/historical non-default scripts distinct so detectors trained on modern
    # orthography are not unfairly penalized for archaic scripts (e.g. Baybayin Tagalog).
    if (lang, script) in {("tgl", "Tglg"), ("azb", "Arab"), ("pnb", "Arab"), ("uzs", "Arab")}:
        return f"{lang}_{script}"

    mapped = MACRO_LANG_MAP.get(lang, lang)
    if script == "Latn" and (lang in NON_LATIN_NATIVE_LANGS or mapped in NON_LATIN_NATIVE_LANGS):
        return f"{mapped}_Latn"
    return mapped


def canonicalize_strict(label: str) -> str:
    """Strict label keeping script & close variety distinctions (for T4/T5).

    Still harmonizes pure code aliases (e.g. `cmn_Hans` -> `zho_Hans`, `arb_Latn` -> `ara_Latn`,
    `ory_Orya` -> `ori_Orya`, `fil_Latn` -> `tgl_Latn`) without merging genuine linguistic
    varieties or scripts.
    """
    alias = {
        "cmn_Hans": "zho_Hans",
        "cmn_Hant": "zho_Hant",
        "cmn_Latn": "zho_Latn",
        "yue_Hani": "yue_Hant",
        "arb_Arab": "ara_Arab",
        "arb_Latn": "ara_Latn",
        "arz_Latn": "ara_Latn",
        "apc_Latn": "ara_Latn",
        "ary_Latn": "ara_Latn",
        "aeb_Latn": "ara_Latn",
        "pes_Arab": "fas_Arab",
        "zsm_Latn": "msa_Latn",
        "azj_Latn": "aze_Latn",
        "ory_Orya": "ori_Orya",
        "ory_Latn": "ori_Latn",
        "npi_Deva": "nep_Deva",
        "npi_Latn": "nep_Latn",
        "fil_Latn": "tgl_Latn",
        "ekk_Latn": "est_Latn",
        "lvs_Latn": "lav_Latn",
        "swh_Latn": "swa_Latn",
        "uzn_Latn": "uzb_Latn",
        "khk_Cyrl": "mon_Cyrl",
        "als_Latn": "sqi_Latn",
        "plt_Latn": "mlg_Latn",
        "ydd_Hebr": "yid_Hebr",
    }
    return alias.get(label, label)


# Reverse helper: canonical iso3 -> iso1 (for detectors accepting ISO 639-1 subset lists)
ISO3_TO_ISO1: dict[str, str] = {}
for _k, _v in ISO1_TO_LABEL.items():
    if "-" not in _k and len(_k) == 2:
        _lang3 = _v.split("_")[0]
        ISO3_TO_ISO1.setdefault(_lang3, _k)
ISO3_TO_ISO1["zho"] = "zh"
ISO3_TO_ISO1["nor"] = "no"
ISO3_TO_ISO1["nob"] = "nb"
ISO3_TO_ISO1["nno"] = "nn"
ISO3_TO_ISO1["msa"] = "ms"
ISO3_TO_ISO1["zsm"] = "ms"
