"""Build <=4.5 MB 10-specialist-subagent ZIP packet for `lect v0.4.0` universal corpus upgrade.

Targets universal, benchmark-agnostic capability gaps diagnosed across 463,864 untouched
third-party blind samples (`lingua` 75-lang, `eld` 5-suite, `papluca`) and internal Dev:

  Task A (`task_a_lexicon_spec.json`, 6 subagents `lex_00..05`, 18,000 unique rows):
      Clean, unmistakable 1-3 word everyday vocabulary, greetings, inflected forms, and short
      colloquial micro-phrases across ALL 77 shared-script native languages (56 Latin + 21
      shared-script non-Latin). Eliminates static mid-sentence crop artifacts and directly
      targets ultra-short 1-2 word lexical accuracy without benchmark gaming.

  Task B (`task_b_gaps_spec.json`, 2 subagents `gap_00..01`, 6,000 unique rows):
      - `gap_00` (3,000): Diacritic-free & informal phone-typed close-cousin Latin
        (Ekavian ASCII `srp_Latn` vs `hrv_Latn`/`bos_Latn`, ASCII `ces_Latn`/`slk_Latn`,
        ASCII `tur_Latn`/`aze_Latn`).
      - `gap_01` (3,000): Maghrebi Darija Arabizi + Gulf/Levantine/Egyptian `ara_Latn`,
        and contrastive `urd_Latn` (Perso-Arabic lexicon) vs `hin_Latn` (Sanskrit/Tadbhava).

  Task C (`shards_audit/aud_00..01.jsonl`, 2 subagents `aud_00..01`, 6,020 rows incl. 20 canaries):
      Blind adjudication of high-conflict close-cousin native rows from `scale_v4/train.jsonl.zst`
      where `lect_v04_u4` strongly disagrees with the raw crawl label (hplt2/opus100/fineweb2).
      Raw crawl labels and 20 unambiguous canary answers are stored ONLY locally in
      `PACKET_MANIFEST_V04_PRIVATE.json`, never inside the ZIP.

Usage:
    uv run --group bench python -m train.build_gemini_packet_v04
"""

from __future__ import annotations

import argparse
import io
import json
import random
import time
import zipfile
from collections import Counter
from pathlib import Path
from typing import Any

import zstandard as zstd

from bench.decontam import DecontamIndex
from lect import Detector
from train.data_pipeline import BENCH_DECONTAM_PATH
from train.script_guard import V1_LABELS_ORDERED

TRAIN_V4_PATH = Path(__file__).resolve().parent / "data" / "scale_v4" / "train.jsonl.zst"
DEFAULT_MODEL_PATH = Path(__file__).resolve().parents[1] / "models" / "lect_v04_u4.lect"
DEFAULT_OUT_ZIP = Path(__file__).resolve().parent / "data" / "gemini_pack_v04" / "lect_v04_gemini_pack.zip"

# ---------------------------------------------------------------------------
# Task A: 6 specialist shards covering ALL 77 shared-script native languages
# ---------------------------------------------------------------------------
TASK_A_LEXICON_SPEC: dict[str, Any] = {
    "total_target": 18000,
    "composition_guide": {
        "single_word_pct": "35-45% unmistakable standalone everyday words (inflected verbs, nouns, adjectives, adverbs, greetings, days/numbers; avoid international cognates like hotel/taxi/ok)",
        "two_word_pct": "30-40% natural 2-word everyday pairs (verb+object, adj+noun, short replies/questions)",
        "three_word_pct": "20-30% natural 3-word colloquial micro-phrases",
        "casing_mix": "~65% lowercase (as typed in chat/search), ~35% sentence-case",
    },
    "shards": {
        "lex_00": {
            "role": "Germanic & Celtic (11 Latin languages): clean 1-3 word everyday vocabulary and micro-phrases",
            "target_rows": 3000,
            "min_rows": 2880,
            "space_delimited": True,
            "label_targets": {
                "eng_Latn": 320,
                "deu_Latn": 300,
                "nld_Latn": 300,
                "afr_Latn": 300,
                "swe_Latn": 260,
                "nob_Latn": 300,
                "nno_Latn": 280,
                "dan_Latn": 300,
                "isl_Latn": 220,
                "cym_Latn": 210,
                "gle_Latn": 210,
            },
            "contrastive_notes": (
                "Keep close cousins unmistakably distinct: nob (ikke/kjøpe/hva/mye) vs dan (ikke/købe/hvad/meget/uge) "
                "vs nno (ikkje/kva/mykje/eg/berre); nld (het/wij/niet/graag/ij) vs afr (die/ons/baie/lekker/ek het/nie...nie)."
            ),
        },
        "lex_01": {
            "role": "Romance, Basque, Latin, Esperanto & Maltese (11 Latin languages): clean 1-3 word everyday vocabulary and micro-phrases",
            "target_rows": 3000,
            "min_rows": 2880,
            "space_delimited": True,
            "label_targets": {
                "fra_Latn": 300,
                "spa_Latn": 300,
                "por_Latn": 300,
                "ita_Latn": 300,
                "cat_Latn": 300,
                "glg_Latn": 300,
                "ron_Latn": 280,
                "lat_Latn": 260,
                "eus_Latn": 260,
                "epo_Latn": 250,
                "mlt_Latn": 250,
            },
            "contrastive_notes": (
                "Keep close cousins unmistakably distinct: spa (mañana/también/ahora/ñ) vs por (amanhã/também/agora/obrigado/ç/ão) "
                "vs glg (mañá/tamén/agora/grazas/hoxe/non/eu/xente) vs cat (demà/també/ara/gràcies/això/amb/molt/avui)."
            ),
        },
        "lex_02": {
            "role": "Slavic Latin, Baltic, Uralic & Albanian (13 Latin languages): clean 1-3 word everyday vocabulary and micro-phrases",
            "target_rows": 3000,
            "min_rows": 2880,
            "space_delimited": True,
            "label_targets": {
                "pol_Latn": 240,
                "ces_Latn": 260,
                "slk_Latn": 260,
                "hrv_Latn": 260,
                "srp_Latn": 260,
                "bos_Latn": 260,
                "slv_Latn": 240,
                "lav_Latn": 210,
                "lit_Latn": 210,
                "est_Latn": 220,
                "fin_Latn": 220,
                "hun_Latn": 180,
                "sqi_Latn": 180,
            },
            "contrastive_notes": (
                "Keep BCMS/Slavic/Finno-Ugric clearly separated: srp_Latn Ekavian (mleko/vreme/gde/hleb/voz/hiljada), "
                "hrv_Latn Ijekavian Croatian (mlijeko/vrijeme/kruh/vlak/tisuća/tjedan/općina), bos_Latn Bosnian "
                "(kahva/lahko/mahala/komšija/sedmica/hljeb/avlija/čaršija), slv_Latn (jaz/sem/kaj/zakaj/včeraj/jutri/hiša), "
                "ces (ř/ě/ů/děkuji/teď) vs slk (ľ/ô/ä/ďakujem/teraz/veľmi), fin vs est."
            ),
        },
        "lex_03": {
            "role": "Turkic, Austronesian, Vietnamese & Maori (10 Latin languages): clean 1-3 word everyday vocabulary and micro-phrases",
            "target_rows": 3000,
            "min_rows": 2880,
            "space_delimited": True,
            "label_targets": {
                "tur_Latn": 340,
                "aze_Latn": 340,
                "uzb_Latn": 320,
                "ind_Latn": 340,
                "msa_Latn": 340,
                "tgl_Latn": 280,
                "ceb_Latn": 260,
                "jav_Latn": 280,
                "vie_Latn": 260,
                "mri_Latn": 240,
            },
            "contrastive_notes": (
                "Keep tur (ben/çok/iyi/nasılsın/şimdi) vs aze (mən/çox/yaxşı/necəsən/indi/ə/x/q) vs uzb (men/yaxshi/rahmat/bugun/oʻ/gʻ) distinct; "
                "ind (tidak/bisa/banget/mobil/kantor/uang/gratis/kemarin/sih) vs msa (tak/boleh/sangat/kereta/pejabat/duit/percuma/semalam/awak/jom) distinct; "
                "tgl vs ceb vs jav distinct."
            ),
        },
        "lex_04": {
            "role": "Sub-Saharan African Latin (11 Latin languages): clean 1-3 word everyday vocabulary and micro-phrases",
            "target_rows": 3000,
            "min_rows": 2880,
            "space_delimited": True,
            "label_targets": {
                "swa_Latn": 300,
                "hau_Latn": 280,
                "yor_Latn": 280,
                "som_Latn": 280,
                "zul_Latn": 300,
                "xho_Latn": 300,
                "sna_Latn": 260,
                "sot_Latn": 260,
                "tsn_Latn": 260,
                "tso_Latn": 240,
                "lug_Latn": 240,
            },
            "contrastive_notes": (
                "Keep Nguni & Sotho-Tswana pairs unmistakably distinct: zul (ngiyabonga/sawubona/unjani/yebo/kakhulu/manje) vs "
                "xho (enkosi/molo/unjani/ewe/kakhulu/ngoku/ndiyabulela/kr/gr); sot (ke a leboha/dumela/hantle/kajeno) vs "
                "tsn (ke a leboga/dumela/sentle/gompieno/tsamaya sentle)."
            ),
        },
        "lex_05": {
            "role": "Shared-Script Non-Latin (21 languages: 8 Cyrillic, 4 Arabic, 3 Devanagari, 2 Bengali-Assamese, 4 CJK/Jpan): clean 1-3 word everyday vocabulary and micro-phrases",
            "target_rows": 3000,
            "min_rows": 2880,
            "space_delimited": False,
            "label_targets": {
                "rus_Cyrl": 180,
                "ukr_Cyrl": 180,
                "bel_Cyrl": 150,
                "bul_Cyrl": 160,
                "mkd_Cyrl": 150,
                "srp_Cyrl": 160,
                "kaz_Cyrl": 120,
                "mon_Cyrl": 120,
                "ara_Arab": 180,
                "fas_Arab": 160,
                "urd_Arab": 160,
                "kur_Arab": 120,
                "hin_Deva": 150,
                "mar_Deva": 140,
                "nep_Deva": 140,
                "ben_Beng": 130,
                "asm_Beng": 130,
                "zho_Hans": 130,
                "zho_Hant": 130,
                "yue_Hant": 130,
                "jpn_Jpan": 80,
            },
            "contrastive_notes": (
                "Use native script strictly and unmistakable language-specific words/morphemes: "
                "ukr (і/ї/є/ґ/дякую/зараз), bel (ў/і/дзякуй/сёння), bul (ъ/благодаря/какво/-ът), mkd (ќ/ѓ/ѕ/благодарам/зошто), "
                "srp_Cyrl (ћ/ђ/њ/љ/џ/хвала/време/млеко), kaz (ә/ғ/қ/ң/ө/ұ/ү/һ/і), mon (ө/ү/баярлалаа/сайн байна уу); "
                "ara vs fas (پ/چ/ژ/گ/خیلی/سلام) vs urd (ٹ/ڈ/ڑ/ے/شکریہ/بہت) vs kur (ێ/ۆ/ڵ/ڕ/ڤ/سڵاو); "
                "hin vs mar (आहे/नाही/धन्यवाद/ळ) vs nep (छ/छैन/धन्यवाद/तपाईं); ben vs asm (ৰ/ৱ/ধন্যবাদ/ভাল); "
                "zho_Hans (strictly simplified chars) vs zho_Hant (Taiwan/HK standard traditional) vs yue_Hant (colloquial Cantonese 係/唔/佢/咗/嘅/啲/冇/咩) vs jpn_Jpan (everyday Japanese words/short phrases with kana or Japanese-specific kanji compounds)."
            ),
        },
    },
}

# ---------------------------------------------------------------------------
# Task B: 2 specialist shards for targeted real-world linguistic blind spots
# ---------------------------------------------------------------------------
TASK_B_GAPS_SPEC: dict[str, Any] = {
    "total_target": 6000,
    "shards": {
        "gap_00": {
            "role": "Informal & diacritic-free phone-keyboard close-cousin Latin utterances (6-65 chars)",
            "target_rows": 3000,
            "min_rows": 2880,
            "length_chars_range": [6, 70],
            "label_targets": {
                "srp_Latn": 1000,
                "hrv_Latn": 500,
                "bos_Latn": 500,
                "ces_Latn": 300,
                "slk_Latn": 300,
                "tur_Latn": 200,
                "aze_Latn": 200,
            },
            "rules": {
                "srp_Latn": "70% MUST be pure ASCII phone-typed Ekavian Serbian with stripped diacritics (c/s/z/dj instead of č/ć/š/ž/đ, e.g. 'gde si brate, cekam te kod stanice', 'nema veze, vidimo se sutra u gradu', 'treba da kupim hleb i mleko'); 30% standard Ekavian Serbian with diacritics. Every row must carry clear Ekavian/Serbian lexical markers.",
                "hrv_Latn": "50% ASCII stripped-diacritic informal Croatian + 50% standard diacritics; always unambiguous Ijekavian Croatian lexicon (vrijeme, mlijeko, kruh, vlak, tjedan, tisuca, kazaliste, opcina, lijepo, gdje si, bok, hvala lijepa).",
                "bos_Latn": "50% ASCII stripped-diacritic informal Bosnian + 50% standard diacritics; always unambiguous Bosnian markers (kahva, lahko, mahala, komsija, avlija, sedmica, hljeb, carsija, cevapi, bujrum, merhaba, jarane, ba).",
                "ces_Latn": "70% ASCII stripped-diacritic Czech chat ('dekuji moc', 'protoze nemam cas', 'vidime se zitra', 'vubec nevim', 'ted jsem doma') + 30% standard Czech.",
                "slk_Latn": "70% ASCII stripped-diacritic Slovak chat ('dakujem velmi pekne', 'pretoze nemam cas', 'teraz som doma', 'vobec neviem', 'zajtra sa uvidime') + 30% standard Slovak.",
                "tur_Latn": "80% ASCII phone-typed Turkish chat ('tesekkur ederim', 'nasilsin bugun', 'cok guzel olmus', 'simdi geliyorum', 'gorusuruz yarin').",
                "aze_Latn": "80% ASCII phone-typed Azerbaijani chat ('cox sag ol', 'necesen qardas', 'yaxsi gedirem indi', 'salam sabah goruserik', 'men seni gozleyirem') + 20% with ə/ş/ç/ğ.",
            },
        },
        "gap_01": {
            "role": "Plain-ASCII Maghrebi Darija + Dialectal Arabizi, and Contrastive Roman Urdu vs Roman Hindi (6-75 chars)",
            "target_rows": 3000,
            "min_rows": 2880,
            "length_chars_range": [6, 75],
            "label_targets": {
                "ara_Latn": 1200,
                "urd_Latn": 900,
                "hin_Latn": 900,
            },
            "rules": {
                "ara_Latn": (
                    "Pure ASCII informal Arabic chat: 75% Maghrebi Darija (Moroccan/Algerian/Tunisian keyboard Arabic, e.g. "
                    "'labas kidayr', 'wach ghadi tji lyoum', 'chokran bzaf khoya', 'machi mochkil', '3afak 3tini lwaqt', "
                    "'7ta ana ghadi nmchi', 'fin rak daba', 'bsslama', 'mezyan') + 25% Egyptian/Levantine/Gulf chat Arabizi. "
                    "Across all 1,200 rows, keep Arabizi numeral usage (2/3/5/7/8/9) balanced at 35%-70% so both plain-letter "
                    "Darija and numeral Arabizi are well represented."
                ),
                "urd_Latn": (
                    "Pure ASCII Roman Urdu WhatsApp/social messages that use unmistakably Urdu Perso-Arabic vocabulary and "
                    "Pakistani/Urdu phrasing (shukriya, khuda hafiz, allah hafiz, waqt, mohabbat, zaroor, masla, mulk, "
                    "meherbani, tabeeyat, izhaar, kyunke, aapka, humara, jazakallah, mashallah, inshallah, dastak, qismat, "
                    "intezar, faisla, khayal, munasib, baraye meherbani, Lahore/Karachi/Islamabad context)."
                ),
                "hin_Latn": (
                    "Pure ASCII Roman Hindi / Hinglish WhatsApp/social messages that use unmistakably Hindi Sanskrit/Tadbhava "
                    "everyday vocabulary and Indian phrasing (dhanyawad, namaste, suprabhat, samay, parivar, vishwas, "
                    "kripaya, swagat, chalo, batao, padhai, dost, khana, ghar, jaldi aao, kya haal hai, bhai, yaar, "
                    "kal milte hain, Delhi/Mumbai/Jaipur context)."
                ),
            },
        },
    },
}

# ---------------------------------------------------------------------------
# Task C: 2 blind close-cousin dirty-label audit shards from scale_v4/train
# ---------------------------------------------------------------------------
AUDIT_SHARD_GROUPS: dict[str, tuple[tuple[str, ...], ...]] = {
    "aud_00": (
        ("hrv_Latn", "srp_Latn", "bos_Latn", "slv_Latn"),
        ("ces_Latn", "slk_Latn", "pol_Latn"),
        ("rus_Cyrl", "ukr_Cyrl", "bel_Cyrl", "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl"),
    ),
    "aud_01": (
        ("nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn"),
        ("nld_Latn", "afr_Latn", "deu_Latn"),
        ("ind_Latn", "msa_Latn"),
        ("aze_Latn", "tur_Latn", "uzb_Latn"),
        ("spa_Latn", "cat_Latn", "glg_Latn", "por_Latn"),
    ),
}

AUDIT_QUOTAS: dict[str, int] = {
    # aud_00 (3,000 real high-conflict rows)
    "hrv_Latn": 360,
    "srp_Latn": 360,
    "bos_Latn": 360,
    "slv_Latn": 200,
    "ces_Latn": 240,
    "slk_Latn": 240,
    "pol_Latn": 100,
    "rus_Cyrl": 240,
    "ukr_Cyrl": 260,
    "bel_Cyrl": 180,
    "bul_Cyrl": 160,
    "mkd_Cyrl": 150,
    "srp_Cyrl": 150,
    # aud_01 (3,000 real high-conflict rows)
    "nob_Latn": 300,
    "nno_Latn": 260,
    "dan_Latn": 300,
    "swe_Latn": 140,
    "nld_Latn": 220,
    "afr_Latn": 220,
    "deu_Latn": 100,
    "ind_Latn": 300,
    "msa_Latn": 300,
    "aze_Latn": 200,
    "tur_Latn": 160,
    "uzb_Latn": 100,
    "spa_Latn": 100,
    "cat_Latn": 100,
    "glg_Latn": 100,
    "por_Latn": 100,
}

# 20 hidden unambiguous canary checks (10 per audit shard) saved ONLY in local private manifest
AUDIT_CANARIES: dict[str, tuple[tuple[str, list[str], str], ...]] = {
    "aud_00": (
        ("Trebam kupiti svježi kruh i mlijeko prije nego vlak krene iz Zagreba.", ["hrv_Latn", "srp_Latn", "bos_Latn", "slv_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "hrv_Latn"),
        ("Treba da kupim hleb i mleko pre nego sto voz krene iz Beograda.", ["hrv_Latn", "srp_Latn", "bos_Latn", "slv_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "srp_Latn"),
        ("Hajde na kahvu u mahalu, komšija me čeka kod avlije.", ["hrv_Latn", "srp_Latn", "bos_Latn", "slv_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "bos_Latn"),
        ("Jaz sem včeraj šel v Ljubljano, jutri pa grem spet domov.", ["hrv_Latn", "srp_Latn", "bos_Latn", "slv_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "slv_Latn"),
        ("Děkuji moc, protože teď opravdu nemám čas jít do města.", ["ces_Latn", "slk_Latn", "pol_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "ces_Latn"),
        ("Ďakujem veľmi pekne, teraz som v Bratislave a zajtra sa uvidíme.", ["ces_Latn", "slk_Latn", "pol_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "slk_Latn"),
        ("Привіт, дякую за допомогу, зараз їду до Києва.", ["rus_Cyrl", "ukr_Cyrl", "bel_Cyrl", "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "ukr_Cyrl"),
        ("Дзякуй вялікі, сёння вельмі добрае надвор'е ў Мінску.", ["rus_Cyrl", "ukr_Cyrl", "bel_Cyrl", "bul_Cyrl", "mkd_Cyrl", "srp_Cyrl", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "bel_Cyrl"),
        ("Click here to accept cookies and subscribe to our newsletter.", ["hrv_Latn", "srp_Latn", "bos_Latn", "slv_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "eng_Latn"),
        ("SELECT user_id, status FROM sessions WHERE expired = false;", ["ces_Latn", "slk_Latn", "pol_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "zxx_Zxxx"),
    ),
    "aud_01": (
        ("Jeg skal kjøpe nye sko i Oslo i morgen, det blir veldig hyggelig.", ["nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "nob_Latn"),
        ("Eg veit ikkje kvifor det tek so mykje tid i dag.", ["nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "nno_Latn"),
        ("Jeg skal købe nye sko i København i morgen, det er rigtig godt.", ["nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "dan_Latn"),
        ("Ik ga morgen met de trein naar het kantoor in Utrecht.", ["nld_Latn", "afr_Latn", "deu_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "nld_Latn"),
        ("Ek het nie geweet dat ons môre so baie werk het nie.", ["nld_Latn", "afr_Latn", "deu_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "afr_Latn"),
        ("Kemarin saya naik mobil ke kantor di Jakarta, macet banget.", ["ind_Latn", "msa_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "ind_Latn"),
        ("Semalam saya pandu kereta ke pejabat di Kuala Lumpur, seronok betul.", ["ind_Latn", "msa_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "msa_Latn"),
        ("Sabah Bakıda hava çox yaxşı olacaq, mən şəhərə gedirəm.", ["aze_Latn", "tur_Latn", "uzb_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "aze_Latn"),
        ("Avui fa molt bon temps a Barcelona, gràcies per tot això.", ["spa_Latn", "cat_Latn", "glg_Latn", "por_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "cat_Latn"),
        ("HTTP/1.1 502 Bad Gateway - upstream timeout after 30000ms", ["nob_Latn", "nno_Latn", "dan_Latn", "swe_Latn", "eng_Latn", "und_Zyyy", "zxx_Zxxx"], "zxx_Zxxx"),
    ),
}

CRAWL_SRCS = frozenset({"hplt2", "opus100", "fineweb2", "wiki", "madlad", "culturax", "cc100"})

VERIFY_SCRIPT_V04 = r'''#!/usr/bin/env python3
"""Closed-loop validator for Gemini Work v0.4.0 10-specialist-subagent outputs.

Run after all 10 subagents finish writing outputs:
    python3 verify.py --in-dir . --out-dir outputs
"""
from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path

ARABIZI_DIGIT_RE = re.compile(r"[235789]")
LATIN_RE = re.compile(r"[A-Za-z\u00C0-\u024F\u1E00-\u1EFF]")
CYRILLIC_RE = re.compile(r"[\u0400-\u052F]")
ARABIC_RE = re.compile(r"[\u0600-\u06FF\u0750-\u077F\u08A0-\u08FF]")
DEVA_RE = re.compile(r"[\u0900-\u097F]")
BENG_RE = re.compile(r"[\u0980-\u09FF]")
HAN_RE = re.compile(r"[\u4E00-\u9FFF]")
JP_RE = re.compile(r"[\u3040-\u30FF\u4E00-\u9FFF]")
NON_LATIN_SCRIPTS_RE = re.compile(r"[\u0400-\u052F\u0600-\u06FF\u0900-\u09FF\u3040-\u30FF\u4E00-\u9FFF]")


def _read_jsonl(path: Path) -> list[dict]:
    rows = []
    with path.open("r", encoding="utf-8") as fh:
        for lineno, line in enumerate(fh, 1):
            s = line.strip()
            if not s:
                continue
            try:
                rows.append(json.loads(s))
            except json.JSONDecodeError as e:
                raise ValueError(f"{path}:{lineno} invalid JSON: {e}") from e
    return rows


def _script_ok(text: str, label: str) -> bool:
    if label.endswith("_Latn"):
        return bool(LATIN_RE.search(text)) and not bool(NON_LATIN_SCRIPTS_RE.search(text))
    if label.endswith("_Cyrl"):
        return bool(CYRILLIC_RE.search(text))
    if label.endswith("_Arab"):
        return bool(ARABIC_RE.search(text))
    if label.endswith("_Deva"):
        return bool(DEVA_RE.search(text))
    if label.endswith("_Beng"):
        return bool(BENG_RE.search(text))
    if label in ("zho_Hans", "zho_Hant", "yue_Hant"):
        return bool(HAN_RE.search(text))
    if label == "jpn_Jpan":
        return bool(JP_RE.search(text))
    return True


def check_task_a(in_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    spec = json.loads((in_dir / "task_a_lexicon_spec.json").read_text(encoding="utf-8"))
    total = 0
    global_seen: set[str] = set()
    dups = 0
    by_shard: dict[str, dict] = {}

    for shard_name, cfg in spec["shards"].items():
        out_p = out_dir / "lexicon" / f"{shard_name}.jsonl"
        if not out_p.exists():
            errors.append(f"[Task A] Missing output shard: {out_p}")
            continue
        try:
            rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(f"[Task A] {e}")
            continue

        if len(rows) < int(cfg["min_rows"]):
            errors.append(f"[Task A] {out_p.name}: only {len(rows)} rows (need >= {cfg['min_rows']})")

        allowed = set(cfg["label_targets"].keys())
        space_delim = bool(cfg.get("space_delimited", True))
        shard_lbl: Counter[str] = Counter()
        bad_lbl = 0
        bad_len = 0
        bad_script = 0
        single_word = 0
        prefix_counts: dict[str, Counter[str]] = {}

        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl not in allowed:
                bad_lbl += 1
                continue
            if not (2 <= len(txt) <= 48):
                bad_len += 1
            else:
                if space_delim:
                    n_tok = len(txt.split())
                    if not (1 <= n_tok <= 4):
                        bad_len += 1
                    elif n_tok == 1:
                        single_word += 1
                else:
                    if lbl in ("zho_Hans", "zho_Hant", "yue_Hant", "jpn_Jpan"):
                        if not (2 <= len(txt) <= 14):
                            bad_len += 1
                    else:
                        n_tok = len(txt.split())
                        if not (1 <= n_tok <= 4):
                            bad_len += 1
                        elif n_tok == 1:
                            single_word += 1
            if not _script_ok(txt, lbl):
                bad_script += 1
            k = txt.casefold()
            if k in global_seen:
                dups += 1
            else:
                global_seen.add(k)
                shard_lbl[lbl] += 1
                toks = k.split()
                pref = " ".join(toks[:2]) if len(toks) >= 3 else k[:7]
                prefix_counts.setdefault(lbl, Counter())[pref] += 1
            total += 1

        if bad_lbl > 0:
            errors.append(f"[Task A] {out_p.name}: {bad_lbl} invalid labels")
        if bad_len > int(max(1, len(rows)) * 0.04):
            errors.append(f"[Task A] {out_p.name}: {bad_len} rows outside 1-3 word / length bounds")
        if bad_script > int(max(1, len(rows)) * 0.01):
            errors.append(f"[Task A] {out_p.name}: {bad_script} rows failed script purity check")
        if space_delim and len(rows) >= 200:
            sw_rate = single_word / len(rows)
            if sw_rate < 0.25:
                errors.append(f"[Task A] {out_p.name}: single-word ratio {sw_rate:.1%} < 25% minimum")

        for lbl, tgt_n in cfg["label_targets"].items():
            min_n = int(tgt_n * 0.90)
            if shard_lbl[lbl] < min_n:
                errors.append(f"[Task A] {out_p.name}: {lbl} has {shard_lbl[lbl]} unique rows (need >= {min_n})")
            pc = prefix_counts.get(lbl)
            if pc and shard_lbl[lbl] >= 80:
                top_p, top_c = pc.most_common(1)[0]
                if top_c > max(10, int(shard_lbl[lbl] * 0.06)):
                    errors.append(
                        f"[Task A] {out_p.name}: template repetition in {lbl} "
                        f"(prefix {top_p!r} appears {top_c}/{shard_lbl[lbl]} times)"
                    )

        by_shard[shard_name] = {
            "rows": len(rows),
            "unique": sum(shard_lbl.values()),
            "single_word_pct": round(single_word / max(1, len(rows)), 3),
        }

    if dups > int(max(1, total) * 0.04):
        errors.append(f"[Task A] Too many duplicates across lexicon shards: {dups}/{total}")
    return {"total": total, "unique": len(global_seen), "dups": dups, "shards": by_shard}


def check_task_b(in_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    spec = json.loads((in_dir / "task_b_gaps_spec.json").read_text(encoding="utf-8"))
    total = 0
    seen: set[str] = set()
    dups = 0
    stats: dict[str, dict] = {}

    for shard_name, cfg in spec["shards"].items():
        out_p = out_dir / "gaps" / f"{shard_name}.jsonl"
        if not out_p.exists():
            errors.append(f"[Task B] Missing output shard: {out_p}")
            continue
        try:
            rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(f"[Task B] {e}")
            continue
        if len(rows) < int(cfg["min_rows"]):
            errors.append(f"[Task B] {out_p.name}: only {len(rows)} rows (need >= {cfg['min_rows']})")

        allowed = set(cfg["label_targets"].keys())
        min_len, max_len = cfg["length_chars_range"]
        shard_lbl: Counter[str] = Counter()
        bad_lbl = 0
        bad_len = 0
        bad_script = 0
        srp_ascii = 0
        srp_tot = 0
        ara_dig = 0
        ara_tot = 0
        gap01_non_ascii = 0
        prefix_counts: dict[str, Counter[str]] = {}

        for r in rows:
            txt = str(r.get("text", "")).strip()
            lbl = r.get("label")
            if lbl not in allowed:
                bad_lbl += 1
                continue
            if not (min_len <= len(txt) <= max_len):
                bad_len += 1
            if not _script_ok(txt, lbl):
                bad_script += 1
            if shard_name == "gap_01" and not txt.isascii():
                gap01_non_ascii += 1
            if lbl == "srp_Latn":
                srp_tot += 1
                if txt.isascii():
                    srp_ascii += 1
            if lbl == "ara_Latn":
                ara_tot += 1
                if ARABIZI_DIGIT_RE.search(txt):
                    ara_dig += 1
            k = txt.casefold()
            if k in seen:
                dups += 1
            else:
                seen.add(k)
                shard_lbl[lbl] += 1
                toks = k.split()
                pref = " ".join(toks[:2]) if len(toks) >= 3 else k[:8]
                prefix_counts.setdefault(lbl, Counter())[pref] += 1
            total += 1

        if bad_lbl > 0:
            errors.append(f"[Task B] {out_p.name}: {bad_lbl} invalid labels")
        if bad_len > int(max(1, len(rows)) * 0.04):
            errors.append(f"[Task B] {out_p.name}: {bad_len} rows outside {min_len}..{max_len} char bounds")
        if bad_script > int(max(1, len(rows)) * 0.01):
            errors.append(f"[Task B] {out_p.name}: {bad_script} rows failed Latin script check")
        if shard_name == "gap_01" and gap01_non_ascii > int(max(1, len(rows)) * 0.02):
            errors.append(f"[Task B] gap_01.jsonl: {gap01_non_ascii} non-ASCII rows (must be plain ASCII keyboard text)")
        if srp_tot >= 100 and (srp_ascii / srp_tot) < 0.50:
            errors.append(f"[Task B] gap_00.jsonl: srp_Latn ASCII stripped-diacritic rate {srp_ascii/srp_tot:.1%} < 50%")
        if ara_tot >= 100:
            dr = ara_dig / ara_tot
            if not (0.25 <= dr <= 0.85):
                errors.append(f"[Task B] gap_01.jsonl: ara_Latn Arabizi numeral rate {dr:.1%} outside 25%..85%")

        for lbl, tgt_n in cfg["label_targets"].items():
            min_n = int(tgt_n * 0.90)
            if shard_lbl[lbl] < min_n:
                errors.append(f"[Task B] {out_p.name}: {lbl} has {shard_lbl[lbl]} unique rows (need >= {min_n})")
            pc = prefix_counts.get(lbl)
            if pc and shard_lbl[lbl] >= 80:
                top_p, top_c = pc.most_common(1)[0]
                if top_c > max(12, int(shard_lbl[lbl] * 0.05)):
                    errors.append(
                        f"[Task B] {out_p.name}: template repetition in {lbl} "
                        f"(prefix {top_p!r} appears {top_c}/{shard_lbl[lbl]} times)"
                    )

        stats[shard_name] = {
            "rows": len(rows),
            "by_label": dict(sorted(shard_lbl.items())),
            **({"srp_ascii_pct": round(srp_ascii / max(1, srp_tot), 3)} if srp_tot else {}),
            **({"ara_digit_pct": round(ara_dig / max(1, ara_tot), 3)} if ara_tot else {}),
        }

    if dups > int(max(1, total) * 0.03):
        errors.append(f"[Task B] Too many duplicates: {dups}/{total}")
    return {"total": total, "unique": len(seen), "shards": stats}


def check_task_c(in_dir: Path, out_dir: Path, errors: list[str]) -> dict:
    valid_labels = set(json.loads((in_dir / "valid_labels.json").read_text(encoding="utf-8")))
    in_shards = sorted((in_dir / "shards_audit").glob("aud_*.jsonl"))
    total_in = 0
    total_out = 0
    by_shard: dict[str, dict] = {}

    for sp in in_shards:
        in_rows = _read_jsonl(sp)
        total_in += len(in_rows)
        in_ids = {r["id"] for r in in_rows}
        out_p = out_dir / "audit" / sp.name
        if not out_p.exists():
            errors.append(f"[Task C] Missing output shard: {out_p}")
            continue
        try:
            out_rows = _read_jsonl(out_p)
        except ValueError as e:
            errors.append(f"[Task C] {e}")
            continue

        seen: set[str] = set()
        bad_lbl = 0
        bad_conf = 0
        dist: Counter[str] = Counter()
        for r in out_rows:
            rid = r.get("id")
            lbl = r.get("label")
            conf = r.get("confidence", "high")
            if rid not in in_ids:
                errors.append(f"[Task C] {sp.name}: unknown id {rid!r}")
                break
            if rid in seen:
                errors.append(f"[Task C] {sp.name}: duplicate id {rid!r}")
                break
            seen.add(rid)
            if lbl not in valid_labels:
                bad_lbl += 1
            else:
                dist[lbl] += 1
            if conf not in ("high", "medium", "low"):
                bad_conf += 1

        missing = len(in_ids) - len(seen)
        if missing > 0:
            errors.append(f"[Task C] {sp.name}: missing {missing}/{len(in_ids)} ids")
        if bad_lbl > 0:
            errors.append(f"[Task C] {sp.name}: {bad_lbl} invalid labels not in valid_labels.json")
        if bad_conf > 0:
            errors.append(f"[Task C] {sp.name}: {bad_conf} invalid confidence values (use high/medium/low)")
        if dist and len(seen) >= 200:
            top_l, top_c = dist.most_common(1)[0]
            if top_c > int(len(seen) * 0.55):
                errors.append(f"[Task C] {sp.name}: collapsed distribution ({top_l} is {top_c}/{len(seen)})")
        total_out += len(seen)
        by_shard[sp.stem] = {"in": len(in_ids), "out": len(seen), "top5": dist.most_common(5)}

    return {"in": total_in, "out": total_out, "shards": by_shard}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--in-dir", type=Path, default=Path("."))
    ap.add_argument("--out-dir", type=Path, default=Path("outputs"))
    args = ap.parse_args()

    errors: list[str] = []
    sa = check_task_a(args.in_dir, args.out_dir, errors)
    sb = check_task_b(args.in_dir, args.out_dir, errors)
    sc = check_task_c(args.in_dir, args.out_dir, errors)
    print(
        json.dumps(
            {"task_a_lexicon": sa, "task_b_gaps": sb, "task_c_audit": sc, "error_count": len(errors)},
            indent=2,
            ensure_ascii=False,
        )
    )
    if errors:
        print("\nFAILED CHECKS:")
        for e in errors[:40]:
            print("  -", e)
        return 1
    print("\nALL CHECKS PASSED! Ready to package outputs/ into lect_v04_gemini_outputs.zip.")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
'''


def _sample_high_conflict_audit_rows(
    train_path: Path,
    model_path: Path,
    decontam: DecontamIndex,
    rng: random.Random,
) -> tuple[dict[str, list[dict[str, Any]]], dict[str, dict[str, Any]]]:
    """Stream scale_v4/train.jsonl.zst and mine high-conflict close-cousin crawl rows."""
    label_to_shard: dict[str, str] = {}
    label_to_cands: dict[str, list[str]] = {}
    for shard_name, groups in AUDIT_SHARD_GROUPS.items():
        for grp in groups:
            cands = list(grp) + ["eng_Latn", "und_Zyyy", "zxx_Zxxx"]
            for lbl in grp:
                label_to_shard[lbl] = shard_name
                label_to_cands[lbl] = cands

    # Reservoir sample up to 10x quota per target class from raw crawl native rows
    reservoirs: dict[str, list[dict[str, Any]]] = {lbl: [] for lbl in AUDIT_QUOTAS}
    seen_counts: Counter[str] = Counter()
    cap_per_lbl = {lbl: max(2500, q * 12) for lbl, q in AUDIT_QUOTAS.items()}

    print(f"  Streaming {train_path} for raw crawl close-cousin pool...", flush=True)
    dctx = zstd.ZstdDecompressor()
    with train_path.open("rb") as fh, dctx.stream_reader(fh) as reader:
        for line in io.TextIOWrapper(reader, encoding="utf-8"):
            obj = json.loads(line)
            lbl = obj.get("label")
            if lbl not in AUDIT_QUOTAS:
                continue
            if obj.get("kind") != "native":
                continue
            src = str(obj.get("src", ""))
            if src not in CRAWL_SRCS:
                continue
            txt = obj["text"].strip()
            if not (16 <= len(txt) <= 220):
                continue
            seen_counts[lbl] += 1
            n = seen_counts[lbl]
            cap = cap_per_lbl[lbl]
            buf = reservoirs[lbl]
            if len(buf) < cap:
                buf.append({"text": txt, "raw_label": lbl, "src": src})
            else:
                j = rng.randrange(n)
                if j < cap:
                    buf[j] = {"text": txt, "raw_label": lbl, "src": src}

    pool: list[dict[str, Any]] = []
    for lbl in sorted(reservoirs):
        pool.extend(reservoirs[lbl])
    print(f"  Scoring {len(pool):,} sampled crawl rows with {model_path.name}...", flush=True)

    det = Detector(model_path=str(model_path))
    texts = [r["text"] for r in pool]
    preds = det.detect_batch(texts)

    # Rank per class by conflict priority: model disagrees with raw label first (higher conf = stronger dirty signal),
    # then lowest confidence agreements.
    by_lbl_scored: dict[str, list[tuple[float, dict[str, Any]]]] = {lbl: [] for lbl in AUDIT_QUOTAS}
    for row, pred in zip(pool, preds, strict=True):
        lbl = row["raw_label"]
        pred_lbl = pred.label
        conf = float(pred.prob)
        if pred_lbl != lbl:
            # Disagreement: prioritize high-confidence disagreements (likely dirty labels!) + close-cousin conflicts
            score = 2.0 + conf
        else:
            # Low-confidence agreement (uncertain boundary cases)
            score = 1.0 - conf
        row["model_pred"] = pred_lbl
        row["model_score"] = round(conf, 4)
        by_lbl_scored[lbl].append((score, row))

    shards_public: dict[str, list[dict[str, Any]]] = {"aud_00": [], "aud_01": []}
    private_meta: dict[str, dict[str, Any]] = {}
    seen_texts: set[str] = set()
    idx = 0

    for lbl, quota in AUDIT_QUOTAS.items():
        shard_name = label_to_shard[lbl]
        cands = label_to_cands[lbl]
        items = by_lbl_scored[lbl]
        items.sort(key=lambda x: x[0], reverse=True)
        taken = 0
        disagreed = 0
        for _, row in items:
            if taken >= quota:
                break
            txt = row["text"]
            k = txt.casefold()
            if k in seen_texts or decontam.is_contaminated(txt):
                continue
            seen_texts.add(k)
            rid = f"a4_{idx:05d}"
            idx += 1
            shards_public[shard_name].append(
                {
                    "id": rid,
                    "candidates": cands,
                    "text": txt,
                }
            )
            private_meta[rid] = {
                "kind": "audit",
                "shard": shard_name,
                "raw_label": row["raw_label"],
                "src": row["src"],
                "model_pred": row["model_pred"],
                "model_score": row["model_score"],
                "text": txt,
            }
            if row["model_pred"] != row["raw_label"]:
                disagreed += 1
            taken += 1
        print(f"    {lbl:10s}: picked {taken:4d}/{quota:4d} (model-disagreed={disagreed:4d})", flush=True)

    # Inject 20 hidden unambiguous canary checks (10 per shard), shuffled into shards
    c_idx = 0
    for shard_name, canaries in AUDIT_CANARIES.items():
        for txt, cands, gold in canaries:
            rid = f"a4_{idx:05d}"
            idx += 1
            c_idx += 1
            shards_public[shard_name].append(
                {
                    "id": rid,
                    "candidates": cands,
                    "text": txt,
                }
            )
            private_meta[rid] = {
                "kind": "canary",
                "shard": shard_name,
                "gold_label": gold,
                "text": txt,
            }
        rng.shuffle(shards_public[shard_name])

    print(
        f"  Task C ready: aud_00={len(shards_public['aud_00'])}, aud_01={len(shards_public['aud_01'])} "
        f"(incl. {c_idx} hidden canary checks)",
        flush=True,
    )
    return shards_public, private_meta


def build_packet_v04(
    out_zip: Path = DEFAULT_OUT_ZIP,
    *,
    train_path: Path = TRAIN_V4_PATH,
    model_path: Path = DEFAULT_MODEL_PATH,
    seed: int = 20261214,
) -> dict[str, Any]:
    t0 = time.perf_counter()
    rng = random.Random(seed)
    print("[1/3] Loading frozen DecontamIndex...", flush=True)
    decontam = DecontamIndex.load(BENCH_DECONTAM_PATH)

    print("[2/3] Mining high-conflict close-cousin audit rows for Task C...", flush=True)
    audit_shards, private_meta = _sample_high_conflict_audit_rows(
        train_path=train_path,
        model_path=model_path,
        decontam=decontam,
        rng=rng,
    )

    print(f"[3/3] Packaging v0.4 10-specialist ZIP -> {out_zip}...", flush=True)
    out_zip.parent.mkdir(parents=True, exist_ok=True)
    tmp_zip = out_zip.with_suffix(".tmp")

    with zipfile.ZipFile(tmp_zip, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=9) as zf:
        zf.writestr(
            "task_a_lexicon_spec.json",
            json.dumps(TASK_A_LEXICON_SPEC, indent=2, ensure_ascii=False).encode("utf-8"),
        )
        zf.writestr(
            "task_b_gaps_spec.json",
            json.dumps(TASK_B_GAPS_SPEC, indent=2, ensure_ascii=False).encode("utf-8"),
        )
        for shard_name, rows in sorted(audit_shards.items()):
            body = "\n".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) for r in rows) + "\n"
            zf.writestr(f"shards_audit/{shard_name}.jsonl", body.encode("utf-8"))
        zf.writestr("valid_labels.json", json.dumps(list(V1_LABELS_ORDERED), indent=2).encode("utf-8"))
        zf.writestr("verify.py", VERIFY_SCRIPT_V04.encode("utf-8"))

    tmp_zip.replace(out_zip)
    size_mb = out_zip.stat().st_size / (1024 * 1024)

    public_manifest = {
        "zip_path": str(out_zip),
        "zip_bytes": out_zip.stat().st_size,
        "zip_mb": round(size_mb, 3),
        "elapsed_sec": round(time.perf_counter() - t0, 1),
        "task_a_lexicon_target": TASK_A_LEXICON_SPEC["total_target"],
        "task_b_gaps_target": TASK_B_GAPS_SPEC["total_target"],
        "task_c_audit_rows": {k: len(v) for k, v in sorted(audit_shards.items())},
        "total_target_rows": (
            TASK_A_LEXICON_SPEC["total_target"]
            + TASK_B_GAPS_SPEC["total_target"]
            + sum(len(v) for v in audit_shards.values())
        ),
    }
    out_zip.with_name("PACKET_MANIFEST_V04.json").write_text(
        json.dumps(public_manifest, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    out_zip.with_name("PACKET_MANIFEST_V04_PRIVATE.json").write_text(
        json.dumps(private_meta, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    print(
        f"Done in {public_manifest['elapsed_sec']}s! Built {out_zip} ({size_mb:.2f} MB) | "
        f"Task A={public_manifest['task_a_lexicon_target']:,} (6 shards), "
        f"Task B={public_manifest['task_b_gaps_target']:,} (2 shards), "
        f"Task C={sum(public_manifest['task_c_audit_rows'].values()):,} (2 shards, incl. 20 canaries)",
        flush=True,
    )
    return public_manifest


def main() -> None:
    ap = argparse.ArgumentParser(description="Build <=5MB Gemini Work v0.4.0 10-specialist ZIP.")
    ap.add_argument("--out", type=Path, default=DEFAULT_OUT_ZIP)
    args = ap.parse_args()
    build_packet_v04(args.out)


if __name__ == "__main__":
    main()
