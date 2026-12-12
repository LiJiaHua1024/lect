"""Tests for the zero-dependency native Rust `lect` Python API and parity guarantees."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import lect
from lect._core import casefold_py
from lect.aliases import LabelResolver

BUNDLE_PATH = Path(__file__).resolve().parents[1] / "models" / "lect_v2b.lect"
HAS_BUNDLE = BUNDLE_PATH.exists()


def test_casefold_unicode_spot_checks() -> None:
    for sample in ("Straße", "İstanbul", "ΟΔΟΣ ς", "Привет МИР", "Hello\u00a0World\u2003Test", "µſ"):
        assert casefold_py(sample) == sample.casefold()


def test_alias_resolver() -> None:
    r = LabelResolver(
        [
            "eng_Latn", "fra_Latn", "zho_Hans", "zho_Hant", "yue_Hant", "zho_Latn",
            "jpn_Jpan", "jpn_Latn", "hin_Deva", "hin_Latn", "ara_Arab", "ara_Latn",
            "msa_Latn", "nob_Latn", "nno_Latn", "srp_Cyrl", "srp_Latn",
        ]
    )
    assert r.resolve_one("en") == ["eng_Latn"]
    assert r.resolve_one("zh-CN") == ["zho_Hans"]
    assert r.resolve_one("zh-TW") == ["zho_Hant"]
    assert r.resolve_one("zh") == ["zho_Hans", "zho_Hant"]
    assert r.resolve_one("pinyin") == ["zho_Latn"]
    assert r.resolve_one("romaji") == ["jpn_Latn"]
    assert r.resolve_one("hinglish") == ["hin_Latn"]
    assert r.resolve_one("arabizi") == ["ara_Latn"]
    assert r.resolve_one("zsm_Latn") == ["msa_Latn"]
    assert r.resolve_candidates(["en", "fr", "pinyin"]) == ["eng_Latn", "fra_Latn", "zho_Latn"]
    priors = r.resolve_priors({"en": 0.6, "zh": 0.4})
    assert pytest.approx(priors["eng_Latn"]) == 0.6
    assert pytest.approx(priors["zho_Hans"]) == 0.2
    assert pytest.approx(priors["zho_Hant"]) == 0.2


@pytest.mark.skipif(not HAS_BUNDLE, reason="models/lect_v2b.lect not built")
def test_public_api_all_domains() -> None:
    det = lect.Detector(BUNDLE_PATH)
    assert det.has_stage2 is True
    assert len(det.labels) == 122

    # Native prose & short chat
    r_en = det.detect("Hold on, I will be right back in five minutes.")
    assert r_en.label == "eng_Latn"
    assert r_en.iso639_1 == "en"
    assert r_en.is_reliable and not r_en.is_noise and not r_en.is_romanized

    r_zh = det.detect("今天天气不错，晚上一起去吃火锅吗？")
    assert r_zh.label == "zho_Hans"
    assert r_zh.iso639_1 == "zh"

    r_yue = det.detect("你今日食咗飯未呀？我哋去飲茶好唔好？")
    assert r_yue.label == "yue_Hant"

    # Informal keyboard romanizations
    r_py = det.detect("ni zai gan ma ne, deng wo yi xia")
    assert r_py.label == "zho_Latn" and r_py.is_romanized

    r_ja = det.detect("chotto matte kudasai, ima ikimasu")
    assert r_ja.label == "jpn_Latn" and r_ja.is_romanized

    r_hi = det.detect("bhai kal milte hain office ke baad")
    assert r_hi.label == "hin_Latn" and r_hi.is_romanized

    r_ru = det.detect("privet kak dela chto delaesh segodnya")
    assert r_ru.label == "rus_Latn" and r_ru.is_romanized

    # Noise abstention (bare domain, bare email, license plate, code)
    for noise_txt in (
        "suministros.finanzas.es",
        "kevin71@hotmail.com",
        "4YR 531",
        "def parse_cfg(x: list[int]) -> float: return sum(x) / max(len(x), 1)",
    ):
        rn = det.detect(noise_txt)
        assert rn.is_noise, f"Expected noise for {noise_txt!r}, got {rn}"
        assert not rn.is_reliable

    # Candidate subset & caller priors
    r_sub = det.detect("bonjour", candidates=["en", "fr", "de"])
    assert r_sub.label == "fra_Latn"
    r_pr = det.detect("ok", candidates=["en", "ja"], priors={"ja": 0.99, "en": 0.01})
    assert r_pr.label == "jpn_Jpan"

    # Top-k & batch GIL-free execution
    top3 = det.detect_top_k("Guten Morgen, wie geht es dir?", k=3)
    assert len(top3) == 3 and top3[0].label == "deu_Latn"

    batch_in = ["hello world", "ni zai gan ma", "こんにちは", "kevin71@hotmail.com"]
    batch_out = det.detect_batch(batch_in)
    assert [x.label for x in batch_out] == ["eng_Latn", "zho_Latn", "jpn_Jpan", "zxx_Zxxx"]

    # Module-level convenience API
    assert lect.detect("deng wo yi xia").label == "zho_Latn"
    assert len(lect.supported_labels()) == 122


@pytest.mark.skipif(not HAS_BUNDLE, reason="models/lect_v2b.lect not built")
def test_multithreaded_concurrent_detection() -> None:
    det = lect.Detector(BUNDLE_PATH)
    inputs = [
        ("hello my friend how are you doing today", "eng_Latn"),
        ("ni zai gan ma ne", "zho_Latn"),
        ("chotto matte kudasai", "jpn_Latn"),
        ("suministros.finanzas.es", "zxx_Zxxx"),
    ] * 40

    def _run(pair: tuple[str, str]) -> bool:
        return det.detect(pair[0]).label == pair[1]

    with ThreadPoolExecutor(max_workers=8) as ex:
        results = list(ex.map(_run, inputs))
    assert all(results)
