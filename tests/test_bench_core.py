"""Unit tests for LectBench taxonomy, decontamination, and metrics."""

from __future__ import annotations

from pathlib import Path

from bench.decontam import DecontamIndex
from bench.metrics import Prediction, compute_abstention_roc, compute_macro_f1, evaluate_slice
from bench.schema import Sample, read_jsonl_zst, write_jsonl_zst
from bench.taxonomy import (
    SHARED_54_CANONICAL,
    V1_CORE_LABELS,
    canonicalize_general,
    canonicalize_strict,
    normalize_raw_label,
)


def test_taxonomy_preserves_romanization_and_aligns_macrolanguages() -> None:
    assert normalize_raw_label("__label__en") == "eng_Latn"
    assert normalize_raw_label("zh-tw") == "zho_Hant"
    assert normalize_raw_label("cmn_Hans") == "zho_Hans"
    assert normalize_raw_label("zho_Latn") == "zho_Latn"
    assert normalize_raw_label("zxx_Code") == "zxx_Zxxx"
    assert normalize_raw_label("und_Bali") == "und_Zyyy"

    # General canonicalization aligns native macrolanguages but NEVER collapses romanization
    assert canonicalize_general("zho_Hans") == "zho"
    assert canonicalize_general("zho_Hant") == "zho"
    assert canonicalize_general("cmn_Hans") == "zho"
    assert canonicalize_general("zho_Latn") == "zho_Latn"
    assert canonicalize_general("jpn_Latn") == "jpn_Latn"
    assert canonicalize_general("hin_Latn") == "hin_Latn"
    assert canonicalize_general("arb_Arab") == "ara"
    assert canonicalize_general("nob_Latn") == "nor"
    # Minority/archaic scripts stay script-distinct so detectors are not unfairly penalized
    assert canonicalize_general("azb_Arab") == "azb_Arab"
    assert canonicalize_general("pnb_Arab") == "pnb_Arab"
    assert canonicalize_general("tgl_Tglg") == "tgl_Tglg"

    # Strict canonicalization keeps script and variety distinctions, while normalizing pure ISO aliases
    assert canonicalize_strict("zho_Hans") != canonicalize_strict("zho_Hant")
    assert canonicalize_strict("nob_Latn") != canonicalize_strict("nno_Latn")
    assert canonicalize_strict("ind_Latn") != canonicalize_strict("zsm_Latn")
    assert canonicalize_strict("arb_Latn") == "ara_Latn"
    assert canonicalize_strict("yue_Hani") == "yue_Hant"
    assert len(V1_CORE_LABELS) >= 100
    assert len(SHARED_54_CANONICAL) == 54


def test_decontam_catches_embedded_udhr_quote_without_killing_short_words(tmp_path: Path) -> None:
    idx = DecontamIndex()
    udhr_quote = "All human beings are born free and equal in dignity and rights."
    idx.add_text(udhr_quote)
    idx.add_text("ok")

    # Embedded quote at ANY prefix offset (0..9) MUST be flagged
    for pad_len in range(10):
        prefix = "x" * pad_len + " "
        assert idx.is_contaminated(prefix + udhr_quote + " trailing text")
    news_doc = (
        "Yesterday at the Geneva summit, delegates repeated the famous clause: "
        "All human beings are born free and equal in dignity and rights. "
        "Observers noted broad consensus."
    )
    assert idx.is_contaminated(news_doc)
    # Exact match with different casing/punctuation
    assert idx.is_contaminated("all human beings are born free and equal in dignity and rights!!!")
    # Unrelated sentence is clean
    assert not idx.is_contaminated("The local bakery opened two hours earlier than usual today.")
    # Very short universal word should NOT trigger false-positive contamination
    assert not idx.is_contaminated("ok")

    save_path = tmp_path / "decontam.json.zst"
    idx.save(save_path)
    reloaded = DecontamIndex.load(save_path)
    assert reloaded.is_contaminated(news_doc)
    assert not reloaded.is_contaminated("Fresh unrelated text for training.")


def test_multilabel_macro_f1_and_partial_roc() -> None:
    golds = [{"ces_Latn", "slk_Latn"}, {"eng_Latn"}, {"eng_Latn"}]
    preds = ["slk_Latn", "eng_Latn", "deu_Latn"]
    macro_f1, n_cls, _ = compute_macro_f1(golds, preds)
    assert n_cls == 2
    assert 0.8 < macro_f1 < 0.95

    noise = [Sample("n1", "12345", "zxx_Zxxx", "T7_noise", "s", "src"), Sample("n2", "http://a.b", "zxx_Zxxx", "T7_noise", "s", "src")]
    clean = [Sample("c1", "hello world", "eng_Latn", "T1_formal", "s", "src"), Sample("c2", "bonjour tout le monde", "fra_Latn", "T1_formal", "s", "src")]
    p_map = {
        "n1": Prediction("n1", "und_Zyyy", prob=0.0, is_reliable=False),
        "n2": Prediction("n2", "eng_Latn", prob=0.2, is_reliable=False),
        "c1": Prediction("c1", "eng_Latn", prob=0.98, is_reliable=True),
        "c2": Prediction("c2", "fra_Latn", prob=0.95, is_reliable=True),
    }
    roc = compute_abstention_roc(noise, clean, p_map, max_fpr=0.10)
    assert roc["full_auroc"] == 1.0
    assert roc["default_point"]["fpr"] == 0.0
    assert roc["default_point"]["recall"] == 1.0

    # Roundtrip Zstd JSONL
    s_eval = evaluate_slice(clean, p_map, canonicalize_general, {"eng_Latn", "fra_Latn"})
    assert s_eval["all_micro_acc"] == 1.0


def test_jsonl_zst_roundtrip(tmp_path: Path) -> None:
    samples = [
        Sample("a", "ni zai gan ma", "zho_Latn", "T4_romanized", "pinyin", "curated"),
        Sample("b", "die", "deu_Latn", "T8_prior", "prior", "curated", prior_candidates=["deu_Latn", "fra_Latn"]),
    ]
    p = tmp_path / "test.jsonl.zst"
    meta = write_jsonl_zst(p, samples)
    assert meta["count"] == 2
    loaded = list(read_jsonl_zst(p))
    assert len(loaded) == 2
    assert loaded[1].prior_candidates == ["deu_Latn", "fra_Latn"]


def test_wili_fixes_and_pinyin_stripping() -> None:
    import random

    from bench.datasets import WILI_CODE_FIXES, _dominant_script, _to_toneless_pinyin

    assert WILI_CODE_FIXES["als"] == "gsw_Latn"
    assert WILI_CODE_FIXES["zh-yue"] == "yue_Hant"
    assert WILI_CODE_FIXES["be-tarask"] == "bel_Cyrl"

    rng = random.Random(0)
    out, style = _to_toneless_pinyin("nǚ hái zi qù lǚ xíng。", rng)
    assert "v" in out
    assert "ü" not in out
    assert "。" not in out
    assert style in ("spaced", "semi_compact", "compact")

    assert _dominant_script("Kako ste?")[0] == "Latn"
    assert _dominant_script("Привет мир")[0] == "Cyrl"
    assert _dominant_script("3tazar, mahek?")[0] == "Latn"


def test_decontam_v2_short_and_space_folded(tmp_path: Path) -> None:
    idx = DecontamIndex()
    idx.add_text("hao de")
    idx.add_text("ni zai gan ma")
    idx.add_text("ok")

    assert idx.is_contaminated("hao de")
    assert idx.is_contaminated("HAO DE!")
    assert idx.is_contaminated("nizaiganma")
    assert not idx.is_contaminated("ok")
    assert not idx.is_contaminated("fresh text")

    p = tmp_path / "decontam_v2.json.zst"
    idx.save(p)
    reloaded = DecontamIndex.load(p)
    assert reloaded.is_contaminated("hao de")
    assert reloaded.is_contaminated("nizaiganma")
    assert not reloaded.is_contaminated("ok")


def test_taxonomy_zho_default_and_t8_strict_abstention() -> None:
    from bench.baselines import DetectorAdapter
    from bench.taxonomy import ISO3_DEFAULT_SCRIPT

    assert ISO3_DEFAULT_SCRIPT["zho"] == "Hans"
    assert normalize_raw_label("zho") == "zho_Hans"

    class _DummyAdapter(DetectorAdapter):
        name = "dummy"
        display_name = "Dummy"

        def load(self) -> None:
            return None

        def supported_labels(self) -> set[str]:
            return {"deu_Latn", "eng_Latn", "zho_Hans"}

        def predict_one(self, sample_id: str, text: str) -> Prediction:
            if text == "chinese":
                return Prediction(sample_id, "zho_Hans", prob=0.95, top_k=[("zho_Hans", 0.95)])
            return Prediction(sample_id, "deu_Latn", prob=0.9, top_k=[("deu_Latn", 0.9)])

    ad = _DummyAdapter()
    # Out-of-set prediction must abstain rather than leak deu_Latn
    out = ad.predict_with_candidates("s1", "hallo", ["eng_Latn", "fra_Latn"])
    assert out.pred is None
    assert out.prob == 0.0
    # Native zho_Hans must NOT collapse onto romanized zho_Latn candidate
    out_rom = ad.predict_with_candidates("s2", "chinese", ["zho_Latn", "eng_Latn"])
    assert out_rom.pred is None


