"""Unit tests for training features, 25 romanizers, dual-head models, and INT8 export."""

from __future__ import annotations

import random
from pathlib import Path

import numpy as np
import torch

from bench.taxonomy import V1_CORE_ROMANIZED_LABELS, canonicalize_strict
from train.augment import (
    apply_antspeak,
    apply_homoglyphs,
    apply_leetspeak,
    generate_und_sample,
    generate_zxx_sample,
    mix_code_switch,
)
from train.eval_adapter import LectHashInt8Adapter
from train.features import (
    BYTE_PAD_ID,
    DEFAULT_MAX_BYTES,
    extract_byte_ids,
    extract_hash_ids,
    extract_struct_features,
    normalize_bytes_text,
)
from train.models import ByteCNNNet, HashLinearNet, HybridNet
from train.romanize import romanize_sample
from train.script_guard import D_STRUCT, NUM_CLASSES, passes_native_purity
from train.train_ablation import export_hashlinear_int8


def test_struct_features_and_purity() -> None:
    f = extract_struct_features("Hello world! 123 def foo(x): return x")
    assert f.shape == (D_STRUCT,)
    assert D_STRUCT == 50
    assert np.all(np.isfinite(f))
    # Verify new Phase 2B bare domain / email / plate features
    assert extract_struct_features("suministros.finanzas.es")[48] == 1.0
    assert extract_struct_features("kevin71@hotmail.com")[48] == 1.0
    assert extract_struct_features("4YR 531")[49] == 1.0
    assert extract_struct_features("03-04-2004")[49] == 1.0
    assert extract_struct_features("Hello world how are you")[48] == 0.0
    assert extract_struct_features("Hello world how are you")[49] == 0.0
    assert canonicalize_strict("zsm_Latn") == "msa_Latn"
    assert canonicalize_strict("ind_Latn") != canonicalize_strict("zsm_Latn")
    assert not passes_native_purity("Posting in language:\nFFFFFFFFFFFFFFFFFFFF", "yue_Hant", strict_web=True)
    assert passes_native_purity("你今日食咗飯未呀？我哋去飲茶好唔好？", "yue_Hant", strict_web=True)
    assert passes_native_purity("今天天气很好，我们去公园散步吧。", "zho_Hans", strict_web=True)
    assert not passes_native_purity("今天天气很好，我们去公园散步吧。", "zho_Hant", strict_web=True)
    # Persian purity guard rejects legacy Arabic ي/ك/ة without Persian ی/ک/پ/چ/گ/ژ
    assert not passes_native_purity("كيف حالك اليوم في المدرسة", "fas_Arab", strict_web=False)
    assert passes_native_purity("سلام چطوری امروز هوا خیلی خوب است", "fas_Arab", strict_web=False)


def test_hash_features_antspeak_and_bounds() -> None:
    normal_ids = extract_hash_ids("hello world how are you", num_buckets=1024)
    ant_ids = extract_hash_ids("h e l l o  w o r l d", num_buckets=1024)
    assert 1 <= len(normal_ids) <= 384
    assert 1 <= len(ant_ids) <= 384
    assert all(0 <= x < 1024 for x in normal_ids + ant_ids)
    long_ids = extract_hash_ids("hello world " * 500, num_buckets=1024)
    assert len(long_ids) <= 384
    # Stage-2 antspeak auto-collapse: preserves normal prose & math, collapses letter-spaced text
    assert normalize_bytes_text("Hello world how are you") == "Hello world how are you"
    assert normalize_bytes_text("1 + 2 = 3 + 4") == "1 + 2 = 3 + 4"
    assert normalize_bytes_text("x = a + b + c + d") == "x = a + b + c + d"
    assert normalize_bytes_text("H e l l o  w o r l d") == "Hello world"
    assert normalize_bytes_text("A n o m e l e t t e") == "Anomelette"
    assert normalize_bytes_text("今 天 天 气 很 好") == "今天天气很好"


def test_romanizers_cover_all_25_targets() -> None:
    rng = random.Random(123)
    samples = {
        "zho_Latn": "你在干嘛呢今天去不去吃饭",
        "jpn_Latn": "ちょっと待ってください",
        "kor_Latn": "안녕하세요 정말 감사합니다",
        "tha_Latn": "สวัสดีครับ ขอบคุณครับ",
        "hin_Latn": "नमस्ते आप कैसे हैं",
        "urd_Latn": "السلام علیکم کیا حال ہے",
        "ben_Latn": "নমস্কার আপনি কেমন আছেন",
        "tam_Latn": "வணக்கம் நீங்கள் எப்படி இருக்கிறீர்கள்",
        "tel_Latn": "నమస్కారం మీరు ఎలా ఉన్నారు",
        "mar_Latn": "नमस्कार तुम्ही कसे आहात धन्यवाद",
        "guj_Latn": "નમસ્તે તમે કેમ છો આભાર",
        "kan_Latn": "ನಮಸ್ಕಾರ ನೀವು ಹೇಗಿದ್ದೀರಿ ಧನ್ಯವಾದಗಳು",
        "mal_Latn": "നമസ്കാരം നിങ്ങൾക്ക് സുഖമാണോ നന്ദി",
        "pan_Latn": "ਸਤ ਸ੍ਰੀ ਅਕਾਲ ਤੁਸੀਂ ਕਿਵੇਂ ਹੋ ਧੰਨਵਾਦ",
        "nep_Latn": "नमस्ते तपाईंलाई कस्तो छ धन्यवाद",
        "ori_Latn": "ନମସ୍କାର ଆପଣ କେମିତି ଅଛନ୍ତି ଧନ୍ୟବାଦ",
        "asm_Latn": "নমস্কাৰ আপুনি কেনে আছে ধন্যবাদ",
        "sin_Latn": "ආයුබෝවන් කොහොමද ස්තුතියි",
        "ara_Latn": "السلام عليكم كيف الحال",
        "fas_Latn": "سلام خوبی ممنون",
        "ell_Latn": "Καλημέρα τι κάνεις",
        "rus_Latn": "Привет, как дела?",
        "ukr_Latn": "Привіт, як справи?",
        "bul_Latn": "Здравей, как си?",
        "mkd_Latn": "Здраво како си многу благодарам",
    }
    assert set(samples.keys()) == set(V1_CORE_ROMANIZED_LABELS)
    for lbl, txt in samples.items():
        out = romanize_sample(txt, lbl, rng)
        assert len(out) >= 3, f"Empty romanization for {lbl}"
        assert any(c.isascii() and c.isalpha() for c in out), f"Non-Latin output for {lbl}: {out!r}"


def test_augment_generators() -> None:
    rng = random.Random(99)
    assert len(apply_leetspeak("hello world", rng, prob=1.0)) == 11
    assert len(apply_homoglyphs("hello", rng, prob=1.0)) == 5
    assert " " in apply_antspeak("hello", rng)
    cs = mix_code_switch("aaj mera office mein meeting hai", "I will call you later bro", rng)
    assert len(cs.split()) >= 4
    word_pool = ["finanzas", "suministros", "dostal", "mercado", "familia", "bonjour"]
    for _ in range(50):
        assert len(generate_zxx_sample(rng, word_pool=word_pool)) >= 3
        assert len(generate_und_sample(rng)) >= 1


def test_models_forward_dual_head_and_int8_parity(tmp_path: Path) -> None:
    text = "ni zai gan ma ne?"
    hids = extract_hash_ids(text, num_buckets=2048)
    h_t = torch.tensor(hids, dtype=torch.long)
    off_t = torch.tensor([0], dtype=torch.long)
    b_np = extract_byte_ids(text)
    assert b_np.shape == (DEFAULT_MAX_BYTES,)
    assert int(b_np[-1]) == BYTE_PAD_ID
    b_t = torch.from_numpy(b_np.astype(np.int64)).unsqueeze(0)
    st_t = torch.from_numpy(extract_struct_features(text)).unsqueeze(0)

    cnn_v2 = ByteCNNNet(
        byte_embed_dim=16,
        branch_channels=16,
        cnn_out_dim=32,
        hidden_dim=64,
        num_dilated_blocks=2,
        has_noise_head=True,
        norm_type="layernorm",
    ).eval()
    with torch.no_grad():
        logits, n_logit = cnn_v2.forward_with_aux(h_t, off_t, b_t, st_t)
        # Strict length-invariance check: unpadded L=17 must match padded L=192
        raw_b = text.encode("utf-8")
        b_short = torch.tensor(list(raw_b), dtype=torch.long).unsqueeze(0)
        logits_short, n_logit_short = cnn_v2.forward_with_aux(h_t, off_t, b_short, st_t)
    assert logits.shape == (1, NUM_CLASSES)
    assert n_logit is not None and n_logit.shape == (1,)
    assert n_logit_short is not None
    assert torch.allclose(logits, logits_short, atol=1e-4), f"Max diff: {(logits - logits_short).abs().max().item()}"
    assert torch.allclose(n_logit, n_logit_short, atol=1e-4)

    for model in (
        HashLinearNet(num_buckets=2048, embed_dim=32, hidden_dim=64, use_pad_bucket=True),
        HybridNet(num_buckets=2048, hash_dim=32, byte_embed_dim=16, branch_channels=16, cnn_out_dim=32, hidden_dim=64),
    ):
        model.eval()
        with torch.no_grad():
            out_l = model(h_t, off_t, b_t, st_t)
        assert out_l.shape == (1, NUM_CLASSES)
        assert torch.all(torch.isfinite(out_l))

    # Verify HashLinear FP32 (with pad bucket) vs pure-NumPy INT8 export logit parity
    m_hash = HashLinearNet(num_buckets=2048, embed_dim=32, hidden_dim=64, use_pad_bucket=True).eval()
    with torch.no_grad():
        fp32_logits = m_hash(h_t, off_t, b_t, st_t).squeeze(0).numpy()
    npz_path = tmp_path / "hash_int8.npz"
    export_hashlinear_int8(m_hash, npz_path, rel_thresh=0.35)
    adapter = LectHashInt8Adapter("test_int8", npz_path)
    adapter.load()
    int8_logits = adapter.compute_logits(text)
    assert np.allclose(fp32_logits, int8_logits, atol=5e-2), f"Max diff: {np.max(np.abs(fp32_logits - int8_logits))}"
    pred = adapter.predict_with_candidates("id1", text, ["zho_Latn", "eng_Latn"])
    assert pred.pred in ("zho_Latn", "eng_Latn")


def test_extract_hash_ids_power_of_two_guard() -> None:
    import pytest

    with pytest.raises(ValueError, match="power of two"):
        extract_hash_ids("hello world", num_buckets=1000)
    with pytest.raises(ValueError, match="power of two"):
        extract_hash_ids("hello world", num_buckets=0)


def test_compute_kd_loss_exact_lse_preserves_tail_mass() -> None:
    from train.train_ablation import compute_kd_loss_rows

    # Uniform teacher across 122 classes: top-16 holds only 16/122 of mass, tail holds 106/122.
    # Exact lumped (Top-16 + Tail) KL between uniform teacher and uniform student must be ~0,
    # and true teacher top-1 probability must be 1/122 (not 1/16!).
    t_full = torch.zeros(2, NUM_CLASSES, dtype=torch.float32)
    s_full = torch.zeros(2, NUM_CLASSES, dtype=torch.float32)
    tau = 2.0
    top_v, top_i = torch.topk(t_full, k=16, dim=1)
    lse_t1 = torch.logsumexp(t_full, dim=1)
    lse_tau = torch.logsumexp(t_full / tau, dim=1)

    kd_exact, top1_p = compute_kd_loss_rows(
        s_full,
        top_i,
        top_v,
        kd_temp=tau,
        t_lse_t1=lse_t1,
        t_lse_tau=lse_tau,
        cached_tau=tau,
    )
    assert torch.allclose(kd_exact, torch.zeros_like(kd_exact), atol=1e-5)
    assert torch.allclose(top1_p, torch.full_like(top1_p, 1.0 / NUM_CLASSES), atol=1e-5)

    # Non-uniform teacher: student matching teacher logits yields ~0 KL; mismatched student yields >0 KL
    rng_t = torch.Generator().manual_seed(42)
    t_logits = torch.randn(4, NUM_CLASSES, generator=rng_t) * 2.0
    tv, ti = torch.topk(t_logits, k=16, dim=1)
    l1 = torch.logsumexp(t_logits, dim=1)
    lt = torch.logsumexp(t_logits / tau, dim=1)
    kd_same, tp1 = compute_kd_loss_rows(t_logits, ti, tv, kd_temp=tau, t_lse_t1=l1, t_lse_tau=lt, cached_tau=tau)
    kd_diff, _ = compute_kd_loss_rows(-t_logits, ti, tv, kd_temp=tau, t_lse_t1=l1, t_lse_tau=lt, cached_tau=tau)
    assert torch.allclose(kd_same, torch.zeros_like(kd_same), atol=1e-4)
    assert torch.all(kd_diff > 0.5)
    expected_tp1 = torch.softmax(t_logits, dim=1).max(dim=1).values
    assert torch.allclose(tp1, expected_tp1, atol=1e-5)


def test_doc_disjoint_split_and_tiny_class_guard() -> None:
    from train.data_pipeline import split_dev_select_cal, split_rows_doc_disjoint

    # Paragraphs sharing doc_id must NEVER split across dev and train
    rows = [{"text": f"doc {d} para {p}", "src": "hplt2", "doc_id": f"d{d}"} for d in range(30) for p in range(4)]
    dev_r, tr_r = split_rows_doc_disjoint(rows, dev_ratio=0.15, rng=random.Random(7))
    dev_docs = {r["doc_id"] for r in dev_r}
    tr_docs = {r["doc_id"] for r in tr_r}
    assert dev_docs and tr_docs
    assert dev_docs.isdisjoint(tr_docs)

    # Tiny class (<= 40 rows) must keep >= 80% in train and never leave train empty
    tiny = [{"text": f"line {i}", "src": "opus100"} for i in range(15)]
    dev_t, tr_t = split_rows_doc_disjoint(tiny, dev_ratio=0.025, rng=random.Random(7))
    assert len(tr_t) >= 12
    assert len(dev_t) + len(tr_t) == 15

    singleton = [{"text": "only one", "src": "opus100"}]
    dev_s, tr_s = split_rows_doc_disjoint(singleton, dev_ratio=0.025, rng=random.Random(7))
    assert len(dev_s) == 0 and len(tr_s) == 1

    # Dev select/cal split is stratified ~50/50 and disjoint
    dev_recs = [{"text": f"s{i}", "label": "eng_Latn", "kind": "native"} for i in range(20)]
    vs, vc = split_dev_select_cal(dev_recs, seed=11)
    assert len(vs) == 10 and len(vc) == 10
    assert {r["text"] for r in vs}.isdisjoint({r["text"] for r in vc})


def test_export_single_dilated_block_and_small_label_eval(tmp_path: Path) -> None:
    from train.eval_adapter import LectTorchAdapter, _prediction_from_logits
    from train.export_lect import export_lect_bundle
    from train.script_guard import V1_LABELS_ORDERED

    # 1. Small 2-class label set must not crash argpartition, and noise candidate is never reliable
    pred2 = _prediction_from_logits("s1", np.array([2.0, 0.5], dtype=np.float32), ["eng_Latn", "fra_Latn"], 0.5)
    assert pred2.pred == "eng_Latn" and len(pred2.top_k) == 2
    pred_noise = _prediction_from_logits(
        "s2", np.array([0.1, 4.0], dtype=np.float32), ["eng_Latn", "zxx_Zxxx"], 0.5, candidates=["zxx_Zxxx"]
    )
    assert pred_noise.pred == "zxx_Zxxx" and pred_noise.is_reliable is False
    pred_miss = _prediction_from_logits(
        "s3", np.array([2.0, 0.5], dtype=np.float32), ["eng_Latn", "fra_Latn"], 0.5, candidates=["deu_Latn"]
    )
    assert pred_miss.pred is None and pred_miss.is_reliable is False

    # 2. Single-block LayerNorm ByteCNN exports cleanly and matches homoglyph-normalized logits
    s1 = HashLinearNet(num_buckets=1024, embed_dim=16, hidden_dim=32, use_pad_bucket=True).eval()
    s2 = ByteCNNNet(
        byte_embed_dim=16,
        branch_channels=16,
        cnn_out_dim=32,
        hidden_dim=32,
        num_dilated_blocks=1,
        has_noise_head=True,
        norm_type="layernorm",
    ).eval()
    s1_pt = tmp_path / "s1.pt"
    s2_pt = tmp_path / "s2.pt"
    torch.save(
        {
            "config": s1.config_dict(),
            "state_dict": s1.state_dict(),
            "labels": list(V1_LABELS_ORDERED),
            "temperature": 1.0,
            "rel_thresh": 0.3,
        },
        s1_pt,
    )
    torch.save(
        {
            "config": s2.config_dict(),
            "state_dict": s2.state_dict(),
            "labels": list(V1_LABELS_ORDERED),
            "temperature": 1.0,
            "rel_thresh": 0.3,
            "noise_thresh": 0.5,
        },
        s2_pt,
    )
    out_bundle = tmp_path / "test_blk1.lect"
    meta = export_lect_bundle(s1_pt, out_bundle, stage1_quant="u4", stage2_pt=s2_pt)
    assert out_bundle.exists() and meta["has_stage2"] is True

    ad = LectTorchAdapter("test_s2", s2_pt)
    ad.load()
    l_ascii, _ = ad.compute_logits_and_noise("Hello world")
    l_homo, _ = ad.compute_logits_and_noise("H\u03b5llo world")
    assert np.allclose(l_ascii, l_homo, atol=1e-5)


def test_ingest_v05_strict_canary_and_script_guard(tmp_path: Path) -> None:
    import json
    import zipfile

    import pytest

    from bench.decontam import DecontamIndex
    from train.ingest_gemini_outputs_v05 import ingest_v05

    priv_dir = tmp_path / "private"
    priv_dir.mkdir()
    private_meta = {
        "c1": {"kind": "canary", "shard": "aud_00", "gold_label": "hrv_Latn", "text": "svjezi kruh i mlijeko"},
        "c2": {"kind": "canary", "shard": "aud_00", "gold_label": "srp_Latn", "text": "hleb i mleko voz"},
        "r1": {"kind": "audit", "shard": "aud_00", "raw_label": "hrv_Latn", "src": "opus100", "text": "gde si brate"},
    }
    (priv_dir / "wave1_private_manifest.json").write_text(json.dumps(private_meta), encoding="utf-8")

    dc_path = tmp_path / "decontam.json.zst"
    dc = DecontamIndex()
    dc.add_text("blocked eval text")
    dc.save(dc_path)

    # 1. Missing 1 canary must abort BEFORE creating any output files
    bad_zip = tmp_path / "missing_canary.zip"
    with zipfile.ZipFile(bad_zip, "w") as zf:
        zf.writestr(
            "outputs/audit/aud_00.jsonl",
            json.dumps({"id": "c1", "label": "hrv_Latn", "confidence": "high"}) + "\n",
        )
    out_abort = tmp_path / "out_abort"
    with pytest.raises(RuntimeError, match="Canary QA FAILED"):
        ingest_v05(bad_zip, private_root=priv_dir, out_dir=out_abort, decontam_path=dc_path)
    assert not out_abort.exists()

    # 2. Oversized ZIP entry must be rejected by bounded reader
    with pytest.raises(ValueError, match="exceeds"):
        ingest_v05(bad_zip, private_root=priv_dir, out_dir=out_abort, decontam_path=dc_path, max_entry_bytes=16)

    # 3. Local 6-wave directory: valid canaries + Wave 5 Hangul loanword check + Wave 6 entity check
    work_dir = tmp_path / "work"
    (work_dir / "wave1" / "out").mkdir(parents=True)
    (work_dir / "wave1" / "in").mkdir(parents=True)
    # Input files under in/ must be ignored by ingester
    (work_dir / "wave1" / "in" / "aud_00.jsonl").write_text(
        json.dumps({"id": "c1", "text": "ignored input"}) + "\n", encoding="utf-8"
    )
    (work_dir / "wave1" / "out" / "aud_00.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"id": "c1", "label": "hrv_Latn", "confidence": "high"}),
                json.dumps({"id": "c2", "label": "srp_Latn", "confidence": "high"}),
                json.dumps({"id": "r1", "label": "srp_Latn", "confidence": "high"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (work_dir / "wave5" / "out").mkdir(parents=True)
    (work_dir / "wave5" / "out" / "loan_02.jsonl").write_text(
        "\n".join(
            [
                json.dumps({"text": "GitHub PR 리뷰 부탁드립니다", "label": "kor_Hang"}),
                json.dumps({"text": "pure english text no hangul", "label": "kor_Hang"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    (work_dir / "wave6" / "out").mkdir(parents=True)
    (work_dir / "wave6" / "out" / "clean_ent_05.jsonl").write_text(
        json.dumps({"text": "订单 #8841 金额 299 元请发至 cs@demo.cn", "label": "zho_Hans"}) + "\n",
        encoding="utf-8",
    )
    out_ok = tmp_path / "out_ok"
    rep = ingest_v05(work_dir, private_root=priv_dir, out_dir=out_ok, decontam_path=dc_path)
    assert rep["wave1_canary"]["qa"] == "2/2"
    assert rep["wave1_dirty_excluded"] == 1
    assert rep["wave5_mixed_clean"] == 1
    assert rep["wave5_mixed_dropped"].get("bad_script") == 1
    assert rep["wave6_clean"] == 1

