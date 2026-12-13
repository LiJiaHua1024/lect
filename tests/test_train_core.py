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
