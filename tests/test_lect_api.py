"""Tests for the zero-dependency native Rust `lect` Python API and parity guarantees."""

from __future__ import annotations

import hashlib
import http.server
import json
import math
import os
import pickle
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest

import lect
from lect._core import casefold_py, normalize_homoglyphs_py
from lect.aliases import LabelResolver
from lect.cli import main as cli_main
from lect.download import MODEL_SPECS, ModelSpec, build_mirror_urls, cache_dir, download_model


def _locate_test_bundle() -> Path | None:
    env_p = os.environ.get("LECT_MODEL_PATH")
    candidates = [
        Path(env_p) if env_p else None,
        Path(__file__).resolve().parents[1] / "models" / "lect_v05.lect",
        cache_dir() / "lect_v05.lect",
    ]
    for p in candidates:
        if p is not None and p.is_file():
            return p
    return None


BUNDLE_PATH = _locate_test_bundle()
HAS_BUNDLE = BUNDLE_PATH is not None


def test_casefold_unicode_spot_checks() -> None:
    for sample in ("Straße", "İstanbul", "ΟΔΟΣ ς", "Привет МИР", "Hello\u00a0World\u2003Test", "µſ"):
        assert casefold_py(sample) == sample.casefold()


def test_homoglyph_restoration_and_safety() -> None:
    # Mixed-script Cyrillic/Greek/Fullwidth/Math spoofing restores cleanly
    assert normalize_homoglyphs_py("th\u0456s \u0456s \u0430 t\u0435st") == "this is a test"
    assert normalize_homoglyphs_py("\u041fp\u0438\u0432e\u0442 \u043a\u0430\u043a \u0434e\u043ba?") == "Привет как дела?"
    assert normalize_homoglyphs_py("\uff28\uff45\uff4c\uff4c\uff4f \uff11\uff12\uff13") == "Hello 123"
    assert normalize_homoglyphs_py("\U0001d407\U0001d41e\U0001d425\U0001d425\U0001d428") == "Hello"
    assert normalize_homoglyphs_py("h\u200be\u200bl\u00adl\ufeffo") == "hello"
    # Legitimate code-switching and Persian ZWNJ stay untouched
    assert normalize_homoglyphs_py("Я работаю в Google и с Python3") == "Я работаю в Google и с Python3"
    assert normalize_homoglyphs_py("می\u200cخواهم به خانه بروم") == "می\u200cخواهم به خانه بروم"


def test_alias_resolver() -> None:
    r = LabelResolver(
        [
            "eng_Latn", "fra_Latn", "por_Latn", "ind_Latn", "jav_Latn", "tso_Latn",
            "zho_Hans", "zho_Hant", "yue_Hant", "zho_Latn",
            "jpn_Jpan", "jpn_Latn", "hin_Deva", "hin_Latn", "ara_Arab", "ara_Latn",
            "msa_Latn", "nob_Latn", "nno_Latn", "srp_Cyrl", "srp_Latn",
        ]
    )
    assert r.resolve_one("en") == ["eng_Latn"]
    assert r.resolve_one("en-US") == ["eng_Latn"]
    assert r.resolve_one("pt-BR") == ["por_Latn"]
    assert r.resolve_one("ja-JP") == ["jpn_Jpan"]
    assert r.resolve_one("zh-CN") == ["zho_Hans"]
    assert r.resolve_one("zh-TW") == ["zho_Hant"]
    assert r.resolve_one("zh-Hant-TW") == ["zho_Hant"]
    assert r.resolve_one("sr-Latn") == ["srp_Latn"]
    assert r.resolve_one("sr-Cyrl-RS") == ["srp_Cyrl"]
    assert r.resolve_one("zh") == ["zho_Hans", "zho_Hant"]
    assert r.resolve_one("jv") == ["jav_Latn"]
    assert r.resolve_one("jw") == ["jav_Latn"]
    assert r.resolve_one("in") == ["ind_Latn"]
    assert r.resolve_one("ts") == ["tso_Latn"]
    assert r.resolve_one("en-notavalidsubtag") == []
    assert r.resolve_one("pinyin") == ["zho_Latn"]
    assert r.resolve_one("romaji") == ["jpn_Latn"]
    assert r.resolve_one("hinglish") == ["hin_Latn"]
    assert r.resolve_one("arabizi") == ["ara_Latn"]
    assert r.resolve_one("zsm_Latn") == ["msa_Latn"]
    assert r.resolve_candidates(["en-US", "fr", "pinyin"]) == ["eng_Latn", "fra_Latn", "zho_Latn"]
    priors = r.resolve_priors({"en": 0.6, "zh": 0.4})
    assert pytest.approx(priors["eng_Latn"]) == 0.6
    assert pytest.approx(priors["zho_Hans"]) == 0.2
    assert pytest.approx(priors["zho_Hant"]) == 0.2
    with pytest.raises(ValueError, match="finite"):
        r.resolve_priors({"en": math.inf})
    with pytest.raises(ValueError, match="finite"):
        r.resolve_priors({"en": math.nan})


@pytest.mark.skipif(not HAS_BUNDLE, reason="models/lect_v05.lect not built")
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

    # v0.2-v0.5 short mixed-script dev/chat, Arabizi, homoglyph, antspeak, & real-world regression guards
    assert det.detect("看下 log 里的错误").label == "zho_Hans"
    assert det.detect("git pushできないんだけど").label == "jpn_Jpan"
    assert det.detect("3amel eh ya sa7bi").label == "ara_Latn"
    assert det.detect("sho r2yk bhalktab?").label == "ara_Latn"
    assert det.detect("fraise (12%), framboise (10%)").label == "fra_Latn"
    assert det.detect("In den Warenkorb").label == "deu_Latn"
    assert det.detect("Stairway to Heaven").label == "eng_Latn"
    assert det.detect("ايه ده؟").label == "ara_Arab"
    assert det.detect("معرفش.").label == "ara_Arab"
    assert det.detect("th\u0456s \u0456s \u0430 t\u0435st of mixed homoglyphs").label == "eng_Latn"
    assert det.detect("H e l l o  w o r l d  h o w  a r e  y o u").label == "eng_Latn"
    assert det.detect("W e a r e g o i n g t o t h e p a r k t o d a y w i t h o u r f r i e n d s").label == "eng_Latn"

    # Noise abstention (bare domain, bare email, numeric date, license plate, code / SQL)
    for noise_txt in (
        "suministros.finanzas.es",
        "kevin71@hotmail.com",
        "31.05",
        "4YR 531",
        "def parse_cfg(x: list[int]) -> float: return sum(x) / max(len(x), 1)",
        "SELECT user_id, COUNT(*) FROM events WHERE status = 200 GROUP BY 1;",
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


@pytest.mark.skipif(not HAS_BUNDLE, reason="models/lect_v05.lect not built")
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


def test_mirror_url_building(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("LECT_MIRROR_URLS", raising=False)
    monkeypatch.delenv("HF_ENDPOINT", raising=False)
    urls = build_mirror_urls("lect_v05.lect")
    assert urls[0].startswith("https://huggingface.co/LiJiaHua1024/lect/resolve/main/")
    assert urls[1].startswith("https://github.com/LiJiaHua1024/lect/releases/download/")

    monkeypatch.setenv("HF_ENDPOINT", "https://hf-mirror.com/")
    urls_cn = build_mirror_urls("lect_v05.lect")
    assert urls_cn[0] == "https://hf-mirror.com/LiJiaHua1024/lect/resolve/main/lect_v05.lect"

    monkeypatch.setenv("LECT_MIRROR_URLS", "https://intranet.corp/models")
    assert build_mirror_urls("lect_v05.lect") == ["https://intranet.corp/models/lect_v05.lect"]


def test_downloader_mirror_fallback_and_sha256_verification(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"LECT_FAKE_BUNDLE_PAYLOAD_1234567890"
    good_sha = hashlib.sha256(payload).hexdigest()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/bad_404":
                self.send_response(404)
                self.end_headers()
            elif self.path == "/corrupt":
                self.send_response(200)
                self.send_header("Content-Length", "10")
                self.end_headers()
                self.wfile.write(b"0123456789")
            elif self.path == "/good":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setitem(
            MODEL_SPECS,
            "default",
            ModelSpec("default", "fake.lect", good_sha, len(payload)),
        )
        base = f"http://127.0.0.1:{port}"
        # Fails on 404 and corrupt SHA-256, succeeds cleanly on third mirror
        out = download_model(
            "default",
            dest_dir=tmp_path,
            mirror_urls=[f"{base}/bad_404", f"{base}/corrupt", f"{base}/good"],
        )
        assert out == tmp_path / "fake.lect"
        assert out.read_bytes() == payload

        # Subsequent call hits cache without needing working mirrors
        cached = download_model("default", dest_dir=tmp_path, mirror_urls=[f"{base}/bad_404"])
        assert cached == out

        # All mirrors failing raises RuntimeError and leaves no stray .tmp files
        bad_dir = tmp_path / "fail_case"
        with pytest.raises(RuntimeError, match="Failed to download"):
            download_model("default", dest_dir=bad_dir, mirror_urls=[f"{base}/corrupt"])
        assert not list(bad_dir.glob("*.tmp*"))
    finally:
        srv.shutdown()
        srv.server_close()


def test_downloader_enforces_size_limit_url_scheme_and_concurrency(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"LECT_SAFE_BUNDLE_" * 100
    good_sha = hashlib.sha256(payload).hexdigest()

    class _Handler(http.server.BaseHTTPRequestHandler):
        def do_GET(self) -> None:
            if self.path == "/huge_header":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload) + 1024))
                self.end_headers()
                self.wfile.write(payload + b"x" * 1024)
            elif self.path == "/huge_stream":
                # No Content-Length header; streams past size_bytes
                self.send_response(200)
                self.end_headers()
                self.wfile.write(payload + b"overflow")
            elif self.path == "/good":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setitem(
            MODEL_SPECS,
            "default",
            ModelSpec("default", "safe.lect", good_sha, len(payload)),
        )
        base = f"http://127.0.0.1:{port}"

        # Reject non-HTTP(S) URL schemes
        with pytest.raises(RuntimeError, match="Unsupported download URL"):
            download_model("default", dest_dir=tmp_path / "scheme", mirror_urls=["file:///etc/passwd"])

        # Reject oversized Content-Length and oversized streaming body without Content-Length
        for ep in ("/huge_header", "/huge_stream"):
            d = tmp_path / ep.lstrip("/")
            with pytest.raises(RuntimeError, match="exceeds limit|exceeded maximum allowed size"):
                download_model("default", dest_dir=d, mirror_urls=[f"{base}{ep}"])
            assert not (d / "safe.lect").exists()
            assert not list(d.glob("*.tmp*"))

        # Concurrent multi-threaded downloads into the same directory never collide on temp files
        conc_dir = tmp_path / "concurrent"

        def _fetch(_: int) -> Path:
            return download_model("default", dest_dir=conc_dir, force=True, mirror_urls=[f"{base}/good"])

        with ThreadPoolExecutor(max_workers=8) as ex:
            paths = list(ex.map(_fetch, range(8)))
        assert all(p == conc_dir / "safe.lect" for p in paths)
        assert (conc_dir / "safe.lect").read_bytes() == payload
        assert not list(conc_dir.glob("*.tmp*"))
    finally:
        srv.shutdown()
        srv.server_close()


def test_resolve_model_path_rejects_cwd_hijack_and_tampered_cache(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    valid_bytes = b"LECT_VERIFIED_BYTES_0123456789"
    valid_sha = hashlib.sha256(valid_bytes).hexdigest()
    fname = "audit_test.lect"

    monkeypatch.delenv("LECT_MODEL_PATH", raising=False)
    monkeypatch.setitem(
        MODEL_SPECS,
        "default",
        ModelSpec("default", fname, valid_sha, len(valid_bytes)),
    )

    cache_root = tmp_path / "cache"
    cache_root.mkdir()
    monkeypatch.setenv("LECT_CACHE_DIR", str(cache_root))

    # 1. Ambient CWD models/<fname> must NEVER be picked up, even with valid bytes
    cwd_root = tmp_path / "untrusted_cwd"
    (cwd_root / "models").mkdir(parents=True)
    (cwd_root / "models" / fname).write_bytes(valid_bytes)
    monkeypatch.chdir(cwd_root)
    with pytest.raises(FileNotFoundError):
        lect.resolve_model_path(auto_download=False)

    # 2. Tampered file in cache_dir must be rejected when auto_download=False
    cached = cache_root / fname
    cached.write_bytes(b"TAMPERED_PAYLOAD_NOT_THE_MODEL")
    with pytest.raises(ValueError, match="integrity verification failed"):
        lect.resolve_model_path(auto_download=False)

    # 3. Valid cached file passes SHA-256 + size check
    cached.write_bytes(valid_bytes)
    assert lect.resolve_model_path(auto_download=False) == cached

    # 4. Explicit model_path with expected_sha256 verifies digest
    explicit = tmp_path / "pinned.lect"
    explicit.write_bytes(valid_bytes)
    assert lect.resolve_model_path(explicit, expected_sha256=valid_sha) == explicit
    with pytest.raises(ValueError, match="SHA-256 checksum mismatch"):
        lect.resolve_model_path(explicit, expected_sha256="0" * 64)


@pytest.mark.skipif(not HAS_BUNDLE, reason="models/lect_v05.lect not built")
def test_cli_detect_json_info_and_subcommand_disambiguation(capsys: pytest.CaptureFixture[str]) -> None:
    rc = cli_main(["--json", "--model", str(BUNDLE_PATH), "ni zai gan ma ne"])
    assert rc == 0
    data = json.loads(capsys.readouterr().out)
    assert data["label"] == "zho_Latn"
    assert data["is_romanized"] is True

    # Multi-word sentence starting with "download" must run detection, not download subcommand
    rc2 = cli_main(["--json", "--model", str(BUNDLE_PATH), "download", "the", "report", "please"])
    assert rc2 == 0
    data2 = json.loads(capsys.readouterr().out)
    assert data2["label"] == "eng_Latn"

    rc3 = cli_main(["info", "--model", str(BUNDLE_PATH)])
    assert rc3 == 0
    out3 = capsys.readouterr().out
    assert "lect-v05" in out3 and "122 classes" in out3

    rc4 = cli_main(
        [
            "--segments",
            "--json",
            "--model",
            str(BUNDLE_PATH),
            "Hello world, this is English. Bonjour tout le monde. 今天天气真好。",
        ]
    )
    assert rc4 == 0
    segs_json = json.loads(capsys.readouterr().out)
    assert [s["iso639_1"] for s in segs_json] == ["en", "fr", "zh"]


@pytest.mark.skipif(not HAS_BUNDLE, reason="models/lect_v05.lect not built")
def test_native_detection_metadata_parity_and_parallel_batch() -> None:
    from lect._core import NativeEngine
    from lect.types import ISO639_3_TO_1, ROMANIZED_LABELS, SPECIAL_LABELS, split_label

    det = lect.Detector(BUNDLE_PATH)
    eng = NativeEngine(BUNDLE_PATH)

    # Exhaustive 122-label metadata parity between Rust PyLabelMeta and Python types.py tables
    for lbl in det.labels:
        lang, script = split_label(lbl)
        cand = lect.Candidate.from_raw(lbl, 0.75)
        assert cand.label == lbl
        assert cand.language == lang
        assert cand.script == script
        assert cand.iso639_1 == ISO639_3_TO_1.get(lang)
        assert cand.is_romanized == (lbl in ROMANIZED_LABELS)
        d_raw = lect.Detection.from_core((lbl, 0.75, True, False, [(lbl, 0.75)]))
        assert d_raw.label == lbl
        assert d_raw.iso639_1 == ISO639_3_TO_1.get(lang)
        assert d_raw.is_romanized == (lbl in ROMANIZED_LABELS)
        assert d_raw.is_noise == (lbl in SPECIAL_LABELS)

    # Native frozen Detection == Detection.from_core, repr parity, and immutability
    sample = "Hold on, I will be right back in five minutes."
    r_obj = det.detect(sample)
    r_core = lect.Detection.from_core(eng.detect(sample))
    assert r_obj == r_core
    assert r_obj.top_k == r_core.top_k
    assert repr(r_obj) == repr(r_core)
    with pytest.raises(AttributeError):
        r_obj.label = "fra_Latn"  # type: ignore[misc]

    # Parallel Rayon batch path (>= 64 items) matches single detect() bit-for-bit, including generator input
    batch_texts = [
        "Hold on, I will be right back in five minutes.",
        "今天天气不错，晚上一起去吃火锅吗？",
        "ni zai gan ma ne, deng wo yi xia",
        "chotto matte kudasai, ima ikimasu",
        "SELECT user_id, COUNT(*) FROM events WHERE status = 200;",
        "th\u0456s \u0456s \u0430 t\u0435st of mixed homoglyphs",
        "Bonjour tout le monde, comment allez-vous aujourd'hui ?",
        "Привет, как дела? Что делаешь сегодня?",
    ] * 16  # 128 items -> triggers Rayon parallel execution in both fast and auto modes
    for mode in ("fast", "auto"):
        single = [det.detect(t, mode=mode) for t in batch_texts]
        batched = det.detect_batch((t for t in batch_texts), mode=mode)
        assert batched == single

    # Pickle round-trip for Detection and Candidate
    assert pickle.loads(pickle.dumps(r_obj)) == r_obj
    assert pickle.loads(pickle.dumps(r_obj.top_k[0])) == r_obj.top_k[0]


@pytest.mark.skipif(not HAS_BUNDLE, reason="models/lect_v05.lect not built")
def test_empty_whitespace_candidates_priors_and_surrogates() -> None:
    assert BUNDLE_PATH is not None
    det = lect.Detector(BUNDLE_PATH)

    # Empty, whitespace-only, and zero-width-only inputs must abstain cleanly (never hau_Latn)
    for blank in ("", "   ", "\t\n\r", "\xa0\u2003", "\u200b\ufeff"):
        for mode in ("auto", "fast"):
            res = det.detect(blank, mode=mode)
            assert res.label == "und_Zyyy"
            assert res.is_noise is True
            assert res.is_reliable is False

    # BCP-47 candidates resolve properly
    r_bcp = det.detect("Hello world, how are you?", candidates=["en-US", "fr"])
    assert r_bcp.label == "eng_Latn"

    # Candidates including noise class apply Stage-2 noise fusion and never mark noise reliable
    r_sql_cands = det.detect("SELECT user_id, COUNT(*) FROM events WHERE status = 200;", candidates=["en", "fr", "zxx_Zxxx"])
    assert r_sql_cands.label == "zxx_Zxxx"
    assert r_sql_cands.is_noise is True
    assert r_sql_cands.is_reliable is False

    r_only_zxx = det.detect("SELECT * FROM t;", candidates=["zxx_Zxxx"])
    assert r_only_zxx.label == "zxx_Zxxx"
    assert r_only_zxx.is_noise is True
    assert r_only_zxx.is_reliable is False

    # Empty or unresolvable candidate lists must raise ValueError (never fail-open)
    with pytest.raises(ValueError, match="non-empty"):
        det.detect("hello world", candidates=[])
    with pytest.raises(ValueError, match="None of the provided candidates"):
        det.detect("hello world", candidates=["xx", "not-a-lang"])

    # Non-finite priors raise ValueError
    with pytest.raises(ValueError, match="finite"):
        det.detect("hello world", priors={"en": math.inf})
    with pytest.raises(ValueError, match="finite"):
        det.detect("hello world", priors={"en": math.nan})

    # Lone UTF-16 surrogates do not crash detect() or detect_batch()
    dirty = "Hello world \ud800 how are you today?"
    assert det.detect(dirty).label == "eng_Latn"
    batch_dirty = det.detect_batch(["Bonjour le monde", dirty, "ni zai gan ma ne"])
    assert [x.label for x in batch_dirty] == ["fra_Latn", "eng_Latn", "zho_Latn"]

    # Requesting mode="stage2" on a Stage-1-only bundle raises ValueError
    fast_path = Path(__file__).resolve().parents[1] / "models" / "lect_v05_fast.lect"
    if fast_path.is_file():
        fast_det = lect.Detector(fast_path)
        with pytest.raises(ValueError, match="Stage-2"):
            fast_det.detect("hello world", mode="stage2")


def test_downloader_redirect_validation_incomplete_read_and_verify_pin(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    payload = b"LECT_REDIRECT_AND_FALLBACK_PAYLOAD"
    good_sha = hashlib.sha256(payload).hexdigest()

    class _Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"

        def do_GET(self) -> None:
            if self.path == "/redir_ftp":
                self.send_response(302)
                self.send_header("Location", "ftp://127.0.0.1/evil.lect")
                self.send_header("Content-Length", "0")
                self.end_headers()
            elif self.path == "/truncated":
                # Claim 200 bytes then close early -> triggers http.client.IncompleteRead
                self.send_response(200)
                self.send_header("Content-Length", "200")
                self.end_headers()
                self.wfile.write(b"partial")
                self.wfile.flush()
                self.close_connection = True
            elif self.path == "/good":
                self.send_response(200)
                self.send_header("Content-Length", str(len(payload)))
                self.end_headers()
                self.wfile.write(payload)
            else:
                self.send_response(404)
                self.send_header("Content-Length", "0")
                self.end_headers()

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    srv = http.server.ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    port = srv.server_address[1]
    th = threading.Thread(target=srv.serve_forever, daemon=True)
    th.start()
    try:
        monkeypatch.setitem(
            MODEL_SPECS,
            "default",
            ModelSpec("default", "redir.lect", good_sha, len(payload)),
        )
        base = f"http://127.0.0.1:{port}"

        # 302 redirect to ftp:// must be rejected even with verify=False
        with pytest.raises(RuntimeError, match="Unsupported download URL"):
            download_model("default", dest_dir=tmp_path / "r1", verify=False, mirror_urls=[f"{base}/redir_ftp"])

        # IncompleteRead on mirror 1 must cleanly fall back to healthy mirror 2
        out = download_model(
            "default",
            dest_dir=tmp_path / "r2",
            mirror_urls=[f"{base}/truncated", f"{base}/good"],
        )
        assert out.read_bytes() == payload

        # Explicit expected_sha256 is enforced even if verify=False on auto-discovered cache
        cache_root = tmp_path / "r3_cache"
        cache_root.mkdir()
        (cache_root / "redir.lect").write_bytes(payload)
        monkeypatch.delenv("LECT_MODEL_PATH", raising=False)
        monkeypatch.setenv("LECT_CACHE_DIR", str(cache_root))
        with pytest.raises(ValueError, match="integrity verification failed"):
            lect.resolve_model_path(auto_download=False, verify=False, expected_sha256="0" * 64)
    finally:
        srv.shutdown()
        srv.server_close()


def test_cli_missing_explicit_model_returns_nonzero(tmp_path: Path) -> None:
    rc = cli_main(["info", "--model", str(tmp_path / "nonexistent.lect")])
    assert rc == 1


@pytest.mark.skipif(not HAS_BUNDLE, reason="models/lect_v05.lect not built")
def test_verified_single_handle_long_doc_and_detect_segments(tmp_path: Path) -> None:
    assert BUNDLE_PATH is not None
    good_sha = MODEL_SPECS["default"].sha256

    # 1. Single-handle Rust SHA-256 verification (valid succeeds, wrong digest fails)
    det = lect.Detector(BUNDLE_PATH, expected_sha256=good_sha)
    assert det.detect("ni zai gan ma ne").label == "zho_Latn"

    with pytest.raises(ValueError, match="SHA-256"):
        lect.Detector(BUNDLE_PATH, expected_sha256="0" * 64)

    bad_copy = tmp_path / "tampered.lect"
    raw = bytearray(BUNDLE_PATH.read_bytes())
    raw[-1] ^= 0x01
    bad_copy.write_bytes(raw)
    with pytest.raises(ValueError, match="SHA-256"):
        lect.Detector(bad_copy, expected_sha256=good_sha)

    # 2. Long-document multi-window sampling keeps calibrated confidence high
    para = (
        "The Mediterranean Sea is connected to the Atlantic Ocean and surrounded by the Mediterranean Basin. "
        "Throughout history, maritime trade routes across coastal cities shaped navigation, architecture, "
        "and regional cuisine for centuries while scientists continue to study marine currents and climate patterns. "
    )
    long_doc = para * 55  # ~16.5 KB English document
    r_fast = det.detect(long_doc, mode="fast")
    assert r_fast.label == "eng_Latn" and r_fast.prob > 0.70 and r_fast.is_reliable
    r_auto = det.detect(long_doc, mode="auto")
    assert r_auto.label == "eng_Latn" and r_auto.prob > 0.75 and r_auto.is_reliable

    # Even repetitive technical prose stays reliable (v0.4.3 single-pass collapsed to prob=0.08)
    tech_rep = (
        "Language identification in production pipelines must handle both short chat messages "
        "and long technical articles without losing confidence calibration or wasting milliseconds "
        "normalizing megabytes of text. "
    ) * 80
    r_tech = det.detect(tech_rep, mode="auto")
    assert r_tech.label == "eng_Latn" and r_tech.prob > 0.50 and r_tech.is_reliable

    long_sql = "SELECT user_id, COUNT(*) AS cnt FROM telemetry_events WHERE status = 200 GROUP BY user_id;\n" * 40
    r_sql = det.detect(long_sql)
    assert r_sql.is_noise and not r_sql.is_reliable

    # 3. Native multi-language span segmentation (`detect_segments`)
    assert det.detect_segments("") == []
    assert det.detect_segments("   \n\t  ") == []

    mono = "This is a straightforward English paragraph. Every single sentence here stays in English."
    mono_segs = det.detect_segments(mono)
    assert len(mono_segs) == 1
    assert mono_segs[0].iso639_1 == "en"
    assert mono[mono_segs[0].start : mono_segs[0].end] == mono_segs[0].text

    mixed = (
        "Hello world, this is an English introduction. "
        "Bonjour tout le monde, comment allez-vous aujourd'hui? "
        "今天天气真好，我们去公园散步吧。"
    )
    segs = det.detect_segments(mixed)
    assert len(segs) == 3, f"Expected 3 segments, got {segs!r}"
    assert [s.iso639_1 for s in segs] == ["en", "fr", "zh"]
    for s in segs:
        assert mixed[s.start : s.end] == s.text
        assert isinstance(s, lect.Segment)
        assert s.is_reliable and not s.is_noise

    # Embedded short brand token inside CJK stays fused as one Chinese segment
    cjk_embed = "我喜欢Rust语言，写起来非常快，运行效率也很高。"
    cjk_segs = det.detect_segments(cjk_embed)
    assert len(cjk_segs) == 1
    assert cjk_segs[0].label == "zho_Hans"

    # Code-mixed multiline document separates prose, SQL noise, and Cyrillic cleanly
    code_mixed = (
        "Please inspect the query below carefully.\n"
        "SELECT user_id, COUNT(*) FROM events WHERE status = 200;\n"
        "Привет, как у тебя сегодня дела?"
    )
    cm_segs = det.detect_segments(code_mixed)
    assert len(cm_segs) == 3, f"Expected 3 code-mixed segments, got {cm_segs!r}"
    assert cm_segs[0].iso639_1 == "en"
    assert cm_segs[1].is_noise and not cm_segs[1].is_reliable
    assert cm_segs[2].iso639_1 == "ru"
    for s in cm_segs:
        assert code_mixed[s.start : s.end] == s.text

    # Frozen immutability, pickle round-trip, validation, parallel chunking, and module-level helper
    with pytest.raises(AttributeError):
        segs[0].label = "deu_Latn"  # type: ignore[misc]
    assert pickle.loads(pickle.dumps(segs[0])) == segs[0]
    assert [s.iso639_1 for s in lect.detect_segments(mixed)] == ["en", "fr", "zh"]

    with pytest.raises(ValueError, match="min_segment_chars"):
        det.detect_segments(mixed, min_segment_chars=0)
    with pytest.raises(ValueError, match="switch_penalty"):
        det.detect_segments(mixed, switch_penalty=-0.5)
    with pytest.raises(ValueError, match="switch_penalty"):
        det.detect_segments(mixed, switch_penalty=math.nan)

    # Multi-chunk document (>= 16 chunks) exercises Rayon parallel chunk scoring path cleanly
    long_multi = (mixed + "\n") * 10
    long_segs = det.detect_segments(long_multi)
    assert len(long_segs) == 30
    assert [s.iso639_1 for s in long_segs[:3]] == ["en", "fr", "zh"]
    for s in long_segs:
        assert long_multi[s.start : s.end] == s.text



