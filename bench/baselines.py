"""Unified baseline detector adapters for LectBench.

Supports:
- eldc (v3 C library, 60 languages)
- lingua_high (lingua-py 2.2 full accuracy, 75 languages)
- lingua_low (lingua-py 2.2 low-accuracy/low-memory mode, 75 languages)
- fasttext_176_bin (Meta lid.176.bin, 176 languages, 126 MB)
- fasttext_176_ftz (Meta lid.176.ftz, 176 languages, 917 KB)
- openlid_v3 (HPLT/OpenLID-v3, 194 languages incl. zxx_Zxxx)
- glotlid_v3 (cis-lmu/glotlid model_v3.bin, 2100+ labels)
- py3langid (97 languages, normalized probabilities)
- langdetect (55 languages, deterministic seed=0)
"""

from __future__ import annotations

import os
from abc import ABC, abstractmethod
from pathlib import Path
from typing import Any

import requests
from huggingface_hub import hf_hub_download

from bench.metrics import Prediction
from bench.taxonomy import (
    ISO3_TO_ISO1,
    MACRO_LANG_MAP,
    NON_LATIN_NATIVE_LANGS,
    canonicalize_general,
    normalize_raw_label,
)

MODELS_DIR = Path(__file__).resolve().parent / "models"


def _is_romanized_candidate(label: str) -> bool:
    if not label.endswith("_Latn"):
        return False
    lang = label.split("_", 1)[0]
    return lang in NON_LATIN_NATIVE_LANGS or MACRO_LANG_MAP.get(lang, lang) in NON_LATIN_NATIVE_LANGS


def _download_file(url: str, dest: Path) -> Path:
    dest.parent.mkdir(parents=True, exist_ok=True)
    if dest.exists() and dest.stat().st_size > 0:
        return dest
    tmp = dest.with_suffix(dest.suffix + ".tmp")
    with requests.get(url, stream=True, timeout=120) as resp:
        resp.raise_for_status()
        with tmp.open("wb") as fh:
            for chunk in resp.iter_content(chunk_size=1 << 20):
                if chunk:
                    fh.write(chunk)
    os.replace(tmp, dest)
    return dest


class DetectorAdapter(ABC):
    name: str
    display_name: str
    supports_subset: bool = False
    model_size_mb: float | None = None

    @abstractmethod
    def load(self) -> None: ...

    @abstractmethod
    def supported_labels(self) -> set[str]: ...

    @abstractmethod
    def predict_one(self, sample_id: str, text: str) -> Prediction: ...

    def predict_with_candidates(
        self,
        sample_id: str,
        text: str,
        candidates: list[str],
    ) -> Prediction:
        """Predict restricting/re-ranking to given canonical candidate labels.

        Returns an explicit abstention (`pred=None`) if no candidate matches the model's
        ranked output, rather than returning an out-of-set prediction.
        """
        pred = self.predict_one(sample_id, text)
        cand_general = {canonicalize_general(c): c for c in candidates}
        cand_set = set(candidates)
        if not pred.top_k:
            if pred.pred in cand_set:
                return pred
            if pred.pred is not None:
                cg = canonicalize_general(pred.pred)
                if cg in cand_general and not _is_romanized_candidate(cand_general[cg]):
                    return Prediction(
                        sample_id=sample_id,
                        pred=cand_general[cg],
                        prob=pred.prob,
                        top_k=pred.top_k,
                        raw_label=pred.raw_label,
                    )
            return Prediction(sample_id=sample_id, pred=None, prob=0.0, top_k=pred.top_k, raw_label=pred.raw_label)
        for lbl, prob in pred.top_k:
            if lbl in cand_set:
                return Prediction(sample_id=sample_id, pred=lbl, prob=prob, top_k=pred.top_k, raw_label=pred.raw_label)
            cg = canonicalize_general(lbl)
            if cg in cand_general and not _is_romanized_candidate(cand_general[cg]):
                return Prediction(
                    sample_id=sample_id,
                    pred=cand_general[cg],
                    prob=prob,
                    top_k=pred.top_k,
                    raw_label=pred.raw_label,
                )
        return Prediction(sample_id=sample_id, pred=None, prob=0.0, top_k=pred.top_k, raw_label=pred.raw_label)


class EldcAdapter(DetectorAdapter):
    name = "eldc"
    display_name = "eldc 0.4.0 (C v3, 60 langs)"
    supports_subset = True

    def __init__(self) -> None:
        self._eldc: Any = None
        self._inst: Any = None
        self._subset_cache: dict[tuple[str, ...], Any] = {}

    def load(self) -> None:
        import eldc

        self._eldc = eldc
        eldc.init()
        self._inst = eldc.instance()
        self._inst.set_scheme("iso639-2t")
        self._inst.set_scores(10)
        pkg_dir = Path(eldc.__file__).resolve().parent
        total_bytes = sum(p.stat().st_size for p in pkg_dir.rglob("*") if p.is_file())
        self.model_size_mb = round(total_bytes / (1024 * 1024), 2)

    def supported_labels(self) -> set[str]:
        out: set[str] = set()
        for code in self._eldc.LANGUAGES_ISO2T:
            lbl = normalize_raw_label(code)
            if lbl:
                out.add(lbl)
        return out

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        r = self._inst.detect_details(text)
        raw = r.language
        lbl = normalize_raw_label(raw)
        scores = r.scores or {}
        top_k: list[tuple[str, float]] = []
        for k, v in scores.items():
            nl = normalize_raw_label(k)
            if nl:
                top_k.append((nl, float(v)))
        top_k.sort(key=lambda x: x[1], reverse=True)
        prob = float(scores.get(raw, top_k[0][1])) if top_k else None
        return Prediction(
            sample_id=sample_id,
            pred=lbl,
            prob=prob,
            is_reliable=bool(r.reliable),
            top_k=top_k,
            raw_label=raw,
        )

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        iso1_set = []
        valid_iso1 = set(self._eldc.LANGUAGES)
        for c in candidates:
            if c.endswith("_Latn"):
                lang3 = c.split("_")[0]
                if lang3 in ("zho", "jpn", "kor", "hin", "urd", "ara", "rus", "ukr", "ell", "fas", "tha"):
                    continue
            lang3 = canonicalize_general(c)
            i1 = ISO3_TO_ISO1.get(lang3)
            if i1 and i1 in valid_iso1 and i1 not in iso1_set:
                iso1_set.append(i1)
        if not iso1_set:
            return Prediction(sample_id=sample_id, pred=None, prob=0.0, is_reliable=False, top_k=[])
        key = tuple(sorted(iso1_set))
        sub = self._subset_cache.get(key)
        if sub is None:
            sub = self._eldc.instance()
            sub.set_scheme("iso639-2t")
            sub.set_scores(5)
            sub.set_languages(list(key))
            self._subset_cache[key] = sub
        r = sub.detect_details(text)
        lbl = normalize_raw_label(r.language)
        scores = r.scores or {}
        prob = float(scores.get(r.language, 0.0)) if scores else None
        return Prediction(sample_id=sample_id, pred=lbl, prob=prob, is_reliable=bool(r.reliable), raw_label=r.language)


class LinguaAdapter(DetectorAdapter):
    supports_subset = True

    def __init__(self, *, low_accuracy: bool = False) -> None:
        self.low_accuracy = low_accuracy
        self.name = "lingua_low" if low_accuracy else "lingua_high"
        self.display_name = (
            "lingua 2.2 (low-accuracy, 75 langs)"
            if low_accuracy
            else "lingua 2.2 (high-accuracy, 75 langs)"
        )
        self._lingua: Any = None
        self._detector: Any = None
        self._iso3_to_lang: dict[str, Any] = {}
        self._subset_cache: dict[tuple[str, ...], Any] = {}

    def load(self) -> None:
        import lingua

        self._lingua = lingua
        builder = lingua.LanguageDetectorBuilder.from_all_languages()
        if self.low_accuracy:
            builder = builder.with_low_accuracy_mode()
        self._detector = builder.with_preloaded_language_models().build()
        for lang in lingua.Language.all():
            self._iso3_to_lang[lang.iso_code_639_3.name.lower()] = lang
        pkg_dir = Path(lingua.__file__).resolve().parent
        total_bytes = sum(p.stat().st_size for p in pkg_dir.rglob("*") if p.is_file())
        self.model_size_mb = round(total_bytes / (1024 * 1024), 2)

    def supported_labels(self) -> set[str]:
        out: set[str] = set()
        for code in self._iso3_to_lang:
            lbl = normalize_raw_label(code)
            if lbl:
                out.add(lbl)
        return out

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        vals = self._detector.compute_language_confidence_values(text)
        if not vals:
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False, top_k=[])
        top_k: list[tuple[str, float]] = []
        for cv in vals[:10]:
            code3 = cv.language.iso_code_639_3.name.lower()
            nl = normalize_raw_label(code3)
            if nl:
                top_k.append((nl, float(cv.value)))
        top_lbl, top_prob = top_k[0]
        return Prediction(
            sample_id=sample_id,
            pred=top_lbl,
            prob=top_prob,
            is_reliable=top_prob >= 0.5,
            top_k=top_k,
            raw_label=vals[0].language.iso_code_639_3.name.lower(),
        )

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        langs = []
        key_codes = []
        for c in candidates:
            lang3 = c.split("_")[0]
            if c.endswith("_Latn") and lang3 in ("zho", "jpn", "kor", "hin", "urd", "ara", "rus", "ukr", "ell", "fas", "tha"):
                continue
            cand_iso3 = lang3 if lang3 in self._iso3_to_lang else canonicalize_general(c)
            if cand_iso3 in self._iso3_to_lang and cand_iso3 not in key_codes:
                key_codes.append(cand_iso3)
                langs.append(self._iso3_to_lang[cand_iso3])
        if len(langs) < 2:
            return super().predict_with_candidates(sample_id, text, candidates)
        cache_key = tuple(sorted(key_codes))
        det = self._subset_cache.get(cache_key)
        if det is None:
            builder = self._lingua.LanguageDetectorBuilder.from_languages(*langs)
            if self.low_accuracy:
                builder = builder.with_low_accuracy_mode()
            det = builder.build()
            self._subset_cache[cache_key] = det
        vals = det.compute_language_confidence_values(text)
        if not vals:
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False)
        code3 = vals[0].language.iso_code_639_3.name.lower()
        return Prediction(
            sample_id=sample_id,
            pred=normalize_raw_label(code3),
            prob=float(vals[0].value),
            raw_label=code3,
        )


class FastTextBaseAdapter(DetectorAdapter):
    supports_subset = True

    def __init__(self, *, name: str, display_name: str) -> None:
        self.name = name
        self.display_name = display_name
        self._model: Any = None
        self._labels: set[str] = set()
        self._model_path: Path | None = None

    @abstractmethod
    def _ensure_model_path(self) -> Path: ...

    def load(self) -> None:
        import fasttext

        self._model_path = self._ensure_model_path()
        self.model_size_mb = round(self._model_path.stat().st_size / (1024 * 1024), 2)
        self._model = fasttext.load_model(str(self._model_path))
        self._labels = set()
        raw_labels, _ = self._model.predict("a", k=-1, threshold=-1.0)
        for raw in raw_labels:
            nl = normalize_raw_label(raw)
            if nl:
                self._labels.add(nl)

    def supported_labels(self) -> set[str]:
        return set(self._labels)

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        cleaned = text.replace("\r", " ").replace("\n", " ").strip()
        if not cleaned:
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False, top_k=[])
        raw_labels, probs = self._model.predict(cleaned, k=10)
        top_k: list[tuple[str, float]] = []
        for rl, pr in zip(raw_labels, probs):
            nl = normalize_raw_label(rl)
            if nl:
                top_k.append((nl, float(pr)))
        if not top_k:
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False, top_k=[])
        pred_lbl, pred_prob = top_k[0]
        return Prediction(
            sample_id=sample_id,
            pred=pred_lbl,
            prob=pred_prob,
            is_reliable=(pred_lbl not in ("zxx_Zxxx", "und_Zyyy") and pred_prob >= 0.5),
            top_k=top_k,
            raw_label=raw_labels[0],
        )

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        cleaned = text.replace("\r", " ").replace("\n", " ").strip()
        if not cleaned:
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False, top_k=[])
        raw_labels, probs = self._model.predict(cleaned, k=-1, threshold=-1.0)
        cand_set = set(candidates)
        cand_general = {canonicalize_general(c): c for c in candidates if not _is_romanized_candidate(c)}
        matched: list[tuple[str, float, str]] = []
        for rl, pr in zip(raw_labels, probs):
            nl = normalize_raw_label(rl)
            if not nl:
                continue
            if nl in cand_set:
                matched.append((nl, float(pr), rl))
            else:
                cg = canonicalize_general(nl)
                if cg in cand_general:
                    matched.append((cand_general[cg], float(pr), rl))
        if not matched:
            return Prediction(sample_id=sample_id, pred=None, prob=0.0, is_reliable=False, top_k=[])
        denom = sum(p for _, p, _ in matched) or 1.0
        best_lbl, best_p, best_raw = matched[0]
        return Prediction(
            sample_id=sample_id,
            pred=best_lbl,
            prob=float(best_p / denom),
            top_k=[(lbl, float(p / denom)) for lbl, p, _ in matched[:5]],
            raw_label=best_raw,
        )


class FastText176Adapter(FastTextBaseAdapter):
    def __init__(self, *, quantized: bool = False) -> None:
        self.quantized = quantized
        if quantized:
            super().__init__(name="fasttext_176_ftz", display_name="fastText lid.176.ftz (917 KB, 176 langs)")
        else:
            super().__init__(name="fasttext_176_bin", display_name="fastText lid.176.bin (126 MB, 176 langs)")

    def _ensure_model_path(self) -> Path:
        fname = "lid.176.ftz" if self.quantized else "lid.176.bin"
        url = f"https://dl.fbaipublicfiles.com/fasttext/supervised-models/{fname}"
        return _download_file(url, MODELS_DIR / fname)


class OpenLIDv3Adapter(FastTextBaseAdapter):
    def __init__(self) -> None:
        super().__init__(name="openlid_v3", display_name="OpenLID-v3 (HPLT 2026, 194 langs + zxx)")

    def _ensure_model_path(self) -> Path:
        p = hf_hub_download("HPLT/OpenLID-v3", "openlid-v3.bin", revision="6b9560483e17e42f48d86cebf22b4b58dffeaa70")
        return Path(p)


class GlotLIDAdapter(FastTextBaseAdapter):
    def __init__(self, *, filename: str = "model_v4.bin") -> None:
        self.filename = filename
        ver = filename.replace("model_", "").replace(".bin", "")
        super().__init__(name=f"glotlid_{ver}", display_name=f"GlotLID {ver} (fastText, 2100+ labels)")

    def _ensure_model_path(self) -> Path:
        p = hf_hub_download("cis-lmu/glotlid", self.filename, revision="bd7574ed2482e425aea09d7df709e7618b72f8d9")
        return Path(p)


class Py3LangidAdapter(DetectorAdapter):
    name = "py3langid"
    display_name = "py3langid 0.4 (Naive Bayes)"
    supports_subset = True

    def __init__(self) -> None:
        self._ident: Any = None
        self._model_file: Any = None
        self._cls_cls: Any = None
        self._lang_codes: list[str] = []
        self._subset_cache: dict[tuple[str, ...], Any] = {}

    def load(self) -> None:
        import py3langid
        from py3langid.langid import MODEL_FILE, LanguageIdentifier

        self._model_file = MODEL_FILE
        self._cls_cls = LanguageIdentifier
        self._ident = LanguageIdentifier.from_model_file(MODEL_FILE, norm_probs=True)
        self._lang_codes = list(self._ident.nb_classes)
        self.display_name = f"py3langid 0.4 (Naive Bayes, {len(self._lang_codes)} langs)"
        mpath = Path(py3langid.__file__).resolve().parent / MODEL_FILE
        if mpath.exists():
            self.model_size_mb = round(mpath.stat().st_size / (1024 * 1024), 2)

    def supported_labels(self) -> set[str]:
        out: set[str] = set()
        for code in self._lang_codes:
            nl = normalize_raw_label(code)
            if nl:
                out.add(nl)
        return out

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        if not text.strip():
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False, top_k=[])
        ranked = self._ident.rank(text)[:10]
        top_k: list[tuple[str, float]] = []
        for raw, prob in ranked:
            nl = normalize_raw_label(raw)
            if nl:
                top_k.append((nl, float(prob)))
        if not top_k:
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False, top_k=[])
        raw_top, prob_top = ranked[0]
        return Prediction(
            sample_id=sample_id,
            pred=top_k[0][0],
            prob=float(prob_top),
            is_reliable=float(prob_top) >= 0.5,
            top_k=top_k,
            raw_label=raw_top,
        )

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        valid = set(self._lang_codes)
        matched_codes: list[str] = []
        for c in candidates:
            lang3 = c.split("_")[0]
            if c.endswith("_Latn") and lang3 in ("zho", "jpn", "kor", "hin", "urd", "ara", "rus", "ukr", "ell", "fas", "tha"):
                continue
            cg = canonicalize_general(c)
            i1 = ISO3_TO_ISO1.get(cg)
            if i1 and i1 in valid and i1 not in matched_codes:
                matched_codes.append(i1)
            elif cg in valid and cg not in matched_codes:
                matched_codes.append(cg)
        if not matched_codes:
            return Prediction(sample_id=sample_id, pred=None, prob=0.0, is_reliable=False, top_k=[])
        key = tuple(sorted(matched_codes))
        ident = self._subset_cache.get(key)
        if ident is None:
            ident = self._cls_cls.from_model_file(self._model_file, norm_probs=True)
            ident.set_languages(list(key))
            self._subset_cache[key] = ident
        raw, prob = ident.classify(text)
        return Prediction(sample_id=sample_id, pred=normalize_raw_label(raw), prob=float(prob), raw_label=raw)


class LangDetectAdapter(DetectorAdapter):
    name = "langdetect"
    display_name = "langdetect 1.0.9 (55 langs)"
    supports_subset = False

    def __init__(self) -> None:
        self._detect_langs: Any = None
        self._exc: Any = None
        self._langs: list[str] = []

    def load(self) -> None:
        import langdetect
        from langdetect import DetectorFactory, detect_langs
        from langdetect.lang_detect_exception import LangDetectException

        DetectorFactory.seed = 0
        self._detect_langs = detect_langs
        self._exc = LangDetectException
        prof_dir = Path(langdetect.__file__).resolve().parent / "profiles"
        self._langs = [p.name for p in prof_dir.iterdir() if p.is_file()]
        total_bytes = sum(p.stat().st_size for p in prof_dir.iterdir() if p.is_file())
        self.model_size_mb = round(total_bytes / (1024 * 1024), 2)

    def supported_labels(self) -> set[str]:
        out: set[str] = set()
        for code in self._langs:
            nl = normalize_raw_label(code)
            if nl:
                out.add(nl)
        return out

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        from langdetect import DetectorFactory

        DetectorFactory.seed = 0
        try:
            res = self._detect_langs(text)
        except self._exc:
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False, top_k=[])
        if not res:
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False, top_k=[])
        top_k: list[tuple[str, float]] = []
        for item in res:
            nl = normalize_raw_label(item.lang)
            if nl:
                top_k.append((nl, float(item.prob)))
        if not top_k:
            return Prediction(sample_id=sample_id, pred="und_Zyyy", prob=0.0, is_reliable=False, top_k=[])
        return Prediction(
            sample_id=sample_id,
            pred=top_k[0][0],
            prob=top_k[0][1],
            is_reliable=top_k[0][1] >= 0.5,
            top_k=top_k,
            raw_label=res[0].lang,
        )


class LectNativeAdapter(DetectorAdapter):
    """Zero-dependency native Rust `lect` adapter (no PyTorch/NumPy inference overhead)."""

    supports_subset = True

    def __init__(self, name: str, bundle_path: Path, mode: str, display_name: str) -> None:
        self.name = name
        self.display_name = display_name
        self._bundle_path = bundle_path
        self._mode = mode
        self._engine: Any = None
        self._labels: list[str] = []
        self._label_set: set[str] = set()

    def load(self) -> None:
        from lect._core import NativeEngine

        self._engine = NativeEngine(self._bundle_path)
        self._labels = list(self._engine.labels)
        self._label_set = set(self._labels)
        self.model_size_mb = round(self._bundle_path.stat().st_size / (1024 * 1024), 2)

    def supported_labels(self) -> set[str]:
        return self._label_set

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        lbl, prob, is_rel, _, top_k = self._engine.detect(text, mode=self._mode, top_k=10)
        return Prediction(
            sample_id=sample_id,
            pred=lbl,
            prob=float(prob),
            is_reliable=bool(is_rel),
            top_k=[(x, float(p)) for x, p in top_k],
            raw_label=lbl,
        )

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        from bench.taxonomy import canonicalize_general, canonicalize_strict

        cand_exact = {canonicalize_strict(c): c for c in candidates}
        cand_gen = {canonicalize_general(c): c for c in candidates}
        internal_cands: list[str] = []
        back_map: dict[str, str] = {}
        for lbl in self._labels:
            if lbl in ("zxx_Zxxx", "und_Zyyy"):
                continue
            sc = canonicalize_strict(lbl)
            if sc in cand_exact:
                internal_cands.append(lbl)
                back_map[lbl] = cand_exact[sc]
            else:
                cg = canonicalize_general(lbl)
                if cg in cand_gen and not _is_romanized_candidate(cand_gen[cg]):
                    internal_cands.append(lbl)
                    back_map[lbl] = cand_gen[cg]
        if not internal_cands:
            return Prediction(sample_id=sample_id, pred=None, prob=0.0, is_reliable=False, top_k=[])
        lbl, prob, is_rel, _, top_k = self._engine.detect(
            text, mode=self._mode, top_k=10, candidates=internal_cands
        )
        mapped = back_map.get(lbl, lbl)
        return Prediction(
            sample_id=sample_id,
            pred=mapped,
            prob=float(prob),
            is_reliable=bool(is_rel),
            top_k=[(back_map.get(x, x), float(p)) for x, p in top_k],
            raw_label=mapped,
        )


def build_registry() -> dict[str, DetectorAdapter]:
    adapters: list[DetectorAdapter] = [
        EldcAdapter(),
        LinguaAdapter(low_accuracy=False),
        LinguaAdapter(low_accuracy=True),
        FastText176Adapter(quantized=True),
        FastText176Adapter(quantized=False),
        OpenLIDv3Adapter(),
        GlotLIDAdapter(filename="model_v4.bin"),
        Py3LangidAdapter(),
        LangDetectAdapter(),
    ]
    repo_root = Path(__file__).resolve().parents[1]
    bundle_v2b = repo_root / "models" / "lect_v2b.lect"
    bundle_fast = repo_root / "models" / "lect_v2b_fast.lect"
    if bundle_fast.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_rust_fast",
                bundle_fast,
                "fast",
                "lect (Rust native fast / Stage-1 INT8, 122 langs)",
            )
        )
    elif bundle_v2b.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_rust_fast",
                bundle_v2b,
                "fast",
                "lect (Rust native fast / Stage-1 INT8, 122 langs)",
            )
        )
    if bundle_v2b.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_rust_stage2",
                bundle_v2b,
                "stage2",
                "lect (Rust native Stage-2 LayerNorm CNN, 122 langs)",
            )
        )
        adapters.append(
            LectNativeAdapter(
                "lect_rust_cascade",
                bundle_v2b,
                "auto",
                "lect (Rust native Cascade, 122 langs)",
            )
        )
    bundle_v02 = repo_root / "models" / "lect_v02.lect"
    bundle_v02_fast = repo_root / "models" / "lect_v02_fast.lect"
    if bundle_v02_fast.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_v02_rust_fast",
                bundle_v02_fast,
                "fast",
                "lect v0.2 (Rust native fast / Stage-1 INT8, 122 langs)",
            )
        )
    if bundle_v02.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_v02_rust_stage2",
                bundle_v02,
                "stage2",
                "lect v0.2 (Rust native Stage-2 LayerNorm CNN, 122 langs)",
            )
        )
        adapters.append(
            LectNativeAdapter(
                "lect_v02_rust_cascade",
                bundle_v02,
                "auto",
                "lect v0.2 (Rust native Cascade, 122 langs)",
            )
        )
    bundle_v03 = repo_root / "models" / "lect_v03.lect"
    bundle_v03_fast = repo_root / "models" / "lect_v03_fast.lect"
    if bundle_v03_fast.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_v03_rust_fast",
                bundle_v03_fast,
                "fast",
                "lect v0.3 (Rust native fast / Stage-1 512K INT8, 122 langs)",
            )
        )
    if bundle_v03.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_v03_rust_stage2",
                bundle_v03,
                "stage2",
                "lect v0.3 (Rust native Stage-2 3-Block CNN, 122 langs)",
            )
        )
        adapters.append(
            LectNativeAdapter(
                "lect_v03_rust_cascade",
                bundle_v03,
                "auto",
                "lect v0.3 (Rust native Cascade, 122 langs)",
            )
        )
    bundle_v04 = repo_root / "models" / "lect_v04.lect"
    bundle_v04_fast = repo_root / "models" / "lect_v04_fast.lect"
    if bundle_v04_fast.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_v04_rust_fast",
                bundle_v04_fast,
                "fast",
                "lect v0.4 (Rust native fast / 1M UINT4 KD Stage-1, 28.2 MB, 122 langs)",
            )
        )
    if bundle_v04.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_v04_rust_stage2",
                bundle_v04,
                "stage2",
                "lect v0.4 (Rust native Stage-2 FP16 KD ByteCNN, 122 langs)",
            )
        )
        adapters.append(
            LectNativeAdapter(
                "lect_v04_rust_cascade",
                bundle_v04,
                "auto",
                "lect v0.4 (Rust native Cascade 1M UINT4 + FP16 KD CNN, 31.4 MB, 122 langs)",
            )
        )
    bundle_v05 = repo_root / "models" / "lect_v05.lect"
    bundle_v05_fast = repo_root / "models" / "lect_v05_fast.lect"
    if bundle_v05_fast.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_v05_rust_fast",
                bundle_v05_fast,
                "fast",
                "lect v0.5 (Rust native fast / 1M UINT4 3-Way Exact-LSE KD Stage-1, 28.2 MB, 122 langs)",
            )
        )
    if bundle_v05.exists():
        adapters.append(
            LectNativeAdapter(
                "lect_v05_rust_stage2",
                bundle_v05,
                "stage2",
                "lect v0.5 (Rust native Stage-2 FP16 3-Way Exact-LSE KD ByteCNN, 122 langs)",
            )
        )
        adapters.append(
            LectNativeAdapter(
                "lect_v05_rust_cascade",
                bundle_v05,
                "auto",
                "lect v0.5 (Rust native Cascade 1M UINT4 + FP16 3-Way KD CNN, 31.4 MB, 122 langs)",
            )
        )
    try:
        from train.eval_adapter import discover_pilot_adapters
    except ImportError:
        pass
    else:
        adapters.extend(discover_pilot_adapters())
    return {a.name: a for a in adapters}
