"""LectBench evaluation runner: isolated per-model workers, metrics, and reports.

Usage:
    uv run python -m bench.runner --split fast
    uv run python -m bench.runner --split full --models eldc lingua_high fasttext_176_bin openlid_v3
"""

from __future__ import annotations

import argparse
import gc
import json
import os
import subprocess
import sys
import time
from collections import defaultdict
from pathlib import Path
from typing import Any

import numpy as np
import psutil

from bench.baselines import DetectorAdapter, build_registry
from bench.metrics import (
    Prediction,
    compute_abstention_roc,
    evaluate_length_curve,
    evaluate_slice,
    plot_length_decay,
    plot_partial_roc,
)
from bench.schema import LENGTH_BUCKETS, TRACK_ORDER, Sample, read_jsonl_zst
from bench.taxonomy import SHARED_54_CANONICAL, canonicalize_general, canonicalize_strict

BENCH_DIR = Path(__file__).resolve().parent
FROZEN_DIR = BENCH_DIR / "data" / "frozen"
REPORTS_DIR = BENCH_DIR / "reports"

DEFAULT_MODELS: list[str] = [
    "eldc",
    "lingua_high",
    "lingua_low",
    "fasttext_176_ftz",
    "fasttext_176_bin",
    "openlid_v3",
    "glotlid_v4",
    "py3langid",
    "langdetect",
]


def _rss_mb() -> float:
    return psutil.Process(os.getpid()).memory_info().rss / (1024 * 1024)


def _benchmark_latency(adapter: DetectorAdapter, samples: list[Sample]) -> dict[str, Any]:
    short_texts = [s.text for s in samples if s.track == "T3_short" and 10 <= len(s.text) <= 40][:400]
    long_texts = [s.text for s in samples if s.track == "T1_formal" and 250 <= len(s.text) <= 900][:250]
    if not short_texts:
        short_texts = [s.text for s in samples[:200]]
    if not long_texts:
        long_texts = [s.text for s in samples[:100]]

    # Warmup
    for txt in short_texts[:50]:
        adapter.predict_one("warmup", txt)

    def _measure(texts: list[str]) -> dict[str, float]:
        times_us: list[float] = []
        total_bytes = 0
        t0_all = time.perf_counter()
        for i, txt in enumerate(texts):
            total_bytes += len(txt.encode("utf-8"))
            t0 = time.perf_counter()
            adapter.predict_one(f"lat:{i}", txt)
            times_us.append((time.perf_counter() - t0) * 1e6)
        elapsed_s = max(time.perf_counter() - t0_all, 1e-9)
        arr = np.array(times_us, dtype=np.float64)
        return {
            "n": len(texts),
            "avg_bytes": round(total_bytes / max(1, len(texts)), 1),
            "p50_us": round(float(np.percentile(arr, 50)), 2),
            "p95_us": round(float(np.percentile(arr, 95)), 2),
            "p99_us": round(float(np.percentile(arr, 99)), 2),
            "mean_us": round(float(arr.mean()), 2),
            "lines_per_sec": round(len(texts) / elapsed_s, 1),
            "mb_per_sec": round((total_bytes / (1024 * 1024)) / elapsed_s, 3),
        }

    return {
        "short": _measure(short_texts),
        "long": _measure(long_texts),
    }


def _canonicalize_lang_any(label: str) -> str:
    """Collapse even romanized `_Latn` to base language (diagnostic upper bound for T4)."""
    if label in ("zxx_Zxxx", "und_Zyyy"):
        return label
    base = label.split("_")[0]
    return canonicalize_general(base)


def run_worker(split: str, model_name: str, out_json: Path) -> None:
    split_path = FROZEN_DIR / f"lectbench_{split}.jsonl.zst"
    samples = list(read_jsonl_zst(split_path))

    registry = build_registry()
    if model_name not in registry:
        raise ValueError(f"Unknown model: {model_name}. Available: {sorted(registry)}")
    adapter = registry[model_name]

    gc.collect()
    rss_before = _rss_mb()
    t0 = time.perf_counter()
    adapter.load()
    cold_load_ms = (time.perf_counter() - t0) * 1000.0
    rss_after = _rss_mb()

    # Trigger lazy-loaded / mmap weights via lightweight warmup before recording steady-state RSS
    warmup_texts = [s.text for s in samples[:100]]
    for i, txt in enumerate(warmup_texts):
        adapter.predict_one(f"warm:{i}", txt)
    rss_after_warmup = _rss_mb()

    supported = adapter.supported_labels()
    print(
        f"[{model_name}] loaded in {cold_load_ms:.1f} ms | RSS={rss_after_warmup:.1f} MB "
        f"(+{max(0.0, rss_after_warmup - rss_before):.1f} MB) | labels={len(supported)} | "
        f"disk={adapter.model_size_mb} MB",
        flush=True,
    )

    # 1. Standard unconstrained inference across all samples
    t_inf0 = time.perf_counter()
    preds_by_id: dict[str, Prediction] = {}
    for s in samples:
        preds_by_id[s.id] = adapter.predict_one(s.id, s.text)
    total_inf_s = time.perf_counter() - t_inf0
    rss_peak = _rss_mb()

    # 2. T8 caller-prior / candidate-subset inference (strictly enforce candidate membership)
    t8_samples = [s for s in samples if s.track == "T8_prior" and s.prior_candidates]
    t8_prior_preds: dict[str, Prediction] = {}
    for s in t8_samples:
        assert s.prior_candidates is not None
        raw_p = adapter.predict_with_candidates(s.id, s.text, s.prior_candidates)
        allowed_gen = {canonicalize_general(c) for c in s.prior_candidates}
        if raw_p.pred is not None and canonicalize_general(raw_p.pred) not in allowed_gen:
            raw_p = Prediction(
                sample_id=s.id,
                pred=None,
                prob=0.0,
                is_reliable=False,
                top_k=raw_p.top_k,
                raw_label=raw_p.raw_label,
            )
        t8_prior_preds[s.id] = raw_p

    # 3. Latency microbenchmark
    latency = _benchmark_latency(adapter, samples)

    # 4. Evaluate per track & per subtrack
    by_track: dict[str, list[Sample]] = defaultdict(list)
    by_subtrack: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_track[s.track].append(s)
        by_subtrack[s.subtrack].append(s)

    track_metrics: dict[str, Any] = {}
    for track in TRACK_ORDER:
        ts = by_track.get(track, [])
        if not ts:
            continue
        if track == "T4_romanized":
            strict_res = evaluate_slice(ts, preds_by_id, canonicalize_strict, supported, strict_script=True)
            lang_any_res = evaluate_slice(ts, preds_by_id, _canonicalize_lang_any, supported, strict_script=False)
            real_s = [s for s in ts if not s.is_synthetic]
            synth_s = [s for s in ts if s.is_synthetic]
            track_metrics[track] = {
                "strict_script": strict_res,
                "lang_only_diagnostic": lang_any_res,
                "real_strict": evaluate_slice(real_s, preds_by_id, canonicalize_strict, supported, strict_script=True),
                "real_lang_any": evaluate_slice(real_s, preds_by_id, _canonicalize_lang_any, supported, strict_script=False),
                "synth_strict": evaluate_slice(synth_s, preds_by_id, canonicalize_strict, supported, strict_script=True),
                "synth_lang_any": evaluate_slice(synth_s, preds_by_id, _canonicalize_lang_any, supported, strict_script=False),
            }
        elif track == "T5_orthography":
            track_metrics[track] = {
                "strict": evaluate_slice(ts, preds_by_id, canonicalize_strict, supported, strict_script=True),
                "general": evaluate_slice(ts, preds_by_id, canonicalize_general, supported, strict_script=False),
            }
        elif track == "T7_noise":
            clean_ref = [s for s in samples if s.track in ("T1_formal", "T3_short")]
            track_metrics[track] = {
                "abstention_roc": compute_abstention_roc(ts, clean_ref, preds_by_id, max_fpr=0.10),
                "strict_label": evaluate_slice(ts, preds_by_id, canonicalize_strict, supported, strict_script=True),
            }
        elif track == "T8_prior":
            track_metrics[track] = {
                "unconstrained": evaluate_slice(ts, preds_by_id, canonicalize_general, supported, strict_script=False),
                "with_prior": evaluate_slice(ts, t8_prior_preds, canonicalize_general, supported, strict_script=False),
            }
        else:
            track_metrics[track] = evaluate_slice(ts, preds_by_id, canonicalize_general, supported, strict_script=False)

    subtrack_metrics: dict[str, Any] = {}
    for sub, ss in sorted(by_subtrack.items()):
        tname = ss[0].track
        if tname == "T4_romanized":
            subtrack_metrics[sub] = {
                "track": tname,
                "strict": evaluate_slice(ss, preds_by_id, canonicalize_strict, supported, strict_script=True),
                "lang_any": evaluate_slice(ss, preds_by_id, _canonicalize_lang_any, supported, strict_script=False),
            }
        elif tname == "T5_orthography":
            subtrack_metrics[sub] = {
                "track": tname,
                "strict": evaluate_slice(ss, preds_by_id, canonicalize_strict, supported, strict_script=True),
                "general": evaluate_slice(ss, preds_by_id, canonicalize_general, supported, strict_script=False),
            }
        else:
            subtrack_metrics[sub] = {
                "track": tname,
                **evaluate_slice(ss, preds_by_id, canonicalize_general, supported, strict_script=False),
            }

    # Length decay curve on native text (T1 + T2 + T3): both covered and apples-to-apples Shared-54
    native_samples = [s for s in samples if s.track in ("T1_formal", "T2_web", "T3_short")]
    length_curve = evaluate_length_curve(native_samples, preds_by_id, canonicalize_general, supported)

    shared54_native = [s for s in native_samples if canonicalize_general(s.label) in SHARED_54_CANONICAL]
    shared54_tracks: dict[str, Any] = {}
    for tname in ("T1_formal", "T2_web", "T3_short"):
        sub_s = [s for s in shared54_native if s.track == tname]
        if sub_s:
            shared54_tracks[tname] = evaluate_slice(sub_s, preds_by_id, canonicalize_general, supported)
    shared54_length_curve = evaluate_length_curve(shared54_native, preds_by_id, canonicalize_general, supported)

    # Diagnostic sample failure examples across distinct T4 romanization families
    t4_examples: list[dict[str, Any]] = []
    seen_t4_sub: dict[str, int] = defaultdict(int)
    wanted_t4_subs = (
        "curated_pinyin_spaced",
        "curated_pinyin_compact_v",
        "curated_romaji",
        "curated_kor_latn",
        "curated_rus_latn",
        "curated_arabizi",
    )
    for s in samples:
        if s.subtrack in wanted_t4_subs and seen_t4_sub[s.subtrack] < 2:
            seen_t4_sub[s.subtrack] += 1
            p = preds_by_id[s.id]
            t4_examples.append(
                {"text": s.text, "gold": s.label, "pred": p.pred, "raw": p.raw_label, "prob": p.prob}
            )

    result = {
        "model": model_name,
        "display_name": adapter.display_name,
        "split": split,
        "n_samples": len(samples),
        "supported_label_count": len(supported),
        "supports_subset": adapter.supports_subset,
        "system": {
            "cold_load_ms": round(cold_load_ms, 2),
            "rss_before_mb": round(rss_before, 2),
            "rss_after_load_mb": round(rss_after, 2),
            "rss_after_warmup_mb": round(rss_after_warmup, 2),
            "rss_delta_mb": round(max(0.0, rss_after_warmup - rss_before), 2),
            "rss_peak_mb": round(rss_peak, 2),
            "model_size_mb": adapter.model_size_mb,
            "total_eval_sec": round(total_inf_s, 3),
        },
        "latency": latency,
        "tracks": track_metrics,
        "shared54_tracks": shared54_tracks,
        "subtracks": subtrack_metrics,
        "length_curve": length_curve,
        "shared54_length_curve": shared54_length_curve,
        "t4_examples": t4_examples,
    }

    out_json.parent.mkdir(parents=True, exist_ok=True)
    out_json.write_text(json.dumps(result, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    print(f"[{model_name}] finished {len(samples)} samples in {total_inf_s:.2f}s -> {out_json}", flush=True)


def _fmt_pct(v: float | None) -> str:
    if v is None:
        return "—"
    return f"{v * 100:.1f}%"


def generate_report(split: str, model_results: list[dict[str, Any]]) -> Path:
    REPORTS_DIR.mkdir(parents=True, exist_ok=True)
    manifest_path = FROZEN_DIR / "MANIFEST.json"
    manifest = json.loads(manifest_path.read_text(encoding="utf-8")) if manifest_path.exists() else {}
    split_sum = (manifest.get("splits", {}).get(split, {}).get("summary")) or {}

    # Generate charts
    roc_map = {}
    length_map = {}
    for r in model_results:
        name = r["model"]
        t7 = r["tracks"].get("T7_noise", {}).get("abstention_roc")
        if t7 and t7.get("curve"):
            roc_map[name] = t7
        lc = r.get("shared54_length_curve") or r.get("length_curve")
        if lc:
            length_map[name] = lc

    roc_chart = REPORTS_DIR / f"abstention_roc_{split}.png"
    len_chart = REPORTS_DIR / f"length_decay_{split}.png"
    base_featured = ["eldc", "lingua_high", "fasttext_176_bin", "openlid_v3", "glotlid_v4", "py3langid"]
    featured_roc = base_featured + [m for m in roc_map if m not in base_featured and m.startswith("lect")]
    featured_len = base_featured + [m for m in length_map if m not in base_featured and m.startswith("lect")]
    if roc_map:
        plot_partial_roc(
            roc_map,
            roc_chart,
            max_fpr=0.10,
            title=f"LectBench-{split.capitalize()} T7 Noise Abstention (Partial ROC, FPR <= 10%)",
            featured_models=featured_roc,
        )
    if length_map:
        plot_length_decay(
            length_map,
            len_chart,
            metric_key="all_micro_acc",
            title=f"LectBench-{split.capitalize()} Accuracy vs. Input Length (T1-T3, Shared-54 Languages)",
            featured_models=featured_len if len(length_map) > 8 else None,
        )

    lines: list[str] = []
    lines.append(f"# LectBench Baseline Report (`{split}`)")
    lines.append("")
    if split_sum:
        lines.append(
            f"Frozen split `{split}`: **{split_sum.get('total', 0):,}** samples across "
            f"**{split_sum.get('unique_labels', 0)}** unique labels and 8 tracks."
        )
        lines.append("")

    # Table 1: Apples-to-Apples Headline Summary (Shared-54 Native + T4-T8)
    lines.append("## 1. Apples-to-Apples Multi-Track Summary (Shared-54 Native + T4–T8)")
    lines.append("")
    lines.append(
        "Native tracks (`T1`, `T2`, `T3`) are evaluated on **Shared-54**: the exact 54 major languages supported "
        "jointly by `eldc`, `lingua`, `fastText-176`, `OpenLID-v3`, `GlotLID-v4`, `py3langid`, and `lect` "
        "(eliminates coverage-count bias; `langdetect` covers 48 of the 54). `T4` reports **All-32 (Covered / nL)** "
        "Strict Script Macro-F1 across all 32 romanized classes; `T5` reports strict orthography/variety accuracy; "
        "`T6` reports All Micro-Acc across loanwords & code-switching; `T7` reports partial AUROC@10% FPR; "
        "`T8` reports accuracy with caller prior."
    )
    lines.append("")
    lines.append(
        "| Model | Labels | T1 Formal<br>S54 F1 / Acc | T2 Web<br>S54 F1 / Acc | T3 Short<br>S54 F1 / Acc | "
        "T4 Romanized<br>All-32 (Cov) F1 | T5 Orthog<br>Strict Acc | T6 Mixed<br>All Acc | T7 Noise<br>pAUC@10% | T8 Prior<br>Prior (Base) Acc |"
    )
    lines.append("| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: |")

    for r in model_results:
        tr = r["tracks"]
        s54 = r.get("shared54_tracks") or {}

        def _s54_pair(key: str, m: dict[str, Any] = s54) -> str:
            d = m.get(key) or {}
            if not d:
                return "—"
            return f"{_fmt_pct(d.get('all_macro_f1'))} / {_fmt_pct(d.get('all_micro_acc'))}"

        t4 = tr.get("T4_romanized", {}).get("strict_script", {})
        t4_all_f1 = t4.get("all_macro_f1")
        t4_cov_f1 = t4.get("covered_macro_f1")
        t4_cov_n = int(t4.get("covered_classes", 0))
        t4_str = (
            f"{_fmt_pct(t4_all_f1)} ({_fmt_pct(t4_cov_f1)} / {t4_cov_n}L)"
            if t4_cov_n > 0
            else f"{_fmt_pct(t4_all_f1)} (0.0%)"
        )

        t5 = tr.get("T5_orthography", {}).get("strict", {})
        t6 = tr.get("T6_mixed", {})
        t7 = tr.get("T7_noise", {}).get("abstention_roc", {})
        t8 = tr.get("T8_prior", {})
        t8_p = t8.get("with_prior", {}).get("all_micro_acc")
        t8_u = t8.get("unconstrained", {}).get("all_micro_acc")

        lines.append(
            f"| `{r['model']}` | {r['supported_label_count']} | {_s54_pair('T1_formal')} | {_s54_pair('T2_web')} | "
            f"{_s54_pair('T3_short')} | {t4_str} | {_fmt_pct(t5.get('all_micro_acc'))} | "
            f"{_fmt_pct(t6.get('all_micro_acc'))} | {t7.get('partial_auroc_10pct', 0.0):.3f} | "
            f"{_fmt_pct(t8_p)} ({_fmt_pct(t8_u)}) |"
        )
    lines.append("")

    # Table 1.1: Per-Model Covered & Full 652-Language Coverage Breakdown
    lines.append("### 1.1 Per-Model Covered & Full-Taxonomy Breakdown (652 Languages)")
    lines.append("")
    lines.append(
        "Reports each model's **Covered Macro-F1 `[nL]` (All-652 Macro-F1)** across its own supported native "
        "languages. Models covering fewer, higher-resource languages appear higher on `Cov F1` even when lower on "
        "Shared-54 above because harder/mutually-intelligible varieties are excluded from their covered denominator."
    )
    lines.append("")
    lines.append(
        "| Model | Labels | T1 Formal<br>Cov [nL] (All) F1 | T2 Web<br>Cov [nL] (All) F1 | T3 Short<br>Cov [nL] (All) F1 | "
        "T4 Romanized<br>Cov [nL] F1 [Cov Acc] |"
    )
    lines.append("| :--- | ---: | :---: | :---: | :---: | :---: |")
    for r in model_results:
        tr = r["tracks"]

        def _cov_pair(key: str, tracks_map: dict[str, Any] = tr) -> str:
            d = tracks_map.get(key, {})
            if not d:
                return "—"
            nc = int(d.get("covered_classes", 0))
            return f"{_fmt_pct(d.get('covered_macro_f1'))} [{nc}L] ({_fmt_pct(d.get('all_macro_f1'))})"

        t4 = tr.get("T4_romanized", {}).get("strict_script", {})
        t4_nc = int(t4.get("covered_classes", 0))
        t4_cov_str = f"{_fmt_pct(t4.get('covered_macro_f1'))} [{t4_nc}L] [{_fmt_pct(t4.get('covered_micro_acc'))}]"
        lines.append(
            f"| `{r['model']}` | {r['supported_label_count']} | {_cov_pair('T1_formal')} | "
            f"{_cov_pair('T2_web')} | {_cov_pair('T3_short')} | {t4_cov_str} |"
        )
    lines.append("")

    # Table 2: T4 Romanized breakdown
    lines.append("## 2. T4 Informal Romanization Breakdown (Strict Script: Covered / All Accuracy)")
    lines.append("")
    t4_subs = [
        ("bhasha_indic_real", "Indic Real (Cov/All)"),
        ("arabizi_real", "Arabizi Real"),
        ("curated_pinyin_spaced", "Pinyin Chat"),
        ("curated_pinyin_compact_v", "Pinyin Compact/v"),
        ("hsk_pinyin_variant", "HSK Pinyin (Synth)"),
        ("curated_romaji", "Romaji"),
        ("curated_kor_latn", "Korean Latn"),
        ("curated_rus_latn", "Russian Latn"),
        ("curated_arabizi", "Arabizi Chat"),
        ("chalis_cyrillic_romanized", "CHALIS Cyr->Latn"),
    ]
    header = "| Model | " + " | ".join(label for _, label in t4_subs) + " |"
    sep = "| :--- | " + " | ".join(":---:" for _ in t4_subs) + " |"
    lines.append(header)
    lines.append(sep)
    for r in model_results:
        cells = []
        for key, _ in t4_subs:
            st = r["subtracks"].get(key)
            if not st:
                cells.append("—")
            elif key == "bhasha_indic_real":
                ca = st["strict"].get("covered_micro_acc")
                aa = st["strict"].get("all_micro_acc")
                cells.append(f"{_fmt_pct(ca)} / {_fmt_pct(aa)}")
            else:
                sa = st["strict"].get("all_micro_acc")
                la = st["lang_any"].get("all_micro_acc")
                cells.append(f"{_fmt_pct(sa)} / {_fmt_pct(la)}")
        lines.append(f"| `{r['model']}` | " + " | ".join(cells) + " |")
    lines.append("")

    # Table 3: T5 Orthography & Cousin Languages breakdown
    lines.append("## 3. T5 Cousin Languages & Orthographic Noise Breakdown (Strict Accuracy)")
    lines.append("")
    t5_subs = [
        ("chalis_cousin_single", "Cousin Single"),
        ("chalis_cousin_joint", "Cousin Joint"),
        ("chalis_no_diacritics", "CHALIS No-Diac"),
        ("chalis_leetspeak", "Leetspeak"),
        ("chalis_homoglyphs", "Homoglyphs"),
        ("chalis_antspeak", "Antspeak"),
        ("curated_vie_no_diacritics", "Vie No-Tone"),
        ("curated_cjk_variants", "Hans/Hant/Yue"),
        ("curated_ind_zsm", "Ind/Zsm"),
        ("curated_eu_no_diacritics", "EU No-Diac"),
    ]
    lines.append("| Model | " + " | ".join(lbl for _, lbl in t5_subs) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in t5_subs) + " |")
    for r in model_results:
        cells = []
        for key, _ in t5_subs:
            st = r["subtracks"].get(key)
            cells.append(_fmt_pct(st["strict"].get("all_micro_acc")) if st else "—")
        lines.append(f"| `{r['model']}` | " + " | ".join(cells) + " |")
    lines.append("")

    # Table 4: Length decay (Shared-54 apples-to-apples)
    lines.append("## 4. Accuracy vs. Input Length (T1-T3 Native, Shared-54 Languages)")
    lines.append("")
    bnames = [b[0] for b in LENGTH_BUCKETS]
    lines.append("| Model | " + " | ".join(f"{b} chars" for b in bnames) + " | ECE (T3 Short) |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in bnames) + " | ---: |")
    for r in model_results:
        lc = r.get("shared54_length_curve") or r.get("length_curve", {})
        cells = [_fmt_pct(lc.get(b, {}).get("all_micro_acc")) for b in bnames]
        ece = r["tracks"].get("T3_short", {}).get("calibration", {}).get("ece")
        ece_str = f"{ece:.3f}" if ece is not None else "—"
        lines.append(f"| `{r['model']}` | " + " | ".join(cells) + f" | {ece_str} |")
    lines.append("")
    if len_chart.exists():
        lines.append(f"![Length Decay]({len_chart.name})")
        lines.append("")

    # Table 5: T7 Noise Abstention & Calibration
    lines.append("## 5. T7 Noise / Non-Language Abstention (Low-FPR Operating Points)")
    lines.append("")
    lines.append(
        "| Model | Full AUROC | pAUC@10% FPR | Recall@1% FPR | Recall@2% FPR | Recall@5% FPR | Default (FPR / Recall) |"
    )
    lines.append("| :--- | ---: | ---: | ---: | ---: | ---: | :---: |")
    for r in model_results:
        roc = r["tracks"].get("T7_noise", {}).get("abstention_roc", {})
        raf = roc.get("recall_at_fpr", {})
        dp = roc.get("default_point", {})
        dp_str = f"{_fmt_pct(dp.get('fpr'))} / {_fmt_pct(dp.get('recall'))}" if dp else "—"
        lines.append(
            f"| `{r['model']}` | {roc.get('full_auroc', 0.0):.3f} | {roc.get('partial_auroc_10pct', 0.0):.3f} | "
            f"{_fmt_pct(raf.get('fpr_0.010'))} | {_fmt_pct(raf.get('fpr_0.020'))} | {_fmt_pct(raf.get('fpr_0.050'))} | {dp_str} |"
        )
    lines.append("")
    if roc_chart.exists():
        lines.append(f"![Partial ROC]({roc_chart.name})")
        lines.append("")

    # Table 6: Runtime performance & footprint
    lines.append("## 6. Single-Thread CPU Performance & Resource Footprint")
    lines.append("")
    lines.append(
        "Note: `Warmup RSS Delta` = `rss_after_warmup_mb - rss_before_mb` after 100-sample warmup; "
        "`Peak RSS Delta` = `rss_peak_mb - rss_before_mb` after evaluating all 69.6k samples "
        "(includes lazy-loaded weights plus ~80–100 MB of Python prediction objects held by the harness)."
    )
    lines.append("")
    lines.append(
        "| Model | Disk (MB) | Load (ms) | Warmup / Peak RSS Delta (MB) | Short P50 / P95 (µs) | Long P50 / P95 (µs) | Short (MB/s) | Long (MB/s) |"
    )
    lines.append("| :--- | ---: | ---: | :---: | :---: | :---: | ---: | ---: |")
    for r in model_results:
        sysinfo = r["system"]
        ls = r["latency"]["short"]
        ll = r["latency"]["long"]
        disk = f"{sysinfo['model_size_mb']:.2f}" if sysinfo.get("model_size_mb") is not None else "—"
        warmup_delta = max(0.0, float(sysinfo.get("rss_after_warmup_mb", 0.0)) - float(sysinfo.get("rss_before_mb", 0.0)))
        peak_rss = max(
            float(sysinfo.get("rss_peak_mb", 0.0)),
            float(sysinfo.get("rss_after_warmup_mb", 0.0)),
        )
        peak_delta = max(0.0, peak_rss - float(sysinfo.get("rss_before_mb", 0.0)))
        lines.append(
            f"| `{r['model']}` | {disk} | {sysinfo['cold_load_ms']:.1f} | {warmup_delta:.1f} / {peak_delta:.1f} | "
            f"{ls['p50_us']:.1f} / {ls['p95_us']:.1f} | {ll['p50_us']:.1f} / {ll['p95_us']:.1f} | "
            f"{ls['mb_per_sec']:.2f} | {ll['mb_per_sec']:.2f} |"
        )
    lines.append("")

    # Table 7: T6 Mixed & Loanword breakdown
    lines.append("## 7. T6 Loanwords & Code-Switching Breakdown (All Micro-Acc)")
    lines.append("")
    lines.append(
        "| Model | Short Hard Loanwords | Long Matrix Loanwords | Curated Code-Switch | LinCE Spa-Eng CS | LinCE Hin-Eng CS |"
    )
    lines.append("| :--- | :---: | :---: | :---: | :---: | :---: |")
    for r in model_results:
        st_short = r["subtracks"].get("curated_short_loanword_hard", {})
        st_loan = r["subtracks"].get("curated_loanword_matrix", {})
        st_cs = r["subtracks"].get("curated_code_switch", {})
        st_spa = r["subtracks"].get("lince_spaeng_cs", {})
        st_hin = r["subtracks"].get("lince_hineng_cs", {})
        lines.append(
            f"| `{r['model']}` | {_fmt_pct(st_short.get('all_micro_acc'))} | {_fmt_pct(st_loan.get('all_micro_acc'))} | "
            f"{_fmt_pct(st_cs.get('all_micro_acc'))} | {_fmt_pct(st_spa.get('all_micro_acc'))} | {_fmt_pct(st_hin.get('all_micro_acc'))} |"
        )
    lines.append("")

    if model_results and model_results[0].get("t4_examples"):
        lines.append("## 8. Diagnostic Romanization Misclassification Samples (T4)")
        lines.append("")
        sample_rows = model_results[0]["t4_examples"][:12]
        show_models = [r for r in model_results if r["model"] in ("eldc", "lingua_high", "fasttext_176_bin", "openlid_v3", "glotlid_v4")]
        if not show_models:
            show_models = model_results[:5]
        lines.append("| Text | Gold | " + " | ".join(f"`{m['model']}`" for m in show_models) + " |")
        lines.append("| :--- | :---: | " + " | ".join(":---:" for _ in show_models) + " |")
        for idx, base_ex in enumerate(sample_rows):
            preds_cells = []
            for m in show_models:
                exs = m.get("t4_examples") or []
                if idx < len(exs):
                    p = exs[idx]
                    preds_cells.append(f"`{p['pred']}`")
                else:
                    preds_cells.append("—")
            safe_txt = base_ex["text"].replace("|", "\\|")
            lines.append(f"| `{safe_txt}` | `{base_ex['gold']}` | " + " | ".join(preds_cells) + " |")
        lines.append("")

    report_path = REPORTS_DIR / f"baseline_{split}.md"
    report_path.write_text("\n".join(lines) + "\n", encoding="utf-8")
    return report_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Run LectBench baseline evaluations.")
    parser.add_argument("--split", choices=["fast", "full"], default="fast")
    parser.add_argument("--models", nargs="+", default=DEFAULT_MODELS)
    parser.add_argument("--force", action="store_true", help="Re-run even if cached raw JSON exists.")
    parser.add_argument("--worker", type=str, default=None, help="Internal: execute a single model in-process.")
    parser.add_argument("--out-json", type=str, default=None, help="Internal: output path for worker.")
    args = parser.parse_args()

    if args.worker:
        assert args.out_json
        run_worker(args.split, args.worker, Path(args.out_json))
        return

    raw_dir = REPORTS_DIR / "raw" / args.split
    raw_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, Any]] = []
    for model_name in args.models:
        out_json = raw_dir / f"{model_name}.json"
        if not out_json.exists() or args.force:
            print(f"=== Running worker: {model_name} (split={args.split}) ===", flush=True)
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "bench.runner",
                "--split",
                args.split,
                "--worker",
                model_name,
                "--out-json",
                str(out_json),
            ]
            proc = subprocess.run(cmd, check=False)
            if proc.returncode != 0:
                print(f"[WARN] Worker {model_name} failed with code {proc.returncode}", flush=True)
                continue
        else:
            print(f"=== Reusing cached result: {out_json} ===", flush=True)
        results.append(json.loads(out_json.read_text(encoding="utf-8")))

    if results:
        report_path = generate_report(args.split, results)
        print(f"\nReport written to: {report_path}", flush=True)


if __name__ == "__main__":
    main()
