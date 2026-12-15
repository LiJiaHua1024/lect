"""Generate head-to-head Phase 1 ablation comparison report & charts against frozen baselines.

Reads existing raw JSONs in `bench/reports/raw/<split>/` and outputs:
- `bench/reports/phase1_ablation_<split>.md`
- `bench/reports/phase1_ablation_roc_<split>.png`
- `bench/reports/phase1_ablation_length_<split>.png`
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from bench.metrics import plot_length_decay, plot_partial_roc
from bench.runner import REPORTS_DIR, _fmt_pct

COMPARE_ORDER: list[str] = [
    "eldc",
    "lingua_high",
    "fasttext_176_ftz",
    "fasttext_176_bin",
    "openlid_v3",
    "glotlid_v4",
    "py3langid",
    "lect_v2b_cascade",
    "lect_rust_fast",
    "lect_rust_stage2",
    "lect_rust_cascade",
]


def build_ablation_report(split: str, models: list[str], prefix: str = "phase2a") -> Path:
    raw_dir = REPORTS_DIR / "raw" / split
    results: list[dict[str, Any]] = []
    for m in models:
        p = raw_dir / f"{m}.json"
        if p.exists():
            results.append(json.loads(p.read_text(encoding="utf-8")))
    if not results:
        raise FileNotFoundError(f"No model JSONs found in {raw_dir}")

    roc_map = {}
    len_map = {}
    for r in results:
        name = r["model"]
        t7 = r["tracks"].get("T7_noise", {}).get("abstention_roc")
        if t7 and t7.get("curve"):
            roc_map[name] = t7
        lc = r.get("shared54_length_curve") or r.get("length_curve")
        if lc:
            len_map[name] = lc

    roc_chart = REPORTS_DIR / f"{prefix}_roc_{split}.png"
    len_chart = REPORTS_DIR / f"{prefix}_length_{split}.png"

    featured_roc = [
        m
        for m in ("eldc", "glotlid_v4", "py3langid", "lect_v04_rust_fast", "lect_v04_rust_stage2", "lect_v04_rust_cascade")
        if m in roc_map
    ]
    if len(featured_roc) < 4:
        featured_roc = [
            m
            for m in ("eldc", "glotlid_v4", "py3langid", "lect_v03_rust_fast", "lect_v03_rust_stage2", "lect_v03_rust_cascade")
            if m in roc_map
        ]
    if len(featured_roc) < 4:
        featured_roc = [
            m
            for m in ("eldc", "glotlid_v4", "py3langid", "lect_v02_rust_fast", "lect_v02_rust_stage2", "lect_v02_rust_cascade")
            if m in roc_map
        ]
    if len(featured_roc) < 4:
        featured_roc = [
            m
            for m in ("eldc", "glotlid_v4", "py3langid", "lect_rust_fast", "lect_rust_stage2", "lect_rust_cascade")
            if m in roc_map
        ]
    if len(featured_roc) < 4:
        featured_roc = [
            m
            for m in ("eldc", "glotlid_v4", "py3langid", "lect_v2_cascade", "lect_v2b_stage2_cnn", "lect_v2b_cascade")
            if m in roc_map
        ]
    if roc_map:
        plot_partial_roc(
            roc_map,
            roc_chart,
            max_fpr=0.05,
            title=f"LectBench-{split.capitalize()}: T7 Noise Abstention (FPR <= 5%)",
            featured_models=featured_roc,
        )
    if len_map:
        cand_len_v04 = (
            "eldc",
            "lingua_high",
            "glotlid_v4",
            "py3langid",
            "lect_v04_rust_fast",
            "lect_v04_rust_cascade",
        )
        featured_len = {m: len_map[m] for m in cand_len_v04 if m in len_map}
        if len(featured_len) < 5:
            cand_len_v03 = (
                "eldc",
                "lingua_high",
                "glotlid_v4",
                "py3langid",
                "lect_v03_rust_fast",
                "lect_v03_rust_cascade",
            )
            featured_len = {m: len_map[m] for m in cand_len_v03 if m in len_map}
        if len(featured_len) < 5:
            cand_len_v02 = (
                "eldc",
                "lingua_high",
                "glotlid_v4",
                "py3langid",
                "lect_v02_rust_fast",
                "lect_v02_rust_cascade",
            )
            featured_len = {m: len_map[m] for m in cand_len_v02 if m in len_map}
        if len(featured_len) < 5:
            cand_len = (
                "eldc",
                "lingua_high",
                "glotlid_v4",
                "py3langid",
                "lect_rust_fast",
                "lect_rust_cascade",
            )
            featured_len = {m: len_map[m] for m in cand_len if m in len_map}
        if len(featured_len) < 5:
            cand_len_fb = (
                "eldc",
                "lingua_high",
                "glotlid_v4",
                "lect_v2_cascade",
                "lect_v2b_stage1_int8",
                "lect_v2b_stage2_cnn",
                "lect_v2b_cascade",
            )
            featured_len = {m: len_map[m] for m in cand_len_fb if m in len_map}
        plot_length_decay(
            featured_len,
            len_chart,
            metric_key="all_micro_acc",
            title=f"LectBench-{split.capitalize()}: Accuracy vs. Length (T1-T3, Shared-54)",
        )

    lines: list[str] = [
        f"# `lect` Evaluation Report (`{prefix}` on `LectBench-{split}`)",
        "",
        f"Controlled apples-to-apples comparison on `LectBench-{split.capitalize()} v0.2` between existing mainstream baselines and `lect` models (all trained strictly on source-disjoint, decontaminated corpora).",
        "",
        "## 1. Overall 8-Track Summary",
        "",
        "| Model | Labels | T1 Formal<br>Cov F1 | T2 Web<br>Cov F1 | T3 Short<br>Cov F1 | T4 Romanized<br>Macro-F1 [Acc] | T5 Orthog<br>Strict Acc | T6 Mixed<br>All Acc | T7 Noise<br>pAUC@10% | T8 Prior<br>Prior (Base) |",
        "| :--- | ---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: | :---: |",
    ]

    for r in results:
        tr = r["tracks"]
        t4 = tr.get("T4_romanized", {}).get("strict_script", {})
        t5 = tr.get("T5_orthography", {}).get("strict", {})
        t6 = tr.get("T6_mixed", {})
        t7 = tr.get("T7_noise", {}).get("abstention_roc", {})
        t8 = tr.get("T8_prior", {})
        lines.append(
            f"| `{r['model']}` | {r['supported_label_count']} | "
            f"{_fmt_pct(tr.get('T1_formal', {}).get('covered_macro_f1'))} | "
            f"{_fmt_pct(tr.get('T2_web', {}).get('covered_macro_f1'))} | "
            f"{_fmt_pct(tr.get('T3_short', {}).get('covered_macro_f1'))} | "
            f"{_fmt_pct(t4.get('all_macro_f1'))} [{_fmt_pct(t4.get('all_micro_acc'))}] | "
            f"{_fmt_pct(t5.get('all_micro_acc'))} | "
            f"{_fmt_pct(t6.get('all_micro_acc'))} | "
            f"{t7.get('partial_auroc_10pct', 0.0):.3f} | "
            f"{_fmt_pct(t8.get('with_prior', {}).get('all_micro_acc'))} ({_fmt_pct(t8.get('unconstrained', {}).get('all_micro_acc'))}) |"
        )

    lines.extend(
        [
            "",
            "## 2. Apples-to-Apples Native Comparison (Shared-54) & Length Decay",
            "",
            "| Model | T1 Shared-54<br>F1 / Acc | T2 Web S54<br>F1 / Acc | T3 Short S54<br>F1 / Acc | 1-10 chars | 11-25 chars | 26-60 chars | 61-150 chars | 151+ chars | T3 ECE |",
            "| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: | ---: |",
        ]
    )
    for r in results:
        s54 = r.get("shared54_tracks") or {}
        lc = r.get("shared54_length_curve") or {}
        ece = (r["tracks"].get("T3_short", {}).get("calibration") or {}).get("ece")
        ece_s = f"{ece:.3f}" if ece is not None else "—"

        def _pair(k: str, m: dict[str, Any] = s54) -> str:
            d = m.get(k) or {}
            return f"{_fmt_pct(d.get('all_macro_f1'))} / {_fmt_pct(d.get('all_micro_acc'))}" if d else "—"

        lines.append(
            f"| `{r['model']}` | {_pair('T1_formal')} | {_pair('T2_web')} | {_pair('T3_short')} | "
            f"{_fmt_pct((lc.get('1-10') or {}).get('all_micro_acc'))} | "
            f"{_fmt_pct((lc.get('11-25') or {}).get('all_micro_acc'))} | "
            f"{_fmt_pct((lc.get('26-60') or {}).get('all_micro_acc'))} | "
            f"{_fmt_pct((lc.get('61-150') or {}).get('all_micro_acc'))} | "
            f"{_fmt_pct((lc.get('151+') or {}).get('all_micro_acc'))} | {ece_s} |"
        )

    lines.extend(
        [
            "",
            f"![Length Decay]({len_chart.name})",
            "",
            "## 3. T4 Informal Romanization Breakdown (Strict Script Accuracy)",
            "",
        ]
    )
    t4_subs = [
        ("bhasha_indic_real", "Indic Real"),
        ("arabizi_real", "Arabizi Real"),
        ("curated_pinyin_spaced", "Pinyin Chat"),
        ("curated_pinyin_compact_v", "Pinyin Compact/v"),
        ("hsk_pinyin_variant", "HSK Pinyin"),
        ("curated_romaji", "Romaji"),
        ("curated_kor_latn", "Korean Latn"),
        ("curated_rus_latn", "Russian Latn"),
        ("curated_arabizi", "Arabizi Chat"),
        ("chalis_cyrillic_romanized", "CHALIS Cyr->Latn"),
    ]
    lines.append("| Model | " + " | ".join(lbl for _, lbl in t4_subs) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in t4_subs) + " |")
    for r in results:
        cells = [_fmt_pct((r["subtracks"].get(k) or {}).get("strict", {}).get("all_micro_acc")) for k, _ in t4_subs]
        lines.append(f"| `{r['model']}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 4. T5 Orthography & Cousin Varieties Breakdown (Strict Accuracy)",
            "",
        ]
    )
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
    for r in results:
        cells = [
            _fmt_pct(((r["subtracks"].get(k) or {}).get("strict") or {}).get("all_micro_acc"))
            for k, _ in t5_subs
        ]
        lines.append(f"| `{r['model']}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 5. T6 Loanwords & Code-Switching Breakdown (All Micro-Acc)",
            "",
        ]
    )
    t6_subs = [
        ("curated_short_loanword_hard", "Short Hard Loanwords"),
        ("curated_loanword_matrix", "Long Matrix Loanwords"),
        ("curated_code_switch", "Curated Code-Switch"),
        ("lince_spaeng_cs", "LinCE Spa-Eng CS"),
        ("lince_hineng_cs", "LinCE Hin-Eng CS"),
    ]
    lines.append("| Model | " + " | ".join(lbl for _, lbl in t6_subs) + " |")
    lines.append("| :--- | " + " | ".join(":---:" for _ in t6_subs) + " |")
    for r in results:
        cells = [_fmt_pct((r["subtracks"].get(k) or {}).get("all_micro_acc")) for k, _ in t6_subs]
        lines.append(f"| `{r['model']}` | " + " | ".join(cells) + " |")

    lines.extend(
        [
            "",
            "## 6. T7 Noise Abstention & Single-Thread CPU Footprint",
            "",
            "| Model | pAUC@10% | Rec@1% FPR | Rec@2% FPR | Rec@5% FPR | Default (FPR / Rec) | Disk (MB) | Net RAM (MB) | Short P50/P95 (µs) | Long P50/P95 (µs) |",
            "| :--- | ---: | ---: | ---: | ---: | :---: | ---: | ---: | :---: | :---: |",
        ]
    )
    for r in results:
        t7 = r["tracks"].get("T7_noise", {}).get("abstention_roc", {})
        rec = t7.get("recall_at_fpr") or {}
        dp = t7.get("default_point") or {}
        dp_s = f"{dp['fpr']*100:.1f}% / {dp['recall']*100:.1f}%" if dp else "—"
        lat = r.get("latency") or {}
        sh = lat.get("short") or {}
        lg = lat.get("long") or {}
        sys_m = r.get("system") or {}
        disk_mb = sys_m.get("model_size_mb") or 0.0
        rss_net = sys_m.get("rss_delta_mb")
        if rss_net is None:
            rss_net = sys_m.get("rss_after_warmup_mb", 0.0) - sys_m.get("rss_before_mb", 0.0)
        lines.append(
            f"| `{r['model']}` | {t7.get('partial_auroc_10pct', 0.0):.3f} | "
            f"{_fmt_pct(rec.get('fpr_0.010'))} | "
            f"{_fmt_pct(rec.get('fpr_0.020'))} | "
            f"{_fmt_pct(rec.get('fpr_0.050'))} | "
            f"{dp_s} | {disk_mb:.2f} | {max(0.0, float(rss_net)):.1f} | "
            f"{sh.get('p50_us', 0):.1f} / {sh.get('p95_us', 0):.1f} | "
            f"{lg.get('p50_us', 0):.1f} / {lg.get('p95_us', 0):.1f} |"
        )
    lines.extend(["", f"![Partial ROC]({roc_chart.name})", ""])

    out_md = REPORTS_DIR / f"{prefix}_{split}.md"
    out_md.write_text("\n".join(lines), encoding="utf-8")
    print(f"Wrote {out_md}")
    return out_md


def main() -> None:
    parser = argparse.ArgumentParser(description="Build comparison report.")
    parser.add_argument("--split", default="fast")
    parser.add_argument("--prefix", default="phase2a")
    parser.add_argument("--models", nargs="*", default=COMPARE_ORDER)
    args = parser.parse_args()
    build_ablation_report(args.split, args.models, prefix=args.prefix)


if __name__ == "__main__":
    main()
