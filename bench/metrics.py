"""Metrics, calibration, partial ROC (low-FPR abstention), and charts for LectBench."""

from __future__ import annotations

import math
from collections import Counter, defaultdict
from collections.abc import Callable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np

from bench.schema import LENGTH_BUCKETS, Sample


@dataclass(slots=True)
class Prediction:
    sample_id: str
    pred: str | None  # canonical iso639_3_Script or None/und_Zyyy/zxx_Zxxx
    prob: float | None = None  # top-1 confidence in [0, 1] if available
    is_reliable: bool | None = None
    top_k: list[tuple[str, float]] | None = None
    raw_label: str | None = None


def compute_macro_f1(
    gold_sets: Sequence[set[str]],
    preds: Sequence[str | None],
    *,
    min_support: int = 1,
) -> tuple[float, int, dict[str, dict[str, float]]]:
    """Compute macro-averaged F1 across classes present in gold.

    For multi-label gold sets (e.g. genuinely shared cousin sentences where any accepted
    label is valid), predicting an accepted label attributes that sample's support and TP
    to the predicted class (so valid cousin hits do not penalize the other twin's recall).
    Predicting outside the accepted set counts as an FP for the predicted class and an FN
    for the primary gold label (deterministic min).
    """
    tp: Counter[str] = Counter()
    fp: Counter[str] = Counter()
    fn: Counter[str] = Counter()
    support: Counter[str] = Counter()

    for accepted, pred in zip(gold_sets, preds):
        primary = min(accepted)
        support[primary] += 1
        if pred is not None and pred in accepted:
            tp[pred] += 1
            if pred != primary:
                # Re-attribute support to the matched accepted label so precision/recall stay in [0, 1]
                support[primary] -= 1
                support[pred] += 1
        else:
            fn[primary] += 1
            if pred is not None:
                fp[pred] += 1

    per_class: dict[str, dict[str, float]] = {}
    f1_values: list[float] = []
    for cls, sup in sorted(support.items()):
        if sup < min_support:
            continue
        t = tp[cls]
        f_p = fp[cls]
        f_n = fn[cls]
        prec = t / (t + f_p) if (t + f_p) > 0 else 0.0
        rec = t / (t + f_n) if (t + f_n) > 0 else 0.0
        f1 = (2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0
        per_class[cls] = {
            "support": float(sup),
            "precision": prec,
            "recall": rec,
            "f1": f1,
        }
        f1_values.append(f1)

    macro = float(sum(f1_values) / len(f1_values)) if f1_values else 0.0
    return macro, len(f1_values), per_class


def compute_calibration(
    correct_flags: Sequence[bool],
    probs: Sequence[float | None],
    *,
    n_bins: int = 15,
) -> dict[str, float | int | None]:
    pairs = [(1.0 if c else 0.0, float(p)) for c, p in zip(correct_flags, probs) if p is not None and math.isfinite(p)]
    if not pairs:
        return {"ece": None, "nll_top1": None, "n_prob": 0}
    y = np.array([a for a, _ in pairs], dtype=np.float64)
    p = np.clip(np.array([b for _, b in pairs], dtype=np.float64), 1e-6, 1.0 - 1e-6)
    bins = np.linspace(0.0, 1.0, n_bins + 1)
    ece = 0.0
    total = len(y)
    for i in range(n_bins):
        lo, hi = bins[i], bins[i + 1]
        if i == n_bins - 1:
            mask = (p >= lo) & (p <= hi)
        else:
            mask = (p >= lo) & (p < hi)
        cnt = int(mask.sum())
        if cnt > 0:
            acc_bin = float(y[mask].mean())
            conf_bin = float(p[mask].mean())
            ece += (cnt / total) * abs(acc_bin - conf_bin)
    # Binary top-1 calibration log loss (proper scoring rule on top-1 correctness)
    nll = float(-np.mean(y * np.log(p) + (1.0 - y) * np.log(1.0 - p)))
    return {"ece": float(ece), "nll_top1": nll, "n_prob": total}


def evaluate_slice(
    samples: Sequence[Sample],
    preds_by_id: dict[str, Prediction],
    canonicalize: Callable[[str], str],
    supported_labels: set[str] | None = None,
    *,
    strict_script: bool = False,
) -> dict[str, Any]:
    """Evaluate a slice of samples with both All and Covered scopes."""
    if not samples:
        return {"n": 0}

    def norm(lbl: str | None) -> str | None:
        if lbl is None:
            return None
        return canonicalize(lbl)

    norm_supported: set[str] | None = None
    if supported_labels is not None:
        norm_supported = {canonicalize(lbl) for lbl in supported_labels}

    all_golds: list[set[str]] = []
    all_preds: list[str | None] = []
    all_correct: list[bool] = []
    all_probs: list[float | None] = []
    top3_hits = 0
    top3_total = 0

    cov_golds: list[set[str]] = []
    cov_preds: list[str | None] = []
    cov_correct: list[bool] = []

    for s in samples:
        pred_obj = preds_by_id.get(s.id)
        gold_set = {norm(x) for x in s.accepted_labels}
        gold_set.discard(None)
        gold_set_str: set[str] = {x for x in gold_set if x is not None}
        pred_lbl = norm(pred_obj.pred) if pred_obj is not None else None

        is_ok = pred_lbl is not None and pred_lbl in gold_set_str
        all_golds.append(gold_set_str)
        all_preds.append(pred_lbl)
        all_correct.append(is_ok)
        all_probs.append(pred_obj.prob if pred_obj is not None else None)

        if pred_obj is not None and pred_obj.top_k:
            top3_total += 1
            tk = {norm(lbl) for lbl, _ in pred_obj.top_k[:3]}
            if any(g in tk for g in gold_set_str):
                top3_hits += 1

        if norm_supported is not None and any(g in norm_supported for g in gold_set_str):
            cov_golds.append(gold_set_str)
            cov_preds.append(pred_lbl)
            cov_correct.append(is_ok)

    all_macro_f1, all_classes, _ = compute_macro_f1(all_golds, all_preds)
    all_acc = sum(all_correct) / len(all_correct)
    calib = compute_calibration(all_correct, all_probs)

    res: dict[str, Any] = {
        "n": len(samples),
        "all_classes": all_classes,
        "all_micro_acc": round(all_acc, 6),
        "all_macro_f1": round(all_macro_f1, 6),
        "top3_recall": round(top3_hits / top3_total, 6) if top3_total else None,
        "calibration": calib,
    }

    if norm_supported is not None:
        if cov_golds:
            cov_macro_f1, cov_classes, _ = compute_macro_f1(cov_golds, cov_preds)
            cov_acc = sum(cov_correct) / len(cov_correct)
        else:
            cov_macro_f1, cov_classes, cov_acc = 0.0, 0, 0.0
        res.update(
            {
                "covered_n": len(cov_golds),
                "covered_classes": cov_classes,
                "covered_micro_acc": round(cov_acc, 6),
                "covered_macro_f1": round(cov_macro_f1, 6),
            }
        )
    return res


def compute_abstention_roc(
    noise_samples: Sequence[Sample],
    clean_samples: Sequence[Sample],
    preds_by_id: dict[str, Prediction],
    *,
    max_fpr: float = 0.10,
) -> dict[str, Any]:
    """Compute partial ROC for abstention/noise detection (T7 positive vs clean negative).

    Abstention score is defined strictly from detector output:
    - If detector predicts None: score = 2.0 (always abstains first)
    - If detector predicts und_Zyyy / zxx_Zxxx: score = 1.0 + confidence in [1.0, 2.0]
      (higher-confidence explicit noise predictions rank above lower-confidence ones)
    - Else if probability p is available: score = 1.0 - p (lower confidence => higher abstention score)
    - Else if is_reliable is False: score = 1.5 else 0.0.
    Also records the detector's out-of-the-box operating point (default abstention/unreliable flag).
    """

    def _score_and_default(sample: Sample) -> tuple[float, bool]:
        p = preds_by_id.get(sample.id)
        if p is None or p.pred is None:
            return 2.0, True
        if p.pred in ("und_Zyyy", "zxx_Zxxx"):
            conf = float(np.clip(p.prob, 0.0, 1.0)) if (p.prob is not None and math.isfinite(p.prob)) else 1.0
            return 1.0 + conf, True
        default_abstain = (p.is_reliable is False)
        if p.prob is not None and math.isfinite(p.prob):
            return 1.0 - float(np.clip(p.prob, 0.0, 1.0)), default_abstain
        return (1.5 if default_abstain else 0.0), default_abstain

    pos_scores = []
    pos_default = 0
    for s in noise_samples:
        sc, da = _score_and_default(s)
        pos_scores.append(sc)
        if da:
            pos_default += 1

    neg_scores = []
    neg_default = 0
    for s in clean_samples:
        sc, da = _score_and_default(s)
        neg_scores.append(sc)
        if da:
            neg_default += 1

    n_pos = len(pos_scores)
    n_neg = len(neg_scores)
    if n_pos == 0 or n_neg == 0:
        return {"n_pos": n_pos, "n_neg": n_neg}

    y_true = np.concatenate([np.ones(n_pos, dtype=np.int32), np.zeros(n_neg, dtype=np.int32)])
    scores = np.array(pos_scores + neg_scores, dtype=np.float64)

    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y_true[order]
    s_sorted = scores[order]

    # Group ties so step transitions are exact
    distinct_idx = np.where(np.diff(s_sorted) != 0)[0]
    threshold_idx = np.r_[distinct_idx, len(s_sorted) - 1]
    tps = np.cumsum(y_sorted)[threshold_idx]
    fps = (1 + threshold_idx) - tps

    tpr = np.r_[0.0, tps / n_pos]
    fpr = np.r_[0.0, fps / n_neg]

    # Full AUROC & partial AUROC normalized to [0, 1] on [0, max_fpr]
    full_auroc = float(np.trapezoid(tpr, fpr))

    # Interpolate curve up to max_fpr
    mask = fpr <= max_fpr
    fpr_p = fpr[mask]
    tpr_p = tpr[mask]
    if fpr_p[-1] < max_fpr:
        interp_tpr = float(np.interp(max_fpr, fpr, tpr))
        fpr_p = np.r_[fpr_p, max_fpr]
        tpr_p = np.r_[tpr_p, interp_tpr]
    partial_auc_norm = float(np.trapezoid(tpr_p, fpr_p) / max_fpr) if max_fpr > 0 else 0.0

    # Recall at fixed low-FPR targets
    recall_at_fpr = {}
    for target in (0.005, 0.01, 0.02, 0.05):
        recall_at_fpr[f"fpr_{target:.3f}"] = round(float(np.interp(target, fpr, tpr)), 6)

    # Downsample curve points for JSON storage (max ~80 points on [0, max_fpr])
    step = max(1, len(fpr_p) // 80)
    curve_fpr = [round(float(x), 6) for x in fpr_p[::step]]
    curve_tpr = [round(float(x), 6) for x in tpr_p[::step]]
    if curve_fpr[-1] != round(float(fpr_p[-1]), 6):
        curve_fpr.append(round(float(fpr_p[-1]), 6))
        curve_tpr.append(round(float(tpr_p[-1]), 6))

    return {
        "n_pos": n_pos,
        "n_neg": n_neg,
        "full_auroc": round(full_auroc, 6),
        "partial_auroc_10pct": round(partial_auc_norm, 6),
        "recall_at_fpr": recall_at_fpr,
        "default_point": {
            "fpr": round(neg_default / n_neg, 6),
            "recall": round(pos_default / n_pos, 6),
        },
        "curve": {"fpr": curve_fpr, "tpr": curve_tpr},
    }


def evaluate_length_curve(
    samples: Sequence[Sample],
    preds_by_id: dict[str, Prediction],
    canonicalize: Callable[[str], str],
    supported_labels: set[str] | None = None,
    *,
    strict_script: bool = False,
) -> dict[str, dict[str, Any]]:
    by_bucket: dict[str, list[Sample]] = defaultdict(list)
    for s in samples:
        by_bucket[s.length_bucket].append(s)
    out: dict[str, dict[str, Any]] = {}
    for name, _, _ in LENGTH_BUCKETS:
        bucket_samples = by_bucket.get(name, [])
        if bucket_samples:
            out[name] = evaluate_slice(
                bucket_samples,
                preds_by_id,
                canonicalize,
                supported_labels,
                strict_script=strict_script,
            )
    return out


def plot_partial_roc(
    roc_by_model: dict[str, dict[str, Any]],
    out_path: Path,
    *,
    max_fpr: float = 0.10,
    title: str = "T7 Noise / Non-Language Abstention (Partial ROC, Low-FPR Region)",
    featured_models: Sequence[str] | None = None,
) -> None:
    """Plot partial ROC with strict z-order (background < grid < lines < labels)."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    palette = [
        "#2563eb",  # blue
        "#dc2626",  # red
        "#059669",  # emerald
        "#d97706",  # amber
        "#7c3aed",  # violet
        "#0891b2",  # cyan
        "#db2777",  # pink
        "#475569",  # slate
        "#111827",  # charcoal (stands out for hero lect curve)
        "#65a30d",  # lime
        "#ea580c",  # orange
        "#9333ea",  # purple
    ]
    linestyles = ["-", "-", "-", "--", "-", "-.", ":", "--", "-", "-.", ":", "--"]

    items = list(roc_by_model.items())
    if featured_models:
        order = [m for m in featured_models if m in roc_by_model]
        items = [(m, roc_by_model[m]) for m in order]

    fig, ax = plt.subplots(figsize=(8.8, 5.4), dpi=160)
    fig.patch.set_facecolor("#ffffff")
    ax.set_facecolor("#f8fafc")

    # Layer 1: subtle region shading
    ax.axvspan(0.0, 1.0, color="#e0f2fe", alpha=0.45, zorder=1)

    # Layer 2: grid & spines
    ax.set_axisbelow(True)
    ax.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.8, zorder=2)
    for spine in ax.spines.values():
        spine.set_color("#94a3b8")
        spine.set_linewidth(0.9)
        spine.set_zorder(2)

    # Layer 3: curves & default operating points
    plotted = 0
    for idx, (model_name, data) in enumerate(items):
        curve = data.get("curve")
        if not curve:
            continue
        fpr = np.array(curve["fpr"], dtype=np.float64)
        tpr = np.array(curve["tpr"], dtype=np.float64)
        mask = fpr <= max_fpr
        fpr_c = fpr[mask]
        tpr_c = tpr[mask]
        if len(fpr_c) == 0:
            continue
        if fpr_c[-1] < max_fpr:
            tpr_c = np.r_[tpr_c, float(np.interp(max_fpr, fpr, tpr))]
            fpr_c = np.r_[fpr_c, max_fpr]
        color = palette[idx % len(palette)]
        ls = linestyles[idx % len(linestyles)]
        is_hero = model_name == "lect_v05_rust_cascade"
        if is_hero:
            color = "#111827"
            ls = "-"
        pauc = data.get("partial_auroc_10pct", 0.0)
        dp = data.get("default_point")
        dp_note = f", def={dp['fpr']*100:.1f}%/{dp['recall']*100:.0f}%" if dp else ""
        ax.plot(
            fpr_c * 100.0,
            tpr_c * 100.0,
            label=f"{model_name} (pAUC@10%={pauc:.3f}{dp_note})",
            color=color,
            linestyle=ls,
            linewidth=2.7 if is_hero else 2.0,
            zorder=6 if is_hero else 4,
        )
        if dp and dp["fpr"] <= max_fpr:
            ax.scatter(
                [dp["fpr"] * 100.0],
                [dp["recall"] * 100.0],
                color=color,
                edgecolor="#ffffff",
                linewidth=1.3,
                s=76 if is_hero else 60,
                zorder=7 if is_hero else 5,
            )
        plotted += 1

    ax.set_xlim(0.0, max_fpr * 100.0)
    ax.set_ylim(0.0, 107.0)
    ax.set_xlabel("False Positive Rate on Clean Text (%)", fontsize=10.5)
    ax.set_ylabel("Noise / Undetermined Abstention Recall (%)", fontsize=10.5)
    ax.set_title(title, fontsize=11.5, pad=10)

    # Layer 4 (topmost): region badge placed above 100% line so zero curves are obscured
    ax.text(
        0.5,
        105.0,
        "FPR < 1%",
        fontsize=8.5,
        color="#0369a1",
        ha="center",
        va="top",
        bbox={"boxstyle": "round,pad=0.22", "facecolor": "#ffffff", "edgecolor": "#bae6fd", "alpha": 0.96},
        zorder=10,
    )
    if plotted > 0:
        leg = ax.legend(
            loc="upper center",
            bbox_to_anchor=(0.5, -0.15),
            ncol=2,
            frameon=True,
            facecolor="#ffffff",
            edgecolor="#cbd5e1",
            framealpha=0.98,
            fontsize=8.3,
        )
        leg.set_zorder(10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.tight_layout()
    fig.savefig(out_path, format=out_path.suffix.lstrip(".") or "png", bbox_inches="tight")
    plt.close(fig)


def plot_length_decay(
    length_by_model: dict[str, dict[str, dict[str, Any]]],
    out_path: Path,
    *,
    metric_key: str = "covered_micro_acc",
    title: str = "Accuracy vs. Input Length (Native Text, Shared-54 Languages)",
    featured_models: Sequence[str] | None = None,
) -> None:
    """Plot accuracy across length buckets with distinct colors and strict z-order."""
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    bucket_names = [b[0] for b in LENGTH_BUCKETS]
    xs = np.arange(len(bucket_names))
    palette = [
        "#2563eb",  # blue
        "#dc2626",  # red
        "#059669",  # emerald
        "#d97706",  # amber
        "#7c3aed",  # violet
        "#0891b2",  # cyan
        "#db2777",  # pink
        "#475569",  # slate
        "#111827",  # charcoal
        "#65a30d",  # lime
        "#ea580c",  # orange
        "#9333ea",  # purple
    ]
    linestyles = ["-", "-", "--", "--", "-", "-", "-.", "--", "-", ":", "-.", ":"]
    markers = ["o", "s", "^", "v", "D", "P", "*", "X", "o", "d", "p", "h"]

    items = list(length_by_model.items())
    if featured_models:
        order = [m for m in featured_models if m in length_by_model]
        items = [(m, length_by_model[m]) for m in order]

    fig, (ax_full, ax_zoom) = plt.subplots(
        1,
        2,
        figsize=(11.4, 4.9),
        dpi=160,
        gridspec_kw={"width_ratios": [1.05, 1.05], "wspace": 0.18},
    )
    fig.patch.set_facecolor("#ffffff")
    for ax in (ax_full, ax_zoom):
        ax.set_facecolor("#f8fafc")
        ax.set_axisbelow(True)
        ax.grid(True, linestyle="--", linewidth=0.6, color="#cbd5e1", alpha=0.8, zorder=2)
        for spine in ax.spines.values():
            spine.set_color("#94a3b8")
            spine.set_linewidth(0.9)
            spine.set_zorder(2)

    handles = []
    labels = []
    for idx, (model_name, buckets) in enumerate(items):
        ys = []
        valid_x = []
        for i, bname in enumerate(bucket_names):
            info = buckets.get(bname)
            if info and metric_key in info:
                valid_x.append(xs[i])
                ys.append(info[metric_key] * 100.0)
        if valid_x:
            is_hero = model_name == "lect_v05_rust_cascade"
            color = "#111827" if is_hero else palette[idx % len(palette)]
            ls = "-" if is_hero else linestyles[idx % len(linestyles)]
            kw = {
                "marker": markers[idx % len(markers)],
                "markersize": 6.2 if is_hero else 4.8,
                "linewidth": 2.6 if is_hero else 1.8,
                "linestyle": ls,
                "color": color,
                "zorder": 6 if is_hero else 4,
            }
            (line,) = ax_full.plot(valid_x, ys, label=model_name, **kw)
            ax_zoom.plot(valid_x, ys, **kw)
            handles.append(line)
            labels.append(model_name)

    short_labels = ["1–10", "11–25", "26–60", "61–150", "151+"]
    for ax in (ax_full, ax_zoom):
        ax.set_xticks(xs)
        ax.set_xticklabels(short_labels, fontsize=9.2)
        ax.set_xlabel("Input Length (chars)", fontsize=9.8)

    ax_full.set_ylim(55.0, 101.5)
    ax_full.set_ylabel("Accuracy (%)", fontsize=10.2)
    ax_full.set_title("Full Range (55%–101%)", fontsize=10.5, pad=6)
    ax_full.axhspan(80.0, 100.5, color="#e0f2fe", alpha=0.28, zorder=1)

    ax_zoom.set_ylim(80.0, 100.5)
    ax_zoom.set_title("Top-End Zoom (80%–100%)", fontsize=10.5, pad=6)

    fig.suptitle(title, fontsize=11.8, y=0.98)
    leg = fig.legend(
        handles,
        labels,
        loc="upper center",
        bbox_to_anchor=(0.5, 0.02),
        ncol=3,
        frameon=True,
        facecolor="#ffffff",
        edgecolor="#cbd5e1",
        framealpha=0.98,
        fontsize=8.6,
    )
    leg.set_zorder(10)

    out_path.parent.mkdir(parents=True, exist_ok=True)
    fig.subplots_adjust(top=0.86, bottom=0.14, left=0.07, right=0.98)
    fig.savefig(out_path, format=out_path.suffix.lstrip(".") or "png", bbox_inches="tight")
    plt.close(fig)
