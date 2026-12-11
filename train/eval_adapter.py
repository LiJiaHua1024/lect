"""LectBench DetectorAdapter implementations for Phase 1 lect models (pure-NumPy INT8, PyTorch CPU, Cascade)."""

from __future__ import annotations

import json
import math
from pathlib import Path
from typing import Any

import numpy as np

from bench.baselines import DetectorAdapter
from bench.metrics import Prediction
from bench.taxonomy import canonicalize_general, canonicalize_strict
from train.features import (
    BYTE_PAD_ID,
    DEFAULT_MAX_BYTES,
    extract_byte_ids,
    extract_hash_ids,
    extract_struct_features,
)

PILOT_CKPT_DIR = Path(__file__).resolve().parent / "checkpoints" / "pilot_v1"


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - float(logits.max())
    e = np.exp(z)
    return e / float(e.sum())


def _prediction_from_logits(
    sample_id: str,
    logits: np.ndarray,
    labels: list[str],
    rel_thresh: float,
    *,
    candidates: list[str] | None = None,
) -> Prediction:
    if candidates:
        # Exact Bayesian candidate masking over calibrated logits
        cand_exact = {canonicalize_strict(c): c for c in candidates}
        cand_gen = {canonicalize_general(c): c for c in candidates}
        matched_idx: list[int] = []
        matched_out: list[str] = []
        for idx, lbl in enumerate(labels):
            if lbl in ("zxx_Zxxx", "und_Zyyy"):
                continue
            sc = canonicalize_strict(lbl)
            if sc in cand_exact:
                matched_idx.append(idx)
                matched_out.append(cand_exact[sc])
            else:
                cg = canonicalize_general(lbl)
                if cg in cand_gen and not cand_gen[cg].endswith("_Latn"):
                    matched_idx.append(idx)
                    matched_out.append(cand_gen[cg])
        if matched_idx:
            sub_logits = logits[matched_idx]
            sub_probs = _softmax_np(sub_logits)
            order = np.argsort(-sub_probs)
            best_pos = int(order[0])
            top_k = [(matched_out[int(p)], float(sub_probs[int(p)])) for p in order[:10]]
            best_lbl = matched_out[best_pos]
            best_p = float(sub_probs[best_pos])
            return Prediction(
                sample_id=sample_id,
                pred=best_lbl,
                prob=best_p,
                is_reliable=best_p >= rel_thresh,
                top_k=top_k,
                raw_label=best_lbl,
            )

    probs = _softmax_np(logits)
    top_idx = np.argpartition(-probs, 10)[:10]
    top_idx = top_idx[np.argsort(-probs[top_idx])]
    top_k = [(labels[int(i)], float(probs[int(i)])) for i in top_idx]
    best_lbl, best_p = top_k[0]
    is_rel = (best_lbl not in ("zxx_Zxxx", "und_Zyyy")) and (best_p >= rel_thresh)
    return Prediction(
        sample_id=sample_id,
        pred=best_lbl,
        prob=best_p,
        is_reliable=is_rel,
        top_k=top_k,
        raw_label=best_lbl,
    )


class LectHashInt8Adapter(DetectorAdapter):
    """Zero-PyTorch pure-NumPy INT8 adapter for HashLinearNet (Stage-1)."""

    supports_subset = True

    def __init__(self, name: str = "lect_exp_a_int8", npz_path: Path | None = None) -> None:
        self.name = name
        self.display_name = f"{name} (NumPy INT8, 112 langs)"
        self._npz_path = npz_path or (PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz")
        self._emb_q: np.ndarray | None = None
        self._emb_scale: np.ndarray | None = None
        self._in_norm_w: np.ndarray | None = None
        self._in_norm_b: np.ndarray | None = None
        self._fc1_wt: np.ndarray | None = None
        self._fc1_b: np.ndarray | None = None
        self._fc2_wt: np.ndarray | None = None
        self._fc2_b: np.ndarray | None = None
        self._temp: float = 1.0
        self._rel_thresh: float = 0.0
        self._labels: list[str] = []
        self._num_buckets: int = 262_144

    def load(self) -> None:
        data = np.load(self._npz_path, allow_pickle=False)
        self._emb_q = np.ascontiguousarray(data["emb_q"])  # [H, D] int8
        self._emb_scale = np.ascontiguousarray(data["emb_scale"].astype(np.float32))  # [H]
        self._num_buckets = int(self._emb_q.shape[0])
        self._in_norm_w = data["in_norm_w"].astype(np.float32)
        self._in_norm_b = data["in_norm_b"].astype(np.float32)
        self._fc1_wt = np.ascontiguousarray(data["fc1_w"].astype(np.float32).T)
        self._fc1_b = data["fc1_b"].astype(np.float32)
        self._fc2_wt = np.ascontiguousarray(data["fc2_w"].astype(np.float32).T)
        self._fc2_b = data["fc2_b"].astype(np.float32)
        self._temp = float(data["temperature"][0])
        self._rel_thresh = float(data["rel_thresh"][0])
        self._labels = [str(x) for x in data["labels"].tolist()]
        self.model_size_mb = round(self._npz_path.stat().st_size / (1024 * 1024), 2)

    def supported_labels(self) -> set[str]:
        return set(self._labels)

    def compute_logits(self, text: str) -> np.ndarray:
        assert self._emb_q is not None and self._emb_scale is not None
        assert self._in_norm_w is not None and self._in_norm_b is not None
        assert self._fc1_wt is not None and self._fc1_b is not None
        assert self._fc2_wt is not None and self._fc2_b is not None

        hids = extract_hash_ids(text, num_buckets=self._num_buckets)
        # Dequantize only active buckets and average
        rows = self._emb_q[hids].astype(np.float32)
        rows *= self._emb_scale[hids, None]
        h_emb = rows.mean(axis=0)
        st = extract_struct_features(text)
        x = np.concatenate([h_emb, st])
        mean = float(x.mean())
        var = float(((x - mean) ** 2).mean())
        x = ((x - mean) / math.sqrt(var + 1e-5)) * self._in_norm_w + self._in_norm_b
        h = x @ self._fc1_wt + self._fc1_b
        h *= 1.0 / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
        logits = (h @ self._fc2_wt + self._fc2_b) / self._temp
        return logits

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        logits = self.compute_logits(text)
        return _prediction_from_logits(sample_id, logits, self._labels, self._rel_thresh)

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        logits = self.compute_logits(text)
        return _prediction_from_logits(sample_id, logits, self._labels, self._rel_thresh, candidates=candidates)


class LectTorchAdapter(DetectorAdapter):
    """Single-thread CPU PyTorch adapter for ByteCNN / HybridNet / HashLinear checkpoints."""

    supports_subset = True

    def __init__(self, name: str, ckpt_path: Path, display_name: str | None = None) -> None:
        self.name = name
        self.display_name = display_name or f"{name} (PyTorch CPU, 112 langs)"
        self._ckpt_path = ckpt_path
        self._model: Any = None
        self._labels: list[str] = []
        self._temp: float = 1.0
        self._rel_thresh: float = 0.0
        self._arch: str = ""
        self._num_buckets: int = 262_144

    def load(self) -> None:
        import torch

        from train.models import build_model_from_config

        torch.set_num_threads(1)
        payload = torch.load(self._ckpt_path, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        self._arch = str(cfg["arch"])
        self._num_buckets = int(cfg.get("num_buckets", 262_144))
        model = build_model_from_config(cfg)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        self._model = model
        self._labels = list(payload["labels"])
        self._temp = float(payload["temperature"])
        self._rel_thresh = float(payload["rel_thresh"])
        self.model_size_mb = round(self._ckpt_path.stat().st_size / (1024 * 1024), 2)

    def supported_labels(self) -> set[str]:
        return set(self._labels)

    def compute_logits(self, text: str) -> np.ndarray:
        import torch

        with torch.inference_mode():
            if self._arch in ("hash_linear", "hybrid"):
                hids = extract_hash_ids(text, num_buckets=self._num_buckets)
                h_t = torch.tensor(hids, dtype=torch.long)
                off_t = torch.tensor([0], dtype=torch.long)
            else:
                h_t = torch.empty(0, dtype=torch.long)
                off_t = torch.empty(0, dtype=torch.long)

            if self._arch in ("byte_cnn", "hybrid"):
                raw = text.encode("utf-8", errors="ignore")
                n = len(raw)
                if n == 0:
                    b_t = torch.full((1, 8), BYTE_PAD_ID, dtype=torch.long)
                elif n <= DEFAULT_MAX_BYTES:
                    pad_to = max(8, n)
                    arr = np.full(pad_to, BYTE_PAD_ID, dtype=np.int64)
                    arr[:n] = np.frombuffer(raw, dtype=np.uint8)
                    b_t = torch.from_numpy(arr).unsqueeze(0)
                else:
                    b_t = torch.from_numpy(extract_byte_ids(text).astype(np.int64)).unsqueeze(0)
            else:
                b_t = torch.empty(0, dtype=torch.long)

            st_t = torch.from_numpy(extract_struct_features(text)).unsqueeze(0)
            logits = self._model(h_t, off_t, b_t, st_t).squeeze(0).numpy() / self._temp
            return logits

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        logits = self.compute_logits(text)
        return _prediction_from_logits(sample_id, logits, self._labels, self._rel_thresh)

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        logits = self.compute_logits(text)
        return _prediction_from_logits(sample_id, logits, self._labels, self._rel_thresh, candidates=candidates)


class LectCascadeAdapter(DetectorAdapter):
    """Two-stage cascade: fast NumPy INT8 Stage-1 early-exit -> HybridNet Stage-2 refiner."""

    supports_subset = True

    def __init__(
        self,
        name: str = "lect_exp_d_cascade",
        stage1_npz: Path | None = None,
        stage2_ckpt: Path | None = None,
        config_json: Path | None = None,
        *,
        display_name: str | None = None,
        default_s1_weight: float = 0.50,
    ) -> None:
        self.name = name
        self.display_name = display_name or f"{name} (Stage1 INT8 -> Stage2)"
        self._s1 = LectHashInt8Adapter(name=f"{name}_s1", npz_path=stage1_npz)
        self._s2 = LectTorchAdapter(
            name=f"{name}_s2",
            ckpt_path=stage2_ckpt or (PILOT_CKPT_DIR / "exp_c_hybrid.pt"),
        )
        self._config_json = config_json
        self.tau: float = 0.70
        self.margin: float = 0.50
        self.min_len: int = 12
        self.s1_weight: float = default_s1_weight
        self.total_calls: int = 0
        self.stage2_calls: int = 0

    def load(self) -> None:
        self._s1.load()
        self._s2.load()
        if self._config_json is not None and self._config_json.exists():
            cfg = json.loads(self._config_json.read_text(encoding="utf-8"))
            self.tau = float(cfg.get("tau", self.tau))
            self.margin = float(cfg.get("margin", self.margin))
            self.min_len = int(cfg.get("min_len", self.min_len))
            self.s1_weight = float(cfg.get("s1_weight", self.s1_weight))
        self.model_size_mb = round((self._s1.model_size_mb or 0.0) + (self._s2.model_size_mb or 0.0), 2)

    def supported_labels(self) -> set[str]:
        return self._s1.supported_labels()

    def _route_logits(self, text: str) -> tuple[np.ndarray, float]:
        self.total_calls += 1
        logits1 = self._s1.compute_logits(text)
        probs1 = _softmax_np(logits1)
        top2 = np.argpartition(-probs1, 2)[:2]
        if probs1[top2[0]] < probs1[top2[1]]:
            top2[0], top2[1] = top2[1], top2[0]
        p1, p2 = float(probs1[top2[0]]), float(probs1[top2[1]])
        top1_lbl = self._s1._labels[int(top2[0])]

        if (
            len(text) >= self.min_len
            and p1 >= self.tau
            and (p1 - p2) >= self.margin
            and top1_lbl not in ("zxx_Zxxx", "und_Zyyy")
        ):
            return logits1, self._s1._rel_thresh

        self.stage2_calls += 1
        logits2 = self._s2.compute_logits(text)
        blended = self.s1_weight * logits1 + (1.0 - self.s1_weight) * logits2
        return blended, self._s2._rel_thresh

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        logits, rel_th = self._route_logits(text)
        return _prediction_from_logits(sample_id, logits, self._s1._labels, rel_th)

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        logits, rel_th = self._route_logits(text)
        return _prediction_from_logits(sample_id, logits, self._s1._labels, rel_th, candidates=candidates)


def discover_pilot_adapters() -> list[DetectorAdapter]:
    """Return LectBench adapters for any trained Pilot v1 checkpoints present on disk."""
    out: list[DetectorAdapter] = []
    if (PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz").exists():
        out.append(LectHashInt8Adapter("lect_exp_a_int8", PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz"))
    if (PILOT_CKPT_DIR / "exp_a_hashlinear.pt").exists():
        out.append(
            LectTorchAdapter(
                "lect_exp_a_fp32",
                PILOT_CKPT_DIR / "exp_a_hashlinear.pt",
                "lect_exp_a_fp32 (HashLinear FP32, 112 langs)",
            )
        )
    if (PILOT_CKPT_DIR / "exp_b_bytecnn.pt").exists():
        out.append(
            LectTorchAdapter(
                "lect_exp_b_cnn",
                PILOT_CKPT_DIR / "exp_b_bytecnn.pt",
                "lect_exp_b_cnn (Byte 1D-CNN, 112 langs)",
            )
        )
    if (PILOT_CKPT_DIR / "exp_c_hybrid.pt").exists():
        out.append(
            LectTorchAdapter(
                "lect_exp_c_hybrid",
                PILOT_CKPT_DIR / "exp_c_hybrid.pt",
                "lect_exp_c_hybrid (Hybrid Hash+CNN, 112 langs)",
            )
        )
    if (PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz").exists() and (PILOT_CKPT_DIR / "exp_b_bytecnn.pt").exists():
        out.append(
            LectCascadeAdapter(
                "lect_exp_d_cascade_ab",
                PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz",
                PILOT_CKPT_DIR / "exp_b_bytecnn.pt",
                config_json=None,
                display_name="lect_exp_d_cascade_ab (INT8 -> ByteCNN)",
                default_s1_weight=0.65,
            )
        )
    if (PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz").exists() and (PILOT_CKPT_DIR / "exp_c_hybrid.pt").exists():
        out.append(
            LectCascadeAdapter(
                "lect_exp_d_cascade",
                PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz",
                PILOT_CKPT_DIR / "exp_c_hybrid.pt",
                PILOT_CKPT_DIR / "cascade_config.json",
                display_name="lect_exp_d_cascade (INT8 -> Hybrid)",
            )
        )
    return out
