"""LectBench DetectorAdapter implementations for lect models (NumPy INT8, PyTorch CPU, Dual-Head Cascade)."""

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
    extract_byte_ids,
    extract_hash_ids,
    extract_struct_features,
    normalize_bytes_text,
)

PILOT_CKPT_DIR = Path(__file__).resolve().parent / "checkpoints" / "pilot_v1"
V2_CKPT_DIR = Path(__file__).resolve().parent / "checkpoints" / "scale_v2"
V2B_CKPT_DIR = Path(__file__).resolve().parent / "checkpoints" / "scale_v2b"
V3_CKPT_DIR = Path(__file__).resolve().parent / "checkpoints" / "scale_v3"
V4_CKPT_DIR = Path(__file__).resolve().parent / "checkpoints" / "scale_v4"


def _softmax_np(logits: np.ndarray) -> np.ndarray:
    z = logits - float(logits.max())
    e = np.exp(z)
    return e / float(e.sum())


def _fuse_probs_with_noise(
    logits: np.ndarray,
    labels: list[str],
    noise_prob: float | None,
    noise_alpha: float = 0.5,
) -> np.ndarray:
    """Combine calibrated multiclass probabilities with Stage-2 binary noise_head probability."""
    probs = _softmax_np(logits)
    if noise_prob is None or noise_alpha <= 0.0:
        return probs
    p_n = float(np.clip(noise_prob, 0.0, 0.9999))
    try:
        zxx_i = labels.index("zxx_Zxxx")
        und_i = labels.index("und_Zyyy")
    except ValueError:
        return probs
    # Soft Bayesian mixture between multiclass posterior and binary noise head
    cls_noise = float(probs[zxx_i] + probs[und_i])
    fused_noise = (1.0 - noise_alpha) * cls_noise + noise_alpha * p_n
    non_noise_mass = max(1e-7, 1.0 - cls_noise)
    out = probs.copy()
    scale_lang = (1.0 - fused_noise) / non_noise_mass
    out *= scale_lang
    # Split fused_noise between zxx and und using their relative multiclass preference
    if cls_noise > 1e-6:
        zxx_share = float(probs[zxx_i]) / cls_noise
    else:
        zxx_share = 0.85
    out[zxx_i] = fused_noise * zxx_share
    out[und_i] = fused_noise * (1.0 - zxx_share)
    # Phase 6 / v0.3.0 Scale v4 checkpoints (53.8k Gemini v0.2+v0.3 + 1M-bucket S1 + 3-block S2)
    s1_v4 = V4_CKPT_DIR / "v4_stage1_hash_int8.npz"
    s2_v4 = V4_CKPT_DIR / "v4_stage2_cnn.pt"
    if s1_v4.exists():
        out.append(LectHashInt8Adapter("lect_v4_stage1_int8", s1_v4))
    if s2_v4.exists():
        out.append(LectTorchAdapter("lect_v4_stage2_cnn", s2_v4, "lect_v4_stage2_cnn (ByteCNN v4 3-Block DualHead, 122 langs)", noise_alpha=0.45))
    if s1_v4.exists() and s2_v4.exists():
        out.append(
            LectCascadeAdapter(
                "lect_v4_cascade",
                s1_v4,
                s2_v4,
                config_json=V4_CKPT_DIR / "cascade_v4_config.json",
                display_name="lect_v4_cascade (Stage1 1M INT8 -> Stage2 3-Block CNN v0.3)",
                default_s1_weight=0.70,
                default_noise_alpha=0.45,
            )
        )
    return out


def _prediction_from_logits(
    sample_id: str,
    logits: np.ndarray,
    labels: list[str],
    rel_thresh: float,
    *,
    candidates: list[str] | None = None,
    noise_prob: float | None = None,
    noise_alpha: float = 0.0,
) -> Prediction:
    if candidates:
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

    probs = _fuse_probs_with_noise(logits, labels, noise_prob, noise_alpha=noise_alpha)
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
        self.display_name = f"{name} (NumPy INT8)"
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
        self._struct_dim: int = 40
        self._labels: list[str] = []
        self._num_buckets: int = 262_144

    def load(self) -> None:
        data = np.load(self._npz_path, allow_pickle=False)
        self._emb_q = np.ascontiguousarray(data["emb_q"])
        self._emb_scale = np.ascontiguousarray(data["emb_scale"].astype(np.float32))
        self._num_buckets = int(self._emb_q.shape[0])
        self._in_norm_w = data["in_norm_w"].astype(np.float32)
        self._in_norm_b = data["in_norm_b"].astype(np.float32)
        self._fc1_wt = np.ascontiguousarray(data["fc1_w"].astype(np.float32).T)
        self._fc1_b = data["fc1_b"].astype(np.float32)
        self._fc2_wt = np.ascontiguousarray(data["fc2_w"].astype(np.float32).T)
        self._fc2_b = data["fc2_b"].astype(np.float32)
        self._temp = float(data["temperature"][0])
        self._rel_thresh = float(data["rel_thresh"][0])
        self._struct_dim = int(data["struct_dim"][0]) if "struct_dim" in data else int(self._in_norm_w.shape[0] - self._emb_q.shape[1])
        self._labels = [str(x) for x in data["labels"].tolist()]
        self.model_size_mb = round(self._npz_path.stat().st_size / (1024 * 1024), 2)

    def supported_labels(self) -> set[str]:
        return set(self._labels)

    def compute_logits_with_struct(self, text: str) -> tuple[np.ndarray, np.ndarray]:
        assert self._emb_q is not None and self._emb_scale is not None
        assert self._in_norm_w is not None and self._in_norm_b is not None
        assert self._fc1_wt is not None and self._fc1_b is not None
        assert self._fc2_wt is not None and self._fc2_b is not None

        hids = extract_hash_ids(text, num_buckets=self._num_buckets)
        rows = self._emb_q[hids].astype(np.float32)
        rows *= self._emb_scale[hids, None]
        h_emb = rows.mean(axis=0)
        st_full = extract_struct_features(text)
        st = st_full[: self._struct_dim]
        x = np.concatenate([h_emb, st])
        mean = float(x.mean())
        var = float(((x - mean) ** 2).mean())
        x = ((x - mean) / math.sqrt(var + 1e-5)) * self._in_norm_w + self._in_norm_b
        h = x @ self._fc1_wt + self._fc1_b
        h *= 1.0 / (1.0 + np.exp(-np.clip(h, -20.0, 20.0)))
        logits = (h @ self._fc2_wt + self._fc2_b) / self._temp
        return logits, st_full

    def compute_logits(self, text: str) -> np.ndarray:
        logits, _ = self.compute_logits_with_struct(text)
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

    def __init__(
        self,
        name: str,
        ckpt_path: Path,
        display_name: str | None = None,
        *,
        noise_alpha: float = 0.50,
    ) -> None:
        self.name = name
        self.display_name = display_name or f"{name} (PyTorch CPU)"
        self._ckpt_path = ckpt_path
        self._noise_alpha = noise_alpha
        self._model: Any = None
        self._labels: list[str] = []
        self._temp: float = 1.0
        self._rel_thresh: float = 0.0
        self._arch: str = ""
        self._num_buckets: int = 262_144
        self._struct_dim: int = 40
        self._norm_type: str = "groupnorm"
        self._max_bytes: int = 192
        self._has_aux: bool = False

    def load(self) -> None:
        import torch

        from train.models import build_model_from_config

        torch.set_num_threads(1)
        payload = torch.load(self._ckpt_path, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        self._arch = str(cfg["arch"])
        self._num_buckets = int(cfg.get("num_buckets", 262_144))
        self._struct_dim = int(cfg.get("struct_dim", 40))
        self._norm_type = str(cfg.get("norm_type", "groupnorm"))
        self._max_bytes = int(cfg.get("max_bytes", 192 if self._struct_dim >= 48 else 256))
        model = build_model_from_config(cfg)
        model.load_state_dict(payload["state_dict"])
        model.eval()
        self._model = model
        self._has_aux = hasattr(model, "forward_with_aux") and bool(cfg.get("has_noise_head", False))
        self._labels = list(payload["labels"])
        self._temp = float(payload["temperature"])
        self._rel_thresh = float(payload["rel_thresh"])
        self.model_size_mb = round(self._ckpt_path.stat().st_size / (1024 * 1024), 2)

    def supported_labels(self) -> set[str]:
        return set(self._labels)

    def compute_logits_and_noise(self, text: str, st_full: np.ndarray | None = None) -> tuple[np.ndarray, float | None]:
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
                if self._norm_type == "layernorm":
                    # Length-invariant Channel LayerNorm: run at true input byte length (3-6x faster on short text!)
                    raw = normalize_bytes_text(text).encode("utf-8", errors="ignore")
                    n = len(raw)
                    if n == 0:
                        b_t = torch.full((1, 8), BYTE_PAD_ID, dtype=torch.long)
                    elif n <= self._max_bytes:
                        pad_to = max(8, n)
                        arr = np.full(pad_to, BYTE_PAD_ID, dtype=np.int64)
                        arr[:n] = np.frombuffer(raw, dtype=np.uint8)
                        b_t = torch.from_numpy(arr).unsqueeze(0)
                    else:
                        b_t = torch.from_numpy(extract_byte_ids(text, max_bytes=self._max_bytes).astype(np.int64)).unsqueeze(0)
                else:
                    # Legacy GroupNorm checkpoints require fixed training length padding
                    b_t = torch.from_numpy(extract_byte_ids(text, max_bytes=self._max_bytes).astype(np.int64)).unsqueeze(0)
            else:
                b_t = torch.empty(0, dtype=torch.long)

            st_vec = (st_full if st_full is not None else extract_struct_features(text))[: self._struct_dim]
            st_t = torch.from_numpy(st_vec).unsqueeze(0)
            if self._has_aux:
                logits_t, n_logit_t = self._model.forward_with_aux(h_t, off_t, b_t, st_t)
                logits = logits_t.squeeze(0).numpy() / self._temp
                noise_p = float(torch.sigmoid(n_logit_t).item()) if n_logit_t is not None else None
                return logits, noise_p
            logits = self._model(h_t, off_t, b_t, st_t).squeeze(0).numpy() / self._temp
            return logits, None

    def compute_logits(self, text: str) -> np.ndarray:
        logits, _ = self.compute_logits_and_noise(text)
        return logits

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        logits, noise_p = self.compute_logits_and_noise(text)
        return _prediction_from_logits(
            sample_id,
            logits,
            self._labels,
            self._rel_thresh,
            noise_prob=noise_p,
            noise_alpha=self._noise_alpha if noise_p is not None else 0.0,
        )

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        logits, _ = self.compute_logits_and_noise(text)
        return _prediction_from_logits(sample_id, logits, self._labels, self._rel_thresh, candidates=candidates)


def _looks_like_clean_prose(st: np.ndarray) -> bool:
    """Zero-cost structural guard routing code, gibberish, hashes, and antspeak to Stage-2."""
    # Indices from train/script_guard.py (valid for both 40-dim and 48-dim)
    digit_ratio = float(st[27])
    code_punct = float(st[29])
    single_tok = float(st[33])
    mixed_alnum = float(st[34])
    max_run = float(st[35])
    if code_punct >= 0.08 or digit_ratio >= 0.22 or single_tok >= 0.35 or mixed_alnum >= 0.30 or max_run >= 0.30:
        return False
    if len(st) >= 48:
        latn_ratio = float(st[0] + st[1])
        latn_vowel = float(st[40])
        sym_in_word = float(st[46])
        if sym_in_word >= 0.25:
            return False
        # Consonant-mash or vowel-starved Latin gibberish / acronyms / SKUs
        if latn_ratio >= 0.50 and (latn_vowel < 0.16 or latn_vowel > 0.72):
            return False
    # Bare domain / bare email / license plate / short alnum code ALWAYS goes to Stage-2
    return not (len(st) >= 50 and (float(st[48]) > 0.25 or float(st[49]) > 0.25))


class LectCascadeAdapter(DetectorAdapter):
    """Two-stage orthogonal cascade: Stage-1 INT8 early-exit -> Stage-2 ByteCNN/Hybrid refiner."""

    supports_subset = True

    def __init__(
        self,
        name: str = "lect_v2_cascade",
        stage1_npz: Path | None = None,
        stage2_ckpt: Path | None = None,
        config_json: Path | None = None,
        *,
        display_name: str | None = None,
        default_s1_weight: float = 0.65,
        default_noise_alpha: float = 0.55,
    ) -> None:
        self.name = name
        self.display_name = display_name or f"{name} (Stage1 INT8 -> Stage2)"
        self._s1 = LectHashInt8Adapter(name=f"{name}_s1", npz_path=stage1_npz)
        self._s2 = LectTorchAdapter(
            name=f"{name}_s2",
            ckpt_path=stage2_ckpt or (V2_CKPT_DIR / "v2_stage2_cnn.pt"),
        )
        self._config_json = config_json
        self.tau: float = 0.85
        self.margin: float = 0.70
        self.min_len: int = 12
        self.s1_weight: float = default_s1_weight
        self.noise_alpha: float = default_noise_alpha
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
            self.noise_alpha = float(cfg.get("noise_alpha", self.noise_alpha))
        self.model_size_mb = round((self._s1.model_size_mb or 0.0) + (self._s2.model_size_mb or 0.0), 2)

    def supported_labels(self) -> set[str]:
        return self._s1.supported_labels()

    def _route(self, text: str) -> tuple[np.ndarray, float, float | None]:
        self.total_calls += 1
        logits1, st_full = self._s1.compute_logits_with_struct(text)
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
            and _looks_like_clean_prose(st_full)
        ):
            return logits1, self._s1._rel_thresh, None

        self.stage2_calls += 1
        logits2, noise_p = self._s2.compute_logits_and_noise(text, st_full=st_full)
        blended = self.s1_weight * logits1 + (1.0 - self.s1_weight) * logits2
        return blended, self._s2._rel_thresh, noise_p

    def predict_one(self, sample_id: str, text: str) -> Prediction:
        logits, rel_th, noise_p = self._route(text)
        return _prediction_from_logits(
            sample_id,
            logits,
            self._s1._labels,
            rel_th,
            noise_prob=noise_p,
            noise_alpha=self.noise_alpha if noise_p is not None else 0.0,
        )

    def predict_with_candidates(self, sample_id: str, text: str, candidates: list[str]) -> Prediction:
        logits, rel_th, _ = self._route(text)
        return _prediction_from_logits(sample_id, logits, self._s1._labels, rel_th, candidates=candidates)


def discover_pilot_adapters() -> list[DetectorAdapter]:
    """Return LectBench adapters for trained Pilot v1 and Scale v2 checkpoints present on disk."""
    out: list[DetectorAdapter] = []

    # Phase 1 Pilot v1 checkpoints
    if (PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz").exists():
        out.append(LectHashInt8Adapter("lect_exp_a_int8", PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz"))
    if (PILOT_CKPT_DIR / "exp_b_bytecnn.pt").exists():
        out.append(LectTorchAdapter("lect_exp_b_cnn", PILOT_CKPT_DIR / "exp_b_bytecnn.pt", "lect_exp_b_cnn (Byte 1D-CNN, 112 langs)"))
    if (PILOT_CKPT_DIR / "exp_c_hybrid.pt").exists():
        out.append(LectTorchAdapter("lect_exp_c_hybrid", PILOT_CKPT_DIR / "exp_c_hybrid.pt", "lect_exp_c_hybrid (Hybrid, 112 langs)"))
    if (PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz").exists() and (PILOT_CKPT_DIR / "exp_b_bytecnn.pt").exists():
        out.append(
            LectCascadeAdapter(
                "lect_exp_d_cascade_ab",
                PILOT_CKPT_DIR / "exp_a_hashlinear_int8.npz",
                PILOT_CKPT_DIR / "exp_b_bytecnn.pt",
                config_json=None,
                display_name="lect_exp_d_cascade_ab (INT8 -> ByteCNN)",
                default_s1_weight=0.65,
                default_noise_alpha=0.0,
            )
        )

    # Phase 2A Scale v2 checkpoints (122 classes)
    s1_v2 = V2_CKPT_DIR / "v2_stage1_hash_int8.npz"
    s2_v2 = V2_CKPT_DIR / "v2_stage2_cnn.pt"
    if s1_v2.exists():
        out.append(LectHashInt8Adapter("lect_v2_stage1_int8", s1_v2))
    if s2_v2.exists():
        out.append(LectTorchAdapter("lect_v2_stage2_cnn", s2_v2, "lect_v2_stage2_cnn (ByteCNN v2 DualHead, 122 langs)", noise_alpha=0.55))
    if s1_v2.exists() and s2_v2.exists():
        out.append(
            LectCascadeAdapter(
                "lect_v2_cascade",
                s1_v2,
                s2_v2,
                config_json=V2_CKPT_DIR / "cascade_v2_config.json",
                display_name="lect_v2_cascade (Stage1 INT8 -> Stage2 DualHead CNN, 122 langs)",
                default_s1_weight=0.65,
                default_noise_alpha=0.55,
            )
        )
    # Phase 2B Scale v2b checkpoints (Active Learning + LayerNorm Dual-Head CNN, 122 classes)
    s1_v2b = V2B_CKPT_DIR / "v2b_stage1_hash_int8.npz"
    s2_v2b = V2B_CKPT_DIR / "v2b_stage2_cnn.pt"
    if s1_v2b.exists():
        out.append(LectHashInt8Adapter("lect_v2b_stage1_int8", s1_v2b))
    if s2_v2b.exists():
        out.append(LectTorchAdapter("lect_v2b_stage2_cnn", s2_v2b, "lect_v2b_stage2_cnn (ByteCNN v2B LayerNorm DualHead, 122 langs)", noise_alpha=0.50))
    if s1_v2b.exists() and s2_v2b.exists():
        out.append(
            LectCascadeAdapter(
                "lect_v2b_cascade",
                s1_v2b,
                s2_v2b,
                config_json=V2B_CKPT_DIR / "cascade_v2b_config.json",
                display_name="lect_v2b_cascade (Stage1 INT8 -> Stage2 LayerNorm CNN, 122 langs)",
                default_s1_weight=0.62,
                default_noise_alpha=0.50,
            )
        )
    s2_spec = V2B_CKPT_DIR / "v2b_stage2_specialist.pt"
    if s1_v2b.exists() and s2_spec.exists():
        out.append(
            LectCascadeAdapter(
                "lect_v2b_specialist_cascade",
                s1_v2b,
                s2_spec,
                config_json=V2B_CKPT_DIR / "cascade_v2b_specialist_config.json",
                display_name="lect_v2b_specialist_cascade (Stage1 Frozen -> Stage2 Residual Specialist)",
                default_s1_weight=0.70,
                default_noise_alpha=0.50,
            )
        )
    # Phase 5 / v0.2.0 Scale v3 checkpoints (Gemini-distilled + clean balanced scaling)
    s1_v3 = V3_CKPT_DIR / "v3_stage1_hash_int8.npz"
    s2_v3 = V3_CKPT_DIR / "v3_stage2_cnn.pt"
    if s1_v3.exists():
        out.append(LectHashInt8Adapter("lect_v3_stage1_int8", s1_v3))
    if s2_v3.exists():
        out.append(LectTorchAdapter("lect_v3_stage2_cnn", s2_v3, "lect_v3_stage2_cnn (ByteCNN v3 LayerNorm DualHead, 122 langs)", noise_alpha=0.50))
    if s1_v3.exists() and s2_v3.exists():
        out.append(
            LectCascadeAdapter(
                "lect_v3_cascade",
                s1_v3,
                s2_v3,
                config_json=V3_CKPT_DIR / "cascade_v3_config.json",
                display_name="lect_v3_cascade (Stage1 INT8 -> Stage2 LayerNorm CNN v0.2)",
                default_s1_weight=0.62,
                default_noise_alpha=0.50,
            )
        )
    # Phase 6 / v0.3.0 Scale v4 checkpoints (53.8k Gemini v0.2+v0.3 + 1M-bucket S1 + 3-block S2)
    s1_v4 = V4_CKPT_DIR / "v4_stage1_hash_int8.npz"
    s2_v4 = V4_CKPT_DIR / "v4_stage2_cnn.pt"
    if s1_v4.exists():
        out.append(LectHashInt8Adapter("lect_v4_stage1_int8", s1_v4))
    if s2_v4.exists():
        out.append(LectTorchAdapter("lect_v4_stage2_cnn", s2_v4, "lect_v4_stage2_cnn (ByteCNN v4 3-Block DualHead, 122 langs)", noise_alpha=0.45))
    if s1_v4.exists() and s2_v4.exists():
        out.append(
            LectCascadeAdapter(
                "lect_v4_cascade",
                s1_v4,
                s2_v4,
                config_json=V4_CKPT_DIR / "cascade_v4_config.json",
                display_name="lect_v4_cascade (Stage1 1M INT8 -> Stage2 3-Block CNN v0.3)",
                default_s1_weight=0.70,
                default_noise_alpha=0.45,
            )
        )
    return out
