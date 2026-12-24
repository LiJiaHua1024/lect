"""Architecture trainer with BF16, hash feature dropout, auxiliary Noise/OOD head, Dev calibration, and INT8 export.

Designed to be wrapped with `descend run --name <exp> -- uv run --group bench --group train python -m train.train_ablation ...`
so step-level train/val losses stream live to the desktop monitor.
"""

from __future__ import annotations

import argparse
import copy
import itertools
import json
import math
import os
import queue
import random
import signal
import threading
import time
import unicodedata
from pathlib import Path
from typing import Any

import numpy as np
import torch
import torch.nn.functional as F
from torch import nn

from lect._core import extract_struct_batch_py
from train.features import BYTE_PAD_ID, DEFAULT_MAX_HASHES, DEFAULT_NUM_BUCKETS, extract_hash_ids
from train.featurize_cache import ID_TO_KIND
from train.models import ByteCNNNet, HashLinearNet, HybridNet
from train.script_guard import LABEL_TO_ID, NUM_CLASSES, V1_LABELS_ORDERED


def compute_kd_loss_rows(
    logits_f: torch.Tensor,
    t_idx: torch.Tensor,
    t_log: torch.Tensor,
    *,
    kd_temp: float,
    t_lse_t1: torch.Tensor | None = None,
    t_lse_tau: torch.Tensor | None = None,
    cached_tau: float | None = None,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Compute per-row KD loss and true teacher top-1 probability.

    When exact full-vocabulary logsumexp is available (`t_lse_tau` at matching `kd_temp`, or
    `t_lse_t1` at `kd_temp == 1.0`), computes the exact lumped (Top-K + Tail) KL divergence so
    residual probability mass outside Top-K is preserved instead of renormalized away.
    """
    s_logp_all = F.log_softmax(logits_f / kd_temp, dim=1)
    s_logp_top = s_logp_all.gather(1, t_idx)

    if t_lse_t1 is not None:
        t_top1_p = torch.exp((t_log[:, 0] - t_lse_t1).clamp(max=0.0))
    else:
        t_top1_p = F.softmax(t_log, dim=1)[:, 0]

    lse_for_tau: torch.Tensor | None = None
    if t_lse_tau is not None and cached_tau is not None and abs(kd_temp - cached_tau) < 1e-4:
        lse_for_tau = t_lse_tau
    elif t_lse_t1 is not None and abs(kd_temp - 1.0) < 1e-4:
        lse_for_tau = t_lse_t1

    if lse_for_tau is not None:
        t_p_top = torch.exp(((t_log / kd_temp) - lse_for_tau.unsqueeze(1)).clamp(max=0.0))
        top_sum = t_p_top.sum(dim=1, keepdim=True)
        t_p_top = torch.where(top_sum > 1.0, t_p_top / top_sum.clamp_min(1.0), t_p_top)
        t_p_tail = (1.0 - t_p_top.sum(dim=1)).clamp(min=0.0)

        s_p_top_sum = torch.exp(s_logp_top).sum(dim=1).clamp(max=1.0 - 1e-7)
        s_logp_tail = torch.log((1.0 - s_p_top_sum).clamp_min(1e-7))

        kl_top = (t_p_top * (torch.log(t_p_top.clamp_min(1e-7)) - s_logp_top)).sum(dim=1)
        kl_tail = torch.where(
            t_p_tail > 1e-7,
            t_p_tail * (torch.log(t_p_tail.clamp_min(1e-7)) - s_logp_tail),
            torch.zeros_like(t_p_tail),
        )
        kd_row = (kl_top + kl_tail).clamp_min(0.0) * (kd_temp * kd_temp)
    else:
        t_p_t = F.softmax(t_log / kd_temp, dim=1)
        kd_row = -(t_p_t * (s_logp_top - torch.log(t_p_t.clamp_min(1e-7)))).sum(dim=1) * (kd_temp * kd_temp)

    return kd_row, t_top1_p


class MemCachedSplit:
    """Fast memory-mapped or RAM-backed split supporting CSR hash slicing and dynamic byte padding."""

    def __init__(
        self,
        cache_dir: Path,
        split: str,
        *,
        need_hash: bool,
        need_bytes: bool,
        load_bytes_for_crop: bool = False,
        num_buckets: int = DEFAULT_NUM_BUCKETS,
        mmap: bool = False,
        hash_mask: int | None = None,
        need_kd: bool = False,
    ) -> None:
        self.split = split
        self.need_hash = need_hash
        self.need_bytes = need_bytes
        self.num_buckets = num_buckets
        self.hash_mask = hash_mask
        mode = "r" if mmap else None
        self.labels = np.load(cache_dir / f"{split}_labels.npy")
        self.kinds = np.load(cache_dir / f"{split}_kinds.npy")
        self.struct = np.load(cache_dir / f"{split}_struct.npy", mmap_mode=mode)
        self.struct_dim = int(self.struct.shape[1])
        self.n = len(self.labels)
        clen_path = cache_dir / f"{split}_char_lens.npy"
        self.char_lens: np.ndarray | None = np.load(clen_path) if clen_path.exists() else None

        self.kd_idx: np.ndarray | None = None
        self.kd_logits: np.ndarray | None = None
        self.kd_gold_prob: np.ndarray | None = None
        self.kd_lse_t1: np.ndarray | None = None
        self.kd_lse_tau: np.ndarray | None = None
        self.kd_cached_tau: float | None = None
        if need_kd:
            kd_meta_path = cache_dir / "teacher_kd_meta.json"
            top_k = 8
            if kd_meta_path.exists():
                kd_meta = json.loads(kd_meta_path.read_text(encoding="utf-8"))
                top_k = int(kd_meta.get("top_k", 16))
                if "kd_temp" in kd_meta:
                    self.kd_cached_tau = float(kd_meta["kd_temp"])
            elif (cache_dir / "teacher_top16_idx.npy").exists():
                top_k = 16
            idx_p = cache_dir / f"teacher_top{top_k}_idx.npy"
            log_p = cache_dir / f"teacher_top{top_k}_logits.npy"
            gp_p = cache_dir / "teacher_gold_prob.npy"
            if not idx_p.exists() and (cache_dir / "teacher_top8_idx.npy").exists():
                idx_p = cache_dir / "teacher_top8_idx.npy"
                log_p = cache_dir / "teacher_top8_logits.npy"
            if idx_p.exists() and log_p.exists() and gp_p.exists():
                self.kd_idx = np.load(idx_p, mmap_mode="r")
                self.kd_logits = np.load(log_p, mmap_mode="r")
                self.kd_gold_prob = np.load(gp_p, mmap_mode="r")
                assert len(self.kd_idx) == self.n, f"KD cache length {len(self.kd_idx)} != train length {self.n}"
                if (cache_dir / "teacher_lse.npy").exists():
                    self.kd_lse_t1 = np.load(cache_dir / "teacher_lse.npy", mmap_mode="r")
                if (cache_dir / "teacher_lse_tau.npy").exists():
                    self.kd_lse_tau = np.load(cache_dir / "teacher_lse_tau.npy", mmap_mode="r")

        if need_hash:
            self.hash_ids = np.load(cache_dir / f"{split}_hash_ids.npy", mmap_mode=mode)
            self.hash_offsets = np.load(cache_dir / f"{split}_hash_offsets.npy")
        else:
            self.hash_ids = None
            self.hash_offsets = None

        if need_bytes or load_bytes_for_crop:
            b_mode = "r" if (mmap or not need_bytes) else None
            self.byte_ids = np.load(cache_dir / f"{split}_byte_ids.npy", mmap_mode=b_mode)
            self.byte_lens = np.load(cache_dir / f"{split}_byte_lens.npy")
        else:
            self.byte_ids = None
            self.byte_lens = None

    def get_char_lens(self) -> np.ndarray:
        """Return per-sample Unicode character lengths matching Rust `engine.rs` routing."""
        if self.char_lens is not None:
            return self.char_lens.astype(np.int32)
        if self.byte_ids is None or self.byte_lens is None:
            raise ValueError("char_lens unavailable without byte_ids cache")
        out = np.empty(self.n, dtype=np.int32)
        chunk = 65536
        max_cap = int(self.byte_ids.shape[1])
        pos = np.arange(max_cap, dtype=np.int32)[None, :]
        for s0 in range(0, self.n, chunk):
            s1 = min(self.n, s0 + chunk)
            b = np.asarray(self.byte_ids[s0:s1], dtype=np.uint8)
            bl = self.byte_lens[s0:s1].astype(np.int32)[:, None]
            valid = pos < bl
            leading = (b & 0xC0) != 0x80
            out[s0:s1] = (valid & leading).sum(axis=1)
        return out

    def prepare_kd_cpu(
        self,
        idx: np.ndarray,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
        """Slice compact uint8/float16 KD arrays on CPU (zero float32 upcast before PCIe transfer)."""
        if self.kd_idx is None or self.kd_logits is None or self.kd_gold_prob is None:
            return None
        t_idx = torch.from_numpy(np.ascontiguousarray(self.kd_idx[idx], dtype=np.uint8))
        t_log = torch.from_numpy(np.ascontiguousarray(self.kd_logits[idx], dtype=np.float16))
        t_gp = torch.from_numpy(np.ascontiguousarray(self.kd_gold_prob[idx], dtype=np.float16))
        k_t = torch.from_numpy(np.ascontiguousarray(self.kinds[idx], dtype=np.uint8))
        t_lse_t1 = (
            torch.from_numpy(np.ascontiguousarray(self.kd_lse_t1[idx], dtype=np.float16))
            if self.kd_lse_t1 is not None
            else None
        )
        t_lse_tau = (
            torch.from_numpy(np.ascontiguousarray(self.kd_lse_tau[idx], dtype=np.float16))
            if self.kd_lse_tau is not None
            else None
        )
        return t_idx, t_log, t_gp, k_t, t_lse_t1, t_lse_tau

    @staticmethod
    def kd_cpu_to_device(
        kd_cpu: tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None]
        | None,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
        if kd_cpu is None:
            return None
        t_idx, t_log, t_gp, k_t, t_lse_t1, t_lse_tau = kd_cpu
        return (
            t_idx.to(device, non_blocking=True).long(),
            t_log.to(device, non_blocking=True).float(),
            t_gp.to(device, non_blocking=True).float(),
            k_t.to(device, non_blocking=True),
            t_lse_t1.to(device, non_blocking=True).float() if t_lse_t1 is not None else None,
            t_lse_tau.to(device, non_blocking=True).float() if t_lse_tau is not None else None,
        )

    def get_kd_batch(
        self,
        idx: np.ndarray,
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor | None, torch.Tensor | None] | None:
        return self.kd_cpu_to_device(self.prepare_kd_cpu(idx), device)

    def prepare_batch_cpu(
        self,
        idx: np.ndarray,
        *,
        pad_mult: int = 1,
        dyn_crop_prob: float = 0.0,
        crop_rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int, torch.Tensor, torch.Tensor]:
        """Prepare compact CPU batch tensors (runs in background prefetch thread, zero GPU sync)."""
        bsz = len(idx)
        y_cpu = torch.from_numpy(np.ascontiguousarray(self.labels[idx], dtype=np.int64))
        st_np = np.array(self.struct[idx], dtype=np.float32, copy=True)

        cropped_hash_map: dict[int, list[int]] = {}
        b_u8_np: np.ndarray | None = None
        blens: np.ndarray | None = None
        max_l = 0

        if self.need_bytes:
            assert self.byte_ids is not None and self.byte_lens is not None
            blens = np.array(self.byte_lens[idx], dtype=np.int32, copy=True)
            max_cap = int(self.byte_ids.shape[1])
            raw_max = max(8, int(blens.max()))
            if pad_mult > 1:
                max_l = min(max_cap, max(pad_mult, ((raw_max + pad_mult - 1) // pad_mult) * pad_mult))
            else:
                max_l = min(max_cap, raw_max)
            b_u8_np = np.ascontiguousarray(self.byte_ids[idx, :max_l])

        # Online dynamic 1-4 word-boundary cropping on non-truncated clean native (>28B) &
        # long romanized (>36B) rows, shared across BOTH Stage-1 (hash_linear) and Stage-2 (byte_cnn).
        if dyn_crop_prob > 0.0 and crop_rng is not None and self.byte_ids is not None and self.byte_lens is not None:
            max_cap = int(self.byte_ids.shape[1])
            cur_blens = blens if blens is not None else self.byte_lens[idx].astype(np.int32)
            k_batch = self.kinds[idx]
            # Exclude rows truncated at max_cap so dynamic crop never spans an artificial head+tail splice
            elig_nat = np.flatnonzero((k_batch == 0) & (cur_blens > 28) & (cur_blens < max_cap))
            elig_rom = np.flatnonzero((k_batch == 4) & (cur_blens > 36) & (cur_blens < max_cap))
            chosen_parts: list[np.ndarray] = []
            if len(elig_nat) > 0:
                chosen_parts.append(elig_nat[crop_rng.random(len(elig_nat)) < dyn_crop_prob])
            if len(elig_rom) > 0:
                chosen_parts.append(elig_rom[crop_rng.random(len(elig_rom)) < (dyn_crop_prob * 0.5)])
            chosen = np.concatenate(chosen_parts) if chosen_parts else np.empty(0, dtype=np.int64)
            if len(chosen) > 0:
                if b_u8_np is not None:
                    b_u8_np = b_u8_np.copy()
                cropped_texts: list[str] = []
                cropped_pos: list[int] = []
                for k in chosen.tolist():
                    bl_k = int(cur_blens[k])
                    raw_bytes = bytes(b_u8_np[k, :bl_k]) if b_u8_np is not None else bytes(self.byte_ids[idx[k], :bl_k])
                    raw_s = raw_bytes.decode("utf-8", errors="ignore").strip()
                    if not raw_s:
                        continue
                    if " " in raw_s:
                        words = raw_s.split()
                        if len(words) < 2:
                            continue
                        r = float(crop_rng.random())
                        w_cnt = 1 if r < 0.45 else (2 if r < 0.75 else (3 if r < 0.90 else 4))
                        w_cnt = min(w_cnt, len(words))
                        s0 = int(crop_rng.integers(0, len(words) - w_cnt + 1))
                        sub = " ".join(words[s0 : s0 + w_cnt])
                    else:
                        if len(raw_s) < 4:
                            continue
                        c_len = int(crop_rng.integers(2, min(14, len(raw_s))))
                        s0 = int(crop_rng.integers(0, len(raw_s) - c_len + 1))
                        sub = raw_s[s0 : s0 + c_len]
                    sub_cap = max_l if b_u8_np is not None else max_cap
                    sub_b = sub.encode("utf-8", errors="ignore")[:sub_cap]
                    if (
                        len(sub_b) >= 2
                        and "://" not in sub
                        and not any(ch in sub for ch in ("@", "_", "/", "\\", "{", "}", "[", "]", "=", "<", ">"))
                    ):
                        letter_cnt = 0
                        lm_cnt = 0
                        digit_cnt = 0
                        non_ws = 0
                        for ch in sub:
                            if ch.isspace():
                                continue
                            non_ws += 1
                            cat0 = unicodedata.category(ch)[0]
                            if cat0 == "L":
                                letter_cnt += 1
                                lm_cnt += 1
                            elif cat0 == "M":
                                lm_cnt += 1
                            elif cat0 == "N":
                                digit_cnt += 1
                        max_dig = 0.25 if int(k_batch[k]) == 4 else 0.20
                        if (
                            letter_cnt >= 2
                            and non_ws > 0
                            and (lm_cnt / non_ws) >= 0.65
                            and (digit_cnt / non_ws) <= max_dig
                        ):
                            if b_u8_np is not None and blens is not None:
                                b_u8_np[k, : len(sub_b)] = np.frombuffer(sub_b, dtype=np.uint8)
                                blens[k] = len(sub_b)
                            cropped_texts.append(sub)
                            cropped_pos.append(k)
                if cropped_texts:
                    new_st = np.asarray(extract_struct_batch_py(cropped_texts), dtype=np.float32)
                    st_np[cropped_pos, : self.struct_dim] = new_st[:, : self.struct_dim]
                    if self.need_hash:
                        for pos_k, sub_txt in zip(cropped_pos, cropped_texts, strict=True):
                            cropped_hash_map[pos_k] = extract_hash_ids(
                                sub_txt, num_buckets=self.num_buckets, max_features=DEFAULT_MAX_HASHES
                            )

        h_ids_cpu: torch.Tensor | None = None
        h_off_cpu: torch.Tensor | None = None
        if self.need_hash:
            assert self.hash_ids is not None and self.hash_offsets is not None
            starts = self.hash_offsets[idx]
            ends = self.hash_offsets[idx + 1]
            if not cropped_hash_map:
                lens = ends - starts
                total_h = int(lens.sum())
                local_offsets = np.empty(bsz, dtype=np.int64)
                local_offsets[0] = 0
                if bsz > 1:
                    np.cumsum(lens[:-1], out=local_offsets[1:])
                flat_pos = np.repeat(starts - local_offsets, lens) + np.arange(total_h, dtype=np.int64)
                # Keep int32 across PCIe (2x less bandwidth; EmbeddingBag accepts int32 directly!)
                h_ids_cpu = torch.from_numpy(np.ascontiguousarray(self.hash_ids[flat_pos], dtype=np.int32))
            else:
                chunks_h: list[np.ndarray] = []
                local_offsets = np.empty(bsz, dtype=np.int64)
                cursor = 0
                for bi in range(bsz):
                    local_offsets[bi] = cursor
                    repl = cropped_hash_map.get(bi)
                    if repl is not None:
                        arr_h = np.asarray(repl, dtype=np.int32)
                    else:
                        arr_h = np.asarray(self.hash_ids[starts[bi] : ends[bi]], dtype=np.int32)
                    chunks_h.append(arr_h)
                    cursor += len(arr_h)
                h_ids_cpu = torch.from_numpy(
                    np.concatenate(chunks_h) if chunks_h else np.empty(0, dtype=np.int32)
                )
            h_off_cpu = torch.from_numpy(local_offsets)

        b_u8_cpu = torch.from_numpy(b_u8_np) if b_u8_np is not None else None
        blens_cpu = torch.from_numpy(blens) if blens is not None else None
        st_cpu = torch.from_numpy(st_np)
        return h_ids_cpu, h_off_cpu, b_u8_cpu, blens_cpu, max_l, st_cpu, y_cpu

    def batch_cpu_to_device(
        self,
        pack: tuple[torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None, int, torch.Tensor, torch.Tensor],
        device: torch.device,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        h_ids_cpu, h_off_cpu, b_u8_cpu, blens_cpu, max_l, st_cpu, y_cpu = pack
        y = y_cpu.to(device, non_blocking=True)
        st = st_cpu.to(device, non_blocking=True)
        if h_ids_cpu is not None and h_off_cpu is not None:
            h_ids = h_ids_cpu.to(device, non_blocking=True).long()
            if self.hash_mask is not None:
                h_ids = h_ids & self.hash_mask
            h_off = h_off_cpu.to(device, non_blocking=True)
        else:
            h_ids = torch.empty(0, dtype=torch.long, device=device)
            h_off = torch.empty(0, dtype=torch.long, device=device)

        if b_u8_cpu is not None and blens_cpu is not None:
            if device.type == "cuda":
                b_u8 = b_u8_cpu.to(device, non_blocking=True)
                bl_t = blens_cpu.to(device, non_blocking=True)
                pos = torch.arange(max_l, device=device, dtype=torch.int32).unsqueeze(0)
                b_ids = torch.where(pos >= bl_t.unsqueeze(1), BYTE_PAD_ID, b_u8.to(torch.long))
            else:
                raw_b = b_u8_cpu.numpy().astype(np.int64)
                pos_np = np.arange(max_l, dtype=np.int32)[None, :]
                raw_b[pos_np >= blens_cpu.numpy()[:, None]] = BYTE_PAD_ID
                b_ids = torch.from_numpy(raw_b)
        else:
            b_ids = torch.empty(0, dtype=torch.long, device=device)
        return h_ids, h_off, b_ids, st, y

    def get_batch(
        self,
        idx: np.ndarray,
        device: torch.device,
        *,
        pad_mult: int = 1,
        dyn_crop_prob: float = 0.0,
        crop_rng: np.random.Generator | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        pack = self.prepare_batch_cpu(
            idx, pad_mult=pad_mult, dyn_crop_prob=dyn_crop_prob, crop_rng=crop_rng
        )
        return self.batch_cpu_to_device(pack, device)


def _atomic_torch_save(obj: dict[str, Any], path: Path) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def _make_epoch_batches(
    indices: np.ndarray,
    batch_size: int,
    *,
    seed: int,
    epoch: int,
    byte_lens: np.ndarray | None,
    bucket_by_length: bool,
) -> list[np.ndarray]:
    """Deterministically build epoch mini-batches (optionally length-bucketed, then batch-shuffled)."""
    ep_rng = np.random.default_rng(seed + epoch * 1_000_003)
    perm = ep_rng.permutation(indices)
    n = len(perm)
    if bucket_by_length and byte_lens is not None:
        keys = byte_lens[perm].astype(np.float32) + ep_rng.uniform(0.0, 8.0, size=n).astype(np.float32)
        perm = perm[np.argsort(keys, kind="mergesort")]
        batches = [perm[i : i + batch_size] for i in range(0, n, batch_size)]
        ep_rng.shuffle(batches)
        return batches
    return [perm[i : i + batch_size] for i in range(0, n, batch_size)]


@torch.no_grad()
def evaluate_dev(
    model: nn.Module,
    dev: MemCachedSplit,
    device: torch.device,
    *,
    batch_size: int = 2048,
    use_amp: bool = True,
) -> tuple[dict[str, Any], torch.Tensor, torch.Tensor | None, torch.Tensor]:
    model.eval()
    all_logits: list[torch.Tensor] = []
    all_noise: list[torch.Tensor] = []
    all_y: list[torch.Tensor] = []
    total_loss = 0.0
    total_n = 0
    has_aux = hasattr(model, "forward_with_aux")

    sort_bytes = dev.need_bytes and dev.byte_lens is not None
    if sort_bytes:
        assert dev.byte_lens is not None
        order = np.argsort(dev.byte_lens, kind="mergesort")
        pad_mult = 16
    else:
        order = None
        pad_mult = 1

    for start in range(0, dev.n, batch_size):
        if order is not None:
            idx = order[start : min(dev.n, start + batch_size)]
        else:
            idx = np.arange(start, min(dev.n, start + batch_size))
        h_ids, h_off, b_ids, st, y = dev.get_batch(idx, device, pad_mult=pad_mult)
        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=use_amp and device.type == "cuda"):
            if has_aux:
                logits, n_logit = model.forward_with_aux(h_ids, h_off, b_ids, st)  # type: ignore[operator]
            else:
                logits = model(h_ids, h_off, b_ids, st)
                n_logit = None
            loss = F.cross_entropy(logits.float(), y)
        total_loss += float(loss.item()) * len(idx)
        total_n += len(idx)
        all_logits.append(logits.float().cpu())
        if n_logit is not None:
            all_noise.append(n_logit.float().cpu())
        all_y.append(y.cpu())

    logits_t = torch.cat(all_logits, dim=0)
    noise_t = torch.cat(all_noise, dim=0) if all_noise else None
    y_t = torch.cat(all_y, dim=0)
    if order is not None:
        inv_order = np.empty_like(order)
        inv_order[order] = np.arange(len(order))
        inv_t = torch.from_numpy(inv_order)
        logits_t = logits_t.index_select(0, inv_t)
        if noise_t is not None:
            noise_t = noise_t.index_select(0, inv_t)
        y_t = y_t.index_select(0, inv_t)
    preds = logits_t.argmax(dim=1)
    correct = (preds == y_t).numpy()
    overall_acc = float(correct.mean())

    y_np = y_t.numpy()
    p_np = preds.numpy()
    f1s: list[float] = []
    for c in range(NUM_CLASSES):
        tp = int(((y_np == c) & (p_np == c)).sum())
        fp = int(((y_np != c) & (p_np == c)).sum())
        fn = int(((y_np == c) & (p_np != c)).sum())
        if tp + fn == 0:
            continue
        prec = tp / (tp + fp) if (tp + fp) > 0 else 0.0
        rec = tp / (tp + fn)
        f1s.append((2 * prec * rec / (prec + rec)) if (prec + rec) > 0 else 0.0)
    macro_f1 = float(np.mean(f1s)) if f1s else 0.0

    by_kind: dict[str, float] = {}
    for kid, kname in ID_TO_KIND.items():
        mask = dev.kinds == kid
        if mask.any():
            by_kind[kname] = round(float(correct[mask].mean()), 5)

    metrics = {
        "val_loss": round(total_loss / max(1, total_n), 5),
        "val_acc": round(overall_acc, 5),
        "val_macro_f1": round(macro_f1, 5),
        "by_kind": by_kind,
    }
    return metrics, logits_t, noise_t, y_t


def fit_temperature_and_threshold(
    logits: torch.Tensor,
    y: torch.Tensor,
    kinds: np.ndarray,
    noise_logits: torch.Tensor | None = None,
) -> tuple[float, float, float, float, float]:
    """Fit post-hoc temperature T on dev NLL, clean <=1% FPR threshold, and optional noise_head threshold."""
    log_t = torch.zeros(1, requires_grad=True)
    opt = torch.optim.LBFGS([log_t], lr=0.1, max_iter=50)

    def _closure() -> torch.Tensor:
        opt.zero_grad()
        temp = torch.exp(log_t).clamp(0.25, 5.0)
        loss = F.cross_entropy(logits / temp, y)
        loss.backward()
        return loss

    opt.step(_closure)
    temp_val = float(torch.exp(log_t.detach()).clamp(0.25, 5.0).item())

    probs = torch.softmax(logits / temp_val, dim=1)
    max_p, preds = probs.max(dim=1)
    max_p_np = max_p.numpy()
    preds_np = preds.numpy()
    correct_np = (preds == y).numpy()

    ece = 0.0
    bins = np.linspace(0.0, 1.0, 16)
    for b0, b1 in itertools.pairwise(bins):
        m = (max_p_np >= b0) & (max_p_np < b1 if b1 < 1.0 else max_p_np <= b1)
        if m.any():
            ece += float(m.mean()) * abs(float(correct_np[m].mean()) - float(max_p_np[m].mean()))

    zxx_id = LABEL_TO_ID["zxx_Zxxx"]
    und_id = LABEL_TO_ID["und_Zyyy"]
    clean_mask = kinds == 0
    clean_probs = max_p_np[clean_mask]
    clean_noise_pred = (preds_np[clean_mask] == zxx_id) | (preds_np[clean_mask] == und_id)
    base_fpr = float(clean_noise_pred.mean())
    rem_budget = max(0.0, 0.01 - base_fpr)
    if rem_budget > 0.0 and (~clean_noise_pred).any():
        rel_thresh = float(np.quantile(clean_probs[~clean_noise_pred], rem_budget))
    else:
        rel_thresh = 0.0
    rel_thresh = round(float(np.clip(rel_thresh, 0.0, 0.90)), 4)

    noise_thresh = 0.75
    if noise_logits is not None:
        n_probs = torch.sigmoid(noise_logits).numpy()
        # Pick noise_head threshold holding FPR <= 0.5% on clean native dev text
        noise_thresh = round(float(np.clip(np.quantile(n_probs[clean_mask], 0.995), 0.35, 0.98)), 4)

    nll = float(F.cross_entropy(logits / temp_val, y).item())
    return round(temp_val, 4), rel_thresh, noise_thresh, round(ece, 5), round(nll, 5)


def export_hashlinear_int8(model: HashLinearNet, out_path: Path, rel_thresh: float) -> float:
    """Export HashLinearNet to a compact pure-NumPy INT8 .npz artifact (zero PyTorch at inference)."""
    state = {k: v.detach().cpu().float().numpy() for k, v in model.state_dict().items()}
    # Drop training-only padding bucket row if present
    emb_w = state["emb.weight"][: model.num_buckets]
    scales = np.max(np.abs(emb_w), axis=1, keepdims=True) / 127.0
    scales = np.where(scales < 1e-8, 1.0, scales).astype(np.float16)
    emb_q = np.clip(np.round(emb_w / scales.astype(np.float32)), -127, 127).astype(np.int8)

    np.savez(
        out_path,
        emb_q=emb_q,
        emb_scale=scales.squeeze(1),
        in_norm_w=state["in_norm.weight"].astype(np.float32),
        in_norm_b=state["in_norm.bias"].astype(np.float32),
        fc1_w=state["fc1.weight"].astype(np.float32),
        fc1_b=state["fc1.bias"].astype(np.float32),
        fc2_w=state["fc2.weight"].astype(np.float32),
        fc2_b=state["fc2.bias"].astype(np.float32),
        temperature=np.array([float(model.temperature.item())], dtype=np.float32),
        rel_thresh=np.array([rel_thresh], dtype=np.float32),
        struct_dim=np.array([model.struct_dim], dtype=np.int32),
        labels=np.array(V1_LABELS_ORDERED),
    )
    return round(out_path.stat().st_size / (1024 * 1024), 2)


def train_experiment(args: argparse.Namespace) -> None:
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() and not args.cpu else "cpu")
    if device.type == "cuda":
        # Enable cuDNN autotuning for ByteCNN (12 discrete pad_mult=16 lengths -> fast TensorCore conv1d)
        # and enforce a hard 72% VRAM ceiling on Windows WDDM so PyTorch never spills to shared RAM.
        torch.backends.cudnn.benchmark = args.arch == "byte_cnn"
        torch.set_float32_matmul_precision("high")
        if hasattr(torch.cuda, "set_per_process_memory_fraction"):
            torch.cuda.set_per_process_memory_fraction(0.72)

    cache_dir = args.data_dir / "cache"
    need_hash = args.arch in ("hash_linear", "hybrid")
    need_bytes = args.arch in ("byte_cnn", "hybrid")
    if need_hash and (args.num_buckets <= 0 or (args.num_buckets & (args.num_buckets - 1)) != 0):
        raise ValueError(f"--num-buckets must be a positive power of two, got {args.num_buckets}")

    print(
        f"[{args.name}] Loading cache from {cache_dir} (arch={args.arch}, device={device}, mmap={args.mmap})...",
        flush=True,
    )
    hash_mask = args.num_buckets - 1 if need_hash else None
    train_ds = MemCachedSplit(
        cache_dir,
        "train",
        need_hash=need_hash,
        need_bytes=need_bytes,
        load_bytes_for_crop=(need_hash and not need_bytes and args.dyn_crop_prob > 0.0),
        num_buckets=args.num_buckets,
        mmap=args.mmap,
        hash_mask=hash_mask,
        need_kd=(args.kd_alpha > 0.0),
    )
    has_split_val = (cache_dir / "val_select_labels.npy").exists() and (cache_dir / "val_cal_labels.npy").exists()
    sel_split = "val_select" if has_split_val else "dev"
    cal_split = "val_cal" if has_split_val else "dev"
    dev_ds = MemCachedSplit(
        cache_dir,
        sel_split,
        need_hash=need_hash,
        need_bytes=need_bytes,
        num_buckets=args.num_buckets,
        mmap=False,
        hash_mask=hash_mask,
    )
    cal_ds = (
        MemCachedSplit(
            cache_dir,
            cal_split,
            need_hash=need_hash,
            need_bytes=need_bytes,
            num_buckets=args.num_buckets,
            mmap=False,
            hash_mask=hash_mask,
        )
        if cal_split != sel_split
        else dev_ds
    )
    struct_dim = train_ds.struct_dim
    if args.max_train_samples > 0 and args.max_train_samples < train_ds.n:
        sub_rng = np.random.default_rng(args.seed + 777)
        train_indices = sub_rng.choice(train_ds.n, size=args.max_train_samples, replace=False)
        train_indices.sort()
    else:
        train_indices = np.arange(train_ds.n, dtype=np.int64)
    print(
        f"[{args.name}] Train={len(train_indices):,}/{train_ds.n:,} | Dev={dev_ds.n:,} | "
        f"Classes={NUM_CLASSES} | StructDim={struct_dim} | DynCrop={args.dyn_crop_prob} | EMA={args.ema_decay}",
        flush=True,
    )

    if args.arch == "hash_linear":
        model: nn.Module = HashLinearNet(
            num_buckets=args.num_buckets,
            embed_dim=args.hash_dim,
            hidden_dim=args.hidden_dim,
            num_classes=NUM_CLASSES,
            struct_dim=struct_dim,
            dropout=args.dropout,
            feat_drop=args.feat_drop,
            use_pad_bucket=True,
        )
    elif args.arch == "byte_cnn":
        model = ByteCNNNet(
            byte_embed_dim=args.byte_embed_dim,
            branch_channels=args.branch_channels,
            cnn_out_dim=args.cnn_out_dim,
            hidden_dim=args.hidden_dim,
            num_classes=NUM_CLASSES,
            struct_dim=struct_dim,
            num_dilated_blocks=args.dilated_blocks,
            has_noise_head=args.noise_head,
            norm_type=args.norm_type,
            dropout=args.dropout,
        )
    elif args.arch == "hybrid":
        model = HybridNet(
            num_buckets=args.num_buckets,
            hash_dim=args.hash_dim,
            byte_embed_dim=32,
            branch_channels=64,
            cnn_out_dim=192,
            hidden_dim=args.hidden_dim,
            num_classes=NUM_CLASSES,
            struct_dim=struct_dim,
            dropout=args.dropout,
            modality_drop=args.modality_drop,
        )
    else:
        raise ValueError(f"Unknown arch: {args.arch}")

    model.to(device)
    if args.init_from is not None and not (args.resume and (args.out_dir / f"{args.name}_resume.pt").exists()):
        init_ckpt = torch.load(args.init_from, map_location="cpu", weights_only=False)
        model.load_state_dict(init_ckpt["state_dict"])
        print(f"[{args.name}] Initialized weights from {args.init_from}", flush=True)
    total_params = sum(p.numel() for p in model.parameters())
    dense_params = sum(p.numel() for n, p in model.named_parameters() if not n.startswith("emb."))
    print(f"[{args.name}] Total params: {total_params:,} (dense={dense_params:,})", flush=True)

    emb_params = [p for n, p in model.named_parameters() if n.startswith("emb.")]
    other_params = [p for n, p in model.named_parameters() if not n.startswith("emb.")]
    param_groups = []
    if emb_params:
        param_groups.append({"params": emb_params, "weight_decay": args.emb_wd, "lr": args.lr * args.emb_lr_mult})
    param_groups.append({"params": other_params, "weight_decay": args.weight_decay, "lr": args.lr})
    try:
        optimizer = torch.optim.AdamW(param_groups, fused=(device.type == "cuda"))
    except (RuntimeError, TypeError):
        optimizer = torch.optim.AdamW(param_groups)

    steps_per_epoch = math.ceil(len(train_indices) / args.batch_size)
    total_steps = steps_per_epoch * args.epochs
    warmup_steps = max(100, int(total_steps * 0.04))

    def _lr_scale(step: int) -> float:
        if step < warmup_steps:
            return (step + 1) / warmup_steps
        prog = min(1.0, (step - warmup_steps) / max(1, total_steps - warmup_steps))
        return 0.04 + 0.96 * 0.5 * (1.0 + math.cos(math.pi * prog))

    scheduler = torch.optim.lr_scheduler.LambdaLR(optimizer, _lr_scale)

    zxx_id = LABEL_TO_ID["zxx_Zxxx"]
    und_id = LABEL_TO_ID["und_Zyyy"]
    has_aux = isinstance(model, ByteCNNNet) and model.noise_head is not None
    bucket_by_length = bool(args.bucket_by_length and need_bytes)
    pad_mult = 16 if bucket_by_length else 1

    ema_decay = float(args.ema_decay)
    ema_state: dict[str, torch.Tensor] | None = (
        {k: v.detach().clone().float() for k, v in model.state_dict().items()} if ema_decay > 0.0 else None
    )

    out_dir = args.out_dir
    out_dir.mkdir(parents=True, exist_ok=True)
    resume_path = out_dir / f"{args.name}_resume.pt"
    best_path = out_dir / f"{args.name}_best.pt"

    best_score = -1e9 if args.select_by == "val_acc" else 1e9
    best_state: dict[str, torch.Tensor] | None = None
    global_step = 0
    start_epoch = 1
    start_batch_idx = 0
    prior_elapsed = 0.0
    resumed_crop_bg_state: dict[str, Any] | None = None

    if args.resume and resume_path.exists():
        ckpt = torch.load(resume_path, map_location="cpu", weights_only=False)
        if int(ckpt["next_batch_idx"]) > 0 and (
            int(ckpt.get("batch_size", args.batch_size)) != args.batch_size
            or bool(ckpt.get("bucket_by_length", bucket_by_length)) != bucket_by_length
        ):
            raise ValueError(
                f"Mid-epoch resume requires matching batch_size ({ckpt.get('batch_size')}) "
                f"and bucket_by_length ({ckpt.get('bucket_by_length')})."
            )
        model.load_state_dict(ckpt["model_state_dict"])
        if ema_state is not None and "ema_state_dict" in ckpt and ckpt["ema_state_dict"] is not None:
            for k, v in ckpt["ema_state_dict"].items():
                if k in ema_state:
                    ema_state[k].copy_(v.to(ema_state[k].device, dtype=ema_state[k].dtype))
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
        global_step = int(ckpt["global_step"])
        if int(ckpt.get("total_epochs", args.epochs)) == args.epochs:
            scheduler.load_state_dict(ckpt["scheduler_state_dict"])
        else:
            scheduler.last_epoch = global_step
            for pg, base_lr in zip(optimizer.param_groups, scheduler.base_lrs, strict=True):
                pg["lr"] = base_lr * _lr_scale(global_step)
        start_epoch = int(ckpt["next_epoch"])
        start_batch_idx = int(ckpt["next_batch_idx"])
        best_score = float(ckpt["best_score"])
        prior_elapsed = float(ckpt.get("elapsed_sec", 0.0))
        rng_state = ckpt.get("rng_state")
        if isinstance(rng_state, dict):
            if rng_state.get("python") is not None:
                random.setstate(rng_state["python"])
            if rng_state.get("numpy") is not None:
                np.random.set_state(rng_state["numpy"])
            if rng_state.get("torch") is not None:
                torch.set_rng_state(rng_state["torch"])
            if device.type == "cuda" and rng_state.get("cuda") is not None:
                torch.cuda.set_rng_state_all(rng_state["cuda"])
            if rng_state.get("crop_bg") is not None:
                resumed_crop_bg_state = rng_state["crop_bg"]
        if best_path.exists():
            best_state = torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"]
        print(
            f"[{args.name}] RESUMED from {resume_path.name} | "
            f"next_epoch={start_epoch}/{args.epochs} next_batch={start_batch_idx} "
            f"step={global_step}/{total_steps} best_score={best_score:.5f} prior={prior_elapsed:.1f}s",
            flush=True,
        )
    elif args.resume:
        print(f"[{args.name}] --resume set but {resume_path.name} not found; starting fresh.", flush=True)

    stop_requested = False

    def _handle_stop(signum: int, _frame: Any) -> None:
        nonlocal stop_requested
        stop_requested = True
        print(f"\n[{args.name}] Signal {signum} received; saving resume checkpoint after current step...", flush=True)

    prev_sigint = signal.signal(signal.SIGINT, _handle_stop)
    prev_sigterm = signal.signal(signal.SIGTERM, _handle_stop)

    t_start = time.perf_counter()
    last_save_t = t_start

    def _save_resume(
        next_epoch: int,
        next_batch_idx: int,
        *,
        finished: bool = False,
        crop_rng_obj: np.random.Generator | None = None,
        crop_bg_state: dict[str, Any] | None = None,
    ) -> None:
        nonlocal last_save_t
        elapsed_total = prior_elapsed + (time.perf_counter() - t_start)
        saved_crop_bg = (
            crop_bg_state
            if crop_bg_state is not None
            else (crop_rng_obj.bit_generator.state if crop_rng_obj is not None else None)
        )
        payload_r = {
            "name": args.name,
            "config": model.config_dict(),  # type: ignore[operator]
            "model_state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
            "ema_state_dict": ({k: v.detach().cpu() for k, v in ema_state.items()} if ema_state is not None else None),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "next_epoch": next_epoch,
            "next_batch_idx": next_batch_idx,
            "global_step": global_step,
            "total_epochs": args.epochs,
            "batch_size": args.batch_size,
            "seed": args.seed,
            "bucket_by_length": bucket_by_length,
            "best_score": best_score,
            "elapsed_sec": round(elapsed_total, 2),
            "finished": finished,
            "rng_state": {
                "python": random.getstate(),
                "numpy": np.random.get_state(),
                "torch": torch.get_rng_state(),
                "cuda": torch.cuda.get_rng_state_all() if device.type == "cuda" else None,
                "crop_bg": saved_crop_bg,
            },
        }
        _atomic_torch_save(payload_r, resume_path)
        last_save_t = time.perf_counter()
        print(
            f"[{args.name}] [ckpt] saved {resume_path.name} "
            f"(next_ep={next_epoch} next_batch={next_batch_idx} step={global_step}/{total_steps})",
            flush=True,
        )

    pos_weight_t = torch.tensor(2.0, device=device)

    # Pre-bind fused multi-tensor EMA handles (mathematically identical to per-tensor loop, ~20x fewer launches)
    ema_fp_keys: list[str] = []
    ema_nonfp_keys: list[str] = []
    ema_fp_dsts: list[torch.Tensor] = []
    ema_fp_srcs: list[torch.Tensor] = []
    if ema_state is not None:
        sd_live = model.state_dict()
        for k, v in sd_live.items():
            if v.is_floating_point():
                ema_fp_keys.append(k)
                ema_fp_dsts.append(ema_state[k])
                ema_fp_srcs.append(v.detach())
            else:
                ema_nonfp_keys.append(k)
    use_foreach_ema = (
        ema_state is not None
        and device.type == "cuda"
        and bool(ema_fp_dsts)
        and all(t.dtype == torch.float32 for t in ema_fp_srcs)
    )

    try:
        for epoch in range(start_epoch, args.epochs + 1):
            model.train()
            batches = _make_epoch_batches(
                train_indices,
                args.batch_size,
                seed=args.seed,
                epoch=epoch,
                byte_lens=train_ds.byte_lens,
                bucket_by_length=bucket_by_length,
            )
            crop_rng = np.random.default_rng(args.seed + epoch * 999_983)
            if epoch == start_epoch and start_batch_idx > 0 and resumed_crop_bg_state is not None:
                crop_rng.bit_generator.state = resumed_crop_bg_state
                resumed_crop_bg_state = None
            t_ep = time.perf_counter()
            running_loss_t = torch.zeros((), device=device, dtype=torch.float32)
            running_steps = 0
            ep_start_idx = start_batch_idx if epoch == start_epoch else 0

            # Deterministic 1-thread background CPU prefetcher: overlaps mmap + DynCrop + Rust struct
            # extraction + KD slicing 100% with GPU compute while preserving exact sequential crop_rng!
            prefetch_q: queue.Queue[Any] = queue.Queue(maxsize=3)
            prefetch_stop = threading.Event()

            def _prefetch_worker(
                _batches: list[np.ndarray] = batches,
                _ep_start: int = ep_start_idx,
                _crop_rng: np.random.Generator = crop_rng,
                _q: queue.Queue[Any] = prefetch_q,
                _stop: threading.Event = prefetch_stop,
            ) -> None:
                try:
                    for bi in range(_ep_start, len(_batches)):
                        if _stop.is_set():
                            break
                        b_indices = _batches[bi]
                        cpu_pack = train_ds.prepare_batch_cpu(
                            b_indices,
                            pad_mult=pad_mult,
                            dyn_crop_prob=args.dyn_crop_prob,
                            crop_rng=_crop_rng,
                        )
                        kd_cpu = train_ds.prepare_kd_cpu(b_indices) if args.kd_alpha > 0.0 else None
                        rng_snap = (
                            copy.deepcopy(_crop_rng.bit_generator.state)
                            if args.dyn_crop_prob > 0.0
                            else None
                        )
                        while not _stop.is_set():
                            try:
                                _q.put((bi, len(b_indices), cpu_pack, kd_cpu, rng_snap), timeout=0.5)
                                break
                            except queue.Full:
                                continue
                except Exception as exc:  # noqa: BLE001
                    _q.put(("ERR", exc))
                finally:
                    while True:
                        try:
                            _q.put(None, timeout=0.5)
                            break
                        except queue.Full:
                            if _stop.is_set():
                                break

            pf_thread = threading.Thread(target=_prefetch_worker, daemon=True)
            pf_thread.start()

            try:
                while True:
                    item = prefetch_q.get()
                    if item is None:
                        break
                    if isinstance(item, tuple) and len(item) == 2 and item[0] == "ERR":
                        raise item[1]
                    b_idx, bsz_cur, cpu_pack, kd_cpu, rng_snap = item

                    h_ids, h_off, b_ids, st, y = train_ds.batch_cpu_to_device(cpu_pack, device)
                    kd_pack = train_ds.kd_cpu_to_device(kd_cpu, device)

                    optimizer.zero_grad(set_to_none=True)
                    # Byte-budget adaptive micro-batching: mathematically identical (LayerNorm-only) to
                    # full `batch_size`, keeping VRAM safely below 72% cap without excessive chunk splitting.
                    micro_bsz = bsz_cur
                    if device.type == "cuda" and need_bytes and not need_hash and args.max_long_micro_bsz > 0:
                        seq_l = max(1, int(b_ids.size(1)))
                        byte_budget = args.max_long_micro_bsz * 112
                        dyn_mb = max(64, (byte_budget // seq_l // 32) * 32)
                        if bsz_cur > dyn_mb:
                            n_chunks = math.ceil(bsz_cur / dyn_mb)
                            micro_bsz = math.ceil(bsz_cur / n_chunks)

                    step_loss_t = torch.zeros((), device=device, dtype=torch.float32)
                    kd_temp = float(args.kd_temp)
                    kd_alpha = float(args.kd_alpha)
                    dirty_gp_th = float(args.dirty_gp_thresh)
                    for mb0 in range(0, bsz_cur, micro_bsz):
                        mb1 = min(bsz_cur, mb0 + micro_bsz)
                        scale = (mb1 - mb0) / bsz_cur
                        mb_b = b_ids[mb0:mb1] if need_bytes else b_ids
                        mb_st = st[mb0:mb1]
                        mb_y = y[mb0:mb1]
                        with torch.amp.autocast("cuda", dtype=torch.bfloat16, enabled=device.type == "cuda"):
                            if has_aux:
                                logits, n_logit = model.forward_with_aux(h_ids, h_off, mb_b, mb_st)  # type: ignore[operator]
                            else:
                                logits = model(h_ids, h_off, mb_b, mb_st)
                                n_logit = None

                            logits_f = logits.float()
                            if kd_pack is not None:
                                t_idx_all, t_log_all, t_gp_all, k_all, t_lse1_all, t_lset_all = kd_pack
                                t_idx = t_idx_all[mb0:mb1]
                                t_log = t_log_all[mb0:mb1]
                                t_gp = t_gp_all[mb0:mb1]
                                mb_k = k_all[mb0:mb1]
                                t_lse1 = t_lse1_all[mb0:mb1] if t_lse1_all is not None else None
                                t_lset = t_lset_all[mb0:mb1] if t_lset_all is not None else None

                                ce_row = F.cross_entropy(
                                    logits_f, mb_y, label_smoothing=args.label_smoothing, reduction="none"
                                )
                                kd_row, t_top1_p = compute_kd_loss_rows(
                                    logits_f,
                                    t_idx,
                                    t_log,
                                    kd_temp=kd_temp,
                                    t_lse_t1=t_lse1,
                                    t_lse_tau=t_lset,
                                    cached_tau=train_ds.kd_cached_tau,
                                )
                                # Auto-denoise raw native crawl rows where teacher strongly disagrees
                                is_dirty = (mb_k == 0) & (t_gp < dirty_gp_th) & (t_top1_p > 0.85)
                                w_kd = torch.where(
                                    is_dirty, torch.ones_like(ce_row), torch.full_like(ce_row, kd_alpha)
                                )
                                mb_loss = ((1.0 - w_kd) * ce_row + w_kd * kd_row).mean()
                            else:
                                mb_loss = F.cross_entropy(logits_f, mb_y, label_smoothing=args.label_smoothing)

                            if has_aux and n_logit is not None:
                                y_noise = ((mb_y == zxx_id) | (mb_y == und_id)).float()
                                bce = F.binary_cross_entropy_with_logits(
                                    n_logit.float(), y_noise, pos_weight=pos_weight_t
                                )
                                mb_loss = mb_loss + args.noise_loss_weight * bce
                        (mb_loss * scale).backward()
                        step_loss_t.add_(mb_loss.detach(), alpha=scale)
                    torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                    optimizer.step()
                    scheduler.step()

                    if ema_state is not None:
                        with torch.no_grad():
                            d_eff = min(ema_decay, (1.0 + global_step) / (10.0 + global_step))
                            if use_foreach_ema:
                                torch._foreach_mul_(ema_fp_dsts, d_eff)
                                torch._foreach_add_(ema_fp_dsts, ema_fp_srcs, alpha=1.0 - d_eff)
                                if ema_nonfp_keys:
                                    sd_cur = model.state_dict()
                                    for k in ema_nonfp_keys:
                                        ema_state[k].copy_(sd_cur[k])
                            else:
                                for k, v in model.state_dict().items():
                                    if v.is_floating_point():
                                        ema_state[k].mul_(d_eff).add_(v.detach().float(), alpha=1.0 - d_eff)
                                    else:
                                        ema_state[k].copy_(v)

                    global_step += 1
                    running_loss_t.add_(step_loss_t)
                    running_steps += 1

                    # Only release cached blocks under real pressure (>8.4 GB, every 128 steps);
                    # calling empty_cache() every 16 steps stalled Windows WDDM unnecessarily.
                    if device.type == "cuda" and (global_step & 127) == 0 and torch.cuda.memory_reserved() > 8_400_000_000:
                        torch.cuda.empty_cache()

                    if global_step % args.log_every == 0 or global_step == 1:
                        avg_l = float(running_loss_t.item()) / running_steps
                        lr_cur = optimizer.param_groups[-1]["lr"]
                        elapsed_total = prior_elapsed + (time.perf_counter() - t_start)
                        print(
                            f"epoch={epoch}/{args.epochs} step={global_step}/{total_steps} "
                            f"loss={avg_l:.4f} lr={lr_cur:.6f} elapsed={elapsed_total:.1f}s",
                            flush=True,
                        )
                        running_loss_t.zero_()
                        running_steps = 0

                    if stop_requested:
                        _save_resume(epoch, b_idx + 1, finished=False, crop_bg_state=rng_snap)
                        print(f"[{args.name}] Paused cleanly. Re-run with --resume to continue.", flush=True)
                        return

                    if args.save_every_sec > 0 and (time.perf_counter() - last_save_t) >= args.save_every_sec:
                        _save_resume(epoch, b_idx + 1, finished=False, crop_bg_state=rng_snap)
            finally:
                prefetch_stop.set()
                try:
                    while not prefetch_q.empty():
                        prefetch_q.get_nowait()
                except queue.Empty:
                    pass
                pf_thread.join(timeout=5.0)

            eval_bs = min(512, args.batch_size) if need_bytes else min(1024, args.batch_size)
            if device.type == "cuda":
                torch.cuda.empty_cache()
            dev_metrics, _, _, _ = evaluate_dev(model, dev_ds, device, batch_size=eval_bs)
            cand_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            cand_metrics = dev_metrics
            ema_note = ""
            if ema_state is not None:
                raw_backup = {k: v.detach().clone() for k, v in model.state_dict().items()}
                model.load_state_dict(ema_state)
                ema_metrics, _, _, _ = evaluate_dev(model, dev_ds, device, batch_size=eval_bs)
                ema_note = f" | ema_loss={ema_metrics['val_loss']:.4f} ema_acc={ema_metrics['val_acc']*100:.2f}%"
                ema_wins = (
                    ema_metrics["val_acc"] > dev_metrics["val_acc"]
                    if args.select_by == "val_acc"
                    else ema_metrics["val_loss"] < dev_metrics["val_loss"]
                )
                if ema_wins:
                    cand_state = {k: v.detach().cpu().clone() for k, v in ema_state.items()}
                    cand_metrics = ema_metrics
                model.load_state_dict(raw_backup)
            ep_sec = time.perf_counter() - t_ep
            print(
                f"[epoch {epoch}] val_loss={dev_metrics['val_loss']:.4f} val_acc={dev_metrics['val_acc']*100:.2f}% "
                f"val_f1={dev_metrics['val_macro_f1']*100:.2f}%{ema_note} ep_sec={ep_sec:.1f}s kinds={cand_metrics['by_kind']}",
                flush=True,
            )
            is_better = (
                cand_metrics["val_acc"] > best_score
                if args.select_by == "val_acc"
                else cand_metrics["val_loss"] < best_score
            )
            if is_better:
                best_score = cand_metrics["val_acc"] if args.select_by == "val_acc" else cand_metrics["val_loss"]
                best_state = cand_state
                _atomic_torch_save(
                    {
                        "name": args.name,
                        "epoch": epoch,
                        "best_score": best_score,
                        "dev_metrics": cand_metrics,
                        "state_dict": best_state,
                    },
                    best_path,
                )
            _save_resume(epoch + 1, 0, finished=(epoch >= args.epochs))
    finally:
        signal.signal(signal.SIGINT, prev_sigint)
        signal.signal(signal.SIGTERM, prev_sigterm)

    if best_state is None:
        if best_path.exists():
            best_state = torch.load(best_path, map_location="cpu", weights_only=False)["state_dict"]
        else:
            best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    model.load_state_dict(best_state)
    if device.type == "cuda":
        torch.cuda.empty_cache()
    final_metrics, cal_logits, cal_noise, cal_y = evaluate_dev(
        model, cal_ds, device, batch_size=min(512, args.batch_size) if need_bytes else min(1024, args.batch_size)
    )
    temp, rel_thresh, noise_thresh, ece, cal_nll = fit_temperature_and_threshold(
        cal_logits, cal_y, cal_ds.kinds, cal_noise
    )
    model.temperature.fill_(temp)  # type: ignore[operator]

    ckpt_path = out_dir / f"{args.name}.pt"
    total_train_sec = round(prior_elapsed + (time.perf_counter() - t_start), 1)
    payload = {
        "name": args.name,
        "config": model.config_dict(),  # type: ignore[operator]
        "state_dict": {k: v.detach().cpu() for k, v in model.state_dict().items()},
        "labels": list(V1_LABELS_ORDERED),
        "temperature": temp,
        "rel_thresh": rel_thresh,
        "noise_thresh": noise_thresh,
        "dev_metrics": {
            **final_metrics,
            "temperature": temp,
            "rel_thresh_1pct_fpr": rel_thresh,
            "noise_thresh_05pct_fpr": noise_thresh,
            "dev_ece": ece,
            "dev_calibrated_nll": cal_nll,
            "train_sec": total_train_sec,
            "total_params": total_params,
            "dense_params": dense_params,
        },
    }
    _atomic_torch_save(payload, ckpt_path)
    ckpt_mb = round(ckpt_path.stat().st_size / (1024 * 1024), 2)

    int8_mb = None
    if isinstance(model, HashLinearNet):
        int8_path = out_dir / f"{args.name}_int8.npz"
        int8_mb = export_hashlinear_int8(model, int8_path, rel_thresh)
        payload["dev_metrics"]["int8_npz_mb"] = int8_mb

    meta_path = out_dir / f"{args.name}_summary.json"
    meta_path.write_text(
        json.dumps({"config": payload["config"], "ckpt_mb": ckpt_mb, **payload["dev_metrics"]}, indent=2),
        encoding="utf-8",
    )
    print(
        f"[{args.name}] FINISHED in {payload['dev_metrics']['train_sec']}s | "
        f"dev_acc={final_metrics['val_acc']*100:.2f}% | dev_f1={final_metrics['val_macro_f1']*100:.2f}% | "
        f"T={temp} | ECE={ece:.4f} | rel_thresh={rel_thresh} | noise_thresh={noise_thresh} | ckpt={ckpt_mb}MB"
        + (f" | int8={int8_mb}MB" if int8_mb is not None else ""),
        flush=True,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a lect architecture candidate.")
    parser.add_argument("--name", type=str, required=True)
    parser.add_argument("--arch", type=str, choices=["hash_linear", "byte_cnn", "hybrid"], required=True)
    parser.add_argument("--data-dir", type=Path, default=Path(__file__).resolve().parent / "data" / "scale_v2")
    parser.add_argument("--out-dir", type=Path, default=Path(__file__).resolve().parent / "checkpoints" / "scale_v2")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=2048)
    parser.add_argument("--lr", type=float, default=2.5e-3)
    parser.add_argument("--num-buckets", type=int, default=DEFAULT_NUM_BUCKETS)
    parser.add_argument("--hash-dim", type=int, default=64)
    parser.add_argument("--byte-embed-dim", type=int, default=64)
    parser.add_argument("--branch-channels", type=int, default=128)
    parser.add_argument("--cnn-out-dim", type=int, default=320)
    parser.add_argument("--dilated-blocks", type=int, default=2)
    parser.add_argument("--ema-decay", type=float, default=0.0)
    parser.add_argument("--dyn-crop-prob", type=float, default=0.0)
    parser.add_argument("--max-train-samples", type=int, default=0)
    parser.add_argument("--max-long-micro-bsz", type=int, default=768)
    parser.add_argument("--kd-alpha", type=float, default=0.0)
    parser.add_argument("--kd-temp", type=float, default=2.0)
    parser.add_argument("--dirty-gp-thresh", type=float, default=0.02)
    parser.add_argument("--norm-type", choices=["layernorm", "groupnorm"], default="layernorm")
    parser.add_argument("--noise-head", action="store_true", default=True)
    parser.add_argument("--no-noise-head", dest="noise_head", action="store_false")
    parser.add_argument("--noise-loss-weight", type=float, default=0.35)
    parser.add_argument("--hidden-dim", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.15)
    parser.add_argument("--feat-drop", type=float, default=0.15)
    parser.add_argument("--emb-wd", type=float, default=2e-3)
    parser.add_argument("--emb-lr-mult", type=float, default=1.0)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--select-by", choices=["val_loss", "val_acc"], default="val_loss")
    parser.add_argument("--modality-drop", type=float, default=0.10)
    parser.add_argument("--label-smoothing", type=float, default=0.02)
    parser.add_argument("--log-every", type=int, default=200)
    parser.add_argument("--save-every-sec", type=int, default=300)
    parser.add_argument("--resume", action="store_true")
    parser.add_argument("--init-from", type=Path, default=None)
    parser.add_argument("--bucket-by-length", action="store_true", default=True)
    parser.add_argument("--no-bucket-by-length", dest="bucket_by_length", action="store_false")
    parser.add_argument("--mmap", action="store_true")
    parser.add_argument("--seed", type=int, default=20261212)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()
    train_experiment(args)


if __name__ == "__main__":
    main()
