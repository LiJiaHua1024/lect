"""Export trained Stage-1 INT8 + Stage-2 LayerNorm Dual-Head ByteCNN into a unified `.lect` bundle.

Binary format (`LECT0001`):
  [0..8]            Magic bytes: b"LECT0001"
  [8..12]           header_len: uint32 (little-endian)
  [12..12+hdr_len]  UTF-8 JSON metadata (labels, model hyperparameters, cascade config, tensor directory)
  [pad..data_start] Zero padding to 64-byte alignment
  [data_start..]    Concatenated 64-byte-aligned little-endian tensor blobs in inference-optimal layouts

Usage:
    uv run --group bench --group train python -m train.export_lect \
        --stage1 train/checkpoints/scale_v2b/v2b_stage1_hash_int8.npz \
        --stage2 train/checkpoints/scale_v2b/v2b_stage2_cnn.pt \
        --cascade-cfg train/checkpoints/scale_v2b/cascade_v2b_config.json \
        --out models/lect_v2b.lect
"""

from __future__ import annotations

import argparse
import json
import struct
from pathlib import Path
from typing import Any

import numpy as np
import torch

MAGIC = b"LECT0001"
ALIGN = 64


def _align64(n: int) -> int:
    return (n + ALIGN - 1) & ~(ALIGN - 1)


def _as_le_bytes(arr: np.ndarray) -> tuple[bytes, str, list[int]]:
    if arr.dtype == np.int8:
        a = np.ascontiguousarray(arr, dtype="<i1")
        dt = "i8"
    elif arr.dtype == np.float16:
        a = np.ascontiguousarray(arr, dtype="<f2")
        dt = "f16"
    else:
        a = np.ascontiguousarray(arr, dtype="<f4")
        dt = "f32"
    return a.tobytes(), dt, [int(x) for x in a.shape]


def export_lect_bundle(
    stage1_npz: Path,
    out_path: Path,
    *,
    stage2_pt: Path | None = None,
    cascade_cfg_json: Path | None = None,
    model_name: str = "lect-v2b",
    max_bytes: int = 192,
) -> dict[str, Any]:
    s1 = np.load(stage1_npz, allow_pickle=False)
    labels = [str(x) for x in s1["labels"].tolist()]
    num_classes = len(labels)
    emb_q = np.ascontiguousarray(s1["emb_q"], dtype=np.int8)
    emb_scale = np.ascontiguousarray(s1["emb_scale"], dtype=np.float16)
    num_buckets, embed_dim = int(emb_q.shape[0]), int(emb_q.shape[1])
    in_norm_w = np.ascontiguousarray(s1["in_norm_w"], dtype=np.float32)
    in_norm_b = np.ascontiguousarray(s1["in_norm_b"], dtype=np.float32)
    fc1_w = np.ascontiguousarray(s1["fc1_w"], dtype=np.float32)  # [hidden_dim, embed_dim + struct_dim]
    fc1_b = np.ascontiguousarray(s1["fc1_b"], dtype=np.float32)
    fc2_w = np.ascontiguousarray(s1["fc2_w"], dtype=np.float32)  # [num_classes, hidden_dim]
    fc2_b = np.ascontiguousarray(s1["fc2_b"], dtype=np.float32)
    s1_temp = float(s1["temperature"][0])
    s1_rel_thresh = float(s1["rel_thresh"][0])
    struct_dim = int(s1["struct_dim"][0]) if "struct_dim" in s1 else int(in_norm_w.shape[0] - embed_dim)
    s1_hidden_dim = int(fc1_w.shape[0])

    blobs: list[tuple[str, bytes, str, list[int]]] = []

    def _add(name: str, arr: np.ndarray) -> None:
        raw, dt, shape = _as_le_bytes(arr)
        blobs.append((name, raw, dt, shape))

    # Stage-1 tensors (row-major inference-ready layouts)
    _add("s1.emb_q", emb_q)
    _add("s1.emb_scale", emb_scale)
    _add("s1.in_norm_w", in_norm_w)
    _add("s1.in_norm_b", in_norm_b)
    _add("s1.fc1_w", fc1_w)
    _add("s1.fc1_b", fc1_b)
    _add("s1.fc2_w", fc2_w)
    _add("s1.fc2_b", fc2_b)

    stage2_meta: dict[str, Any] | None = None
    cascade_meta: dict[str, Any] = {
        "tau": 0.75,
        "margin": 0.60,
        "min_len": 12,
        "s1_weight": 0.75,
        "noise_alpha": 0.75,
    }

    if stage2_pt is not None:
        payload = torch.load(stage2_pt, map_location="cpu", weights_only=False)
        cfg = payload["config"]
        sd = payload["state_dict"]
        if str(cfg.get("arch")) != "byte_cnn":
            raise ValueError(f"Expected byte_cnn Stage-2 checkpoint, got {cfg.get('arch')}")
        if str(cfg.get("norm_type", "groupnorm")) != "layernorm":
            raise ValueError(f"Native Rust exporter requires norm_type='layernorm', got {cfg.get('norm_type')}")
        if list(payload["labels"]) != labels:
            raise ValueError("Stage-1 and Stage-2 label order mismatch!")

        n_blocks = int(cfg.get("num_dilated_blocks", 2))
        has_noise_head = bool(cfg.get("has_noise_head", True))
        byte_embed_dim = int(cfg["byte_embed_dim"])
        branch_channels = int(cfg["branch_channels"])
        cnn_out_dim = int(cfg["cnn_out_dim"])
        s2_hidden_dim = int(cfg["hidden_dim"])
        s2_struct_dim = int(cfg.get("struct_dim", struct_dim))
        if s2_struct_dim != struct_dim:
            raise ValueError(f"struct_dim mismatch: stage1={struct_dim}, stage2={s2_struct_dim}")

        def _t(key: str) -> np.ndarray:
            return sd[key].detach().cpu().float().numpy()

        # Pre-transpose conv weights into SGEMM / SIMD-optimal layouts for [L, C] time-major buffers:
        # PyTorch Conv1d weight is [out_c, in_c, k].
        # For X_col[L, k * in_c] @ W[k * in_c, out_c] -> Out[L, out_c], we transpose to [k, in_c, out_c] -> [k * in_c, out_c].
        embed_w = _t("encoder.embed.weight")  # [257, 64]
        conv3_w = np.ascontiguousarray(np.transpose(_t("encoder.conv3.weight"), (2, 1, 0)).reshape(3 * byte_embed_dim, branch_channels))
        conv5_w = np.ascontiguousarray(np.transpose(_t("encoder.conv5.weight"), (2, 1, 0)).reshape(5 * byte_embed_dim, branch_channels))
        conv7_w = np.ascontiguousarray(np.transpose(_t("encoder.conv7.weight"), (2, 1, 0)).reshape(7 * byte_embed_dim, branch_channels))
        conv_b = np.concatenate(
            [_t("encoder.conv3.bias"), _t("encoder.conv5.bias"), _t("encoder.conv7.bias")], axis=0
        )  # [384]

        _add("s2.embed_w", embed_w)
        _add("s2.conv3_w", conv3_w)
        _add("s2.conv5_w", conv5_w)
        _add("s2.conv7_w", conv7_w)
        _add("s2.conv_b", conv_b)
        _add("s2.norm1_w", _t("encoder.norm1.ln.weight"))
        _add("s2.norm1_b", _t("encoder.norm1.ln.bias"))

        dilations = [2, 4, 8][:n_blocks]
        for i in range(n_blocks):
            # dw_conv: PyTorch [C, 1, k] -> [k, C] so each tap j is contiguous across all C=384 channels!
            dw_w = np.ascontiguousarray(np.transpose(_t(f"encoder.blocks.{i}.dw_conv.weight")[:, 0, :], (1, 0)))
            dw_b = _t(f"encoder.blocks.{i}.dw_conv.bias")
            # pw_conv: PyTorch [out_c, in_c, 1] -> [in_c, out_c] for H[L, C] @ pw_w[C, C] via sgemm!
            pw_w = np.ascontiguousarray(np.transpose(_t(f"encoder.blocks.{i}.pw_conv.weight")[:, :, 0], (1, 0)))
            pw_b = _t(f"encoder.blocks.{i}.pw_conv.bias")
            _add(f"s2.blk{i}.dw_w", dw_w)
            _add(f"s2.blk{i}.dw_b", dw_b)
            _add(f"s2.blk{i}.pw_w", pw_w)
            _add(f"s2.blk{i}.pw_b", pw_b)
            _add(f"s2.blk{i}.norm_w", _t(f"encoder.blocks.{i}.norm.ln.weight"))
            _add(f"s2.blk{i}.norm_b", _t(f"encoder.blocks.{i}.norm.ln.bias"))

        _add("s2.attn_w", _t("encoder.attn_score.weight").reshape(-1))
        _add("s2.attn_b", _t("encoder.attn_score.bias").reshape(-1))
        _add("s2.proj_ln_w", _t("encoder.proj.0.weight"))
        _add("s2.proj_ln_b", _t("encoder.proj.0.bias"))
        _add("s2.proj_w", _t("encoder.proj.1.weight"))  # [320, 1152]
        _add("s2.proj_b", _t("encoder.proj.1.bias"))
        _add("s2.struct_w", _t("struct_proj.0.weight"))  # [64, 50]
        _add("s2.struct_b", _t("struct_proj.0.bias"))
        _add("s2.trunk_ln_w", _t("trunk.0.weight"))
        _add("s2.trunk_ln_b", _t("trunk.0.bias"))
        _add("s2.trunk_w", _t("trunk.1.weight"))  # [320, 384]
        _add("s2.trunk_b", _t("trunk.1.bias"))
        _add("s2.cls_w", _t("classifier.weight"))  # [122, 320]
        _add("s2.cls_b", _t("classifier.bias"))
        if has_noise_head:
            _add("s2.noise_w", _t("noise_head.weight").reshape(-1))
            _add("s2.noise_b", _t("noise_head.bias").reshape(-1))

        stage2_meta = {
            "byte_embed_dim": byte_embed_dim,
            "branch_channels": branch_channels,
            "cnn_out_dim": cnn_out_dim,
            "hidden_dim": s2_hidden_dim,
            "num_dilated_blocks": n_blocks,
            "dilations": dilations,
            "has_noise_head": has_noise_head,
            "max_bytes": max_bytes,
            "temperature": float(payload["temperature"]),
            "rel_thresh": float(payload["rel_thresh"]),
            "noise_thresh": float(payload.get("noise_thresh", 0.5)),
        }

        if cascade_cfg_json is not None and cascade_cfg_json.exists():
            cc = json.loads(cascade_cfg_json.read_text(encoding="utf-8"))
            cascade_meta = {
                "tau": float(cc.get("tau", 0.75)),
                "margin": float(cc.get("margin", 0.60)),
                "min_len": int(cc.get("min_len", 12)),
                "s1_weight": float(cc.get("s1_weight", 0.75)),
                "noise_alpha": float(cc.get("noise_alpha", 0.75)),
            }

    # Assign 64-byte-aligned offsets relative to data_start
    tensor_dir: dict[str, dict[str, Any]] = {}
    cur_off = 0
    for name, raw, dt, shape in blobs:
        cur_off = _align64(cur_off)
        tensor_dir[name] = {
            "offset": cur_off,
            "nbytes": len(raw),
            "dtype": dt,
            "shape": shape,
        }
        cur_off += len(raw)

    header_obj: dict[str, Any] = {
        "format": "LECT0001",
        "version": 1,
        "model_name": model_name,
        "labels": labels,
        "num_classes": num_classes,
        "struct_dim": struct_dim,
        "stage1": {
            "num_buckets": num_buckets,
            "embed_dim": embed_dim,
            "hidden_dim": s1_hidden_dim,
            "temperature": s1_temp,
            "rel_thresh": s1_rel_thresh,
        },
        "has_stage2": stage2_meta is not None,
        "stage2": stage2_meta,
        "cascade": cascade_meta,
        "tensors": tensor_dir,
    }
    header_bytes = json.dumps(header_obj, ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    prefix_len = len(MAGIC) + 4 + len(header_bytes)
    data_start = _align64(prefix_len)
    pad_hdr = data_start - prefix_len

    out_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = out_path.with_suffix(".tmp")
    with tmp.open("wb") as fh:
        fh.write(MAGIC)
        fh.write(struct.pack("<I", len(header_bytes)))
        fh.write(header_bytes)
        if pad_hdr:
            fh.write(b"\x00" * pad_hdr)
        written = 0
        for name, raw, _, _ in blobs:
            target_off = tensor_dir[name]["offset"]
            if target_off > written:
                fh.write(b"\x00" * (target_off - written))
                written = target_off
            fh.write(raw)
            written += len(raw)
    tmp.replace(out_path)

    total_bytes = out_path.stat().st_size
    print(
        f"Exported {out_path} ({total_bytes / (1024 * 1024):.2f} MB) | "
        f"classes={num_classes} | stage2={stage2_meta is not None} | tensors={len(blobs)}",
        flush=True,
    )
    return header_obj


def main() -> None:
    parser = argparse.ArgumentParser(description="Export unified .lect zero-copy binary bundle.")
    parser.add_argument("--stage1", type=Path, default=Path("train/checkpoints/scale_v2b/v2b_stage1_hash_int8.npz"))
    parser.add_argument("--stage2", type=Path, default=Path("train/checkpoints/scale_v2b/v2b_stage2_cnn.pt"))
    parser.add_argument("--stage1-only", action="store_true")
    parser.add_argument("--cascade-cfg", type=Path, default=Path("train/checkpoints/scale_v2b/cascade_v2b_config.json"))
    parser.add_argument("--out", type=Path, default=Path("models/lect_v2b.lect"))
    parser.add_argument("--model-name", type=str, default="lect-v2b")
    args = parser.parse_args()
    export_lect_bundle(
        args.stage1,
        args.out,
        stage2_pt=None if args.stage1_only else args.stage2,
        cascade_cfg_json=None if args.stage1_only else args.cascade_cfg,
        model_name=args.model_name,
    )


if __name__ == "__main__":
    main()
