"""Candidate Phase 1 architectures for controlled ablation on RTX 4070 Super.

Models:
- HashLinearNet (Exp A): Fast multi-granularity hashed n-gram EmbeddingBag + 40-dim
  script/structural features + compact 1-hidden-layer SiLU head. Stage-1 candidate.
- ByteCNNNet (Exp B): Pure lightweight multi-scale UTF-8 Byte 1D-CNN (k=3,5,7 +
  residual dilated depthwise-separable conv + masked Mean/Max/Attention pooling) +
  script/structural features (~530K params, ~1 MB FP16).
- HybridNet (Exp C): Fuses HashLinear lexical branch + compact ByteCNN compositional
  branch + script/structural branch with modality dropout & residual classifier.
  Stage-2 high-accuracy specialist candidate.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from train.features import BYTE_PAD_ID, D_STRUCT, DEFAULT_NUM_BUCKETS
from train.script_guard import NUM_CLASSES


class _MaskedByteEncoder(nn.Module):
    """Multi-scale UTF-8 Byte 1D-CNN with residual dilated dw-sep block & tri-pooling."""

    def __init__(self, embed_dim: int = 48, branch_channels: int = 96, out_dim: int = 256) -> None:
        super().__init__()
        self.embed = nn.Embedding(257, embed_dim, padding_idx=BYTE_PAD_ID)
        self.conv3 = nn.Conv1d(embed_dim, branch_channels, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, branch_channels, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(embed_dim, branch_channels, kernel_size=7, padding=3)

        c_total = branch_channels * 3
        self.norm1 = nn.GroupNorm(8, c_total)

        # Residual dilated depthwise-separable block (receptive field ~17 bytes)
        self.dw_conv = nn.Conv1d(c_total, c_total, kernel_size=5, padding=4, dilation=2, groups=c_total)
        self.pw_conv = nn.Conv1d(c_total, c_total, kernel_size=1)
        self.norm2 = nn.GroupNorm(8, c_total)

        self.attn_score = nn.Conv1d(c_total, 1, kernel_size=1)
        self.proj = nn.Sequential(
            nn.LayerNorm(c_total * 3),
            nn.Linear(c_total * 3, out_dim),
            nn.SiLU(),
        )

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        # byte_ids: [B, L] int64/long
        mask = (byte_ids != BYTE_PAD_ID)  # [B, L] bool
        # Ensure at least one valid token to avoid NaN on degenerate empty string
        mask_f = mask.unsqueeze(1).to(dtype=self.embed.weight.dtype)  # [B, 1, L]

        x = self.embed(byte_ids).transpose(1, 2)  # [B, E, L]
        h = torch.cat([self.conv3(x), self.conv5(x), self.conv7(x)], dim=1)
        h = F.silu(self.norm1(h)) * mask_f

        res = self.pw_conv(F.silu(self.dw_conv(h)))
        h = F.silu(self.norm2(h + res)) * mask_f

        # 1. Masked Mean Pool
        lengths = mask_f.sum(dim=2).clamp(min=1.0)  # [B, 1]
        mean_pool = h.sum(dim=2) / lengths  # [B, C]

        # 2. Masked Max Pool
        neg_inf = torch.finfo(h.dtype).min / 2
        h_masked = h.masked_fill(~mask.unsqueeze(1), neg_inf)
        max_pool = h_masked.max(dim=2).values  # [B, C]
        # Guard completely empty input
        any_valid = mask.any(dim=1, keepdim=True)
        max_pool = torch.where(any_valid, max_pool, torch.zeros_like(max_pool))

        # 3. Masked Attention Pool
        scores = self.attn_score(h).squeeze(1)  # [B, L]
        scores = scores.masked_fill(~mask, -1e4)
        attn_w = torch.softmax(scores, dim=1)  # [B, L]
        attn_w = torch.where(any_valid, attn_w, torch.zeros_like(attn_w))
        attn_pool = torch.bmm(h, attn_w.unsqueeze(2)).squeeze(2)  # [B, C]

        pooled = torch.cat([mean_pool, max_pool, attn_pool], dim=1)
        return self.proj(pooled)


class HashLinearNet(nn.Module):
    """Exp A: Fast hashed multi-granularity n-gram EmbeddingBag + structural MLP head."""

    arch_name = "hash_linear"

    def __init__(
        self,
        num_buckets: int = DEFAULT_NUM_BUCKETS,
        embed_dim: int = 96,
        hidden_dim: int = 192,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.10,
    ) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        self.emb = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean", sparse=False)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)

        self.in_norm = nn.LayerNorm(embed_dim + D_STRUCT)
        self.fc1 = nn.Linear(embed_dim + D_STRUCT, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        # Calibrated temperature buffer (fitted on dev set after training)
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(
        self,
        hash_ids: torch.Tensor,
        hash_offsets: torch.Tensor,
        byte_ids: torch.Tensor,
        struct_feats: torch.Tensor,
    ) -> torch.Tensor:
        del byte_ids  # unused in pure HashLinear
        h_emb = self.emb(hash_ids, hash_offsets)
        x = torch.cat([h_emb, struct_feats], dim=1)
        x = self.in_norm(x)
        x = self.drop(F.silu(self.fc1(x)))
        return self.fc2(x)

    def config_dict(self) -> dict[str, int | float | str]:
        return {
            "arch": self.arch_name,
            "num_buckets": self.num_buckets,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
        }


class ByteCNNNet(nn.Module):
    """Exp B: Pure lightweight multi-scale UTF-8 Byte 1D-CNN + structural features."""

    arch_name = "byte_cnn"

    def __init__(
        self,
        byte_embed_dim: int = 48,
        branch_channels: int = 96,
        cnn_out_dim: int = 256,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.byte_embed_dim = byte_embed_dim
        self.branch_channels = branch_channels
        self.cnn_out_dim = cnn_out_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes

        self.encoder = _MaskedByteEncoder(byte_embed_dim, branch_channels, cnn_out_dim)
        self.struct_proj = nn.Sequential(nn.Linear(D_STRUCT, 64), nn.SiLU())
        self.head = nn.Sequential(
            nn.LayerNorm(cnn_out_dim + 64),
            nn.Linear(cnn_out_dim + 64, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
            nn.Linear(hidden_dim, num_classes),
        )
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(
        self,
        hash_ids: torch.Tensor,
        hash_offsets: torch.Tensor,
        byte_ids: torch.Tensor,
        struct_feats: torch.Tensor,
    ) -> torch.Tensor:
        del hash_ids, hash_offsets
        h_cnn = self.encoder(byte_ids)
        h_st = self.struct_proj(struct_feats)
        return self.head(torch.cat([h_cnn, h_st], dim=1))

    def config_dict(self) -> dict[str, int | float | str]:
        return {
            "arch": self.arch_name,
            "byte_embed_dim": self.byte_embed_dim,
            "branch_channels": self.branch_channels,
            "cnn_out_dim": self.cnn_out_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
        }


class HybridNet(nn.Module):
    """Exp C: Multi-granularity Sparse N-gram + Byte 1D-CNN + Structural Fusion."""

    arch_name = "hybrid"

    def __init__(
        self,
        num_buckets: int = DEFAULT_NUM_BUCKETS,
        hash_dim: int = 96,
        byte_embed_dim: int = 32,
        branch_channels: int = 64,
        cnn_out_dim: int = 192,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        dropout: float = 0.15,
        modality_drop: float = 0.10,
    ) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.hash_dim = hash_dim
        self.byte_embed_dim = byte_embed_dim
        self.branch_channels = branch_channels
        self.cnn_out_dim = cnn_out_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.modality_drop = modality_drop

        self.emb = nn.EmbeddingBag(num_buckets, hash_dim, mode="mean", sparse=False)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.hash_norm = nn.LayerNorm(hash_dim)

        self.cnn = _MaskedByteEncoder(byte_embed_dim, branch_channels, cnn_out_dim)
        self.struct_proj = nn.Sequential(nn.Linear(D_STRUCT, 64), nn.SiLU())

        fused_dim = hash_dim + cnn_out_dim + 64
        self.fuse_norm = nn.LayerNorm(fused_dim)
        self.fc1 = nn.Linear(fused_dim, hidden_dim)
        self.res_fc = nn.Linear(hidden_dim, hidden_dim)
        self.res_norm = nn.LayerNorm(hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(
        self,
        hash_ids: torch.Tensor,
        hash_offsets: torch.Tensor,
        byte_ids: torch.Tensor,
        struct_feats: torch.Tensor,
    ) -> torch.Tensor:
        h_hash = self.hash_norm(self.emb(hash_ids, hash_offsets))
        h_cnn = self.cnn(byte_ids)
        h_st = self.struct_proj(struct_feats)

        # Independent modality dropout during training forces genuine multi-branch utilization
        if self.training and self.modality_drop > 0.0:
            bsz = h_hash.size(0)
            r = torch.rand(bsz, 1, device=h_hash.device)
            drop_hash = (r < self.modality_drop).to(h_hash.dtype)
            drop_cnn = ((r >= self.modality_drop) & (r < 2.0 * self.modality_drop)).to(h_cnn.dtype)
            h_hash = h_hash * (1.0 - drop_hash)
            h_cnn = h_cnn * (1.0 - drop_cnn)

        x = self.fuse_norm(torch.cat([h_hash, h_cnn, h_st], dim=1))
        h = self.drop(F.silu(self.fc1(x)))
        h = self.res_norm(h + self.drop(F.silu(self.res_fc(h))))
        return self.classifier(h)

    def config_dict(self) -> dict[str, int | float | str]:
        return {
            "arch": self.arch_name,
            "num_buckets": self.num_buckets,
            "hash_dim": self.hash_dim,
            "byte_embed_dim": self.byte_embed_dim,
            "branch_channels": self.branch_channels,
            "cnn_out_dim": self.cnn_out_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
        }


def build_model_from_config(cfg: dict[str, int | float | str]) -> nn.Module:
    arch = str(cfg["arch"])
    if arch == "hash_linear":
        return HashLinearNet(
            num_buckets=int(cfg["num_buckets"]),
            embed_dim=int(cfg["embed_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_classes=int(cfg["num_classes"]),
        )
    if arch == "byte_cnn":
        return ByteCNNNet(
            byte_embed_dim=int(cfg["byte_embed_dim"]),
            branch_channels=int(cfg["branch_channels"]),
            cnn_out_dim=int(cfg["cnn_out_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_classes=int(cfg["num_classes"]),
        )
    if arch == "hybrid":
        return HybridNet(
            num_buckets=int(cfg["num_buckets"]),
            hash_dim=int(cfg["hash_dim"]),
            byte_embed_dim=int(cfg["byte_embed_dim"]),
            branch_channels=int(cfg["branch_channels"]),
            cnn_out_dim=int(cfg["cnn_out_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_classes=int(cfg["num_classes"]),
        )
    raise ValueError(f"Unknown architecture: {arch}")
