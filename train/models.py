"""Candidate architectures for Phase 1 ablations and Phase 2A scale-up.

Models:
- HashLinearNet (Stage-1): Multi-granularity CRC32 hashed n-gram EmbeddingBag with
  training-time hash feature dropout + dense script/structural vector + compact SiLU MLP.
- ByteCNNNet (Stage-2): Multi-scale UTF-8 Byte 1D-CNN (k=3,5,7 + stacked residual
  dilated depthwise-separable conv blocks + masked Mean/Max/Attention tri-pooling) +
  optional dedicated binary Noise/OOD head (`noise_head`) for low-FPR T7 abstention.
- HybridNet: Legacy joint fusion baseline kept for checkpoint backward compatibility.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn

from train.features import BYTE_PAD_ID, D_STRUCT, DEFAULT_NUM_BUCKETS
from train.script_guard import NUM_CLASSES


class _ChannelLayerNorm1d(nn.Module):
    """Per-timestep Channel LayerNorm: 100% invariant to sequence length & right-padding."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.ln = nn.LayerNorm(channels)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: [B, C, L]
        return self.ln(x.transpose(1, 2)).transpose(1, 2)


def _make_conv_norm(channels: int, norm_type: str) -> nn.Module:
    if norm_type == "layernorm":
        return _ChannelLayerNorm1d(channels)
    return nn.GroupNorm(8, channels)


class _DilatedDwSepBlock(nn.Module):
    def __init__(self, channels: int, *, kernel_size: int = 5, dilation: int = 2, norm_type: str = "groupnorm") -> None:
        super().__init__()
        pad = ((kernel_size - 1) * dilation) // 2
        self.dw_conv = nn.Conv1d(
            channels,
            channels,
            kernel_size=kernel_size,
            padding=pad,
            dilation=dilation,
            groups=channels,
        )
        self.pw_conv = nn.Conv1d(channels, channels, kernel_size=1)
        self.norm = _make_conv_norm(channels, norm_type)

    def forward(self, h: torch.Tensor, mask_f: torch.Tensor) -> torch.Tensor:
        # Mask before AND after conv so padded positions never bleed into valid neighbors
        h_in = h * mask_f
        res = self.pw_conv(F.silu(self.dw_conv(h_in)))
        return F.silu(self.norm(h_in + res)) * mask_f


class _MaskedByteEncoder(nn.Module):
    """Multi-scale UTF-8 Byte 1D-CNN with stacked dilated dw-sep blocks & tri-pooling."""

    def __init__(
        self,
        embed_dim: int = 48,
        branch_channels: int = 96,
        out_dim: int = 256,
        *,
        num_dilated_blocks: int = 1,
        norm_type: str = "groupnorm",
    ) -> None:
        super().__init__()
        self.norm_type = norm_type
        self.embed = nn.Embedding(257, embed_dim, padding_idx=BYTE_PAD_ID)
        self.conv3 = nn.Conv1d(embed_dim, branch_channels, kernel_size=3, padding=1)
        self.conv5 = nn.Conv1d(embed_dim, branch_channels, kernel_size=5, padding=2)
        self.conv7 = nn.Conv1d(embed_dim, branch_channels, kernel_size=7, padding=3)

        c_total = branch_channels * 3
        self.norm1 = _make_conv_norm(c_total, norm_type)

        self.num_dilated_blocks = num_dilated_blocks
        if num_dilated_blocks == 1:
            self.dw_conv = nn.Conv1d(c_total, c_total, kernel_size=5, padding=4, dilation=2, groups=c_total)
            self.pw_conv = nn.Conv1d(c_total, c_total, kernel_size=1)
            self.norm2 = _make_conv_norm(c_total, norm_type)
            self.blocks = nn.ModuleList()
        else:
            dilations = [2, 4, 8][:num_dilated_blocks]
            self.blocks = nn.ModuleList(
                [_DilatedDwSepBlock(c_total, kernel_size=5, dilation=d, norm_type=norm_type) for d in dilations]
            )

        self.attn_score = nn.Conv1d(c_total, 1, kernel_size=1)
        self.proj = nn.Sequential(
            nn.LayerNorm(c_total * 3),
            nn.Linear(c_total * 3, out_dim),
            nn.SiLU(),
        )

    def forward(self, byte_ids: torch.Tensor) -> torch.Tensor:
        mask = byte_ids != BYTE_PAD_ID
        mask_f = mask.unsqueeze(1).to(dtype=self.embed.weight.dtype)

        # Explicitly zero out padded embeddings so zero-padding at boundary matches variable-L inference
        x = self.embed(byte_ids).transpose(1, 2) * mask_f
        h = torch.cat([self.conv3(x), self.conv5(x), self.conv7(x)], dim=1)
        h = F.silu(self.norm1(h)) * mask_f

        if self.num_dilated_blocks == 1:
            res = self.pw_conv(F.silu(self.dw_conv(h)))
            h = F.silu(self.norm2(h + res)) * mask_f
        else:
            for blk in self.blocks:
                h = blk(h, mask_f)

        lengths = mask_f.sum(dim=2).clamp(min=1.0)
        mean_pool = h.sum(dim=2) / lengths

        neg_inf = torch.finfo(h.dtype).min / 2
        h_masked = h.masked_fill(~mask.unsqueeze(1), neg_inf)
        max_pool = h_masked.max(dim=2).values
        any_valid = mask.any(dim=1, keepdim=True)
        max_pool = torch.where(any_valid, max_pool, torch.zeros_like(max_pool))

        scores = self.attn_score(h).squeeze(1)
        scores = scores.masked_fill(~mask, -1e4)
        attn_w = torch.softmax(scores, dim=1)
        attn_w = torch.where(any_valid, attn_w, torch.zeros_like(attn_w))
        attn_pool = torch.bmm(h, attn_w.unsqueeze(2)).squeeze(2)

        pooled = torch.cat([mean_pool, max_pool, attn_pool], dim=1)
        return self.proj(pooled)


class HashLinearNet(nn.Module):
    """Stage-1: Fast multi-granularity hashed n-gram EmbeddingBag + structural MLP head."""

    arch_name = "hash_linear"

    def __init__(
        self,
        num_buckets: int = DEFAULT_NUM_BUCKETS,
        embed_dim: int = 64,
        hidden_dim: int = 256,
        num_classes: int = NUM_CLASSES,
        struct_dim: int = D_STRUCT,
        dropout: float = 0.12,
        feat_drop: float = 0.08,
        use_pad_bucket: bool = True,
    ) -> None:
        super().__init__()
        self.num_buckets = num_buckets
        self.embed_dim = embed_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.struct_dim = struct_dim
        self.feat_drop = feat_drop
        self.use_pad_bucket = use_pad_bucket

        if use_pad_bucket:
            self.emb = nn.EmbeddingBag(
                num_buckets + 1,
                embed_dim,
                mode="mean",
                sparse=False,
                padding_idx=num_buckets,
            )
            nn.init.normal_(self.emb.weight[:-1], mean=0.0, std=0.02)
            with torch.no_grad():
                self.emb.weight[num_buckets].zero_()
        else:
            self.emb = nn.EmbeddingBag(num_buckets, embed_dim, mode="mean", sparse=False)
            nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)

        self.in_norm = nn.LayerNorm(embed_dim + struct_dim)
        self.fc1 = nn.Linear(embed_dim + struct_dim, hidden_dim)
        self.drop = nn.Dropout(dropout)
        self.fc2 = nn.Linear(hidden_dim, num_classes)
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward(
        self,
        hash_ids: torch.Tensor,
        hash_offsets: torch.Tensor,
        byte_ids: torch.Tensor,
        struct_feats: torch.Tensor,
    ) -> torch.Tensor:
        del byte_ids
        if self.training and self.use_pad_bucket and self.feat_drop > 0.0 and hash_ids.numel() > 0:
            # Bag-of-features dropout: randomly drop active n-grams so short/noisy text generalizes
            drop_mask = torch.rand(hash_ids.shape, device=hash_ids.device) < self.feat_drop
            hash_ids = torch.where(drop_mask, torch.full_like(hash_ids, self.num_buckets), hash_ids)
        h_emb = self.emb(hash_ids, hash_offsets)
        x = torch.cat([h_emb, struct_feats], dim=1)
        x = self.in_norm(x)
        x = self.drop(F.silu(self.fc1(x)))
        return self.fc2(x)

    def config_dict(self) -> dict[str, int | float | str | bool]:
        return {
            "arch": self.arch_name,
            "num_buckets": self.num_buckets,
            "embed_dim": self.embed_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "struct_dim": self.struct_dim,
            "use_pad_bucket": self.use_pad_bucket,
        }


class ByteCNNNet(nn.Module):
    """Stage-2: Multi-scale UTF-8 Byte 1D-CNN + structural features + optional binary Noise/OOD head."""

    arch_name = "byte_cnn"

    def __init__(
        self,
        byte_embed_dim: int = 64,
        branch_channels: int = 128,
        cnn_out_dim: int = 320,
        hidden_dim: int = 320,
        num_classes: int = NUM_CLASSES,
        struct_dim: int = D_STRUCT,
        num_dilated_blocks: int = 2,
        has_noise_head: bool = True,
        norm_type: str = "layernorm",
        dropout: float = 0.15,
    ) -> None:
        super().__init__()
        self.byte_embed_dim = byte_embed_dim
        self.branch_channels = branch_channels
        self.cnn_out_dim = cnn_out_dim
        self.hidden_dim = hidden_dim
        self.num_classes = num_classes
        self.struct_dim = struct_dim
        self.num_dilated_blocks = num_dilated_blocks
        self.has_noise_head = has_noise_head
        self.norm_type = norm_type

        self.encoder = _MaskedByteEncoder(
            byte_embed_dim,
            branch_channels,
            cnn_out_dim,
            num_dilated_blocks=num_dilated_blocks,
            norm_type=norm_type,
        )
        self.struct_proj = nn.Sequential(nn.Linear(struct_dim, 64), nn.SiLU())
        self.trunk = nn.Sequential(
            nn.LayerNorm(cnn_out_dim + 64),
            nn.Linear(cnn_out_dim + 64, hidden_dim),
            nn.SiLU(),
            nn.Dropout(dropout),
        )
        self.classifier = nn.Linear(hidden_dim, num_classes)
        self.noise_head = nn.Linear(hidden_dim, 1) if has_noise_head else None
        self.register_buffer("temperature", torch.tensor(1.0))

    def forward_with_aux(
        self,
        hash_ids: torch.Tensor,
        hash_offsets: torch.Tensor,
        byte_ids: torch.Tensor,
        struct_feats: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        del hash_ids, hash_offsets
        h_cnn = self.encoder(byte_ids)
        h_st = self.struct_proj(struct_feats)
        feat = self.trunk(torch.cat([h_cnn, h_st], dim=1))
        logits = self.classifier(feat)
        noise_logit = self.noise_head(feat).squeeze(1) if self.noise_head is not None else None
        return logits, noise_logit

    def forward(
        self,
        hash_ids: torch.Tensor,
        hash_offsets: torch.Tensor,
        byte_ids: torch.Tensor,
        struct_feats: torch.Tensor,
    ) -> torch.Tensor:
        logits, _ = self.forward_with_aux(hash_ids, hash_offsets, byte_ids, struct_feats)
        return logits

    def config_dict(self) -> dict[str, int | float | str | bool]:
        return {
            "arch": self.arch_name,
            "byte_embed_dim": self.byte_embed_dim,
            "branch_channels": self.branch_channels,
            "cnn_out_dim": self.cnn_out_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "struct_dim": self.struct_dim,
            "num_dilated_blocks": self.num_dilated_blocks,
            "has_noise_head": self.has_noise_head,
            "norm_type": self.norm_type,
        }


class HybridNet(nn.Module):
    """Joint sparse n-gram + Byte 1D-CNN fusion baseline."""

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
        struct_dim: int = D_STRUCT,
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
        self.struct_dim = struct_dim
        self.modality_drop = modality_drop

        self.emb = nn.EmbeddingBag(num_buckets, hash_dim, mode="mean", sparse=False)
        nn.init.normal_(self.emb.weight, mean=0.0, std=0.02)
        self.hash_norm = nn.LayerNorm(hash_dim)

        self.cnn = _MaskedByteEncoder(byte_embed_dim, branch_channels, cnn_out_dim, num_dilated_blocks=1)
        self.struct_proj = nn.Sequential(nn.Linear(struct_dim, 64), nn.SiLU())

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

    def config_dict(self) -> dict[str, int | float | str | bool]:
        return {
            "arch": self.arch_name,
            "num_buckets": self.num_buckets,
            "hash_dim": self.hash_dim,
            "byte_embed_dim": self.byte_embed_dim,
            "branch_channels": self.branch_channels,
            "cnn_out_dim": self.cnn_out_dim,
            "hidden_dim": self.hidden_dim,
            "num_classes": self.num_classes,
            "struct_dim": self.struct_dim,
        }


def build_model_from_config(cfg: dict[str, int | float | str | bool]) -> nn.Module:
    arch = str(cfg["arch"])
    struct_dim = int(cfg.get("struct_dim", 40))
    if arch == "hash_linear":
        return HashLinearNet(
            num_buckets=int(cfg["num_buckets"]),
            embed_dim=int(cfg["embed_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_classes=int(cfg["num_classes"]),
            struct_dim=struct_dim,
            use_pad_bucket=bool(cfg.get("use_pad_bucket", False)),
        )
    if arch == "byte_cnn":
        return ByteCNNNet(
            byte_embed_dim=int(cfg["byte_embed_dim"]),
            branch_channels=int(cfg["branch_channels"]),
            cnn_out_dim=int(cfg["cnn_out_dim"]),
            hidden_dim=int(cfg["hidden_dim"]),
            num_classes=int(cfg["num_classes"]),
            struct_dim=struct_dim,
            num_dilated_blocks=int(cfg.get("num_dilated_blocks", 1)),
            has_noise_head=bool(cfg.get("has_noise_head", False)),
            norm_type=str(cfg.get("norm_type", "groupnorm")),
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
            struct_dim=struct_dim,
        )
    raise ValueError(f"Unknown architecture: {arch}")
