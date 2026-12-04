"""Bangla vision transformer with a local convolutional stem and optional HF backbone."""

from __future__ import annotations

import math
from typing import Optional, Tuple

import torch
import torch.nn as nn

from banglaclip.models.hybrid_block import BanglaLocalGlobalBlock


class LocalWindowConvNeXtStem(nn.Module):
    """Lightweight depthwise-separable stem preserving high-frequency Bangla scene-text edges."""

    def __init__(self, in_chans: int = 3, embed_dim: int = 768) -> None:
        super().__init__()
        mid_dim = max(32, embed_dim // 2)
        self.proj1 = nn.Conv2d(in_chans, mid_dim, kernel_size=4, stride=4)
        self.norm1 = nn.GroupNorm(1, mid_dim)
        self.dw = nn.Conv2d(mid_dim, mid_dim, kernel_size=7, padding=3, groups=mid_dim)
        self.pw1 = nn.Conv2d(mid_dim, embed_dim, kernel_size=1)
        self.act = nn.GELU()
        self.norm2 = nn.GroupNorm(1, embed_dim)

    def forward(self, x: torch.Tensor, target_hw: Tuple[int, int]) -> torch.Tensor:
        h = self.act(self.norm1(self.proj1(x)))
        h = self.norm2(self.pw1(self.act(self.dw(h))))
        if h.shape[-2:] != target_hw:
            h = nn.functional.adaptive_avg_pool2d(h, target_hw)
        return h.flatten(2).transpose(1, 2)  # (B, M, D_v)


class AttentivePooler(nn.Module):
    """Single-query cross-attention pooler for global visual representation."""

    def __init__(self, dim: int, num_heads: int = 8) -> None:
        super().__init__()
        self.query = nn.Parameter(torch.randn(1, 1, dim) * 0.02)
        self.attn = nn.MultiheadAttention(embed_dim=dim, num_heads=num_heads, batch_first=True)
        self.norm = nn.LayerNorm(dim)

    def forward(self, tokens: torch.Tensor) -> torch.Tensor:
        q = self.query.expand(tokens.shape[0], -1, -1)
        out, _ = self.attn(q, tokens, tokens, need_weights=False)
        return self.norm(out.squeeze(1))


class BanglaVisionTower(nn.Module):
    """Multi-scale Vision Tower supporting scratch ViT or pretrained HF backbones (SigLIP / DINOv2)."""

    def __init__(
        self,
        image_size: int = 224,
        patch_size: int = 16,
        embed_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        pretrained_backbone_name_or_path: Optional[str] = None,
        pretrained_backbone_module: Optional[nn.Module] = None,
        freeze_backbone: bool = False,
        unfreeze_top_k_layers: int = 0,
        use_convnext_stem: bool = True,
        use_hybrid_blocks: bool = True,
        use_multiscale_local: bool = True,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-2,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.image_size = image_size
        self.patch_size = patch_size
        self.embed_dim = embed_dim
        self.use_convnext_stem = use_convnext_stem
        self.use_hybrid_blocks = use_hybrid_blocks
        self.use_multiscale_local = use_multiscale_local
        self.use_layer_scale = use_layer_scale
        self.layer_scale_init_value = layer_scale_init_value
        self.drop_path_rate = drop_path_rate
        self.grid_size = image_size // patch_size
        num_patches = self.grid_size * self.grid_size

        # Always keep the BanglaCLIP high-frequency ConvNeXt stem & multi-scale fusion
        self.local_stem = LocalWindowConvNeXtStem(in_chans=3, embed_dim=embed_dim) if use_convnext_stem else None
        self.local_gate = nn.Parameter(torch.tensor(0.25)) if use_convnext_stem else None
        self.fuse_final = nn.Linear(embed_dim, embed_dim, bias=False)
        self.fuse_penult = nn.Linear(embed_dim, embed_dim, bias=False)
        self.norm = nn.LayerNorm(embed_dim)
        self.pooler = AttentivePooler(embed_dim, num_heads=num_heads)

        self.hf_backbone: Optional[nn.Module] = None
        self.backbone_proj: nn.Module = nn.Identity()
        self.post_backbone_block: Optional[BanglaLocalGlobalBlock] = None

        if pretrained_backbone_module is not None or pretrained_backbone_name_or_path is not None:
            if pretrained_backbone_module is not None:
                backbone = pretrained_backbone_module
            else:
                from transformers import AutoModel

                try:
                    full_model = AutoModel.from_pretrained(
                        pretrained_backbone_name_or_path, attn_implementation="eager"
                    )
                except TypeError:
                    full_model = AutoModel.from_pretrained(pretrained_backbone_name_or_path)
                backbone = getattr(full_model, "vision_model", full_model)

            self.hf_backbone = backbone
            bb_dim = int(getattr(getattr(backbone, "config", None), "hidden_size", embed_dim))
            if bb_dim != embed_dim:
                self.backbone_proj = nn.Linear(bb_dim, embed_dim, bias=False)
            if use_hybrid_blocks:
                self.post_backbone_block = BanglaLocalGlobalBlock(
                    embed_dim,
                    num_heads,
                    spatial_dims=2,
                    dropout=dropout,
                    use_multiscale_local=use_multiscale_local,
                    use_layer_scale=use_layer_scale,
                    layer_scale_init_value=layer_scale_init_value,
                    drop_path_rate=drop_path_rate,
                )
            self.set_backbone_trainable(not freeze_backbone, unfreeze_top_k_layers=unfreeze_top_k_layers)
        else:
            self.patch_embed = nn.Conv2d(3, embed_dim, kernel_size=patch_size, stride=patch_size)
            self.pos_embed = nn.Parameter(torch.randn(1, num_patches, embed_dim) * 0.02)
            if use_hybrid_blocks:
                self.blocks = nn.ModuleList(
                    [
                        BanglaLocalGlobalBlock(
                            embed_dim,
                            num_heads,
                            spatial_dims=2,
                            mlp_ratio=mlp_ratio,
                            dropout=dropout,
                            use_multiscale_local=use_multiscale_local,
                            use_layer_scale=use_layer_scale,
                            layer_scale_init_value=layer_scale_init_value,
                            drop_path_rate=drop_path_rate * idx / max(num_layers - 1, 1),
                        )
                        for idx in range(num_layers)
                    ]
                )
            else:
                self.blocks = nn.ModuleList(
                    [
                        nn.TransformerEncoderLayer(
                            d_model=embed_dim,
                            nhead=num_heads,
                            dim_feedforward=int(embed_dim * mlp_ratio),
                            dropout=dropout,
                            activation="gelu",
                            batch_first=True,
                            norm_first=True,
                        )
                        for _ in range(num_layers)
                    ]
                )

    def set_backbone_trainable(self, trainable: bool, unfreeze_top_k_layers: int = 0) -> None:
        """Freeze or partially unfreeze the pretrained HF vision backbone while keeping adapters active."""
        if self.hf_backbone is None:
            return
        for p in self.hf_backbone.parameters():
            p.requires_grad = trainable

        if not trainable and unfreeze_top_k_layers > 0:
            encoder = getattr(self.hf_backbone, "encoder", None)
            layers = getattr(encoder, "layers", getattr(encoder, "layer", None))
            if layers is not None:
                for layer in list(layers)[-unfreeze_top_k_layers:]:
                    for p in layer.parameters():
                        p.requires_grad = True

    def forward(self, pixel_values: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (global_visual: (B, D_v), dense_patches: (B, M, D_v))."""
        if self.hf_backbone is not None:
            outputs = self.hf_backbone(pixel_values=pixel_values, output_hidden_states=True)
            hidden_states = getattr(outputs, "hidden_states", None)
            last_hidden = self.backbone_proj(outputs.last_hidden_state)
            penult_hidden = (
                self.backbone_proj(hidden_states[-2])
                if hidden_states is not None and len(hidden_states) >= 2
                else last_hidden
            )

            # Strip leading [CLS] token if backbone prepends one (e.g., DINOv2 / ViT; SigLIP does not)
            m_tokens = last_hidden.shape[1]
            side = int(math.isqrt(m_tokens))
            if side * side != m_tokens and int(math.isqrt(m_tokens - 1)) ** 2 == (m_tokens - 1):
                last_hidden = last_hidden[:, 1:, :]
                penult_hidden = penult_hidden[:, 1:, :]
                side = int(math.isqrt(last_hidden.shape[1]))

            if self.local_stem is not None and self.local_gate is not None:
                local_feats = self.local_stem(pixel_values, (side, side))
                fused_last = last_hidden + torch.tanh(self.local_gate) * local_feats
            else:
                fused_last = last_hidden
            dense_patches = self.norm(self.fuse_final(fused_last) + self.fuse_penult(penult_hidden))
            if self.post_backbone_block is not None:
                dense_patches = self.post_backbone_block(dense_patches, grid_shape=(side, side))
            global_visual = self.pooler(dense_patches)
            return global_visual, dense_patches

        patch_tokens = self.patch_embed(pixel_values)
        hw = (patch_tokens.shape[-2], patch_tokens.shape[-1])
        x = patch_tokens.flatten(2).transpose(1, 2)
        if self.local_stem is not None and self.local_gate is not None:
            local_feats = self.local_stem(pixel_values, hw)
            x = x + torch.tanh(self.local_gate) * local_feats + self.pos_embed
        else:
            x = x + self.pos_embed

        penult = x
        for idx, block in enumerate(self.blocks):
            if idx == len(self.blocks) - 1:
                penult = x
            if self.use_hybrid_blocks:
                x = block(x, grid_shape=hw)
            else:
                x = block(x)

        dense_patches = self.norm(self.fuse_final(x) + self.fuse_penult(penult))
        global_visual = self.pooler(dense_patches)
        return global_visual, dense_patches
