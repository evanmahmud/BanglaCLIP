"""Stage 2-4 Bangla VLM Connector: SwiGLU Projector and Perceiver Resampler."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

from banglaclip.models.image_encoder import BanglaVisionTower


class SwiGLUVLMProjector(nn.Module):
    """Projects dense BanglaCLIP visual patches into an LLM/decoder hidden dimension."""

    def __init__(self, vision_dim: int, llm_dim: int) -> None:
        super().__init__()
        hidden = llm_dim * 2
        self.norm = nn.LayerNorm(vision_dim)
        self.w_gate = nn.Linear(vision_dim, hidden, bias=False)
        self.w_up = nn.Linear(vision_dim, hidden, bias=False)
        self.w_down = nn.Linear(hidden, llm_dim, bias=False)

    def forward(self, dense_patches: torch.Tensor) -> torch.Tensor:
        x = self.norm(dense_patches)
        return self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))


class PerceiverVisualResampler(nn.Module):
    """Compresses M visual patches into Q fixed learnable visual prefix tokens for VLM decoders."""

    def __init__(self, vision_dim: int, llm_dim: int, num_queries: int = 64, num_heads: int = 8) -> None:
        super().__init__()
        self.queries = nn.Parameter(torch.randn(1, num_queries, llm_dim) * 0.02)
        self.kv_proj = nn.Linear(vision_dim, llm_dim, bias=False)
        self.cross_attn = nn.MultiheadAttention(embed_dim=llm_dim, num_heads=num_heads, batch_first=True)
        self.norm1 = nn.LayerNorm(llm_dim)
        self.mlp = nn.Sequential(
            nn.Linear(llm_dim, llm_dim * 4),
            nn.GELU(),
            nn.Linear(llm_dim * 4, llm_dim),
        )
        self.norm2 = nn.LayerNorm(llm_dim)

    def forward(self, dense_patches: torch.Tensor) -> torch.Tensor:
        bsz = dense_patches.shape[0]
        kv = self.kv_proj(dense_patches)
        q = self.queries.expand(bsz, -1, -1)
        attn_out, _ = self.cross_attn(q, kv, kv, need_weights=False)
        x = self.norm1(q + attn_out)
        return self.norm2(x + self.mlp(x))


class BanglaVLMBridge(nn.Module):
    """Wraps BanglaVisionTower with a VLM connector while optionally freezing the vision backbone."""

    def __init__(
        self,
        vision_tower: BanglaVisionTower,
        vision_dim: int,
        llm_dim: int,
        connector_type: str = "resampler",
        num_queries: int = 64,
        freeze_vision: bool = True,
    ) -> None:
        super().__init__()
        self.vision_tower = vision_tower
        if freeze_vision:
            for p in self.vision_tower.parameters():
                p.requires_grad = False

        if connector_type == "swiglu":
            self.connector: nn.Module = SwiGLUVLMProjector(vision_dim, llm_dim)
        elif connector_type == "resampler":
            self.connector = PerceiverVisualResampler(vision_dim, llm_dim, num_queries=num_queries)
        else:
            raise ValueError(f"Unsupported connector_type: {connector_type}")

    def forward(self, pixel_values: torch.Tensor) -> torch.Tensor:
        _, dense_patches = self.vision_tower(pixel_values)
        return self.connector(dense_patches)
