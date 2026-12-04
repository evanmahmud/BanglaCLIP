"""Hierarchical Phrase & Learnable Contextual Semantic Memory for BanglaMorphTextTower."""

from __future__ import annotations

import torch
import torch.nn as nn


class HierarchicalPhraseMemory(nn.Module):
    """Combines multi-scale n-gram phrase convolutions with a learnable contextual memory bank."""

    def __init__(self, embed_dim: int, num_heads: int = 8, num_slots: int = 32) -> None:
        super().__init__()
        self.conv_k3 = nn.Conv1d(embed_dim, embed_dim, kernel_size=3, padding=1, groups=embed_dim)
        self.conv_k5 = nn.Conv1d(embed_dim, embed_dim, kernel_size=5, padding=2, groups=embed_dim)
        self.phrase_proj = nn.Linear(embed_dim * 2, embed_dim)
        self.phrase_norm = nn.LayerNorm(embed_dim)

        self.memory_slots = nn.Parameter(torch.randn(1, num_slots, embed_dim) * 0.02)
        self.mem_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)
        self.mem_gate = nn.Linear(embed_dim, embed_dim)
        self.out_norm = nn.LayerNorm(embed_dim)

    def forward(self, token_states: torch.Tensor, attention_mask: torch.Tensor) -> torch.Tensor:
        """Refine token states (B, L, D) with phrase-level context and learnable memory."""
        mask_f = attention_mask.unsqueeze(-1).float()
        x_masked = token_states * mask_f

        # Multi-scale phrase features (k=3, k=5 depthwise 1D convolutions)
        xt = x_masked.transpose(1, 2)  # (B, D, L)
        p3 = self.conv_k3(xt).transpose(1, 2)
        p5 = self.conv_k5(xt).transpose(1, 2)
        phrase_feats = self.phrase_norm(self.phrase_proj(torch.cat([p3, p5], dim=-1)))

        # Learnable contextual semantic memory cross-attention
        bsz = token_states.shape[0]
        mem = self.memory_slots.expand(bsz, -1, -1)
        mem_out, _ = self.mem_attn(phrase_feats, mem, mem, need_weights=False)

        gate = torch.sigmoid(self.mem_gate(mem_out))
        refined = token_states + gate * (phrase_feats + mem_out)
        return self.out_norm(refined) * mask_f
