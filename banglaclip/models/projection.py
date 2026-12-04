"""Matryoshka SwiGLU Non-Linear Semantic Adapter."""

from __future__ import annotations

from typing import Dict, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MatryoshkaSwiGLUAdapter(nn.Module):
    """Maps modality representations into nested Matryoshka semantic dimensions."""

    def __init__(self, in_dim: int, max_out_dim: int, matryoshka_dims: Sequence[int]) -> None:
        super().__init__()
        self.matryoshka_dims = tuple(sorted(matryoshka_dims))
        if self.matryoshka_dims[-1] != max_out_dim:
            raise ValueError(
                f"Largest Matryoshka dim ({self.matryoshka_dims[-1]}) must equal max_out_dim ({max_out_dim})."
            )

        hidden_dim = max_out_dim * 2
        self.proj = nn.Linear(in_dim, max_out_dim, bias=False)
        self.w_gate = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w_up = nn.Linear(in_dim, hidden_dim, bias=False)
        self.w_down = nn.Linear(hidden_dim, max_out_dim, bias=False)
        self.norm = nn.LayerNorm(max_out_dim)

    def forward(self, x: torch.Tensor) -> Dict[int, torch.Tensor]:
        h = self.proj(x) + self.w_down(F.silu(self.w_gate(x)) * self.w_up(x))
        h = self.norm(h)
        return {d: F.normalize(h[:, :d], p=2, dim=-1) for d in self.matryoshka_dims}
