"""Training-only complexity-adaptive log-domain Sinkhorn-Knopp Optimal Transport bridge."""

from __future__ import annotations

from typing import Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class SinkhornOTBridge(nn.Module):
    """Computes complexity-weighted log-domain Optimal Transport between tokens and patches."""

    def __init__(
        self,
        vision_dim: int,
        text_dim: int,
        ot_dim: int = 256,
        sinkhorn_iters: int = 5,
        eps: float = 0.05,
    ) -> None:
        super().__init__()
        self.vision_proj = nn.Linear(vision_dim, ot_dim, bias=False)
        self.text_proj = nn.Linear(text_dim, ot_dim, bias=False)
        self.complexity_gate = nn.Sequential(
            nn.Linear(ot_dim * 2, ot_dim // 2),
            nn.GELU(),
            nn.Linear(ot_dim // 2, 1),
        )
        self.sinkhorn_iters = sinkhorn_iters
        self.eps = eps

    def forward(
        self,
        dense_patches: torch.Tensor,
        token_states: torch.Tensor,
        attention_mask: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Returns (transport_plan: (B, L, M), cost_matrix: (B, L, M), adaptive_weights: (B,))."""
        v = F.normalize(self.vision_proj(dense_patches).float(), p=2, dim=-1)  # (B, M, d_ot)
        h = F.normalize(self.text_proj(token_states).float(), p=2, dim=-1)    # (B, L, d_ot)

        sim = torch.bmm(h, v.transpose(1, 2)).clamp(-1.0, 1.0)
        cost = 1.0 - sim  # (B, L, M) in [0, 2]

        bsz, seq_len, num_patches = cost.shape
        mask = attention_mask.float()
        mu = mask / mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        nu = torch.full((bsz, num_patches), 1.0 / num_patches, device=cost.device, dtype=torch.float32)

        log_mu = torch.log(mu.clamp(min=1e-12))
        log_nu = torch.log(nu)

        M = (-cost / self.eps).masked_fill(attention_mask.unsqueeze(-1) == 0, -1e4)

        f = torch.zeros_like(log_mu)
        g = torch.zeros_like(log_nu)
        for _ in range(self.sinkhorn_iters):
            f = (log_mu - torch.logsumexp(M + g.unsqueeze(1), dim=-1)) * mask
            g = log_nu - torch.logsumexp(M + f.unsqueeze(-1), dim=-2)

        log_plan = (M + f.unsqueeze(-1) + g.unsqueeze(1)).clamp(max=0.0)
        plan = torch.exp(log_plan) * mask.unsqueeze(-1)

        # Complexity-adaptive weight alpha in (0, 1) per image-caption pair
        v_pool = v.mean(dim=1)
        h_pool = (h * mask.unsqueeze(-1)).sum(dim=1) / mask.sum(dim=-1, keepdim=True).clamp(min=1.0)
        adaptive_weights = torch.sigmoid(self.complexity_gate(torch.cat([v_pool, h_pool], dim=-1))).squeeze(-1)
        return plan, cost, adaptive_weights
