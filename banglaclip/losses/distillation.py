"""Teacher-student cross-modal representation and relational similarity distillation losses."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class CrossModalDistillationLoss(nn.Module):
    """Distills embedding geometry and batch similarity distributions from a frozen teacher.

    The teacher is used strictly during training; inference remains 100% standalone.
    """

    def __init__(self, student_dim: int, teacher_dim: int, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature
        self.proj = (
            nn.Linear(student_dim, teacher_dim, bias=False)
            if student_dim != teacher_dim
            else nn.Identity()
        )

    def forward(
        self,
        student_img: torch.Tensor,
        student_txt: torch.Tensor,
        teacher_img: torch.Tensor,
        teacher_txt: torch.Tensor,
    ) -> torch.Tensor:
        s_img = F.normalize(self.proj(student_img), p=2, dim=-1)
        s_txt = F.normalize(self.proj(student_txt), p=2, dim=-1)
        t_img = F.normalize(teacher_img.detach(), p=2, dim=-1)
        t_txt = F.normalize(teacher_txt.detach(), p=2, dim=-1)

        # 1. Direct feature alignment (cosine distance)
        feat_loss = (1.0 - (s_img * t_img).sum(dim=-1)).mean() + (1.0 - (s_txt * t_txt).sum(dim=-1)).mean()

        # 2. Relational similarity matrix KL divergence
        s_logits = (s_img @ s_txt.t()) / self.temperature
        t_logits = (t_img @ t_txt.t()) / self.temperature

        kl_i2t = F.kl_div(
            F.log_softmax(s_logits, dim=-1),
            F.softmax(t_logits, dim=-1),
            reduction="batchmean",
        )
        kl_t2i = F.kl_div(
            F.log_softmax(s_logits.t(), dim=-1),
            F.softmax(t_logits.t(), dim=-1),
            reduction="batchmean",
        )
        return 0.5 * feat_loss + 0.5 * (kl_i2t + kl_t2i)
