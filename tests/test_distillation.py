"""Unit tests for CrossModalDistillationLoss."""

from __future__ import annotations

import torch

from banglaclip.losses.distillation import CrossModalDistillationLoss


def test_distillation_loss_and_gradients() -> None:
    loss_fn = CrossModalDistillationLoss(student_dim=64, teacher_dim=128)
    s_img = torch.randn(4, 64, requires_grad=True)
    s_txt = torch.randn(4, 64, requires_grad=True)
    t_img = torch.randn(4, 128)
    t_txt = torch.randn(4, 128)

    loss = loss_fn(s_img, s_txt, t_img, t_txt)
    assert torch.isfinite(loss)
    loss.backward()
    assert s_img.grad is not None
    assert s_txt.grad is not None
