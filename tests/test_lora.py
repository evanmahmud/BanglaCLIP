"""Unit tests for LoRA injection, zero-perturbation initialization, gradient flow, and weight merging."""

from __future__ import annotations

import torch
import torch.nn as nn

from banglaclip.models.lora import (
    LoRALinear,
    count_trainable_parameters,
    inject_lora_adapters,
    merge_lora_adapters,
)


class _DummyAttentionBlock(nn.Module):
    def __init__(self, dim: int = 32) -> None:
        super().__init__()
        self.q_proj = nn.Linear(dim, dim)
        self.k_proj = nn.Linear(dim, dim)
        self.v_proj = nn.Linear(dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.q_proj(x) + self.k_proj(x) + self.v_proj(x)


def test_lora_injection_gradients_and_merge() -> None:
    block = _DummyAttentionBlock(dim=32)
    for p in block.parameters():
        p.requires_grad = False

    x = torch.randn(2, 5, 32)
    with torch.no_grad():
        y_before = block(x)

    replaced = inject_lora_adapters(block, target_names=("q_proj", "v_proj"), rank=4, alpha=8.0, dropout=0.0)
    assert replaced == 2
    assert isinstance(block.q_proj, LoRALinear)
    assert isinstance(block.v_proj, LoRALinear)
    assert isinstance(block.k_proj, nn.Linear)

    # Zero-init B guarantees exact identity at step 0
    with torch.no_grad():
        y_after_init = block(x)
    assert torch.allclose(y_before, y_after_init, atol=1e-6)

    trainable, total = count_trainable_parameters(block)
    assert trainable == 2 * (4 * 32 + 32 * 4)
    assert trainable < total

    # Verify gradient flow into LoRA weights only
    loss = block(x).pow(2).sum()
    loss.backward()
    assert block.q_proj.lora_A.grad is not None
    assert block.q_proj.lora_B.grad is not None
    assert block.q_proj.base_layer.weight.grad is None

    # Simulate one update so LoRA delta is non-zero, then merge and verify exact output
    with torch.no_grad():
        block.q_proj.lora_B.add_(0.05)
        y_unmerged = block(x)

    merged = merge_lora_adapters(block)
    assert merged == 2
    assert isinstance(block.q_proj, nn.Linear)
    with torch.no_grad():
        y_merged = block(x)
    assert torch.allclose(y_unmerged, y_merged, atol=1e-5)
