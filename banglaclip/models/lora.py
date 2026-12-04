"""Lightweight pure-PyTorch LoRA adapters for memory-efficient vision & text backbone tuning."""

from __future__ import annotations

import math
from typing import Iterable, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class LoRALinear(nn.Module):
    """Wraps a frozen nn.Linear with trainable low-rank adaptation matrices (A, B)."""

    def __init__(
        self,
        base_layer: nn.Linear,
        rank: int = 8,
        alpha: float = 16.0,
        dropout: float = 0.05,
    ) -> None:
        super().__init__()
        self.base_layer = base_layer
        for p in self.base_layer.parameters():
            p.requires_grad = False

        self.rank = rank
        self.scaling = alpha / float(max(1, rank))
        self.dropout = nn.Dropout(dropout) if dropout > 0.0 else nn.Identity()

        device = base_layer.weight.device
        dtype = base_layer.weight.dtype
        self.lora_A = nn.Parameter(
            torch.empty((rank, base_layer.in_features), device=device, dtype=dtype)
        )
        self.lora_B = nn.Parameter(
            torch.zeros((base_layer.out_features, rank), device=device, dtype=dtype)
        )
        nn.init.kaiming_uniform_(self.lora_A, a=math.sqrt(5))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        base_out = self.base_layer(x)
        lora_out = F.linear(F.linear(self.dropout(x), self.lora_A), self.lora_B) * self.scaling
        return base_out + lora_out

    def merge_to_linear(self) -> nn.Linear:
        """Merge LoRA delta into the base nn.Linear for zero-overhead inference."""
        with torch.no_grad():
            delta = (self.lora_B @ self.lora_A) * self.scaling
            self.base_layer.weight.add_(delta.to(self.base_layer.weight.dtype))
        return self.base_layer


def inject_lora_adapters(
    module: nn.Module,
    target_names: Iterable[str] = ("q_proj", "v_proj", "query", "value"),
    rank: int = 8,
    alpha: float = 16.0,
    dropout: float = 0.05,
) -> int:
    """Replace matching nn.Linear submodules in-place with LoRALinear; returns count replaced."""
    targets = tuple(target_names)
    replaced = 0

    for full_name, child in list(module.named_modules()):
        if not isinstance(child, nn.Linear):
            continue
        leaf_name = full_name.split(".")[-1]
        if leaf_name not in targets:
            continue

        parent_path = full_name.split(".")[:-1]
        parent = module
        for part in parent_path:
            parent = getattr(parent, part)

        setattr(parent, leaf_name, LoRALinear(child, rank=rank, alpha=alpha, dropout=dropout))
        replaced += 1

    return replaced


def merge_lora_adapters(module: nn.Module) -> int:
    """Merge all LoRALinear modules back into standard nn.Linear layers; returns count merged."""
    merged = 0
    for full_name, child in list(module.named_modules()):
        if not isinstance(child, LoRALinear):
            continue
        parts = full_name.split(".")
        parent = module
        for part in parts[:-1]:
            parent = getattr(parent, part)
        setattr(parent, parts[-1], child.merge_to_linear())
        merged += 1
    return merged


def count_trainable_parameters(module: nn.Module) -> Tuple[int, int]:
    """Return (trainable_params, total_params)."""
    trainable = sum(p.numel() for p in module.parameters() if p.requires_grad)
    total = sum(p.numel() for p in module.parameters())
    return trainable, total
