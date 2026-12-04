"""Zero-shot classification prompt templates and Accuracy / Macro-F1 evaluation for BanglaCLIP-Bench."""

from __future__ import annotations

from typing import Dict, List, Sequence

import torch

BANGLA_PROMPT_TEMPLATES: List[str] = [
    "এটি {} এর একটি ছবি।",
    "ছবিতে একটি {} দেখা যাচ্ছে।",
    "এখানে একটি {} রয়েছে।",
    "{} সম্পর্কিত একটি দৃশ্য।",
    "একটি স্পষ্ট {} এর আলোকচিত্র।",
]


def compute_classification_metrics(
    preds: torch.Tensor,
    targets: torch.Tensor,
    num_classes: int,
) -> Dict[str, float]:
    """Compute Top-1 Accuracy and Macro-F1 across C classes."""
    acc = (preds == targets).float().mean().item() * 100.0
    f1s: List[float] = []
    for c in range(num_classes):
        tp = ((preds == c) & (targets == c)).sum().item()
        fp = ((preds == c) & (targets != c)).sum().item()
        fn = ((preds != c) & (targets == c)).sum().item()
        denom = 2 * tp + fp + fn
        f1s.append((2.0 * tp / denom) if denom > 0 else 0.0)
    return {
        "top1_accuracy": acc,
        "macro_f1": (sum(f1s) / max(1, len(f1s))) * 100.0,
    }
