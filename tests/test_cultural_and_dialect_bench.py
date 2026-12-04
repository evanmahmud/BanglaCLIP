"""Unit tests for Bangla cultural taxonomy, dialect consistency, and bootstrap confidence intervals."""

from __future__ import annotations

import torch

from banglaclip.evaluation.cultural_and_dialect_bench import (
    BANGLA_CULTURAL_TAXONOMY,
    bootstrap_confidence_interval,
    evaluate_dialect_consistency,
)


def test_cultural_taxonomy_and_bootstrap_ci() -> None:
    assert len(BANGLA_CULTURAL_TAXONOMY) == 9
    assert "রিকশা" in BANGLA_CULTURAL_TAXONOMY["transportation"]

    scores = torch.tensor([1.0, 0.8, 0.9, 0.7, 0.85, 0.95])
    mean, lo, hi = bootstrap_confidence_interval(scores, num_resamples=200, seed=42)
    assert lo <= mean <= hi


def test_dialect_consistency_evaluation() -> None:
    def dummy_encode(texts):
        vec = torch.ones(len(texts), 16)
        return torch.nn.functional.normalize(vec, p=2, dim=-1)

    metrics = evaluate_dialect_consistency(dummy_encode)
    assert "sim_vs_formal_colloquial_bn" in metrics
    assert abs(metrics["sim_vs_formal_regional_dialect"] - 1.0) < 1e-4
