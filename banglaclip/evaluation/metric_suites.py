"""Metric families used by retrieval, STS, and cross-modal embedding benchmarks."""

from __future__ import annotations

import math
from collections.abc import Hashable, Sequence
from numbers import Real

import torch
import torch.nn.functional as F


def _validate_ranking_inputs(scores: torch.Tensor, relevance: torch.Tensor) -> None:
    if scores.ndim != 2 or relevance.ndim != 2:
        raise ValueError("scores and relevance must both have shape [queries, candidates].")
    if scores.shape != relevance.shape:
        raise ValueError("scores and relevance must have the same shape.")
    if scores.shape[0] == 0 or scores.shape[1] == 0:
        raise ValueError("ranking metrics require at least one query and one candidate.")
    if not scores.is_floating_point() or not relevance.is_floating_point():
        raise ValueError("scores and relevance must be floating-point tensors.")
    if not torch.isfinite(scores).all():
        raise ValueError("scores must contain only finite values.")
    if not torch.isfinite(relevance).all() or (relevance < 0).any():
        raise ValueError("relevance must contain finite, non-negative values.")
    if (relevance.sum(dim=1) <= 0).any():
        raise ValueError("every query must have at least one relevant candidate.")


def compute_retrieval_at_fractions(
    scores: torch.Tensor,
    relevance: torch.Tensor,
    fractions: Sequence[float] = (0.05, 0.10),
) -> dict[str, float]:
    """Compute macro nDCG, recall, and query hit rate at a fraction of each gallery.

    Relevance can be binary or graded. The cutoff is ceil(fraction * gallery size),
    matching percentage-based benchmark notation such as Recall@5% and nDCG@10%.
    Values are returned on a 0-100 scale.
    """
    _validate_ranking_inputs(scores, relevance)
    fractions = tuple(float(value) for value in fractions)
    if not fractions or any(not math.isfinite(value) or value <= 0 or value > 1 for value in fractions):
        raise ValueError("fractions must contain values in the interval (0, 1].")
    if len(set(fractions)) != len(fractions):
        raise ValueError("fractions must not contain duplicates.")

    relevant = relevance.to(device=scores.device, dtype=torch.float32)
    ranked_indices = scores.argsort(dim=1, descending=True, stable=True)
    ranked_relevance = relevant.gather(1, ranked_indices)
    total_relevance = relevant.sum(dim=1).clamp_min(torch.finfo(torch.float32).eps)
    results: dict[str, float] = {}

    for fraction in fractions:
        cutoff = max(1, min(scores.shape[1], math.ceil(scores.shape[1] * fraction)))
        top_relevance = ranked_relevance[:, :cutoff]
        recall = (top_relevance.sum(dim=1) / total_relevance).mean()
        hit_rate = (top_relevance > 0).any(dim=1).float().mean()

        positions = torch.arange(1, cutoff + 1, device=scores.device, dtype=torch.float32)
        discounts = torch.log2(positions + 1.0).reciprocal()
        gains = torch.pow(2.0, top_relevance) - 1.0
        dcg = (gains * discounts.unsqueeze(0)).sum(dim=1)

        ideal_relevance = torch.sort(relevant, dim=1, descending=True, stable=True).values[:, :cutoff]
        ideal_gains = torch.pow(2.0, ideal_relevance) - 1.0
        idcg = (ideal_gains * discounts.unsqueeze(0)).sum(dim=1)
        ndcg = torch.where(idcg > 0, dcg / idcg.clamp_min(1e-12), torch.zeros_like(dcg)).mean()

        suffix = f"@{fraction * 100:g}pct"
        results[f"ndcg{suffix}"] = ndcg.item() * 100.0
        results[f"recall{suffix}"] = recall.item() * 100.0
        results[f"hit_rate{suffix}"] = hit_rate.item() * 100.0
        results[f"cutoff{suffix}"] = float(cutoff)
    return results


def compute_retrieval_at_cutoffs(
    scores: torch.Tensor,
    relevance: torch.Tensor,
    cutoffs: Sequence[int] = (5, 10),
) -> dict[str, float]:
    """Compute macro nDCG, recall, and hit rate at fixed gallery ranks (for example @5/@10)."""
    _validate_ranking_inputs(scores, relevance)
    cutoffs = tuple(cutoffs)
    if not cutoffs or any(isinstance(k, bool) or not isinstance(k, int) or k <= 0 for k in cutoffs):
        raise ValueError("cutoffs must contain positive integers.")
    if len(set(cutoffs)) != len(cutoffs):
        raise ValueError("cutoffs must not contain duplicates.")

    relevant = relevance.to(device=scores.device, dtype=torch.float32)
    ranked_indices = scores.argsort(dim=1, descending=True, stable=True)
    ranked_relevance = relevant.gather(1, ranked_indices)
    total_relevance = relevant.sum(dim=1).clamp_min(torch.finfo(torch.float32).eps)
    results: dict[str, float] = {}
    for requested_k in cutoffs:
        k = min(requested_k, scores.shape[1])
        top_relevance = ranked_relevance[:, :k]
        recall = (top_relevance.sum(dim=1) / total_relevance).mean()
        hit_rate = (top_relevance > 0).any(dim=1).float().mean()
        positions = torch.arange(1, k + 1, device=scores.device, dtype=torch.float32)
        discounts = torch.log2(positions + 1.0).reciprocal()
        dcg = ((torch.pow(2.0, top_relevance) - 1.0) * discounts.unsqueeze(0)).sum(dim=1)
        ideal = torch.sort(relevant, dim=1, descending=True, stable=True).values[:, :k]
        idcg = ((torch.pow(2.0, ideal) - 1.0) * discounts.unsqueeze(0)).sum(dim=1)
        ndcg = torch.where(idcg > 0, dcg / idcg.clamp_min(1e-12), torch.zeros_like(dcg)).mean()
        results[f"ndcg@{requested_k}"] = ndcg.item() * 100.0
        results[f"recall@{requested_k}"] = recall.item() * 100.0
        results[f"hit_rate@{requested_k}"] = hit_rate.item() * 100.0
        results[f"effective_cutoff@{requested_k}"] = float(k)
    return results


def compute_paired_image_text_metric_suites(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    image_ids: Sequence[Hashable],
    text_ids: Sequence[Hashable],
    fractions: Sequence[float] = (0.05, 0.10),
) -> dict[str, object]:
    """Compute percentage-based bidirectional retrieval and paired-cosine metrics."""
    if image_embeds.ndim != 2 or text_embeds.ndim != 2:
        raise ValueError("image_embeds and text_embeds must both be rank-2 tensors.")
    if image_embeds.shape[1] != text_embeds.shape[1]:
        raise ValueError("image and text embeddings must have the same width.")
    if image_embeds.device != text_embeds.device:
        raise ValueError("image and text embeddings must be on the same device.")
    image_ids, text_ids = tuple(image_ids), tuple(text_ids)
    if len(image_ids) != image_embeds.shape[0] or len(text_ids) != text_embeds.shape[0]:
        raise ValueError("identity lists must match their corresponding embedding counts.")
    try:
        if not image_ids or not text_ids or set(image_ids) != set(text_ids):
            raise ValueError("each image identity must have at least one matching text identity.")
    except TypeError as exc:
        raise ValueError("retrieval identities must be hashable.") from exc

    image_row_by_id: dict[Hashable, int] = {}
    for row, identity in enumerate(image_ids):
        image_row_by_id.setdefault(identity, row)
    gallery_rows = list(image_row_by_id.values())
    unique_image_ids = list(image_row_by_id)
    gallery_images = F.normalize(
        image_embeds.index_select(0, torch.tensor(gallery_rows, device=image_embeds.device)).float(), dim=-1
    )
    normalized_texts = F.normalize(text_embeds.float(), dim=-1)
    image_sims = gallery_images @ normalized_texts.t()
    text_sims = image_sims.t()
    image_identity_index = {identity: index for index, identity in enumerate(unique_image_ids)}
    text_identity_index = torch.tensor(
        [image_identity_index[identity] for identity in text_ids], device=image_embeds.device
    )
    image_positive = torch.arange(len(unique_image_ids), device=image_embeds.device).unsqueeze(1) == text_identity_index.unsqueeze(0)
    text_positive = image_positive.t()
    return {
        "image_to_text": compute_retrieval_at_fractions(image_sims, image_positive.float(), fractions),
        "text_to_image": compute_retrieval_at_fractions(text_sims, text_positive.float(), fractions),
        "cross_modal_alignment": compute_cross_modal_alignment(
            gallery_images, normalized_texts, unique_image_ids, text_ids
        ),
    }


def _average_ranks(values: Sequence[float]) -> list[float]:
    """Return one-based average ranks, giving equal values their mean rank."""
    order = sorted(range(len(values)), key=values.__getitem__)
    ranks = [0.0] * len(values)
    start = 0
    while start < len(order):
        end = start + 1
        while end < len(order) and values[order[end]] == values[order[start]]:
            end += 1
        average_rank = ((start + 1) + end) / 2.0
        for position in range(start, end):
            ranks[order[position]] = average_rank
        start = end
    return ranks


def compute_spearman_correlation(
    predicted_scores: Sequence[Real],
    reference_scores: Sequence[Real],
) -> dict[str, float]:
    """Compute Spearman's rank correlation and its percentage form for STS tasks."""
    if len(predicted_scores) != len(reference_scores) or len(predicted_scores) < 2:
        raise ValueError("Spearman correlation requires equally sized score lists with at least two pairs.")
    predicted = [float(value) for value in predicted_scores]
    reference = [float(value) for value in reference_scores]
    if not all(math.isfinite(value) for value in predicted + reference):
        raise ValueError("Spearman scores must be finite numbers.")
    pred_ranks = _average_ranks(predicted)
    ref_ranks = _average_ranks(reference)
    pred_mean = sum(pred_ranks) / len(pred_ranks)
    ref_mean = sum(ref_ranks) / len(ref_ranks)
    covariance = sum((a - pred_mean) * (b - ref_mean) for a, b in zip(pred_ranks, ref_ranks))
    pred_var = sum((a - pred_mean) ** 2 for a in pred_ranks)
    ref_var = sum((b - ref_mean) ** 2 for b in ref_ranks)
    denominator = math.sqrt(pred_var * ref_var)
    if denominator == 0:
        raise ValueError("Spearman correlation is undefined when either score list is constant.")
    rho = covariance / denominator
    return {"spearman_rho": rho, "spearman_percent": rho * 100.0}


def compute_cross_modal_alignment(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    image_ids: Sequence[Hashable],
    text_ids: Sequence[Hashable],
) -> dict[str, float]:
    """Measure average cosine similarity for matching image-text pairs."""
    if image_embeds.ndim != 2 or text_embeds.ndim != 2:
        raise ValueError("image_embeds and text_embeds must both be rank-2 tensors.")
    if image_embeds.shape[1] != text_embeds.shape[1]:
        raise ValueError("image and text embeddings must have the same width.")
    if image_embeds.device != text_embeds.device:
        raise ValueError("image and text embeddings must be on the same device.")
    image_ids, text_ids = tuple(image_ids), tuple(text_ids)
    if len(image_ids) != image_embeds.shape[0] or len(text_ids) != text_embeds.shape[0]:
        raise ValueError("identity lists must match their corresponding embedding counts.")
    if not image_ids or not text_ids or set(image_ids) != set(text_ids):
        raise ValueError("each image identity must have at least one matching text identity.")
    positions: dict[Hashable, int] = {}
    unique_image_rows: list[int] = []
    for index, identity in enumerate(image_ids):
        if identity not in positions:
            positions[identity] = len(positions)
            unique_image_rows.append(index)
    images = F.normalize(image_embeds.index_select(0, torch.tensor(unique_image_rows, device=image_embeds.device)).float(), dim=-1)
    texts = F.normalize(text_embeds.float(), dim=-1)
    matches = torch.tensor([positions[identity] for identity in text_ids], device=image_embeds.device)
    cosine = (images.index_select(0, matches) * texts).sum(dim=-1)
    return {
        "mean_paired_cosine": cosine.mean().item(),
        "median_paired_cosine": cosine.median().item(),
        "std_paired_cosine": cosine.std(unbiased=False).item(),
        "num_matched_pairs": float(cosine.numel()),
    }
