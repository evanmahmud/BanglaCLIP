"""BanglaCLIP-Bench: Standardized 6-track evaluation metrics for Bangla CLIP & VLM backbones."""

from __future__ import annotations

from collections.abc import Hashable, Sequence
from numbers import Integral

import torch


def compute_retrieval_recall(
    image_embeds: torch.Tensor,
    text_embeds: torch.Tensor,
    ks: Sequence[int] = (1, 5, 10),
    image_ids: Sequence[Hashable] | None = None,
    text_ids: Sequence[Hashable] | None = None,
) -> dict[str, float]:
    """Compute bidirectional Recall@K, allowing several captions per image identity."""
    if image_embeds.ndim != 2 or text_embeds.ndim != 2:
        raise ValueError("image_embeds and text_embeds must both be rank-2 tensors.")
    if image_embeds.shape[1] != text_embeds.shape[1]:
        raise ValueError("image_embeds and text_embeds must have the same embedding width.")
    if image_embeds.device != text_embeds.device:
        raise ValueError("image_embeds and text_embeds must be on the same device.")
    if image_embeds.dtype != text_embeds.dtype:
        raise ValueError("image_embeds and text_embeds must have the same dtype.")
    if not image_embeds.is_floating_point() or not text_embeds.is_floating_point():
        raise ValueError("image_embeds and text_embeds must use floating-point dtypes.")
    if image_embeds.shape[0] == 0 or text_embeds.shape[0] == 0:
        raise ValueError("retrieval evaluation requires at least one image and one text.")

    ks = tuple(ks)
    if not ks or any(isinstance(k, bool) or not isinstance(k, Integral) or k <= 0 for k in ks):
        raise ValueError("ks must contain one or more positive integers.")
    ks = tuple(int(k) for k in ks)
    if len(set(ks)) != len(ks):
        raise ValueError("ks must not contain duplicate values.")

    if (image_ids is None) != (text_ids is None):
        raise ValueError("image_ids and text_ids must be supplied together.")
    if image_ids is None:
        if image_embeds.shape[0] != text_embeds.shape[0]:
            raise ValueError("paired retrieval without IDs requires equal image and text counts.")
        image_ids = tuple(range(image_embeds.shape[0]))
        text_ids = tuple(range(text_embeds.shape[0]))
    else:
        image_ids = tuple(image_ids)
        text_ids = tuple(text_ids) if text_ids is not None else ()
    if len(image_ids) != image_embeds.shape[0] or len(text_ids) != text_embeds.shape[0]:
        raise ValueError("image_ids and text_ids must match their embedding counts.")
    try:
        image_id_set = set(image_ids)
        text_id_set = set(text_ids)
    except TypeError as exc:
        raise ValueError("retrieval IDs must be hashable.") from exc
    if not image_id_set or image_id_set != text_id_set:
        raise ValueError("every image identity must have matching text, and vice versa.")

    unique_image_positions: dict[Hashable, int] = {}
    representative_image_indices = []
    for index, image_id in enumerate(image_ids):
        if image_id not in unique_image_positions:
            unique_image_positions[image_id] = len(unique_image_positions)
            representative_image_indices.append(index)
    image_gallery = image_embeds.index_select(
        0,
        torch.tensor(representative_image_indices, device=image_embeds.device),
    )
    text_identity_indices = torch.tensor(
        [unique_image_positions[text_id] for text_id in text_ids],
        device=image_embeds.device,
    )
    unique_identity_indices = torch.arange(len(unique_image_positions), device=image_embeds.device)
    i2t_positive = unique_identity_indices.unsqueeze(1) == text_identity_indices.unsqueeze(0)
    sims = image_gallery @ text_embeds.t()

    results: dict[str, float] = {}
    i2t_ranks = sims.argsort(dim=1, descending=True, stable=True)
    t2i_ranks = sims.t().argsort(dim=1, descending=True, stable=True)
    t2i_positive = i2t_positive.t()

    recalls = []
    for k in ks:
        i2t_k = min(k, text_embeds.shape[0])
        t2i_k = min(k, image_gallery.shape[0])
        i2t_matches = i2t_positive.gather(1, i2t_ranks[:, :i2t_k]).float()
        t2i_matches = t2i_positive.gather(1, t2i_ranks[:, :t2i_k]).float()
        i2t_hit = i2t_matches.any(dim=1).float().mean().item()
        t2i_hit = t2i_matches.any(dim=1).float().mean().item()
        results[f"i2t_R@{k}"] = i2t_hit * 100.0
        results[f"t2i_R@{k}"] = t2i_hit * 100.0

        i2t_precision = i2t_matches.sum(dim=1) / i2t_k
        t2i_precision = t2i_matches.sum(dim=1) / t2i_k
        i2t_recall = i2t_matches.sum(dim=1) / i2t_positive.sum(dim=1).clamp_min(1)
        t2i_recall = t2i_matches.sum(dim=1) / t2i_positive.sum(dim=1).clamp_min(1)
        i2t_f1 = 2 * i2t_precision * i2t_recall / (i2t_precision + i2t_recall).clamp_min(1e-12)
        t2i_f1 = 2 * t2i_precision * t2i_recall / (t2i_precision + t2i_recall).clamp_min(1e-12)
        results[f"i2t_precision@{k}"] = i2t_precision.mean().item() * 100.0
        results[f"t2i_precision@{k}"] = t2i_precision.mean().item() * 100.0
        results[f"i2t_macro_recall@{k}"] = i2t_recall.mean().item() * 100.0
        results[f"t2i_macro_recall@{k}"] = t2i_recall.mean().item() * 100.0
        results[f"i2t_f1@{k}"] = i2t_f1.mean().item() * 100.0
        results[f"t2i_f1@{k}"] = t2i_f1.mean().item() * 100.0
        if k == 1:
            # In paired retrieval, top-1 accuracy is the fraction of queries whose
            # single highest-ranked candidate has the matching image identity.
            results["i2t_accuracy_top1"] = i2t_hit * 100.0
            results["t2i_accuracy_top1"] = t2i_hit * 100.0
        recalls.extend([i2t_hit * 100.0, t2i_hit * 100.0])

    results["mean_recall"] = sum(recalls) / len(recalls)
    return results


def compute_winoground_bn_group_score(
    sim_i0_t0: torch.Tensor,
    sim_i0_t1: torch.Tensor,
    sim_i1_t0: torch.Tensor,
    sim_i1_t1: torch.Tensor,
) -> dict[str, float]:
    """Compute Text Score, Image Score, and Group Score on minimal-pair Bangla compositional sets."""
    text_ok = (sim_i0_t0 > sim_i0_t1) & (sim_i1_t1 > sim_i1_t0)
    image_ok = (sim_i0_t0 > sim_i1_t0) & (sim_i1_t1 > sim_i0_t1)
    group_ok = text_ok & image_ok
    return {
        "text_score": text_ok.float().mean().item() * 100.0,
        "image_score": image_ok.float().mean().item() * 100.0,
        "group_score": group_ok.float().mean().item() * 100.0,
    }
