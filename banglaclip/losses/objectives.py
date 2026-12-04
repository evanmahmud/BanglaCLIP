"""Composite training objectives: FN-Aware Matryoshka SigLIP + Adaptive OT + Uniformity + Morph-HN."""

from __future__ import annotations

from typing import Dict, Optional, Sequence

import torch
import torch.nn as nn
import torch.nn.functional as F


class MatryoshkaSigLIPLoss(nn.Module):
    """False-negative-aware pairwise Sigmoid loss evaluated across Matryoshka dimensions."""

    def __init__(
        self,
        dims: Sequence[int],
        weights: Optional[Sequence[float]] = None,
        fn_threshold: float = 0.92,
        fn_downweight: float = 0.25,
    ) -> None:
        super().__init__()
        self.dims = tuple(dims)
        self.weights = tuple(weights) if weights is not None else tuple(1.0 / len(self.dims) for _ in self.dims)
        self.fn_threshold = fn_threshold
        self.fn_downweight = fn_downweight

    def forward(
        self,
        image_embeds: Dict[int, torch.Tensor],
        text_embeds: Dict[int, torch.Tensor],
        logit_scale: torch.Tensor,
        logit_bias: torch.Tensor,
    ) -> torch.Tensor:
        total = torch.tensor(0.0, device=logit_scale.device, dtype=logit_scale.dtype)
        max_d = max(self.dims)
        with torch.no_grad():
            zt_ref = text_embeds[max_d]
            txt_sim = zt_ref @ zt_ref.t()
            bsz = zt_ref.shape[0]
            eye = torch.eye(bsz, device=zt_ref.device, dtype=torch.bool)
            fn_mask = (txt_sim >= self.fn_threshold) & (~eye)
            pair_weights = torch.where(fn_mask, self.fn_downweight, 1.0)

        for d, w in zip(self.dims, self.weights):
            zi = image_embeds[d]
            zt = text_embeds[d]
            logits = logit_scale * torch.matmul(zi, zt.t()) + logit_bias
            labels = 2.0 * torch.eye(zi.shape[0], device=logits.device, dtype=logits.dtype) - 1.0
            loss_d = (-F.logsigmoid(labels * logits) * pair_weights).mean()
            total = total + w * loss_d
        return total


class TextPairAlignmentLoss(nn.Module):
    """Align paired Romanized-Bangla and Bengali sentence embeddings symmetrically."""

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        if temperature <= 0:
            raise ValueError("temperature must be positive")
        self.temperature = temperature

    def forward(self, romanized: torch.Tensor, bengali: torch.Tensor) -> torch.Tensor:
        if romanized.ndim != 2 or bengali.ndim != 2 or romanized.shape != bengali.shape:
            raise ValueError("paired embeddings must have matching shape (batch, dimension)")
        targets = torch.arange(romanized.shape[0], device=romanized.device)
        logits = F.normalize(romanized.float(), dim=-1) @ F.normalize(bengali.float(), dim=-1).t()
        logits = logits / self.temperature
        return 0.5 * (F.cross_entropy(logits, targets) + F.cross_entropy(logits.t(), targets))


class SinkhornOTLoss(nn.Module):
    """Complexity-weighted expected transport cost under the Sinkhorn-Knopp alignment plan."""

    def forward(
        self,
        ot_plan: torch.Tensor,
        ot_cost: torch.Tensor,
        adaptive_weights: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        per_sample = (ot_plan * ot_cost).sum(dim=(-2, -1))
        if adaptive_weights is not None:
            return (per_sample * adaptive_weights).mean()
        return per_sample.mean()


class HypersphericalUniformityLoss(nn.Module):
    """Prevents embedding space collapse / anisotropy on the unit hypersphere."""

    def __init__(self, t: float = 2.0) -> None:
        super().__init__()
        self.t = t

    def forward(self, embeddings: torch.Tensor) -> torch.Tensor:
        if embeddings.shape[0] < 2:
            return torch.tensor(0.0, device=embeddings.device, dtype=embeddings.dtype)
        sq_pdist = torch.pdist(embeddings, p=2).pow(2)
        return sq_pdist.mul(-self.t).exp().mean().clamp(min=1e-12).log()


class MorphHardNegativeLoss(nn.Module):
    """Margin ranking loss penalizing morphological/spatial hard negatives over true pairs."""

    def __init__(self, margin: float = 0.2) -> None:
        super().__init__()
        self.margin = margin

    def forward(
        self,
        zi: torch.Tensor,
        zt_pos: torch.Tensor,
        zt_neg: torch.Tensor,
        valid_mask: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        sim_pos = (zi * zt_pos).sum(dim=-1)
        sim_neg = (zi * zt_neg).sum(dim=-1)
        losses = F.relu(self.margin - sim_pos + sim_neg)
        if valid_mask is not None:
            denom = valid_mask.float().sum().clamp(min=1.0)
            return (losses * valid_mask.float()).sum() / denom
        return losses.mean()


class BanglaCLIPCompositeLoss(nn.Module):
    """Combined FN-Aware SigLIP-Matryoshka + Adaptive OT + Uniformity + Morph-HN loss."""

    def __init__(
        self,
        dims: Sequence[int],
        lambda_ot: float = 0.1,
        lambda_hn: float = 0.25,
        lambda_unif: float = 0.05,
        hn_margin: float = 0.2,
    ) -> None:
        super().__init__()
        self.siglip = MatryoshkaSigLIPLoss(dims=dims)
        self.ot = SinkhornOTLoss()
        self.unif = HypersphericalUniformityLoss()
        self.hn = MorphHardNegativeLoss(margin=hn_margin)
        self.lambda_ot = lambda_ot
        self.lambda_hn = lambda_hn
        self.lambda_unif = lambda_unif

    def forward(
        self,
        outputs: Dict[str, object],
        hn_text_embeds: Optional[Dict[int, torch.Tensor]] = None,
        hn_valid_mask: Optional[torch.Tensor] = None,
    ) -> Dict[str, torch.Tensor]:
        img_emb = outputs["image_embeds"]  # type: ignore[assignment]
        txt_emb = outputs["text_embeds"]   # type: ignore[assignment]
        scale = outputs["logit_scale"]     # type: ignore[assignment]
        bias = outputs["logit_bias"]       # type: ignore[assignment]

        l_siglip = self.siglip(img_emb, txt_emb, scale, bias)  # type: ignore[arg-type]
        total = l_siglip
        metrics = {"loss_siglip": l_siglip.detach()}

        if "ot_plan" in outputs and "ot_cost" in outputs:
            l_ot = self.ot(
                outputs["ot_plan"],                 # type: ignore[arg-type]
                outputs["ot_cost"],                 # type: ignore[arg-type]
                outputs.get("ot_weights"),          # type: ignore[arg-type]
            )
            total = total + self.lambda_ot * l_ot
            metrics["loss_ot"] = l_ot.detach()

        max_d = max(img_emb.keys())  # type: ignore[attr-defined]
        if self.lambda_unif > 0.0:
            l_unif = 0.5 * (self.unif(img_emb[max_d]) + self.unif(txt_emb[max_d]))  # type: ignore[index]
            total = total + self.lambda_unif * l_unif
            metrics["loss_unif"] = l_unif.detach()

        if hn_text_embeds is not None:
            l_hn = self.hn(
                img_emb[max_d],        # type: ignore[index]
                txt_emb[max_d],        # type: ignore[index]
                hn_text_embeds[max_d],
                valid_mask=hn_valid_mask,
            )
            total = total + self.lambda_hn * l_hn
            metrics["loss_hn"] = l_hn.detach()

        metrics["loss_total"] = total
        return metrics
