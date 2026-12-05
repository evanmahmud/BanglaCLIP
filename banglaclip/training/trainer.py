"""Reproducible training engine with differential LR, warmup, MPS/CUDA support, and checkpointing."""

from __future__ import annotations

import contextlib
import math
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, Optional, Sequence

import torch
from torch.optim import AdamW
from torch.optim.lr_scheduler import LambdaLR
from torch.utils.data import DataLoader

from banglaclip.losses.objectives import (
    BanglaCLIPCompositeLoss,
    SymmetricMultiPositiveCLIPLoss,
    TextPairAlignmentLoss,
)
from banglaclip.models.banglaclip import BanglaCLIP
from banglaclip.tokenization.bangla_morph import BanglaMorphTokenizer, generate_morph_hard_negative
from banglaclip.utilities.device import get_amp_config, get_best_device


@dataclass
class TrainConfig:
    epochs: int = 10
    lr: float = 2e-4
    backbone_lr_scale: float = 0.05
    weight_decay: float = 0.05
    warmup_steps: int = 20
    total_steps: int = 1000
    grad_accum_steps: int = 1
    max_grad_norm: float = 1.0
    use_amp: bool = True
    lambda_ot: float = 0.1
    lambda_hn: float = 0.25
    lambda_text_pair: float = 0.1
    text_pair_temperature: float = 0.07
    checkpoint_dir: str = "checkpoints"


def cosine_lr_lambda(step: int, total_steps: int, warmup_steps: int) -> float:
    if step < warmup_steps:
        return float(step + 1) / float(max(1, warmup_steps))
    progress = float(step - warmup_steps) / float(max(1, total_steps - warmup_steps))
    return max(0.05, 0.5 * (1.0 + math.cos(math.pi * min(1.0, progress))))


class BanglaCLIPTrainer:
    """Managed training loop for BanglaCLIP supporting MPS (Mac) and CUDA (RTX 4070)."""

    def __init__(
        self,
        model: BanglaCLIP,
        tokenizer: BanglaMorphTokenizer,
        train_cfg: TrainConfig,
        device: Optional[torch.device] = None,
    ) -> None:
        self.device = device or get_best_device()
        self.model = model.to(self.device)
        self.tokenizer = tokenizer
        self.cfg = train_cfg
        self.loss_fn = BanglaCLIPCompositeLoss(
            dims=model.config.matryoshka_dims,
            lambda_ot=train_cfg.lambda_ot,
            lambda_hn=train_cfg.lambda_hn,
        ).to(self.device)
        self.foundation_clip_objective = model.config.pretrained_clip_name_or_path is not None
        self.clip_loss_fn = SymmetricMultiPositiveCLIPLoss(model.config.matryoshka_dims).to(self.device)
        self.text_pair_loss_fn = TextPairAlignmentLoss(train_cfg.text_pair_temperature).to(self.device)

        # Differential learning rate: lower LR for pretrained HF backbones, full LR for new adapters
        backbone_params, head_params = [], []
        for name, param in self.model.named_parameters():
            if not param.requires_grad:
                continue
            if "hf_backbone" in name:
                backbone_params.append(param)
            else:
                head_params.append(param)

        param_groups = [{"params": head_params, "lr": train_cfg.lr}]
        if backbone_params:
            param_groups.append(
                {"params": backbone_params, "lr": train_cfg.lr * train_cfg.backbone_lr_scale}
            )

        self.optimizer = AdamW(param_groups, weight_decay=train_cfg.weight_decay, eps=1e-6)
        self.scheduler = LambdaLR(
            self.optimizer,
            lr_lambda=lambda s: cosine_lr_lambda(s, train_cfg.total_steps, train_cfg.warmup_steps),
        )

    def train_epoch(
        self,
        loader: DataLoader,
        epoch: int,
        compute_ot: bool = True,
        text_pair_loader: Optional[DataLoader] = None,
    ) -> Dict[str, float]:
        if self.cfg.grad_accum_steps < 1:
            raise ValueError("grad_accum_steps must be at least 1.")
        self.model.train()
        running: Dict[str, float] = {}
        valid_steps = 0
        valid_examples = 0
        text_pair_examples_seen = 0
        optimizer_steps = 0
        accumulated_microbatches = 0
        accumulated_examples = 0
        use_amp, amp_dtype = get_amp_config(self.device, self.cfg.use_amp)
        non_blocking = self.device.type == "cuda"

        amp_ctx = (
            torch.autocast(device_type=self.device.type, dtype=amp_dtype)
            if use_amp
            else contextlib.nullcontext()
        )
        self.optimizer.zero_grad(set_to_none=True)
        if text_pair_loader is not None and len(text_pair_loader) == 0:
            raise ValueError("text_pair_loader must contain at least one batch")
        text_pair_iter = iter(text_pair_loader) if text_pair_loader is not None else None
        for step_idx, batch_data in enumerate(loader, start=1):
            images, captions = batch_data[:2]
            pair_ids: Optional[Sequence[str]] = batch_data[2] if len(batch_data) > 2 else None
            images = images.to(self.device, non_blocking=non_blocking)
            batch = self.tokenizer.encode_batch(list(captions), device=self.device)

            hn_batch = None
            hn_mask = None
            if not self.foundation_clip_objective:
                hn_pairs = [generate_morph_hard_negative(c) for c in captions]
                hn_batch = self.tokenizer.encode_batch([p[0] for p in hn_pairs], device=self.device)
                hn_mask = torch.tensor([p[1] for p in hn_pairs], device=self.device)
            text_pair_batch = None
            current_pair_count = 0
            if text_pair_iter is not None and text_pair_loader is not None:
                try:
                    text_pair_batch = next(text_pair_iter)
                except StopIteration:
                    text_pair_iter = iter(text_pair_loader)
                    text_pair_batch = next(text_pair_iter)
                current_pair_count = len(text_pair_batch[0])

            with amp_ctx:
                out = self.model(
                    pixel_values=images,
                    input_ids=batch.input_ids,
                    attention_mask=batch.attention_mask,
                    char_ids=batch.char_ids,
                    morph_ids=batch.morph_ids,
                    compute_ot=compute_ot,
                )
                if self.foundation_clip_objective:
                    loss_clip = self.clip_loss_fn(
                        out["image_embeds"],  # type: ignore[arg-type]
                        out["text_embeds"],  # type: ignore[arg-type]
                        out["logit_scale"],  # type: ignore[arg-type]
                        pair_ids=pair_ids,
                    )
                    losses = {"loss_clip": loss_clip.detach(), "loss_total": loss_clip}
                else:
                    assert hn_batch is not None and hn_mask is not None
                    hn_out = self.model.encode_text(
                        input_ids=hn_batch.input_ids,
                        attention_mask=hn_batch.attention_mask,
                        char_ids=hn_batch.char_ids,
                        morph_ids=hn_batch.morph_ids,
                    )
                    losses = self.loss_fn(
                        out,
                        hn_text_embeds=hn_out["embeddings"],
                        hn_valid_mask=hn_mask,
                        pair_ids=pair_ids,
                    )
                loss = losses["loss_total"]
                if text_pair_batch is not None and self.cfg.lambda_text_pair > 0.0:
                    romanized_texts, bengali_texts = text_pair_batch
                    romanized_batch = self.tokenizer.encode_batch(list(romanized_texts), device=self.device)
                    bengali_batch = self.tokenizer.encode_batch(list(bengali_texts), device=self.device)
                    romanized_out = self.model.encode_text(
                        romanized_batch.input_ids,
                        romanized_batch.attention_mask,
                        romanized_batch.char_ids,
                        romanized_batch.morph_ids,
                    )
                    bengali_out = self.model.encode_text(
                        bengali_batch.input_ids,
                        bengali_batch.attention_mask,
                        bengali_batch.char_ids,
                        bengali_batch.morph_ids,
                    )
                    max_dim = max(self.model.config.matryoshka_dims)
                    pair_loss = self.text_pair_loss_fn(
                        romanized_out["embeddings"][max_dim],  # type: ignore[index]
                        bengali_out["embeddings"][max_dim],  # type: ignore[index]
                    )
                    loss = loss + self.cfg.lambda_text_pair * pair_loss
                    losses["loss_text_pair"] = pair_loss.detach()
                    losses["loss_total"] = loss

            if not torch.isfinite(loss):
                max_d = max(self.model.config.matryoshka_dims)
                zi_ok = bool(torch.isfinite(out["image_embeds"][max_d]).all().item())  # type: ignore[index]
                zt_ok = bool(torch.isfinite(out["text_embeds"][max_d]).all().item())   # type: ignore[index]
                print(
                    f"[NaN Guard] epoch={epoch} step={step_idx} zi_ok={zi_ok} zt_ok={zt_ok} "
                    f"contrastive={losses.get('loss_siglip', losses.get('loss_clip', torch.tensor(0.0))).item()} "
                    f"ot={losses.get('loss_ot', torch.tensor(0.0)).item()} "
                    f"hn={losses.get('loss_hn', torch.tensor(0.0)).item()}"
                )
                continue

            batch_size = int(images.shape[0])
            (loss * batch_size).backward()
            accumulated_microbatches += 1
            accumulated_examples += batch_size
            if accumulated_microbatches == self.cfg.grad_accum_steps:
                self._optimizer_step(accumulated_examples)
                optimizer_steps += 1
                accumulated_microbatches = 0
                accumulated_examples = 0

            valid_steps += 1
            valid_examples += batch_size
            text_pair_examples_seen += current_pair_count if "loss_text_pair" in losses else 0
            for k, v in losses.items():
                running[k] = running.get(k, 0.0) + float(v.item()) * batch_size

        if accumulated_microbatches:
            self._optimizer_step(accumulated_examples)
            optimizer_steps += 1

        if valid_steps == 0:
            return {"loss_total": float("nan")}
        metrics = {k: v / valid_examples for k, v in running.items()}
        metrics.update(
            {
                "image_examples_seen": float(valid_examples),
                "text_pair_examples_seen": float(text_pair_examples_seen),
                "training_microbatches": float(valid_steps),
                "optimizer_steps": float(optimizer_steps),
            }
        )
        return metrics

    def _optimizer_step(self, normalization_examples: int) -> None:
        """Average accumulated gradients over valid examples before clipping and stepping."""
        for parameter in self.model.parameters():
            if parameter.grad is not None:
                parameter.grad.div_(normalization_examples)
        torch.nn.utils.clip_grad_norm_(self.model.parameters(), self.cfg.max_grad_norm)
        self.optimizer.step()
        self.scheduler.step()
        self.optimizer.zero_grad(set_to_none=True)

    def save(self, name: str, epoch: int, trainable_only: bool = True) -> Path:
        ckpt_path = Path(self.cfg.checkpoint_dir) / f"{name}_epoch{epoch}.pt"
        ckpt_path.parent.mkdir(parents=True, exist_ok=True)
        # A frozen foundation CLIP is reproducibly identified by config. Save only the
        # trainable BanglaCLIP adapters so per-epoch checkpoints stay small.
        foundation_backbone = getattr(self.model.config, "pretrained_clip_name_or_path", None)
        compact_foundation_checkpoint = bool(foundation_backbone)
        save_trainable_only = trainable_only or compact_foundation_checkpoint
        if save_trainable_only:
            trainable_names = {n for n, p in self.model.named_parameters() if p.requires_grad}
            all_param_names = {n for n, _ in self.model.named_parameters()}
            state_dict = {
                k: v.detach().cpu()
                for k, v in self.model.state_dict().items()
                if k in trainable_names or k not in all_param_names
            }
        else:
            state_dict = {k: v.detach().cpu() for k, v in self.model.state_dict().items()}

        torch.save(
            {
                "epoch": epoch,
                "trainable_only": save_trainable_only,
                "foundation_backbone": foundation_backbone,
                "model_state_dict": state_dict,
                "config": self.model.config.__dict__,
            },
            ckpt_path,
        )
        return ckpt_path
