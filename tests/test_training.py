"""Training-loop regression tests for gradient accumulation."""

from __future__ import annotations

from types import SimpleNamespace
from typing import Sequence

import pytest
import torch
from torch import nn
from torch.optim.lr_scheduler import LambdaLR

from banglaclip.training.trainer import BanglaCLIPTrainer, TrainConfig


class _ToyModel(nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.scale = nn.Parameter(torch.tensor(0.0))
        self.config = SimpleNamespace(matryoshka_dims=[1])

    def forward(self, pixel_values: torch.Tensor, **_: object) -> dict[str, object]:
        signal = self.scale * pixel_values.mean()
        return {
            "loss_signal": signal,
            "image_embeds": {1: signal.reshape(1, 1)},
            "text_embeds": {1: signal.reshape(1, 1)},
        }

    def encode_text(self, input_ids: torch.Tensor, **_: object) -> dict[str, torch.Tensor]:
        return {"embeddings": self.scale.expand(input_ids.shape[0], 1)}


class _ToyTokenizer:
    def encode_batch(self, texts: Sequence[str], device: torch.device) -> SimpleNamespace:
        ids = torch.zeros((len(texts), 1), dtype=torch.long, device=device)
        return SimpleNamespace(input_ids=ids, attention_mask=ids, char_ids=ids, morph_ids=ids)


class _ToyLoss(nn.Module):
    def forward(
        self,
        outputs: dict[str, object],
        hn_text_embeds: torch.Tensor,
        hn_valid_mask: torch.Tensor,
    ) -> dict[str, torch.Tensor]:
        del hn_text_embeds, hn_valid_mask
        loss = outputs["loss_signal"]
        assert isinstance(loss, torch.Tensor)
        return {"loss_total": loss, "loss_siglip": loss}


def _make_trainer() -> BanglaCLIPTrainer:
    trainer = BanglaCLIPTrainer(
        model=_ToyModel(),  # type: ignore[arg-type]
        tokenizer=_ToyTokenizer(),  # type: ignore[arg-type]
        train_cfg=TrainConfig(
            lr=1.0,
            weight_decay=0.0,
            warmup_steps=0,
            total_steps=10,
            grad_accum_steps=2,
            max_grad_norm=100.0,
            use_amp=False,
        ),
        device=torch.device("cpu"),
    )
    trainer.loss_fn = _ToyLoss()  # type: ignore[assignment]
    trainer.optimizer = torch.optim.SGD(trainer.model.parameters(), lr=1.0)
    trainer.scheduler = LambdaLR(trainer.optimizer, lr_lambda=lambda _: 1.0)
    return trainer


@pytest.mark.parametrize(
    ("values", "expected_scale"),
    [([1.0, 3.0, 5.0], -7.0), ([1.0, float("nan"), 3.0], -2.0)],
)
def test_gradient_accumulation_averages_valid_examples_and_flushes_partial_group(
    values: list[float], expected_scale: float
) -> None:
    trainer = _make_trainer()
    loader = [
        (torch.tensor([[value]]), ("ঢাকায় একটি বাস চলছে",))
        for value in values
    ]

    trainer.train_epoch(loader, epoch=1, compute_ot=False)  # type: ignore[arg-type]

    assert trainer.model.scale.item() == pytest.approx(expected_scale)  # type: ignore[attr-defined]
