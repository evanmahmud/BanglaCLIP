"""Offline unit tests for pretrained Hugging Face backbone initialization & selective freezing."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
import torch.nn as nn

from banglaclip.models.banglaclip import BanglaCLIPConfig, BanglaCLIP
from banglaclip.tokenization.bangla_morph import BanglaMorphTokenizer


@dataclass
class _MockConfig:
    hidden_size: int = 48


@dataclass
class _MockOutput:
    last_hidden_state: torch.Tensor
    hidden_states: Tuple[torch.Tensor, ...]


class _MockEncoder(nn.Module):
    def __init__(self, dim: int, num_layers: int = 4) -> None:
        super().__init__()
        self.layers = nn.ModuleList([nn.Linear(dim, dim) for _ in range(num_layers)])


class MockHFVisionBackbone(nn.Module):
    """Simulates a Hugging Face ViT/SigLIP vision model returning hidden_states."""

    def __init__(self, dim: int = 48, patch_size: int = 16) -> None:
        super().__init__()
        self.config = _MockConfig(hidden_size=dim)
        self.patch = nn.Conv2d(3, dim, kernel_size=patch_size, stride=patch_size)
        self.encoder = _MockEncoder(dim, num_layers=4)

    def forward(self, pixel_values: torch.Tensor, output_hidden_states: bool = True) -> _MockOutput:
        x = self.patch(pixel_values).flatten(2).transpose(1, 2)  # (B, M, D)
        states = []
        for layer in self.encoder.layers:
            x = layer(x)
            states.append(x)
        return _MockOutput(last_hidden_state=x, hidden_states=tuple(states))


class MockHFTextBackbone(nn.Module):
    """Simulates csebuetnlp/banglabert accepting inputs_embeds and attention_mask."""

    def __init__(self, vocab_size: int = 1024, dim: int = 48) -> None:
        super().__init__()
        self.config = _MockConfig(hidden_size=dim)
        self.word_embeddings = nn.Embedding(vocab_size, dim, padding_idx=0)
        self.encoder = _MockEncoder(dim, num_layers=4)

    def get_input_embeddings(self) -> nn.Module:
        return self.word_embeddings

    def forward(self, inputs_embeds: torch.Tensor, attention_mask: torch.Tensor | None = None) -> _MockOutput:
        x = inputs_embeds
        states = []
        for layer in self.encoder.layers:
            x = layer(x)
            states.append(x)
        return _MockOutput(last_hidden_state=x, hidden_states=tuple(states))


def test_pretrained_backbone_injection_and_top_k_unfreezing() -> None:
    cfg = BanglaCLIPConfig(
        model_name="banglaclip-pretrained-mock",
        image_size=64,
        patch_size=16,
        vision_dim=64,
        vision_layers=2,
        vision_heads=4,
        text_vocab_size=1024,
        text_dim=64,
        text_layers=2,
        text_heads=4,
        max_text_len=16,
        matryoshka_dims=[16, 32, 64],
        ot_dim=32,
        freeze_vision_backbone=True,
        freeze_text_backbone=True,
        unfreeze_top_k_vision_layers=1,
        unfreeze_top_k_text_layers=1,
    )

    mock_vis = MockHFVisionBackbone(dim=48, patch_size=16)
    mock_txt = MockHFTextBackbone(vocab_size=1024, dim=48)
    model = BanglaCLIP(cfg, pretrained_vision_module=mock_vis, pretrained_text_module=mock_txt)

    # Bottom layers (0, 1, 2) must be frozen; top layer (3) must be trainable
    assert not any(p.requires_grad for p in mock_vis.encoder.layers[0].parameters())
    assert all(p.requires_grad for p in mock_vis.encoder.layers[-1].parameters())
    assert not any(p.requires_grad for p in mock_txt.encoder.layers[0].parameters())
    assert all(p.requires_grad for p in mock_txt.encoder.layers[-1].parameters())

    # ConvNeXt stem, Morpho-Adapter, Sinkhorn OT, and Matryoshka heads must remain trainable
    assert model.vision_tower.local_gate.requires_grad
    assert model.text_tower.gate_morph.weight.requires_grad

    tokenizer = BanglaMorphTokenizer(vocab_size=cfg.text_vocab_size, max_len=cfg.max_text_len)
    batch = tokenizer.encode_batch(["একটি লাল রিকশা রাস্তার উপরে চলছে", "সবুজ মাঠে ছেলেরা খেলছে"])
    images = torch.randn(2, 3, 64, 64)

    out = model(
        pixel_values=images,
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        char_ids=batch.char_ids,
        morph_ids=batch.morph_ids,
        compute_ot=True,
    )
    assert out["image_embeds"][64].shape == (2, 64)
    assert out["text_embeds"][64].shape == (2, 64)
    assert out["ot_plan"].shape == (2, 16, 16)
