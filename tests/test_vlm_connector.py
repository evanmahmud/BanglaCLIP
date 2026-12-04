"""Tests for BanglaVLMBridge connectors (SwiGLU projector and Perceiver resampler)."""

from __future__ import annotations

import torch

from banglaclip.models.image_encoder import BanglaVisionTower
from banglaclip.models.vlm_connector import BanglaVLMBridge


def test_vlm_bridge_resampler_and_freezing() -> None:
    vision = BanglaVisionTower(image_size=64, patch_size=16, embed_dim=64, num_layers=2, num_heads=4)
    bridge = BanglaVLMBridge(
        vision_tower=vision,
        vision_dim=64,
        llm_dim=128,
        connector_type="resampler",
        num_queries=16,
        freeze_vision=True,
    )
    assert all(not p.requires_grad for p in bridge.vision_tower.parameters())
    assert all(p.requires_grad for p in bridge.connector.parameters())

    images = torch.randn(2, 3, 64, 64)
    visual_tokens = bridge(images)
    assert visual_tokens.shape == (2, 16, 128)


def test_vlm_bridge_swiglu_dense() -> None:
    vision = BanglaVisionTower(image_size=64, patch_size=16, embed_dim=64, num_layers=2, num_heads=4)
    bridge = BanglaVLMBridge(
        vision_tower=vision,
        vision_dim=64,
        llm_dim=128,
        connector_type="swiglu",
        freeze_vision=False,
    )
    images = torch.randn(2, 3, 64, 64)
    visual_tokens = bridge(images)
    assert visual_tokens.shape == (2, 16, 128)  # 4x4 = 16 patches
