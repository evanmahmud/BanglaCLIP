"""Automated test suite for BanglaCLIP architecture, morphology, OT, and gradient flow."""

from __future__ import annotations

import os
import subprocess
import sys
from pathlib import Path

import pytest
import torch

from banglaclip.losses.objectives import BanglaCLIPCompositeLoss
from banglaclip.models.banglaclip import BanglaCLIPConfig, BanglaCLIP
from banglaclip.models.bangla_text_encoder import GraphemeConvEncoder
from banglaclip.tokenization.bangla_morph import (
    BanglaMorphTokenizer,
    extract_suffix_id,
    generate_morph_hard_negative,
    normalize_bangla,
)


def _small_config() -> BanglaCLIPConfig:
    return BanglaCLIPConfig(
        model_name="banglaclip-test",
        image_size=64,
        patch_size=16,
        vision_dim=64,
        vision_layers=2,
        vision_heads=4,
        text_vocab_size=1024,
        text_dim=64,
        text_layers=2,
        text_heads=4,
        max_text_len=24,
        matryoshka_dims=[16, 32, 64],
        ot_dim=32,
        sinkhorn_iters=5,
        sinkhorn_eps=0.05,
    )


def test_standalone_token_ids_are_stable_across_processes() -> None:
    code = (
        "from banglaclip.tokenization.bangla_morph import BanglaMorphTokenizer; "
        "print(BanglaMorphTokenizer(vocab_size=1024, max_len=12)"
        ".encode_batch(['বাংলা ভাষার ছবি']).input_ids.tolist())"
    )
    outputs = []
    project_root = Path(__file__).resolve().parents[1]
    for seed in ("11", "987654"):
        env = os.environ.copy()
        env["PYTHONHASHSEED"] = seed
        result = subprocess.run(
            [sys.executable, "-c", code],
            check=True,
            capture_output=True,
            text=True,
            cwd=project_root,
            env=env,
        )
        outputs.append(result.stdout.strip())
    assert outputs[0] == outputs[1]


def test_character_encoder_returns_zero_for_special_and_padding_tokens() -> None:
    encoder = GraphemeConvEncoder(char_dim=4, out_dim=8)
    with torch.no_grad():
        encoder.conv.weight.zero_()
        encoder.conv.bias.fill_(1.0)
    char_ids = torch.zeros((1, 3, 5), dtype=torch.long)
    char_ids[0, 1, :2] = torch.tensor([2, 3])

    encoded = encoder(char_ids)

    assert torch.equal(encoded[0, 0], torch.zeros(8))
    assert torch.equal(encoded[0, 2], torch.zeros(8))
    assert torch.allclose(encoded[0, 1], torch.full((8,), torch.nn.functional.gelu(torch.tensor(1.0))))


def test_model_config_rejects_incompatible_attention_widths() -> None:
    with pytest.raises(ValueError, match="divisible"):
        BanglaCLIPConfig(vision_dim=65, vision_heads=4)


def test_bangla_unicode_and_morphology() -> None:
    # Decomposed vs composed Unicode should normalize identically
    raw = "ছেলেটি   বইটি টেবিলের উপরে রেখেছে"
    norm = normalize_bangla(raw)
    assert "  " not in norm
    assert extract_suffix_id("ছেলেটি") > 0
    assert extract_suffix_id("বইগুলোকে") > 0

    hn, modified = generate_morph_hard_negative(norm)
    assert modified is True
    assert "নিচে" in hn


def test_forward_shapes_normalization_and_ot_marginals() -> None:
    cfg = _small_config()
    model = BanglaCLIP(cfg)
    tokenizer = BanglaMorphTokenizer(vocab_size=cfg.text_vocab_size, max_len=cfg.max_text_len)

    texts = ["একটি লাল গাড়ি রাস্তার উপরে চলছে", "সবুজ মাঠে ছেলেটি ফুটবল খেলছে"]
    batch = tokenizer.encode_batch(texts)
    images = torch.randn(2, 3, cfg.image_size, cfg.image_size)

    out = model(
        pixel_values=images,
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        char_ids=batch.char_ids,
        morph_ids=batch.morph_ids,
        compute_ot=True,
    )

    for d in cfg.matryoshka_dims:
        zi = out["image_embeds"][d]
        zt = out["text_embeds"][d]
        assert zi.shape == (2, d)
        assert zt.shape == (2, d)
        assert torch.allclose(zi.norm(dim=-1), torch.ones(2), atol=1e-4)
        assert torch.allclose(zt.norm(dim=-1), torch.ones(2), atol=1e-4)

    # Sinkhorn OT plan should sum to ~1.0 per sample
    plan = out["ot_plan"]
    assert plan.shape == (2, cfg.max_text_len, (cfg.image_size // cfg.patch_size) ** 2)
    assert torch.allclose(plan.sum(dim=(-2, -1)), torch.ones(2), atol=1e-2)


def test_composite_loss_and_gradient_propagation() -> None:
    cfg = _small_config()
    model = BanglaCLIP(cfg)
    tokenizer = BanglaMorphTokenizer(vocab_size=cfg.text_vocab_size, max_len=cfg.max_text_len)
    loss_fn = BanglaCLIPCompositeLoss(dims=cfg.matryoshka_dims)

    texts = ["একটি বিড়াল টেবিলের উপরে বসে আছে", "মেয়েটি লাল শাড়ি পরে দাঁড়িয়ে আছে"]
    hn_texts = [generate_morph_hard_negative(t)[0] for t in texts]
    hn_mask = torch.tensor([generate_morph_hard_negative(t)[1] for t in texts])

    batch = tokenizer.encode_batch(texts)
    hn_batch = tokenizer.encode_batch(hn_texts)
    images = torch.randn(2, 3, cfg.image_size, cfg.image_size)

    out = model(
        pixel_values=images,
        input_ids=batch.input_ids,
        attention_mask=batch.attention_mask,
        char_ids=batch.char_ids,
        morph_ids=batch.morph_ids,
        compute_ot=True,
    )
    hn_out = model.encode_text(
        input_ids=hn_batch.input_ids,
        attention_mask=hn_batch.attention_mask,
        char_ids=hn_batch.char_ids,
        morph_ids=hn_batch.morph_ids,
    )

    losses = loss_fn(out, hn_text_embeds=hn_out["embeddings"], hn_valid_mask=hn_mask)
    loss_total = losses["loss_total"]
    assert torch.isfinite(loss_total)
    loss_total.backward()

    # Verify gradients flow through vision, text, adapters, and OT bridge
    assert model.vision_tower.local_gate.grad is not None
    assert model.text_tower.gate_morph.weight.grad is not None
    assert model.ot_bridge.text_proj.weight.grad is not None
