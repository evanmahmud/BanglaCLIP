"""Unit tests verifying ablation toggles (use_convnext_stem=False, use_morph_adapter=False)."""

from __future__ import annotations

import torch

from banglaclip.models.banglaclip import BanglaCLIPConfig, BanglaCLIP
from banglaclip.tokenization.bangla_morph import BanglaMorphTokenizer


def test_ablation_toggles_forward_and_backward() -> None:
    cfg = BanglaCLIPConfig(
        model_name="banglaclip-ablation-a0",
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
        matryoshka_dims=[64],
        ot_dim=32,
        use_convnext_stem=False,
        use_morph_adapter=False,
    )
    model = BanglaCLIP(cfg)
    assert model.vision_tower.local_stem is None
    assert model.text_tower.grapheme_enc is None

    tok = BanglaMorphTokenizer(vocab_size=1024, max_len=16)
    batch = tok.encode_batch(["একটি লাল রিকশা", "সবুজ মাঠ"])
    imgs = torch.randn(2, 3, 64, 64)
    out = model(imgs, batch.input_ids, batch.attention_mask, batch.char_ids, batch.morph_ids, compute_ot=False)
    loss = (out["image_embeds"][64] * out["text_embeds"][64]).sum()
    loss.backward()
