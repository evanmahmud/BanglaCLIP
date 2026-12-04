"""Stage 2-3 BanglaCLIP-VLM training script connecting BanglaVisionTower to a Bangla decoder."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
import torch.nn as nn
from torch.optim import AdamW
from torch.utils.data import DataLoader

from banglaclip.datasets.pipeline import BanglaImageTextDataset
from banglaclip.models.banglaclip import BanglaCLIP
from banglaclip.models.vlm_connector import BanglaVLMBridge
from scripts.train_stage1 import load_manifest_split
from train import load_config


class BanglaVLMForCaptioning(nn.Module):
    """Wraps BanglaVLMBridge with a sequence-to-sequence decoder (e.g., mBART-50 bn_IN)."""

    def __init__(
        self,
        bridge: BanglaVLMBridge,
        decoder_name_or_path: str = "facebook/mbart-large-50-many-to-many-mmt",
    ) -> None:
        super().__init__()
        from transformers import AutoModelForSeq2SeqLM

        self.bridge = bridge
        self.decoder = AutoModelForSeq2SeqLM.from_pretrained(decoder_name_or_path)

    def forward(
        self,
        pixel_values: torch.Tensor,
        labels: torch.Tensor,
    ) -> torch.Tensor:
        from transformers.modeling_outputs import BaseModelOutput

        visual_embeds = self.bridge(pixel_values)  # (B, Q, D_llm)
        encoder_outputs = BaseModelOutput(last_hidden_state=visual_embeds)
        out = self.decoder(encoder_outputs=encoder_outputs, labels=labels)
        return out.loss


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 2 BanglaCLIP-VLM captioning trainer")
    parser.add_argument("--config", type=str, default="configs/model/base.yaml")
    parser.add_argument("--clip-ckpt", type=str, required=True)
    parser.add_argument("--manifest", type=str, required=True)
    parser.add_argument("--decoder", type=str, default="facebook/mbart-large-50-many-to-many-mmt")
    parser.add_argument("--connector", type=str, default="resampler", choices=["resampler", "swiglu"])
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--freeze-vision", action="store_true", default=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    cfg = load_config(args.config)
    ckpt = torch.load(args.clip_ckpt, map_location="cpu", weights_only=True)
    checkpoint_config = ckpt.get("config") or {}
    cfg.use_hybrid_blocks = bool(checkpoint_config.get("use_hybrid_blocks", False))
    cfg.use_multiscale_local = bool(checkpoint_config.get("use_multiscale_local", False))
    cfg.use_layer_scale = bool(checkpoint_config.get("use_layer_scale", False))
    cfg.drop_path_rate = float(checkpoint_config.get("drop_path_rate", 0.0))
    clip_model = BanglaCLIP(cfg)
    clip_model.load_state_dict(ckpt["model_state_dict"])

    tokenizer = AutoTokenizer.from_pretrained(args.decoder, src_lang="bn_IN", tgt_lang="bn_IN")
    bridge = BanglaVLMBridge(
        vision_tower=clip_model.vision_tower,
        vision_dim=cfg.vision_dim,
        llm_dim=1024,  # mBART-large hidden size
        connector_type=args.connector,
        freeze_vision=args.freeze_vision,
    )
    vlm = BanglaVLMForCaptioning(bridge=bridge, decoder_name_or_path=args.decoder).to(device)
    optimizer = AdamW((p for p in vlm.parameters() if p.requires_grad), lr=args.lr, weight_decay=0.01)

    records = load_manifest_split(Path(args.manifest), "train")
    loader = DataLoader(
        BanglaImageTextDataset(
            records,
            image_size=cfg.image_size,
            pretrained_vision_name_or_path=cfg.pretrained_vision_name_or_path,
        ),
        batch_size=args.batch_size,
        shuffle=True,
    )

    vlm.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for images, captions in loader:
            images = images.to(device, non_blocking=True)
            tok = tokenizer(text_target=list(captions), padding=True, truncation=True, max_length=64, return_tensors="pt")
            labels = tok["input_ids"].to(device)
            labels[labels == tokenizer.pad_token_id] = -100

            optimizer.zero_grad(set_to_none=True)
            loss = vlm(pixel_values=images, labels=labels)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(vlm.parameters(), max_norm=1.0)
            optimizer.step()
            total_loss += float(loss.item())
        print(f"Epoch {epoch}/{args.epochs} | VLM Captioning Loss: {total_loss / max(1, len(loader)):.4f}")


if __name__ == "__main__":
    main()
