"""Stage 3 BanglaCLIP-VLM Visual Question Answering (VQA) training script."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List, Tuple

import torch
import torch.nn as nn
from PIL import Image
from torch.optim import AdamW
from torch.utils.data import DataLoader, Dataset

from banglaclip.models.banglaclip import BanglaCLIP
from banglaclip.models.vlm_connector import BanglaVLMBridge
from banglaclip.tokenization.bangla_morph import BanglaMorphTokenizer
from train import load_config


class BanglaVQADataset(Dataset):
    """JSONL dataset of (image_path, question_bn, answer_id) for VQA fine-tuning."""

    def __init__(self, jsonl_path: Path, image_size: int = 224) -> None:
        self.samples: List[Dict[str, object]] = []
        with open(jsonl_path, "r", encoding="utf-8") as f:
            for line in f:
                if line.strip():
                    self.samples.append(json.loads(line))
        self.image_size = image_size

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str, int]:
        row = self.samples[idx]
        with Image.open(str(row["image_path"])) as img:
            rgb = img.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
            tensor = torch.tensor(list(rgb.getdata()), dtype=torch.float32)
            tensor = tensor.view(self.image_size, self.image_size, 3).permute(2, 0, 1) / 255.0
        return tensor, str(row["question"]), int(row["answer_id"])  # type: ignore[arg-type]


class BanglaVQAClassifier(nn.Module):
    """Fuses BanglaVLMBridge visual tokens with BanglaMorphTextTower question features."""

    def __init__(self, bridge: BanglaVLMBridge, clip_model: BanglaCLIP, hidden_dim: int, num_answers: int) -> None:
        super().__init__()
        self.bridge = bridge
        self.text_tower = clip_model.text_tower
        self.cross_attn = nn.MultiheadAttention(embed_dim=hidden_dim, num_heads=8, batch_first=True)
        self.q_proj = nn.Linear(clip_model.config.text_dim, hidden_dim)
        self.head = nn.Sequential(
            nn.LayerNorm(hidden_dim),
            nn.Linear(hidden_dim, hidden_dim),
            nn.GELU(),
            nn.Linear(hidden_dim, num_answers),
        )

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: torch.Tensor,
        morph_ids: torch.Tensor,
    ) -> torch.Tensor:
        vis_tokens = self.bridge(pixel_values)  # (B, Q, H)
        q_global, _ = self.text_tower(input_ids, attention_mask, char_ids, morph_ids)
        q_vec = self.q_proj(q_global).unsqueeze(1)  # (B, 1, H)
        fused, _ = self.cross_attn(q_vec, vis_tokens, vis_tokens, need_weights=False)
        return self.head((fused + q_vec).squeeze(1))


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 3 BanglaCLIP-VLM VQA trainer")
    parser.add_argument("--config", type=str, default="configs/model/base.yaml")
    parser.add_argument("--clip-ckpt", type=str, required=True)
    parser.add_argument("--vqa-jsonl", type=str, required=True)
    parser.add_argument("--num-answers", type=int, default=1000)
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--lr", type=float, default=1e-4)
    args = parser.parse_args()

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

    tokenizer = BanglaMorphTokenizer(
        vocab_size=cfg.text_vocab_size,
        max_len=cfg.max_text_len,
        pretrained_name_or_path=cfg.pretrained_text_name_or_path,
    )
    cfg.text_vocab_size = tokenizer.vocab_size
    bridge = BanglaVLMBridge(clip_model.vision_tower, cfg.vision_dim, cfg.text_dim, connector_type="resampler")
    vqa_model = BanglaVQAClassifier(bridge, clip_model, cfg.text_dim, args.num_answers).to(device)

    loader = DataLoader(BanglaVQADataset(Path(args.vqa_jsonl), cfg.image_size), batch_size=args.batch_size, shuffle=True)
    optimizer = AdamW((p for p in vqa_model.parameters() if p.requires_grad), lr=args.lr)
    criterion = nn.CrossEntropyLoss()

    vqa_model.train()
    for epoch in range(1, args.epochs + 1):
        total_loss = 0.0
        for imgs, questions, ans_ids in loader:
            imgs = imgs.to(device)
            ans_ids = ans_ids.to(device)
            q_batch = tokenizer.encode_batch(list(questions), device=device)

            optimizer.zero_grad(set_to_none=True)
            logits = vqa_model(imgs, q_batch.input_ids, q_batch.attention_mask, q_batch.char_ids, q_batch.morph_ids)
            loss = criterion(logits, ans_ids)
            loss.backward()
            optimizer.step()
            total_loss += float(loss.item())
        print(f"Epoch {epoch}/{args.epochs} | VQA Loss: {total_loss / max(1, len(loader)):.4f}")


if __name__ == "__main__":
    main()
