"""BanglaCLIP SDK: Production-grade inference API and Hugging Face-style wrapper."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple, Union

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image

from banglaclip.models.banglaclip import BanglaCLIPConfig, BanglaCLIP
from banglaclip.processors.processor import BanglaCLIPProcessor
from banglaclip.evaluation.zeroshot import BANGLA_PROMPT_TEMPLATES


class BanglaCLIPModel(nn.Module):
    """High-level SDK model exposing stable retrieval, similarity, and zero-shot APIs."""

    def __init__(self, config: BanglaCLIPConfig, processor: Optional[BanglaCLIPProcessor] = None) -> None:
        super().__init__()
        self.config = config
        self.core = BanglaCLIP(config)
        self.processor = processor or BanglaCLIPProcessor(
            image_size=config.image_size,
            vocab_size=config.text_vocab_size,
            max_text_len=config.max_text_len,
            pretrained_text_name_or_path=config.pretrained_text_name_or_path,
            pretrained_vision_name_or_path=(
                config.pretrained_vision_name_or_path or config.pretrained_clip_name_or_path
            ),
            trust_remote_code=config.pretrained_trust_remote_code,
        )
        self.default_dim = max(config.matryoshka_dims)

    @property
    def device(self) -> torch.device:
        return next(self.parameters()).device

    @torch.inference_mode()
    def encode_image(
        self,
        pixel_values: torch.Tensor,
        dim: Optional[int] = None,
    ) -> torch.Tensor:
        self.eval()
        d = dim or self.default_dim
        out = self.core.encode_image(pixel_values.to(self.device))
        return out["embeddings"][d]  # type: ignore[index, return-value]

    @torch.inference_mode()
    def encode_images(
        self,
        images: Sequence[Image.Image],
        batch_size: int = 32,
        dim: Optional[int] = None,
    ) -> torch.Tensor:
        chunks: List[torch.Tensor] = []
        for i in range(0, len(images), batch_size):
            inputs = self.processor(images=images[i : i + batch_size], return_tensors="pt")
            chunks.append(self.encode_image(inputs["pixel_values"], dim=dim))
        return torch.cat(chunks, dim=0)

    @torch.inference_mode()
    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: torch.Tensor,
        morph_ids: torch.Tensor,
        dim: Optional[int] = None,
    ) -> torch.Tensor:
        self.eval()
        d = dim or self.default_dim
        out = self.core.encode_text(
            input_ids=input_ids.to(self.device),
            attention_mask=attention_mask.to(self.device),
            char_ids=char_ids.to(self.device),
            morph_ids=morph_ids.to(self.device),
        )
        return out["embeddings"][d]  # type: ignore[index, return-value]

    @torch.inference_mode()
    def encode_texts(
        self,
        texts: Sequence[str],
        batch_size: int = 64,
        dim: Optional[int] = None,
    ) -> torch.Tensor:
        chunks: List[torch.Tensor] = []
        for i in range(0, len(texts), batch_size):
            inputs = self.processor(text=texts[i : i + batch_size], return_tensors="pt")
            chunks.append(
                self.encode_text(
                    input_ids=inputs["input_ids"],
                    attention_mask=inputs["attention_mask"],
                    char_ids=inputs["char_ids"],
                    morph_ids=inputs["morph_ids"],
                    dim=dim,
                )
            )
        return torch.cat(chunks, dim=0)

    def get_image_embedding(self, image: Image.Image, dim: Optional[int] = None) -> torch.Tensor:
        return self.encode_images([image], batch_size=1, dim=dim).squeeze(0)

    def get_text_embedding(self, text: str, dim: Optional[int] = None) -> torch.Tensor:
        return self.encode_texts([text], batch_size=1, dim=dim).squeeze(0)

    def compute_similarity(self, image_embeddings: torch.Tensor, text_embeddings: torch.Tensor) -> torch.Tensor:
        return image_embeddings @ text_embeddings.t()

    def search_images(
        self,
        query: str,
        image_embeddings: torch.Tensor,
        top_k: int = 5,
        dim: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        q_emb = self.get_text_embedding(query, dim=dim).unsqueeze(0)
        scores = self.compute_similarity(q_emb, image_embeddings).squeeze(0)
        vals, idxs = torch.topk(scores, k=min(top_k, scores.numel()))
        return [(int(i), float(v)) for i, v in zip(idxs.tolist(), vals.tolist())]

    def search_texts(
        self,
        image: Image.Image,
        text_embeddings: torch.Tensor,
        top_k: int = 5,
        dim: Optional[int] = None,
    ) -> List[Tuple[int, float]]:
        i_emb = self.get_image_embedding(image, dim=dim).unsqueeze(0)
        scores = self.compute_similarity(i_emb, text_embeddings).squeeze(0)
        vals, idxs = torch.topk(scores, k=min(top_k, scores.numel()))
        return [(int(i), float(v)) for i, v in zip(idxs.tolist(), vals.tolist())]

    def zero_shot_classify(
        self,
        image: Image.Image,
        candidate_labels: Sequence[str],
        template: str | Sequence[str] = BANGLA_PROMPT_TEMPLATES,
        dim: Optional[int] = None,
    ) -> List[Tuple[str, float]]:
        if not candidate_labels:
            raise ValueError("candidate_labels must contain at least one label")
        templates = [template] if isinstance(template, str) else list(template)
        if not templates:
            raise ValueError("template must contain at least one prompt template")
        prompts = [prompt.format(label) for label in candidate_labels for prompt in templates]
        img_emb = self.get_image_embedding(image, dim=dim).unsqueeze(0)
        txt_emb = self.encode_texts(prompts, dim=dim)
        txt_emb = txt_emb.reshape(len(candidate_labels), len(templates), -1).mean(dim=1)
        txt_emb = F.normalize(txt_emb, dim=-1)
        logits = (self.core.logit_scale.exp().clamp(max=100.0) * (img_emb @ txt_emb.t())).squeeze(0)
        probs = F.softmax(logits, dim=-1).tolist()
        return sorted(zip(candidate_labels, probs), key=lambda x: x[1], reverse=True)

    def save_pretrained(self, save_dir: Union[str, Path]) -> None:
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)

        config_data = dict(self.config.__dict__)
        omitted_prefixes: List[str] = []
        if not self.config.use_lora:
            for modality, tower_name, config_key in (
                ("vision", "vision_tower", "pretrained_vision_name_or_path"),
                ("text", "text_tower", "pretrained_text_name_or_path"),
            ):
                tower = getattr(self.core, tower_name)
                backbone = getattr(tower, "hf_backbone", None)
                save_backbone = getattr(backbone, "save_pretrained", None)
                if callable(save_backbone):
                    relative_path = f"{modality}_backbone"
                    save_backbone(path / relative_path, safe_serialization=False)
                    config_data[config_key] = relative_path
                    omitted_prefixes.append(f"{tower_name}.hf_backbone.")

        (path / "config.json").write_text(json.dumps(config_data, indent=2), encoding="utf-8")
        state = {
            key: value
            for key, value in self.core.state_dict().items()
            if not any(key.startswith(prefix) for prefix in omitted_prefixes)
        }
        torch.save(state, path / "pytorch_model.bin")
        self.processor.save_pretrained(path)

    @classmethod
    def from_pretrained(cls, model_dir: Union[str, Path]) -> "BanglaCLIPModel":
        path = Path(model_dir)
        cfg_data = json.loads((path / "config.json").read_text(encoding="utf-8"))
        # Configs written before the routed hybrid blocks describe the legacy towers.
        cfg_data.setdefault("use_hybrid_blocks", False)
        # Earlier hybrid checkpoints used one local receptive field per block.
        cfg_data.setdefault("use_multiscale_local", False)
        cfg_data.setdefault("use_layer_scale", False)
        cfg_data.setdefault("drop_path_rate", 0.0)
        local_backbones: List[str] = []
        for key, prefix in (
            ("pretrained_vision_name_or_path", "vision_tower.hf_backbone."),
            ("pretrained_text_name_or_path", "text_tower.hf_backbone."),
        ):
            reference = cfg_data.get(key)
            if reference and not Path(reference).is_absolute():
                local_reference = path / reference
                if local_reference.is_dir():
                    cfg_data[key] = str(local_reference.resolve())
                    local_backbones.append(prefix)
        cfg = BanglaCLIPConfig(**cfg_data)
        proc = BanglaCLIPProcessor.from_pretrained(path)
        model = cls(cfg, processor=proc)
        weights = path / "pytorch_model.bin"
        if weights.is_file():
            state = torch.load(weights, map_location="cpu", weights_only=True)
            incompatible = model.core.load_state_dict(state, strict=False)
            unexpected = list(incompatible.unexpected_keys)
            missing = [
                key for key in incompatible.missing_keys
                if not any(key.startswith(prefix) for prefix in local_backbones)
            ]
            if unexpected or missing:
                raise RuntimeError(
                    f"Checkpoint does not match BanglaCLIP config; missing={missing[:5]}, "
                    f"unexpected={unexpected[:5]}"
                )
        return model
