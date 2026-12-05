"""BanglaCLIPProcessor: Unified image preprocessing and Bangla morphology tokenization."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Union

import torch
from PIL import Image

from banglaclip.tokenization.bangla_morph import BanglaMorphTokenizer

CLIP_MEAN = (0.48145466, 0.4578275, 0.40821073)
CLIP_STD = (0.26862954, 0.26130258, 0.27577711)


class BanglaCLIPProcessor:
    """Preprocessor matching Hugging Face AutoProcessor conventions for BanglaCLIP."""

    def __init__(
        self,
        image_size: int = 224,
        vocab_size: int = 32000,
        max_text_len: int = 96,
        pretrained_text_name_or_path: Optional[str] = None,
        pretrained_vision_name_or_path: Optional[str] = None,
        trust_remote_code: bool = False,
    ) -> None:
        self.image_size = image_size
        self.pretrained_text_name_or_path = pretrained_text_name_or_path
        self.pretrained_vision_name_or_path = pretrained_vision_name_or_path
        self.trust_remote_code = trust_remote_code
        self.image_processor = None
        if pretrained_vision_name_or_path:
            from transformers import AutoImageProcessor

            self.image_processor = AutoImageProcessor.from_pretrained(
                pretrained_vision_name_or_path,
                trust_remote_code=trust_remote_code,
            )
        self.tokenizer = BanglaMorphTokenizer(
            vocab_size=vocab_size,
            max_len=max_text_len,
            pretrained_name_or_path=pretrained_text_name_or_path,
            trust_remote_code=trust_remote_code,
        )
        self._mean = torch.tensor(CLIP_MEAN, dtype=torch.float32).view(3, 1, 1)
        self._std = torch.tensor(CLIP_STD, dtype=torch.float32).view(3, 1, 1)

    def _preprocess_single_image(self, image: Image.Image) -> torch.Tensor:
        rgb = image.convert("RGB").resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
        get_flattened_data = getattr(rgb, "get_flattened_data", None)
        pixels = get_flattened_data() if callable(get_flattened_data) else rgb.getdata()
        tensor = torch.tensor(list(pixels), dtype=torch.float32)
        tensor = tensor.view(self.image_size, self.image_size, 3).permute(2, 0, 1) / 255.0
        return (tensor - self._mean) / self._std

    def __call__(
        self,
        images: Optional[Union[Image.Image, Sequence[Image.Image]]] = None,
        text: Optional[Union[str, Sequence[str]]] = None,
        return_tensors: str = "pt",
    ) -> Dict[str, torch.Tensor]:
        if return_tensors != "pt":
            raise ValueError("Only return_tensors='pt' is currently supported.")
        outputs: Dict[str, torch.Tensor] = {}

        if images is not None:
            img_list = [images] if isinstance(images, Image.Image) else list(images)
            if self.image_processor is not None:
                processed = self.image_processor(images=img_list, return_tensors="pt")
                outputs["pixel_values"] = processed["pixel_values"]
            else:
                outputs["pixel_values"] = torch.stack([self._preprocess_single_image(im) for im in img_list])

        if text is not None:
            txt_list: List[str] = [text] if isinstance(text, str) else list(text)
            batch = self.tokenizer.encode_batch(txt_list)
            outputs["input_ids"] = batch.input_ids
            outputs["attention_mask"] = batch.attention_mask
            outputs["char_ids"] = batch.char_ids
            outputs["morph_ids"] = batch.morph_ids

        return outputs

    def save_pretrained(self, save_dir: Union[str, Path]) -> None:
        path = Path(save_dir)
        path.mkdir(parents=True, exist_ok=True)
        cfg = {
            "image_size": self.image_size,
            "vocab_size": self.tokenizer.vocab_size,
            "max_text_len": self.tokenizer.max_len,
            "pretrained_text_name_or_path": self.pretrained_text_name_or_path,
            "pretrained_vision_name_or_path": self.pretrained_vision_name_or_path,
            "trust_remote_code": self.trust_remote_code,
        }
        if self.tokenizer.hf_tokenizer is not None:
            tokenizer_dir = path / "tokenizer"
            self.tokenizer.hf_tokenizer.save_pretrained(tokenizer_dir)
            cfg["pretrained_text_name_or_path"] = "tokenizer"
        if self.image_processor is not None:
            image_processor_dir = path / "image_processor"
            self.image_processor.save_pretrained(image_processor_dir)
            cfg["pretrained_vision_name_or_path"] = "image_processor"
        (path / "processor_config.json").write_text(json.dumps(cfg, indent=2), encoding="utf-8")

    @classmethod
    def from_pretrained(cls, model_dir: Union[str, Path]) -> "BanglaCLIPProcessor":
        path = Path(model_dir)
        cfg_file = path / "processor_config.json"
        if cfg_file.is_file():
            cfg = json.loads(cfg_file.read_text(encoding="utf-8"))
            for key in ("pretrained_text_name_or_path", "pretrained_vision_name_or_path"):
                reference = cfg.get(key)
                if reference and not Path(reference).is_absolute():
                    local_reference = path / reference
                    if local_reference.exists():
                        cfg[key] = str(local_reference.resolve())
            return cls(**cfg)
        return cls()
