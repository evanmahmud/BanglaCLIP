"""BanglaCLIP dual encoder with optional training-time OT alignment."""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Dict, List, Optional

import torch
import torch.nn as nn
import torch.nn.functional as F

from banglaclip.models.bangla_text_encoder import BanglaMorphTextTower
from banglaclip.models.image_encoder import BanglaVisionTower
from banglaclip.models.lora import inject_lora_adapters
from banglaclip.models.projection import MatryoshkaSwiGLUAdapter
from banglaclip.models.semantic_alignment import SinkhornOTBridge


class ResidualEmbeddingAdapter(nn.Module):
    """Small zero-initialized adapter that preserves a pretrained CLIP space at startup."""

    def __init__(self, dim: int, bottleneck_dim: int, matryoshka_dims: List[int]) -> None:
        super().__init__()
        self.matryoshka_dims = tuple(sorted(matryoshka_dims))
        if not self.matryoshka_dims or self.matryoshka_dims[-1] > dim:
            raise ValueError("Matryoshka dimensions must fit inside the pretrained embedding size.")
        self.down = nn.Linear(dim, bottleneck_dim, bias=False)
        self.up = nn.Linear(bottleneck_dim, dim, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, embeddings: torch.Tensor) -> Dict[int, torch.Tensor]:
        base = F.normalize(embeddings.float(), dim=-1)
        adapted = F.normalize(base + self.up(F.gelu(self.down(base))), dim=-1)
        return {dim: F.normalize(adapted[:, :dim], dim=-1) for dim in self.matryoshka_dims}


@dataclass
class BanglaCLIPConfig:
    model_name: str = "banglaclip-base"
    image_size: int = 224
    patch_size: int = 16
    vision_dim: int = 768
    vision_layers: int = 12
    vision_heads: int = 12
    text_vocab_size: int = 32000
    num_morph_tags: int = 26
    text_dim: int = 768
    text_layers: int = 12
    text_heads: int = 12
    max_text_len: int = 96
    matryoshka_dims: List[int] = field(default_factory=lambda: [128, 256, 512, 768])
    ot_dim: int = 256
    sinkhorn_iters: int = 5
    sinkhorn_eps: float = 0.05
    # Optional independently pretrained image/text tower initialization.
    pretrained_vision_name_or_path: Optional[str] = None
    pretrained_text_name_or_path: Optional[str] = None
    # Optional full, already-aligned multilingual CLIP backbone (for example Jina CLIP v2).
    pretrained_clip_name_or_path: Optional[str] = None
    pretrained_trust_remote_code: bool = False
    pretrained_adapter_dim: int = 256
    freeze_vision_backbone: bool = False
    freeze_text_backbone: bool = False
    unfreeze_top_k_vision_layers: int = 0
    unfreeze_top_k_text_layers: int = 0
    # Optional LoRA fine-tuning on pretrained backbones
    use_lora: bool = False
    lora_rank: int = 8
    lora_alpha: float = 16.0
    lora_dropout: float = 0.05
    lora_target_modules: List[str] = field(default_factory=lambda: ["q_proj", "v_proj", "query", "value"])
    # Architectural switches
    use_convnext_stem: bool = True
    use_hybrid_blocks: bool = True
    use_multiscale_local: bool = True
    use_layer_scale: bool = True
    layer_scale_init_value: float = 1e-2
    drop_path_rate: float = 0.05
    use_morph_adapter: bool = True
    use_phrase_memory: bool = True
    num_memory_slots: int = 32

    def __post_init__(self) -> None:
        """Fail early for shapes that cannot produce valid attention or alignment tensors."""
        if self.image_size <= 0 or self.patch_size <= 0 or (
            self.pretrained_clip_name_or_path is None and self.image_size % self.patch_size
        ):
            raise ValueError("image_size must be positive and divisible by patch_size.")
        if self.vision_dim <= 0 or self.text_dim <= 0:
            raise ValueError("vision_dim and text_dim must be positive.")
        if self.pretrained_adapter_dim <= 0:
            raise ValueError("pretrained_adapter_dim must be positive.")
        if self.vision_heads <= 0 or self.text_heads <= 0:
            raise ValueError("vision_heads and text_heads must be positive.")
        if self.vision_dim % self.vision_heads or self.text_dim % self.text_heads:
            raise ValueError("vision_dim and text_dim must be divisible by their attention head counts.")
        if not self.matryoshka_dims or any(dim <= 0 for dim in self.matryoshka_dims):
            raise ValueError("matryoshka_dims must contain positive dimensions.")
        if len(set(self.matryoshka_dims)) != len(self.matryoshka_dims):
            raise ValueError("matryoshka_dims must not contain duplicates.")
        if self.max_text_len < 2:
            raise ValueError("max_text_len must leave room for start and end tokens.")
        if self.sinkhorn_iters < 1 or self.sinkhorn_eps <= 0:
            raise ValueError("Sinkhorn iterations and epsilon must be positive.")
        if not 0.0 <= self.drop_path_rate < 1.0:
            raise ValueError("drop_path_rate must be in [0, 1).")
        if self.use_layer_scale and self.layer_scale_init_value <= 0.0:
            raise ValueError("layer_scale_init_value must be positive when LayerScale is enabled.")


class BanglaCLIP(nn.Module):
    """BanglaCLIP dual encoder with hierarchical text, dense visual, and optional OT alignment paths."""

    def __init__(
        self,
        config: BanglaCLIPConfig,
        pretrained_vision_module: Optional[nn.Module] = None,
        pretrained_text_module: Optional[nn.Module] = None,
    ) -> None:
        super().__init__()
        self.config = config
        max_out = max(config.matryoshka_dims)

        self.pretrained_clip: Optional[nn.Module] = None
        if config.pretrained_clip_name_or_path:
            import transformers
            from transformers import AutoConfig, AutoModel

            transformers_major = int(transformers.__version__.split(".", maxsplit=1)[0])
            if transformers_major >= 5:
                raise RuntimeError(
                    "Jina CLIP v2's remote model code currently requires Transformers >=4.51,<5. "
                    'Install the compatible dependencies with: python -m pip install --upgrade -e ".[jina-clip]"'
                )
            remote_code = config.pretrained_trust_remote_code
            hf_config = AutoConfig.from_pretrained(
                config.pretrained_clip_name_or_path,
                trust_remote_code=remote_code,
            )
            # Use built-in PyTorch attention kernels. Optional FlashAttention/xFormers
            # packages are not required for the RTX 5070 training path.
            if hasattr(hf_config, "use_text_flash_attn"):
                hf_config.use_text_flash_attn = False
            if hasattr(hf_config, "use_vision_xformers"):
                hf_config.use_vision_xformers = False
            backbone = AutoModel.from_pretrained(
                config.pretrained_clip_name_or_path,
                config=hf_config,
                trust_remote_code=remote_code,
                torch_dtype=torch.bfloat16,
            )
            backbone_dim = int(getattr(backbone.config, "projection_dim", max_out))
            if max_out > backbone_dim:
                raise ValueError(
                    f"Largest Matryoshka dim ({max_out}) exceeds pretrained CLIP output size ({backbone_dim})."
                )
            self.foundation_embedding_dim = backbone_dim
            self.pretrained_clip = backbone
            for parameter in backbone.parameters():
                parameter.requires_grad = False
            self.vision_tower = None
            self.text_tower = None
            self.vision_adapter = ResidualEmbeddingAdapter(
                backbone_dim, config.pretrained_adapter_dim, config.matryoshka_dims
            )
            self.text_adapter = ResidualEmbeddingAdapter(
                backbone_dim, config.pretrained_adapter_dim, config.matryoshka_dims
            )
            self.ot_bridge = None
            base_scale = getattr(backbone, "logit_scale", torch.tensor(2.6592))
            self.logit_scale = nn.Parameter(base_scale.detach().float().clone())
            self.logit_bias = nn.Parameter(torch.tensor(0.0))
            self.pretrained_clip.eval()
            return

        self.vision_tower = BanglaVisionTower(
            image_size=config.image_size,
            patch_size=config.patch_size,
            embed_dim=config.vision_dim,
            num_layers=config.vision_layers,
            num_heads=config.vision_heads,
            pretrained_backbone_name_or_path=config.pretrained_vision_name_or_path,
            pretrained_backbone_module=pretrained_vision_module,
            freeze_backbone=config.freeze_vision_backbone,
            unfreeze_top_k_layers=config.unfreeze_top_k_vision_layers,
            use_convnext_stem=config.use_convnext_stem,
            use_hybrid_blocks=config.use_hybrid_blocks,
            use_multiscale_local=config.use_multiscale_local,
            use_layer_scale=config.use_layer_scale,
            layer_scale_init_value=config.layer_scale_init_value,
            drop_path_rate=config.drop_path_rate,
        )
        self.text_tower = BanglaMorphTextTower(
            vocab_size=config.text_vocab_size,
            num_morph_tags=config.num_morph_tags,
            embed_dim=config.text_dim,
            num_layers=config.text_layers,
            num_heads=config.text_heads,
            max_len=config.max_text_len,
            pretrained_backbone_name_or_path=config.pretrained_text_name_or_path,
            pretrained_backbone_module=pretrained_text_module,
            freeze_backbone=config.freeze_text_backbone,
            unfreeze_top_k_layers=config.unfreeze_top_k_text_layers,
            use_morph_adapter=config.use_morph_adapter,
            use_phrase_memory=config.use_phrase_memory,
            num_memory_slots=config.num_memory_slots,
            use_hybrid_blocks=config.use_hybrid_blocks,
            use_multiscale_local=config.use_multiscale_local,
            use_layer_scale=config.use_layer_scale,
            layer_scale_init_value=config.layer_scale_init_value,
            drop_path_rate=config.drop_path_rate,
        )

        if config.use_lora:
            if self.vision_tower.hf_backbone is not None:
                inject_lora_adapters(
                    self.vision_tower.hf_backbone,
                    target_names=config.lora_target_modules,
                    rank=config.lora_rank,
                    alpha=config.lora_alpha,
                    dropout=config.lora_dropout,
                )
            if self.text_tower.hf_backbone is not None:
                inject_lora_adapters(
                    self.text_tower.hf_backbone,
                    target_names=config.lora_target_modules,
                    rank=config.lora_rank,
                    alpha=config.lora_alpha,
                    dropout=config.lora_dropout,
                )

        self.vision_adapter = MatryoshkaSwiGLUAdapter(
            in_dim=config.vision_dim,
            max_out_dim=max_out,
            matryoshka_dims=config.matryoshka_dims,
        )
        self.text_adapter = MatryoshkaSwiGLUAdapter(
            in_dim=config.text_dim,
            max_out_dim=max_out,
            matryoshka_dims=config.matryoshka_dims,
        )
        self.ot_bridge = SinkhornOTBridge(
            vision_dim=config.vision_dim,
            text_dim=config.text_dim,
            ot_dim=config.ot_dim,
            sinkhorn_iters=config.sinkhorn_iters,
            eps=config.sinkhorn_eps,
        )

        self.logit_scale = nn.Parameter(torch.tensor(2.3026))
        self.logit_bias = nn.Parameter(torch.tensor(-10.0))

    def train(self, mode: bool = True) -> "BanglaCLIP":
        super().train(mode)
        if self.pretrained_clip is not None:
            self.pretrained_clip.eval()
        return self

    def encode_image(self, pixel_values: torch.Tensor) -> Dict[str, object]:
        if self.pretrained_clip is not None:
            with torch.no_grad():
                backbone_dtype = next(self.pretrained_clip.parameters()).dtype
                features = self.pretrained_clip.get_image_features(
                    pixel_values=pixel_values.to(dtype=backbone_dtype)
                )
            return {"embeddings": self.vision_adapter(features), "dense_patches": None}
        global_v, dense_patches = self.vision_tower(pixel_values)
        embeddings = self.vision_adapter(global_v)
        return {"embeddings": embeddings, "dense_patches": dense_patches}

    def encode_text(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: torch.Tensor,
        morph_ids: torch.Tensor,
    ) -> Dict[str, object]:
        if self.pretrained_clip is not None:
            with torch.no_grad():
                features = self.pretrained_clip.get_text_features(input_ids=input_ids)
            return {"embeddings": self.text_adapter(features), "token_states": None}
        global_t, token_states = self.text_tower(input_ids, attention_mask, char_ids, morph_ids)
        embeddings = self.text_adapter(global_t)
        return {"embeddings": embeddings, "token_states": token_states}

    def forward(
        self,
        pixel_values: torch.Tensor,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: torch.Tensor,
        morph_ids: torch.Tensor,
        compute_ot: bool = False,
    ) -> Dict[str, object]:
        vis_out = self.encode_image(pixel_values)
        txt_out = self.encode_text(input_ids, attention_mask, char_ids, morph_ids)

        out: Dict[str, object] = {
            "image_embeds": vis_out["embeddings"],
            "text_embeds": txt_out["embeddings"],
            "dense_patches": vis_out["dense_patches"],
            "token_states": txt_out["token_states"],
            "logit_scale": self.logit_scale.exp().clamp(max=100.0),
            "logit_bias": self.logit_bias,
        }

        if compute_ot and self.ot_bridge is not None:
            plan, cost, adaptive_weights = self.ot_bridge(
                vis_out["dense_patches"],  # type: ignore[arg-type]
                txt_out["token_states"],   # type: ignore[arg-type]
                attention_mask,
            )
            out["ot_plan"] = plan
            out["ot_cost"] = cost
            out["ot_weights"] = adaptive_weights

        return out
