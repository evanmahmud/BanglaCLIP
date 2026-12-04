"""BanglaMorphTextTower: 5-level hierarchical Bangla text encoder with optional BanglaBERT init."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn

from banglaclip.models.hybrid_block import BanglaLocalGlobalBlock
from banglaclip.models.semantic_memory import HierarchicalPhraseMemory


class GraphemeConvEncoder(nn.Module):
    """Encodes Bangla Unicode codepoint sequences (including conjuncts/virama) per token."""

    def __init__(self, num_chars: int = 132, char_dim: int = 64, out_dim: int = 768) -> None:
        super().__init__()
        self.char_emb = nn.Embedding(num_chars, char_dim, padding_idx=0)
        self.conv = nn.Conv1d(char_dim, out_dim, kernel_size=3, padding=1)
        self.act = nn.GELU()

    def forward(self, char_ids: torch.Tensor) -> torch.Tensor:
        if char_ids.ndim != 3:
            raise ValueError("char_ids must have shape (batch, sequence, characters).")
        bsz, seq_len, max_k = char_ids.shape
        flat = char_ids.view(bsz * seq_len, max_k)
        emb = self.char_emb(flat).transpose(1, 2)  # (B*L, C, K)
        feat = self.act(self.conv(emb))
        char_mask = flat.ne(0).unsqueeze(1)
        feat = feat.masked_fill(~char_mask, torch.finfo(feat.dtype).min)
        feat = feat.amax(dim=-1)
        has_chars = flat.ne(0).any(dim=-1, keepdim=True)
        feat = torch.where(has_chars, feat, torch.zeros_like(feat))
        return feat.view(bsz, seq_len, -1)


class BanglaMorphTextTower(nn.Module):
    """Bangla-native hierarchical text encoder: Grapheme -> Subword+Bibhokti -> Phrase+Memory -> Global."""

    def __init__(
        self,
        vocab_size: int = 32000,
        num_morph_tags: int = 26,
        embed_dim: int = 768,
        num_layers: int = 12,
        num_heads: int = 12,
        max_len: int = 96,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        pretrained_backbone_name_or_path: Optional[str] = None,
        pretrained_backbone_module: Optional[nn.Module] = None,
        freeze_backbone: bool = False,
        unfreeze_top_k_layers: int = 0,
        use_morph_adapter: bool = True,
        use_phrase_memory: bool = True,
        num_memory_slots: int = 32,
        use_hybrid_blocks: bool = True,
        use_multiscale_local: bool = True,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-2,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        self.embed_dim = embed_dim
        self.use_morph_adapter = use_morph_adapter
        self.use_phrase_memory = use_phrase_memory
        self.use_hybrid_blocks = use_hybrid_blocks
        self.use_multiscale_local = use_multiscale_local
        self.use_layer_scale = use_layer_scale
        self.layer_scale_init_value = layer_scale_init_value
        self.drop_path_rate = drop_path_rate
        self.hf_backbone: Optional[nn.Module] = None
        self.backbone_out_proj: nn.Module = nn.Identity()
        self.post_backbone_block: Optional[BanglaLocalGlobalBlock] = None

        if pretrained_backbone_module is not None or pretrained_backbone_name_or_path is not None:
            if pretrained_backbone_module is not None:
                backbone = pretrained_backbone_module
            else:
                from transformers import AutoModel

                backbone = AutoModel.from_pretrained(pretrained_backbone_name_or_path)

            self.hf_backbone = backbone
            bb_dim = int(getattr(getattr(backbone, "config", None), "hidden_size", embed_dim))
            if bb_dim != embed_dim:
                self.backbone_out_proj = nn.Linear(bb_dim, embed_dim, bias=False)
            morph_dim = bb_dim
            self.set_backbone_trainable(not freeze_backbone, unfreeze_top_k_layers=unfreeze_top_k_layers)
        else:
            morph_dim = embed_dim
            self.token_emb = nn.Embedding(vocab_size, embed_dim, padding_idx=0)
            self.pos_emb = nn.Embedding(max_len, embed_dim)
            self.emb_norm = nn.LayerNorm(embed_dim)

        if use_morph_adapter:
            self.grapheme_enc = GraphemeConvEncoder(out_dim=morph_dim)
            self.morph_emb = nn.Embedding(num_morph_tags, morph_dim, padding_idx=0)
            self.gate_grapheme = nn.Linear(morph_dim, morph_dim)
            self.gate_morph = nn.Linear(morph_dim, morph_dim)
        else:
            self.grapheme_enc = None
            self.morph_emb = None
            self.gate_grapheme = None
            self.gate_morph = None

        condition_dim = embed_dim if use_morph_adapter and use_hybrid_blocks else 0
        if use_hybrid_blocks and self.hf_backbone is not None:
            self.morph_condition_proj: Optional[nn.Module] = (
                nn.Linear(morph_dim, embed_dim, bias=False)
                if use_morph_adapter and morph_dim != embed_dim
                else nn.Identity() if use_morph_adapter else None
            )
            self.post_backbone_block = BanglaLocalGlobalBlock(
                embed_dim,
                num_heads,
                spatial_dims=1,
                condition_dim=condition_dim,
                mlp_ratio=mlp_ratio,
                dropout=dropout,
                use_multiscale_local=use_multiscale_local,
                use_layer_scale=use_layer_scale,
                layer_scale_init_value=layer_scale_init_value,
                drop_path_rate=drop_path_rate,
            )
        elif use_hybrid_blocks:
            self.morph_condition_proj = nn.Identity() if use_morph_adapter else None
            self.blocks = nn.ModuleList(
                [
                    BanglaLocalGlobalBlock(
                        embed_dim,
                        num_heads,
                        spatial_dims=1,
                        condition_dim=condition_dim,
                        mlp_ratio=mlp_ratio,
                        dropout=dropout,
                        use_multiscale_local=use_multiscale_local,
                        use_layer_scale=use_layer_scale,
                        layer_scale_init_value=layer_scale_init_value,
                        drop_path_rate=drop_path_rate * idx / max(num_layers - 1, 1),
                    )
                    for idx in range(num_layers)
                ]
            )
        elif self.hf_backbone is None:
            self.morph_condition_proj = None
            self.blocks = nn.ModuleList(
                [
                    nn.TransformerEncoderLayer(
                        d_model=embed_dim,
                        nhead=num_heads,
                        dim_feedforward=int(embed_dim * mlp_ratio),
                        dropout=dropout,
                        activation="gelu",
                        batch_first=True,
                        norm_first=True,
                    )
                    for _ in range(num_layers)
                ]
            )
        else:
            self.morph_condition_proj = None

        self.phrase_memory = (
            HierarchicalPhraseMemory(embed_dim=embed_dim, num_heads=num_heads, num_slots=num_memory_slots)
            if use_phrase_memory
            else None
        )

        self.final_norm = nn.LayerNorm(embed_dim)
        self.pool_query = nn.Parameter(torch.randn(1, 1, embed_dim) * 0.02)
        self.pool_attn = nn.MultiheadAttention(embed_dim=embed_dim, num_heads=num_heads, batch_first=True)

    def set_backbone_trainable(self, trainable: bool, unfreeze_top_k_layers: int = 0) -> None:
        """Freeze or partially unfreeze the pretrained HF text backbone while keeping adapters active."""
        if self.hf_backbone is None:
            return
        for p in self.hf_backbone.parameters():
            p.requires_grad = trainable

        if not trainable and unfreeze_top_k_layers > 0:
            encoder = getattr(self.hf_backbone, "encoder", None)
            layers = getattr(encoder, "layer", getattr(encoder, "layers", None))
            if layers is not None:
                for layer in list(layers)[-unfreeze_top_k_layers:]:
                    for p in layer.parameters():
                        p.requires_grad = True

    def _morph_context(
        self,
        char_ids: torch.Tensor,
        morph_ids: torch.Tensor,
    ) -> Optional[torch.Tensor]:
        if not self.use_morph_adapter or self.grapheme_enc is None or self.morph_emb is None:
            return None
        u_g = self.grapheme_enc(char_ids)
        m_s = self.morph_emb(morph_ids)
        return torch.sigmoid(self.gate_grapheme(u_g)) * u_g + torch.sigmoid(self.gate_morph(m_s)) * m_s  # type: ignore[misc]

    def _inject_morpho_adapter(
        self,
        base_embeds: torch.Tensor,
        char_ids: torch.Tensor,
        morph_ids: torch.Tensor,
    ) -> torch.Tensor:
        morph_context = self._morph_context(char_ids, morph_ids)
        if morph_context is None:
            return base_embeds
        return base_embeds + morph_context

    def forward(
        self,
        input_ids: torch.Tensor,
        attention_mask: torch.Tensor,
        char_ids: torch.Tensor,
        morph_ids: torch.Tensor,
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Returns (global_text: (B, D_t), token_states: (B, L, D_t))."""
        bsz, seq_len = input_ids.shape
        key_padding_mask = attention_mask == 0
        morph_context = self._morph_context(char_ids, morph_ids)

        if self.hf_backbone is not None:
            word_emb_layer = self.hf_backbone.get_input_embeddings()
            raw_embeds = word_emb_layer(input_ids)
            adapted_embeds = raw_embeds if morph_context is None else raw_embeds + morph_context
            outputs = self.hf_backbone(inputs_embeds=adapted_embeds, attention_mask=attention_mask)
            x = self.backbone_out_proj(outputs.last_hidden_state)
            if self.post_backbone_block is not None:
                condition = (
                    self.morph_condition_proj(morph_context)
                    if morph_context is not None and self.morph_condition_proj is not None
                    else None
                )
                x = self.post_backbone_block(
                    x,
                    key_padding_mask=key_padding_mask,
                    condition=condition,
                )
        else:
            pos_ids = torch.arange(seq_len, device=input_ids.device).unsqueeze(0).expand(bsz, -1)
            base = self.token_emb(input_ids) + self.pos_emb(pos_ids)
            adapted = base if morph_context is None else base + morph_context
            x = self.emb_norm(adapted)
            for block in self.blocks:
                if self.use_hybrid_blocks:
                    condition = (
                        self.morph_condition_proj(morph_context)
                        if morph_context is not None and self.morph_condition_proj is not None
                        else None
                    )
                    x = block(x, key_padding_mask=key_padding_mask, condition=condition)
                else:
                    x = block(x, src_key_padding_mask=key_padding_mask)

        token_states = self.final_norm(x)
        if self.phrase_memory is not None:
            token_states = self.phrase_memory(token_states, attention_mask)

        q = self.pool_query.expand(bsz, -1, -1)
        pooled, _ = self.pool_attn(
            q, token_states, token_states, key_padding_mask=key_padding_mask, need_weights=False
        )
        return pooled.squeeze(1), token_states
