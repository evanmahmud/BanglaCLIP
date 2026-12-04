"""Morphology-conditioned local/global Transformer blocks for BanglaCLIP."""

from __future__ import annotations

from typing import Optional, Tuple

import torch
import torch.nn as nn
import torch.nn.functional as F


class DropPath(nn.Module):
    """Per-example stochastic depth for residual branches during training."""

    def __init__(self, drop_probability: float = 0.0) -> None:
        super().__init__()
        if not 0.0 <= drop_probability < 1.0:
            raise ValueError("drop_probability must be in [0, 1).")
        self.drop_probability = drop_probability

    def forward(self, values: torch.Tensor) -> torch.Tensor:
        if not self.training or self.drop_probability == 0.0:
            return values
        keep_probability = 1.0 - self.drop_probability
        mask_shape = (values.shape[0],) + (1,) * (values.ndim - 1)
        mask = values.new_empty(mask_shape).bernoulli_(keep_probability)
        return values * mask / keep_probability


class BanglaLocalGlobalBlock(nn.Module):
    """Fuse global self-attention and local convolution with a per-token learned router."""

    def __init__(
        self,
        dim: int,
        num_heads: int,
        spatial_dims: int,
        condition_dim: int = 0,
        mlp_ratio: float = 4.0,
        dropout: float = 0.0,
        use_multiscale_local: bool = True,
        use_layer_scale: bool = True,
        layer_scale_init_value: float = 1e-2,
        drop_path_rate: float = 0.0,
    ) -> None:
        super().__init__()
        if spatial_dims not in (1, 2):
            raise ValueError("spatial_dims must be 1 for text or 2 for image patches.")
        if dim <= 0 or num_heads <= 0 or dim % num_heads:
            raise ValueError("dim must be positive and divisible by num_heads.")
        if condition_dim < 0:
            raise ValueError("condition_dim cannot be negative.")
        if use_layer_scale and layer_scale_init_value <= 0.0:
            raise ValueError("layer_scale_init_value must be positive when LayerScale is enabled.")

        self.spatial_dims = spatial_dims
        self.condition_dim = condition_dim
        self.use_multiscale_local = use_multiscale_local
        self.norm_attention = nn.LayerNorm(dim)
        self.attention = nn.MultiheadAttention(
            embed_dim=dim,
            num_heads=num_heads,
            dropout=dropout,
            batch_first=True,
        )
        conv = nn.Conv2d if spatial_dims == 2 else nn.Conv1d
        self.local_depthwise = conv(dim, dim, kernel_size=3, padding=1, groups=dim, bias=False)
        self.local_depthwise_wide = (
            conv(dim, dim, kernel_size=3, padding=2, dilation=2, groups=dim, bias=False)
            if use_multiscale_local
            else None
        )
        self.local_pointwise = conv(dim, dim, kernel_size=1)
        self.local_scale_router: Optional[nn.Sequential]
        if use_multiscale_local:
            scale_hidden = max(16, dim // 8)
            scale_router = nn.Sequential(
                nn.Linear(dim * 2 + condition_dim, scale_hidden),
                nn.GELU(),
                nn.Linear(scale_hidden, dim),
            )
            nn.init.zeros_(scale_router[-1].weight)
            nn.init.zeros_(scale_router[-1].bias)
            self.local_scale_router = scale_router
        else:
            self.local_scale_router = None
        self.router = nn.Linear(dim * 2 + condition_dim, dim)
        nn.init.zeros_(self.router.weight)
        nn.init.zeros_(self.router.bias)

        hidden_dim = max(dim, int(dim * mlp_ratio))
        self.norm_mlp = nn.LayerNorm(dim)
        self.mlp_in = nn.Linear(dim, hidden_dim * 2)
        self.mlp_out = nn.Linear(hidden_dim, dim)
        self.dropout = nn.Dropout(dropout)
        self.drop_path = DropPath(drop_path_rate)
        self.gamma_local_global: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((dim,), layer_scale_init_value)) if use_layer_scale else None
        )
        self.gamma_mlp: Optional[nn.Parameter] = (
            nn.Parameter(torch.full((dim,), layer_scale_init_value)) if use_layer_scale else None
        )

    def _route_local_scales(
        self,
        narrow: torch.Tensor,
        wide: torch.Tensor,
        condition: Optional[torch.Tensor],
    ) -> torch.Tensor:
        if self.local_scale_router is None:
            return narrow

        router_inputs = [narrow, wide]
        if self.condition_dim:
            if condition is None:
                condition = narrow.new_zeros((*narrow.shape[:2], self.condition_dim))
            router_inputs.append(condition)
        scale_gate = torch.sigmoid(self.local_scale_router(torch.cat(router_inputs, dim=-1)))
        return scale_gate * narrow + (1.0 - scale_gate) * wide

    def _local_features(
        self,
        values: torch.Tensor,
        grid_shape: Optional[Tuple[int, int]],
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        batch_size, sequence_length, dim = values.shape
        if self.spatial_dims == 2:
            if grid_shape is None or grid_shape[0] * grid_shape[1] != sequence_length:
                raise ValueError("2D patch tokens require a grid_shape matching their sequence length.")
            height, width = grid_shape
            feature_map = values.transpose(1, 2).reshape(batch_size, dim, height, width)
            narrow = F.gelu(self.local_depthwise(feature_map)).flatten(2).transpose(1, 2)
            if self.use_multiscale_local:
                assert self.local_depthwise_wide is not None
                wide = F.gelu(self.local_depthwise_wide(feature_map)).flatten(2).transpose(1, 2)
                local = self._route_local_scales(narrow, wide, condition)
                local = local.transpose(1, 2).reshape(batch_size, dim, height, width)
            else:
                local = narrow.transpose(1, 2).reshape(batch_size, dim, height, width)
            local = self.local_pointwise(local)
            return local.flatten(2).transpose(1, 2)

        feature_map = values.transpose(1, 2)
        narrow = F.gelu(self.local_depthwise(feature_map)).transpose(1, 2)
        if self.use_multiscale_local:
            assert self.local_depthwise_wide is not None
            wide = F.gelu(self.local_depthwise_wide(feature_map)).transpose(1, 2)
            local = self._route_local_scales(narrow, wide, condition).transpose(1, 2)
        else:
            local = narrow.transpose(1, 2)
        local = self.local_pointwise(local)
        return local.transpose(1, 2)

    def forward(
        self,
        values: torch.Tensor,
        key_padding_mask: Optional[torch.Tensor] = None,
        grid_shape: Optional[Tuple[int, int]] = None,
        condition: Optional[torch.Tensor] = None,
    ) -> torch.Tensor:
        if values.ndim != 3:
            raise ValueError("values must have shape (batch, sequence, channels).")
        if self.condition_dim and condition is not None:
            if condition.shape != values.shape[:2] + (self.condition_dim,):
                raise ValueError("condition must match the batch, sequence, and configured condition width.")
        elif condition is not None and self.condition_dim == 0:
            raise ValueError("this block was created without a conditioning input.")

        normalized = self.norm_attention(values)
        valid_mask = None
        if key_padding_mask is not None:
            if key_padding_mask.shape != values.shape[:2]:
                raise ValueError("key_padding_mask must match the batch and sequence dimensions.")
            valid_mask = (~key_padding_mask).unsqueeze(-1).to(dtype=normalized.dtype)
            normalized = normalized * valid_mask

        routed_condition = condition
        if self.condition_dim:
            if routed_condition is None:
                routed_condition = values.new_zeros((*values.shape[:2], self.condition_dim))
            elif valid_mask is not None:
                routed_condition = routed_condition * valid_mask

        attended, _ = self.attention(
            normalized,
            normalized,
            normalized,
            key_padding_mask=key_padding_mask,
            need_weights=False,
        )
        local = self._local_features(normalized, grid_shape, routed_condition)
        if valid_mask is not None:
            attended = attended * valid_mask
            local = local * valid_mask

        router_inputs = [attended, local]
        if self.condition_dim:
            assert routed_condition is not None
            router_inputs.append(routed_condition)

        gate = torch.sigmoid(self.router(torch.cat(router_inputs, dim=-1)))
        local_global = gate * attended + (1.0 - gate) * local
        if self.gamma_local_global is not None:
            local_global = local_global * self.gamma_local_global
        values = values + self.drop_path(self.dropout(local_global))
        mlp_left, mlp_gate = self.mlp_in(self.norm_mlp(values)).chunk(2, dim=-1)
        mlp_update = self.mlp_out(F.silu(mlp_left) * mlp_gate)
        if self.gamma_mlp is not None:
            mlp_update = mlp_update * self.gamma_mlp
        values = values + self.drop_path(self.dropout(mlp_update))
        if key_padding_mask is not None:
            values = values.masked_fill(key_padding_mask.unsqueeze(-1), 0.0)
        return values
