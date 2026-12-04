"""Device selection utilities supporting CUDA (RTX 4070), Apple Silicon MPS, and CPU."""

from __future__ import annotations

import torch


def get_best_device(preferred: str | None = None) -> torch.device:
    """Select CUDA -> MPS -> CPU automatically unless an explicit device is requested."""
    if preferred:
        return torch.device(preferred)
    if torch.cuda.is_available():
        return torch.device("cuda")
    if hasattr(torch.backends, "mps") and torch.backends.mps.is_available():
        return torch.device("mps")
    return torch.device("cpu")


def get_amp_config(device: torch.device, use_amp: bool = True) -> tuple[bool, torch.dtype]:
    """Return (enabled, dtype) tuned for CUDA bfloat16 (RTX 4070) vs MPS float32 stability."""
    if not use_amp:
        return False, torch.float32
    if device.type == "cuda":
        # RTX 4070 (Ada Lovelace) has native fast bfloat16 Tensor Cores
        return True, torch.bfloat16
    if device.type == "mps":
        # Keep float32 on MPS for Sinkhorn-Knopp exp() numerical stability
        return False, torch.float32
    return False, torch.float32
