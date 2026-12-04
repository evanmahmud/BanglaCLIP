"""Export a trained BanglaCLIP checkpoint to a Hugging Face Hub-ready directory."""

from __future__ import annotations

import argparse
import shutil
from pathlib import Path

import torch

from banglaclip import BanglaCLIPConfig, BanglaCLIPModel


def export_checkpoint(checkpoint_path: Path, output_dir: Path, model_card: Path | None = None) -> None:
    ckpt = torch.load(checkpoint_path, map_location="cpu", weights_only=True)
    config_data = dict(ckpt["config"])
    # Old checkpoints used the standard TransformerEncoderLayer stack.
    config_data.setdefault("use_hybrid_blocks", False)
    config_data.setdefault("use_multiscale_local", False)
    config_data.setdefault("use_layer_scale", False)
    config_data.setdefault("drop_path_rate", 0.0)
    cfg = BanglaCLIPConfig(**config_data)
    model = BanglaCLIPModel(cfg)
    state_dict = ckpt["model_state_dict"]
    if ckpt.get("trainable_only", False):
        incompatible = model.core.load_state_dict(state_dict, strict=False)
        trainable_names = {
            name for name, parameter in model.core.named_parameters() if parameter.requires_grad
        }
        frozen_names = {
            name for name, parameter in model.core.named_parameters() if not parameter.requires_grad
        }
        missing = set(incompatible.missing_keys)
        invalid_missing = missing - frozen_names
        if incompatible.unexpected_keys or invalid_missing:
            raise RuntimeError(
                "Trainable-only checkpoint could not be safely restored: "
                f"missing trainable or buffer keys={sorted(invalid_missing)[:8]}, "
                f"unexpected keys={incompatible.unexpected_keys[:8]}"
            )
        if not trainable_names:
            raise RuntimeError("The reconstructed model has no trainable parameters to restore.")
    else:
        model.core.load_state_dict(state_dict, strict=True)
    model.save_pretrained(output_dir)

    if model_card is not None and model_card.is_file():
        shutil.copy2(model_card, output_dir / "README.md")

    try:
        from safetensors.torch import save_file  # type: ignore[import-not-found]

        save_file(model.core.state_dict(), str(output_dir / "model.safetensors"))
    except ImportError:
        pass


def main() -> None:
    parser = argparse.ArgumentParser(description="Export BanglaCLIP checkpoint for Hugging Face")
    parser.add_argument("--checkpoint", required=True, type=str)
    parser.add_argument("--output-dir", required=True, type=str)
    parser.add_argument("--model-card", default="docs/MODEL_CARD.md", type=str)
    args = parser.parse_args()

    export_checkpoint(
        checkpoint_path=Path(args.checkpoint),
        output_dir=Path(args.output_dir),
        model_card=Path(args.model_card),
    )
    print(f"Exported Hugging Face bundle to {args.output_dir}")


if __name__ == "__main__":
    main()
