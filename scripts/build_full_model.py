"""Build, verify parameter counts, and export the complete BanglaCLIP model package."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from banglaclip import BanglaCLIPModel
from banglaclip.models.lora import count_trainable_parameters
from train import load_config


def main() -> None:
    parser = argparse.ArgumentParser(description="Build and export the complete BanglaCLIP model")
    parser.add_argument("--config", type=str, default="configs/model/mps_dev.yaml")
    parser.add_argument("--output-dir", type=str, default="artifacts/banglaclip")
    args = parser.parse_args()

    cfg = load_config(args.config)
    sdk_model = BanglaCLIPModel(cfg)
    core = sdk_model.core

    total_trainable, total_all = count_trainable_parameters(core)
    if core.pretrained_clip is not None:
        vis_train, vis_all = 0, 0
        txt_train, txt_all = 0, 0
        ot_train, ot_all = 0, 0
        foundation_train, foundation_all = count_trainable_parameters(core.pretrained_clip)
        adapter_train, adapter_all = count_trainable_parameters(core.vision_adapter)
        text_adapter_train, text_adapter_all = count_trainable_parameters(core.text_adapter)
    else:
        vis_train, vis_all = count_trainable_parameters(core.vision_tower)
        txt_train, txt_all = count_trainable_parameters(core.text_tower)
        ot_train, ot_all = count_trainable_parameters(core.ot_bridge)
        foundation_train, foundation_all = 0, 0
        adapter_train, adapter_all = 0, 0
        text_adapter_train, text_adapter_all = 0, 0

    summary = {
        "model_name": cfg.model_name,
        "total_params": total_all,
        "trainable_params": total_trainable,
        "vision_tower": {"trainable": vis_train, "total": vis_all},
        "text_tower": {"trainable": txt_train, "total": txt_all},
        "ot_bridge": {"trainable": ot_train, "total": ot_all},
        "pretrained_clip_backbone": {"trainable": foundation_train, "total": foundation_all},
        "vision_adapter": {"trainable": adapter_train, "total": adapter_all},
        "text_adapter": {"trainable": text_adapter_train, "total": text_adapter_all},
        "matryoshka_dims": cfg.matryoshka_dims,
        "use_convnext_stem": cfg.use_convnext_stem,
        "use_morph_adapter": cfg.use_morph_adapter,
        "use_phrase_memory": cfg.use_phrase_memory,
        "use_lora": cfg.use_lora,
    }

    out_dir = Path(args.output_dir)
    sdk_model.save_pretrained(out_dir)
    (out_dir / "architecture_summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print(f"Built complete BanglaCLIP model -> {out_dir}")
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
