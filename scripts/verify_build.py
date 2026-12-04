"""Repository structure and syntax verification script for BanglaCLIP."""

from __future__ import annotations

import compileall
import sys
from pathlib import Path

REQUIRED_PATHS = [
    "pyproject.toml",
    "Makefile",
    "README.md",
    "LICENSE",
    "CITATION.cff",
    "CONTRIBUTING.md",
    "CODE_OF_CONDUCT.md",
    "train.py",
    "configs/model/nano.yaml",
    "configs/model/small.yaml",
    "configs/model/base.yaml",
    "configs/model/large.yaml",
    "configs/model/xl.yaml",
    "configs/model/mps_dev.yaml",
    "configs/model/pretrained_siglip_banglabert.yaml",
    "configs/model/pretrained_siglip_banglabert_lora.yaml",
    "configs/training/accelerate_ddp.yaml",
    "configs/training/rtx4070_12gb.yaml",
    "configs/datasets/banglavision_sources.example.json",
    "banglaclip/models/banglaclip.py",
    "banglaclip/models/image_encoder.py",
    "banglaclip/models/bangla_text_encoder.py",
    "banglaclip/models/semantic_memory.py",
    "banglaclip/models/projection.py",
    "banglaclip/models/semantic_alignment.py",
    "banglaclip/models/lora.py",
    "banglaclip/models/vlm_connector.py",
    "banglaclip/losses/objectives.py",
    "banglaclip/losses/distillation.py",
    "banglaclip/tokenization/bangla_morph.py",
    "banglaclip/datasets/pipeline.py",
    "banglaclip/training/trainer.py",
    "banglaclip/evaluation/benchmark.py",
    "banglaclip/evaluation/zeroshot.py",
    "banglaclip/evaluation/cultural_and_dialect_bench.py",
    "banglaclip/processors/processor.py",
    "banglaclip/sdk/client.py",
    "banglaclip/cli/main.py",
    "banglaclip/utilities/device.py",
    "scripts/build_full_model.py",
    "scripts/prepare_bangla_datasets.py",
    "scripts/download_bangla_datasets.py",
    "scripts/generate_synthetic_dataset.py",
    "scripts/run_ablations.py",
    "scripts/train_stage1.py",
    "scripts/train_vlm_stage2.py",
    "scripts/train_vqa_stage3.py",
    "scripts/build_winoground_bn.py",
    "scripts/evaluate_bench.py",
    "scripts/export_to_hf.py",
    "tests/test_banglaclip.py",
    "tests/test_ablation_switches.py",
    "tests/test_dataset_pipeline.py",
    "tests/test_download_datasets.py",
    "tests/test_vlm_connector.py",
    "tests/test_sdk_and_inference.py",
    "tests/test_distillation.py",
    "tests/test_lora.py",
    "tests/test_pretrained_backbones.py",
    "tests/test_cultural_and_dialect_bench.py",
    "docs/MODEL_CARD.md",
    "docs/ARCHITECTURE.md",
    "docs/TRAINING.md",
    "docs/PAPER_MANUSCRIPT_DRAFT.md",
    "examples/quickstart_sdk.py",
    "examples/gradio_demo.py",
    "notebooks/01_banglaclip_stage1_and_ablations.ipynb",
    ".github/workflows/ci.yml",
]


def main() -> int:
    root = Path(__file__).resolve().parent.parent
    missing = [p for p in REQUIRED_PATHS if not (root / p).is_file()]
    if missing:
        print("Missing required files:", missing)
        return 1

    ok = compileall.compile_dir(root / "banglaclip", quiet=1)
    ok = ok and compileall.compile_dir(root / "scripts", quiet=1)
    ok = ok and compileall.compile_dir(root / "tests", quiet=1)
    ok = ok and compileall.compile_dir(root / "examples", quiet=1)
    if not ok:
        print("Syntax compilation failed.")
        return 1

    print(f"Build verification passed: {len(REQUIRED_PATHS)}/{len(REQUIRED_PATHS)} files present and compiled.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
