"""End-to-end orchestrator: build model -> download XM3600 bn -> train Stage 1 -> evaluate -> export."""

from __future__ import annotations

import argparse
import subprocess
import sys
from pathlib import Path


def _run(cmd: list[str], cwd: Path) -> None:
    print("Running:", " ".join(cmd))
    subprocess.run(cmd, cwd=str(cwd), check=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Run full BanglaCLIP build, train, eval, and export pipeline")
    parser.add_argument("--config", type=str, default="configs/model/pretrained_siglip_banglabert_lora.yaml")
    parser.add_argument("--manifest", type=str, default="data/manifest.jsonl")
    parser.add_argument("--epochs", type=int, default=5)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--grad-accum", type=int, default=1)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--skip-xm3600", action="store_true", help="Skip downloading floschne/xm3600 bn test set")
    parser.add_argument("--export-dir", type=str, default="dist/banglaclip-trained")
    args = parser.parse_args()

    root = Path(__file__).resolve().parent.parent
    py = sys.executable

    # 1. Build & export initial model package + architecture summary
    _run(
        [py, "scripts/build_full_model.py", "--config", args.config, "--output-dir", "artifacts/banglaclip_init"],
        cwd=root,
    )

    # 2. Download Crossmodal-3600 (bn) isolated test split if requested
    if not args.skip_xm3600:
        _run(
            [
                py,
                "scripts/download_bangla_datasets.py",
                "--preset",
                "xm3600_bn",
                "--hf-dataset",
                "floschne/xm3600",
                "--hf-split",
                "bn",
                "--max-samples",
                "100",
                "--output",
                "data/xm3600_bn_test.jsonl",
            ],
            cwd=root,
        )

    # 3. Run Stage 1 training on manifest
    train_cmd = [
        py,
        "scripts/train_stage1.py",
        "--config",
        args.config,
        "--manifest",
        args.manifest,
        "--epochs",
        str(args.epochs),
        "--batch-size",
        str(args.batch_size),
        "--grad-accum",
        str(args.grad_accum),
    ]
    if args.device:
        train_cmd.extend(["--device", args.device])
    _run(train_cmd, cwd=root)

    # 4. Evaluate BanglaCLIP-Bench on test split
    eval_manifest = "data/xm3600_bn_test.jsonl" if not args.skip_xm3600 else args.manifest
    _run(
        [
            py,
            "scripts/evaluate_bench.py",
            "--manifest",
            eval_manifest,
            "--split",
            "test",
            "--output",
            "results/bench_report.json",
        ],
        cwd=root,
    )

    # 5. Export latest checkpoint to Hugging Face bundle
    ckpts = sorted((root / "checkpoints").glob("*.pt"), key=lambda p: p.stat().st_mtime)
    if ckpts:
        _run(
            [
                py,
                "scripts/export_to_hf.py",
                "--checkpoint",
                str(ckpts[-1]),
                "--output-dir",
                args.export_dir,
            ],
            cwd=root,
        )
        print(f"Pipeline complete! Trained Hugging Face bundle exported to {args.export_dir}")
    else:
        print("Pipeline finished training/eval, but no checkpoint file was found in checkpoints/.")


if __name__ == "__main__":
    main()
