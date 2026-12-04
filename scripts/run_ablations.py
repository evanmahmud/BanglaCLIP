"""Controlled ablation study runner for BanglaCLIP (A0-A5) with CSV & Markdown output."""

from __future__ import annotations

import argparse
import csv
import dataclasses
import sys
from pathlib import Path
from typing import Dict, List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))


@dataclasses.dataclass(frozen=True)
class AblationSpec:
    name: str
    use_morph_adapter: bool
    use_convnext_stem: bool
    lambda_ot: float
    lambda_hn: float
    matryoshka_dims: List[int]


ABLATION_MATRIX: List[AblationSpec] = [
    AblationSpec("A0_baseline_siglip", False, False, 0.0, 0.0, [384]),
    AblationSpec("A1_plus_morph_adapter", True, False, 0.0, 0.0, [384]),
    AblationSpec("A2_plus_convnext_stem", True, True, 0.0, 0.0, [384]),
    AblationSpec("A3_plus_sinkhorn_ot", True, True, 0.1, 0.0, [384]),
    AblationSpec("A4_plus_morph_hard_neg", True, True, 0.1, 0.25, [384]),
    AblationSpec("A5_full_banglaclip_x", True, True, 0.1, 0.25, [128, 256, 384]),
]


def format_ablation_plan() -> str:
    lines = ["| ID | Morph-Adapter | ConvNeXt Stem | lambda_OT | lambda_HN | Matryoshka Dims |"]
    lines.append("|---|---|---|---|---|---|")
    for spec in ABLATION_MATRIX:
        lines.append(
            f"| {spec.name} | {spec.use_morph_adapter} | {spec.use_convnext_stem} | "
            f"{spec.lambda_ot} | {spec.lambda_hn} | {spec.matryoshka_dims} |"
        )
    return "\n".join(lines)


def run_ablation_suite(
    config_path: str,
    manifest_path: Path,
    epochs: int,
    batch_size: int,
    lr: float,
    device_str: str | None,
    output_csv: Path,
    output_md: Path,
) -> List[Dict[str, object]]:
    import torch
    from torch.utils.data import DataLoader

    from banglaclip.datasets.pipeline import BanglaImageTextDataset
    from banglaclip.models.banglaclip import BanglaCLIP
    from banglaclip.models.lora import count_trainable_parameters
    from banglaclip.tokenization.bangla_morph import BanglaMorphTokenizer
    from banglaclip.training.trainer import BanglaCLIPTrainer, TrainConfig
    from banglaclip.utilities.device import get_best_device
    from scripts.train_stage1 import evaluate_retrieval, load_manifest_split
    from train import load_config

    device = get_best_device(device_str)
    base_cfg = load_config(config_path)
    train_records = load_manifest_split(manifest_path, "train")
    val_records = load_manifest_split(manifest_path, "val") or train_records

    rows: List[Dict[str, object]] = []
    for spec in ABLATION_MATRIX:
        torch.manual_seed(42)
        max_dim = max(base_cfg.matryoshka_dims)
        dims = [d for d in spec.matryoshka_dims if d <= max_dim] or [max_dim]
        if max_dim not in dims:
            dims.append(max_dim)

        cfg = dataclasses.replace(
            base_cfg,
            model_name=f"{base_cfg.model_name}_{spec.name}",
            matryoshka_dims=sorted(dims),
            use_convnext_stem=spec.use_convnext_stem,
            use_morph_adapter=spec.use_morph_adapter,
        )
        tokenizer = BanglaMorphTokenizer(
            vocab_size=cfg.text_vocab_size,
            max_len=cfg.max_text_len,
            pretrained_name_or_path=cfg.pretrained_text_name_or_path,
        )
        cfg.text_vocab_size = tokenizer.vocab_size

        model = BanglaCLIP(cfg)
        trainable_params, _ = count_trainable_parameters(model)
        trainer = BanglaCLIPTrainer(
            model=model,
            tokenizer=tokenizer,
            train_cfg=TrainConfig(
                epochs=epochs,
                lr=lr,
                lambda_ot=spec.lambda_ot,
                lambda_hn=spec.lambda_hn,
            ),
            device=device,
        )

        train_loader = DataLoader(
            BanglaImageTextDataset(
                train_records,
                image_size=cfg.image_size,
                pretrained_vision_name_or_path=cfg.pretrained_vision_name_or_path,
            ),
            batch_size=batch_size,
            shuffle=True,
            drop_last=len(train_records) >= batch_size,
        )
        val_loader = DataLoader(
            BanglaImageTextDataset(
                val_records,
                image_size=cfg.image_size,
                pretrained_vision_name_or_path=cfg.pretrained_vision_name_or_path,
            ),
            batch_size=batch_size,
        )

        last_loss = float("nan")
        for ep in range(1, epochs + 1):
            metrics = trainer.train_epoch(train_loader, epoch=ep, compute_ot=(spec.lambda_ot > 0.0))
            last_loss = metrics["loss_total"]

        val_metrics = evaluate_retrieval(trainer.model, tokenizer, val_loader, trainer.device)
        row = {
            "ablation": spec.name,
            "trainable_params": trainable_params,
            "final_loss": round(last_loss, 4),
            "i2t_R@1": round(val_metrics["i2t_R@1"], 2),
            "t2i_R@1": round(val_metrics["t2i_R@1"], 2),
            "mean_recall": round(val_metrics["mean_recall"], 2),
        }
        rows.append(row)
        print(f"[{spec.name}] loss={row['final_loss']} | val_mR={row['mean_recall']} | params={trainable_params}")

    output_csv.parent.mkdir(parents=True, exist_ok=True)
    with open(output_csv, "w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)

    md_lines = ["| Ablation | Trainable Params | Final Loss | I2T R@1 | T2I R@1 | Mean Recall |"]
    md_lines.append("|---|---:|---:|---:|---:|---:|")
    for r in rows:
        md_lines.append(
            f"| {r['ablation']} | {r['trainable_params']:,} | {r['final_loss']:.4f} | "
            f"{r['i2t_R@1']:.2f} | {r['t2i_R@1']:.2f} | {r['mean_recall']:.2f} |"
        )
    output_md.parent.mkdir(parents=True, exist_ok=True)
    output_md.write_text("\n".join(md_lines) + "\n", encoding="utf-8")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser(description="Inspect or run BanglaCLIP A0-A5 ablations")
    parser.add_argument("--print-plan", action="store_true", help="Print Markdown ablation table")
    parser.add_argument("--manifest", type=str, default=None, help="Path to manifest.jsonl to execute ablations")
    parser.add_argument("--config", type=str, default="configs/model/mps_dev.yaml")
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=4)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--device", type=str, default=None)
    parser.add_argument("--output-csv", type=str, default="results/ablation_results.csv")
    parser.add_argument("--output-md", type=str, default="results/ablation_results.md")
    args = parser.parse_args()

    if args.print_plan or args.manifest is None:
        print(format_ablation_plan())
        return

    run_ablation_suite(
        config_path=args.config,
        manifest_path=Path(args.manifest),
        epochs=args.epochs,
        batch_size=args.batch_size,
        lr=args.lr,
        device_str=args.device,
        output_csv=Path(args.output_csv),
        output_md=Path(args.output_md),
    )


if __name__ == "__main__":
    main()
