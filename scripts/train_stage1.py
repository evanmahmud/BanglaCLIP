"""Stage 1 training & validation runner for Apple Silicon MPS (Mac) and CUDA (RTX 4070)."""

from __future__ import annotations

import argparse
import csv
import hashlib
import json
import platform
import random
import sys
import time
from collections.abc import Sequence
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import torch
from torch.utils.data import DataLoader

from banglaclip.datasets.pipeline import (
    BanglaImageTextDataset,
    DatasetRecord,
    image_identity_ids,
)
from banglaclip.datasets.text_pairs import RomanizedBanglaPairDataset, load_text_pair_split
from banglaclip.evaluation.benchmark import compute_retrieval_recall
from banglaclip.models.banglaclip import BanglaCLIP
from banglaclip.tokenization.bangla_morph import BanglaMorphTokenizer
from banglaclip.training.trainer import BanglaCLIPTrainer, TrainConfig
from banglaclip.utilities.device import get_amp_config, get_best_device
from banglaclip.utilities.telemetry import (
    GpuUsageSampler,
    cuda_memory_summary,
    hardware_summary,
)
from train import load_config


def load_manifest_split(manifest_path: Path, split: str) -> list[DatasetRecord]:
    records: list[DatasetRecord] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("split") == split:
                records.append(DatasetRecord(**item))
    return records


def cap_examples(records: list, limit: int | None, seed: int) -> list:
    """Select a reproducible random subset for short pilot runs."""
    if limit is None or len(records) <= limit:
        return records
    indices = sorted(random.Random(seed).sample(range(len(records)), limit))
    return [records[index] for index in indices]


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def seed_worker(_worker_id: int) -> None:
    """Seed Python RNGs from DataLoader's per-worker PyTorch seed."""
    random.seed(torch.initial_seed() % (2**32))


def apply_ablation(cfg, name: str) -> None:
    """Set a controlled architecture variant without editing the base YAML."""
    if name == "baseline":
        cfg.use_hybrid_blocks = False
        cfg.use_multiscale_local = False
        cfg.use_layer_scale = False
        cfg.drop_path_rate = 0.0
    elif name == "single_scale":
        cfg.use_hybrid_blocks = True
        cfg.use_multiscale_local = False
        cfg.use_layer_scale = False
        cfg.drop_path_rate = 0.0
    elif name == "multiscale":
        cfg.use_hybrid_blocks = True
        cfg.use_multiscale_local = True
        cfg.use_layer_scale = False
        cfg.drop_path_rate = 0.0
    elif name == "no_layer_scale":
        cfg.use_hybrid_blocks = True
        cfg.use_multiscale_local = True
        cfg.use_layer_scale = False
    elif name == "no_drop_path":
        cfg.use_hybrid_blocks = True
        cfg.use_multiscale_local = True
        cfg.use_layer_scale = True
        cfg.drop_path_rate = 0.0
    elif name == "no_morphology":
        cfg.use_morph_adapter = False


@torch.inference_mode()
def evaluate_retrieval(
    model: BanglaCLIP,
    tokenizer: BanglaMorphTokenizer,
    loader: DataLoader,
    device: torch.device,
    image_ids: Sequence[str] | None = None,
) -> dict[str, float]:
    model.eval()
    img_embs, txt_embs = [], []
    max_d = max(model.config.matryoshka_dims)
    non_blocking = device.type == "cuda"
    for batch_data in loader:
        images, captions = batch_data[:2]
        images = images.to(device, non_blocking=non_blocking)
        batch = tokenizer.encode_batch(list(captions), device=device)
        vis_out = model.encode_image(images)
        txt_out = model.encode_text(batch.input_ids, batch.attention_mask, batch.char_ids, batch.morph_ids)
        img_embs.append(vis_out["embeddings"][max_d].cpu())  # type: ignore[index]
        txt_embs.append(txt_out["embeddings"][max_d].cpu())  # type: ignore[index]
    return compute_retrieval_recall(
        torch.cat(img_embs, dim=0),
        torch.cat(txt_embs, dim=0),
        image_ids=image_ids,
        text_ids=image_ids,
    )


@torch.inference_mode()
def evaluate_text_pair_alignment(
    model: BanglaCLIP,
    tokenizer: BanglaMorphTokenizer,
    loader: DataLoader,
    device: torch.device,
    pair_ids: Sequence[str],
) -> dict[str, float]:
    """Measure held-out Romanized-Bangla/Bengali text-to-text retrieval."""
    model.eval()
    romanized_embeds, bengali_embeds = [], []
    max_d = max(model.config.matryoshka_dims)
    for romanized_texts, bengali_texts in loader:
        romanized = tokenizer.encode_batch(list(romanized_texts), device=device)
        bengali = tokenizer.encode_batch(list(bengali_texts), device=device)
        romanized_out = model.encode_text(
            romanized.input_ids, romanized.attention_mask, romanized.char_ids, romanized.morph_ids
        )
        bengali_out = model.encode_text(
            bengali.input_ids, bengali.attention_mask, bengali.char_ids, bengali.morph_ids
        )
        romanized_embeds.append(romanized_out["embeddings"][max_d].cpu())  # type: ignore[index]
        bengali_embeds.append(bengali_out["embeddings"][max_d].cpu())  # type: ignore[index]
    return compute_retrieval_recall(
        torch.cat(romanized_embeds, dim=0),
        torch.cat(bengali_embeds, dim=0),
        image_ids=pair_ids,
        text_ids=pair_ids,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Stage 1 training runner for BanglaCLIP")
    parser.add_argument("--config", type=str, default="configs/model/mps_dev.yaml")
    parser.add_argument("--manifest", type=str, default="data/manifest.jsonl")
    parser.add_argument(
        "--text-pairs-manifest",
        type=str,
        default=None,
        help="Optional JSONL with romanized/bengali/split fields for joint BanglaTLit alignment training.",
    )
    parser.add_argument("--text-pair-weight", type=float, default=0.1)
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--max-train-records", type=int, default=None)
    parser.add_argument("--max-val-records", type=int, default=None)
    parser.add_argument("--max-text-pairs", type=int, default=None)
    parser.add_argument("--max-text-pair-val", type=int, default=None)
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--grad-accum", type=int, default=2)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--seed", type=int, default=17)
    parser.add_argument(
        "--ablation",
        choices=(
            "full",
            "baseline",
            "single_scale",
            "multiscale",
            "no_layer_scale",
            "no_drop_path",
            "no_morphology",
        ),
        default="full",
    )
    parser.add_argument("--disable-ot", action="store_true", help="Disable training-time token-patch OT")
    parser.add_argument("--device", type=str, default=None, help="Optional: cuda, mps, or cpu")
    parser.add_argument("--log-csv", type=str, default=None)
    parser.add_argument("--checkpoint-dir", type=str, default="checkpoints")
    parser.add_argument(
        "--save-every-epoch",
        action="store_true",
        help="Save a full model checkpoint after every epoch, in addition to per-epoch logs.",
    )
    args = parser.parse_args()

    if args.seed < 0:
        parser.error("--seed must be non-negative")
    if args.epochs < 1 or args.batch_size < 1 or args.grad_accum < 1 or args.lr <= 0:
        parser.error("--epochs, --batch-size, --grad-accum, and --lr must all be positive")
    if args.text_pair_weight < 0:
        parser.error("--text-pair-weight must be non-negative")
    for limit_name in ("max_train_records", "max_val_records", "max_text_pairs", "max_text_pair_val"):
        limit = getattr(args, limit_name)
        if limit is not None and limit < 1:
            parser.error(f"--{limit_name.replace('_', '-')} must be positive when supplied")
    run_started = time.perf_counter()
    run_started_at_utc = datetime.now(timezone.utc).isoformat()
    random.seed(args.seed)
    torch.manual_seed(args.seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(args.seed)
        torch.backends.cudnn.deterministic = True
        torch.backends.cudnn.benchmark = False

    device = get_best_device(args.device)
    print(f"Using device: {device}")

    manifest_path = Path(args.manifest)
    train_records = load_manifest_split(manifest_path, "train")
    val_records = load_manifest_split(manifest_path, "val")
    available_records = {"train": len(train_records), "val": len(val_records)}
    train_records = cap_examples(train_records, args.max_train_records, args.seed)
    val_records = cap_examples(val_records, args.max_val_records, args.seed + 1)
    if not val_records:
        raise RuntimeError(f"No 'val' records found in {manifest_path}; checkpoint selection requires validation data.")
    val_image_ids = image_identity_ids(val_records)
    if not train_records:
        raise RuntimeError(f"No 'train' records found in {manifest_path}")
    text_pair_records = (
        load_text_pair_split(Path(args.text_pairs_manifest), "train")
        if args.text_pairs_manifest
        else []
    )
    text_pair_val_records = (
        load_text_pair_split(Path(args.text_pairs_manifest), "val")
        if args.text_pairs_manifest
        else []
    )
    available_text_pairs = {"train": len(text_pair_records), "val": len(text_pair_val_records)}
    text_pair_records = cap_examples(text_pair_records, args.max_text_pairs, args.seed + 2)
    text_pair_val_records = cap_examples(text_pair_val_records, args.max_text_pair_val, args.seed + 3)
    if args.text_pairs_manifest and not text_pair_records:
        raise RuntimeError(f"No 'train' text pairs found in {args.text_pairs_manifest}")

    cfg = load_config(args.config)
    apply_ablation(cfg, args.ablation)
    tokenizer = BanglaMorphTokenizer(
        vocab_size=cfg.text_vocab_size,
        max_len=cfg.max_text_len,
        pretrained_name_or_path=cfg.pretrained_text_name_or_path,
        trust_remote_code=cfg.pretrained_trust_remote_code,
    )
    cfg.text_vocab_size = tokenizer.vocab_size
    model = BanglaCLIP(cfg)
    trainer = BanglaCLIPTrainer(
        model=model,
        tokenizer=tokenizer,
        train_cfg=TrainConfig(
            epochs=args.epochs,
            lr=args.lr,
            grad_accum_steps=args.grad_accum,
            lambda_text_pair=args.text_pair_weight,
            checkpoint_dir=args.checkpoint_dir,
        ),
        device=device,
    )
    amp_enabled, amp_dtype = get_amp_config(device, trainer.cfg.use_amp)
    precision_mode = f"{amp_dtype} autocast" if amp_enabled else "float32"

    pin_mem = device.type == "cuda"
    generator = torch.Generator()
    generator.manual_seed(args.seed)
    train_loader = DataLoader(
        BanglaImageTextDataset(
            train_records,
            image_size=cfg.image_size,
            pretrained_vision_name_or_path=(
                cfg.pretrained_vision_name_or_path or cfg.pretrained_clip_name_or_path
            ),
            trust_remote_code=cfg.pretrained_trust_remote_code,
            return_image_ids=True,
        ),
        batch_size=args.batch_size,
        shuffle=True,
        drop_last=False,
        pin_memory=pin_mem,
        worker_init_fn=seed_worker,
        generator=generator,
    )
    text_pair_loader = (
        DataLoader(
            RomanizedBanglaPairDataset(text_pair_records),
            batch_size=args.batch_size,
            shuffle=True,
            drop_last=False,
            pin_memory=False,
        )
        if text_pair_records
        else None
    )
    text_pair_val_loader = (
        DataLoader(
            RomanizedBanglaPairDataset(text_pair_val_records),
            batch_size=args.batch_size,
            shuffle=False,
            pin_memory=False,
        )
        if text_pair_val_records
        else None
    )
    val_loader = (
        DataLoader(
            BanglaImageTextDataset(
                val_records,
                image_size=cfg.image_size,
                pretrained_vision_name_or_path=(
                    cfg.pretrained_vision_name_or_path or cfg.pretrained_clip_name_or_path
                ),
                trust_remote_code=cfg.pretrained_trust_remote_code,
                return_image_ids=True,
            ),
            batch_size=args.batch_size,
            pin_memory=pin_mem,
        )
        if val_records
        else None
    )

    run_name = f"{cfg.model_name}-{args.ablation}-seed{args.seed}"
    if text_pair_loader is not None:
        run_name += "-banglatlit-joint"
    log_path = Path(args.log_csv) if args.log_csv else Path("logs") / f"{run_name}.csv"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    metadata_path = log_path.with_suffix(".run.json")
    run_metadata = {
        "status": "running",
        "run_name": run_name,
        "seed": args.seed,
        "ablation": args.ablation,
        "config_path": str(Path(args.config)),
        "config_sha256": sha256_file(Path(args.config)),
        "model_config": dict(cfg.__dict__),
        "manifest_path": str(manifest_path),
        "manifest_sha256": sha256_file(manifest_path),
        "dataset_records": {
            "available_before_pilot_caps": {
                "banglalekha_train": available_records["train"],
                "banglalekha_val": available_records["val"],
                "banglatlit_train_pairs": available_text_pairs["train"],
                "banglatlit_val_pairs": available_text_pairs["val"],
            },
            "banglalekha_train": len(train_records),
            "banglalekha_val": len(val_records),
            "banglatlit_train_pairs": len(text_pair_records),
            "banglatlit_val_pairs": len(text_pair_val_records),
        },
        "auxiliary_text_alignment": {
            "enabled": text_pair_loader is not None,
            "manifest_path": args.text_pairs_manifest,
            "manifest_sha256": sha256_file(Path(args.text_pairs_manifest))
            if args.text_pairs_manifest
            else None,
            "loss_weight": args.text_pair_weight,
            "description": "symmetric text-to-text contrastive alignment for paired Romanized-Bangla and Bengali sentences",
        },
        "training": {
            "epochs": args.epochs,
            "pilot_caps": {
                "banglalekha_train_records": args.max_train_records,
                "banglalekha_val_records": args.max_val_records,
                "banglatlit_train_pairs": args.max_text_pairs,
                "banglatlit_val_pairs": args.max_text_pair_val,
                "selection": "reproducible random subset using the run seed and per-split offsets",
            },
            "batch_size": args.batch_size,
            "grad_accum": args.grad_accum,
            "effective_batch_size": args.batch_size * args.grad_accum,
            "learning_rate": args.lr,
            "contrastive_objective": (
                "symmetric_multi_positive_clip"
                if cfg.pretrained_clip_name_or_path
                else "matryoshka_siglip"
            ),
            "compute_ot": not args.disable_ot,
            "precision_mode": precision_mode,
            "parameter_dtype": str(next(model.parameters()).dtype),
        },
        "checkpoint_policy": {
            "save_every_epoch": args.save_every_epoch,
            "checkpoint_dir": args.checkpoint_dir,
            "full_state_for_each_epoch": args.save_every_epoch and not bool(cfg.pretrained_clip_name_or_path),
            "frozen_foundation_reference": cfg.pretrained_clip_name_or_path,
            "foundation_checkpoint_saves_adapters_only": bool(cfg.pretrained_clip_name_or_path),
        },
        "evaluation_metrics": {
            "retrieval": "bidirectional Recall@K, Precision@K, macro Recall@K, F1@K, and top-1 accuracy",
            "inference_precision_mode": "torch.float32",
            "ks": [1, 5, 10],
            "validation_queries": {"images": len(val_records), "texts": len(val_records)},
            "unique_validation_images": len(set(val_image_ids)),
            "romanized_pair_validation": "text-to-text retrieval; diagnostic only, not the XM3600 image-text benchmark",
        },
        "started_at_utc": run_started_at_utc,
        "runtime": {
            "python": platform.python_version(),
            "platform": platform.platform(),
            "torch": torch.__version__,
            "device": str(device),
            "hardware": hardware_summary(device),
            "torch_num_threads": torch.get_num_threads(),
        },
        "log_csv": str(log_path),
        "checkpoint_name_prefix": run_name,
    }
    metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    best_recall = -1.0
    best_epoch = 0
    best_checkpoint_path: Path | None = None
    best_checkpoint_sha256: str | None = None
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_sampler = GpuUsageSampler(device)
    gpu_sampler.start()
    training_started = time.perf_counter()
    epoch_records: list[dict[str, object]] = []

    def telemetry_cell(name: str) -> object:
        value = epoch_gpu.get(name)
        return "" if value is None else value

    retrieval_metric_names = ["i2t_accuracy_top1", "t2i_accuracy_top1"]
    for direction in ("i2t", "t2i"):
        for k in (1, 5, 10):
            retrieval_metric_names.extend(
                [
                    f"{direction}_R@{k}",
                    f"{direction}_precision@{k}",
                    f"{direction}_macro_recall@{k}",
                    f"{direction}_f1@{k}",
                ]
            )

    with open(log_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(
            [
                "epoch",
                "epoch_started_at_utc",
                "epoch_finished_at_utc",
                "loss_total",
                "loss_clip",
                "loss_siglip",
                "loss_text_pair",
                "val_mean_recall",
                "text_pair_val_mean_recall",
                "text_pair_val_i2t_R@1",
                "text_pair_val_t2i_R@1",
                "training_precision_mode",
                "validation_precision_mode",
                "val_image_queries",
                "val_text_queries",
                "val_unique_images",
                *[f"val_{name}" for name in retrieval_metric_names],
                "train_seconds",
                "validation_seconds",
                "checkpoint_save_seconds",
                "checkpoint_path",
                "checkpoint_sha256",
                "checkpoint_size_bytes",
                "epoch_seconds",
                "elapsed_seconds",
                "train_image_examples_seen",
                "train_text_pair_examples_seen",
                "train_microbatches",
                "optimizer_steps",
                "train_examples_per_second",
                "text_pair_examples_per_second",
                "gpu_utilization_mean_pct",
                "gpu_utilization_peak_pct",
                "memory_utilization_mean_pct",
                "memory_utilization_peak_pct",
                "device_memory_mean_mib",
                "device_memory_peak_mib",
                "gpu_power_mean_w",
                "gpu_power_peak_w",
                "gpu_telemetry_samples",
                "cuda_peak_allocated_mib",
                "cuda_peak_reserved_mib",
            ]
        )
        for epoch in range(1, args.epochs + 1):
            if device.type == "cuda":
                torch.cuda.reset_peak_memory_stats(device)
            epoch_started = time.perf_counter()
            epoch_started_at_utc = datetime.now(timezone.utc).isoformat()
            train_started = time.perf_counter()
            train_metrics = trainer.train_epoch(
                train_loader,
                epoch=epoch,
                compute_ot=not args.disable_ot,
                text_pair_loader=text_pair_loader,
            )
            train_seconds = time.perf_counter() - train_started
            validation_started = time.perf_counter()
            val_metrics = (
                evaluate_retrieval(
                    trainer.model,
                    tokenizer,
                    val_loader,
                    trainer.device,
                    image_ids=val_image_ids,
                )
                if val_loader is not None
                else {"mean_recall": 0.0, "i2t_R@1": 0.0, "t2i_R@1": 0.0}
            )
            text_pair_val_metrics = (
                evaluate_text_pair_alignment(
                    trainer.model,
                    tokenizer,
                    text_pair_val_loader,
                    trainer.device,
                    pair_ids=[pair.romanized.casefold() for pair in text_pair_val_records],
                )
                if text_pair_val_loader is not None
                else {}
            )
            if device.type == "cuda":
                torch.cuda.synchronize(device)
            validation_seconds = time.perf_counter() - validation_started

            is_best = val_metrics["mean_recall"] > best_recall
            if is_best:
                best_recall = val_metrics["mean_recall"]
                best_epoch = epoch
            checkpoint_save_seconds = 0.0
            epoch_checkpoint_path: Path | None = None
            epoch_checkpoint_sha256: str | None = None
            epoch_checkpoint_size_bytes: int | None = None
            if args.save_every_epoch or is_best:
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                checkpoint_started = time.perf_counter()
                epoch_checkpoint_path = trainer.save(
                    run_name,
                    epoch=epoch,
                    trainable_only=not args.save_every_epoch,
                )
                if device.type == "cuda":
                    torch.cuda.synchronize(device)
                checkpoint_save_seconds = time.perf_counter() - checkpoint_started
                epoch_checkpoint_sha256 = sha256_file(epoch_checkpoint_path)
                epoch_checkpoint_size_bytes = epoch_checkpoint_path.stat().st_size
                if is_best:
                    best_checkpoint_path = epoch_checkpoint_path
                    best_checkpoint_sha256 = epoch_checkpoint_sha256

            epoch_seconds = time.perf_counter() - epoch_started
            elapsed_seconds = time.perf_counter() - training_started
            epoch_finished_at_utc = datetime.now(timezone.utc).isoformat()
            cuda_memory = cuda_memory_summary(device)
            epoch_gpu = gpu_sampler.snapshot()
            cuda_alloc_peak = cuda_memory["peak_allocated_bytes"]
            cuda_alloc_peak_mib = (
                round(cuda_alloc_peak / (1024**2), 0) if cuda_alloc_peak is not None else None
            )
            print(
                f"Epoch {epoch}/{args.epochs} | loss={train_metrics['loss_total']:.4f} | "
                f"text_pair_loss={train_metrics.get('loss_text_pair', 0.0):.4f} | "
                f"val_mR={val_metrics['mean_recall']:.2f} | "
                f"pair_val_mR={text_pair_val_metrics.get('mean_recall', 0.0):.2f} | "
                f"i2t_acc@1={val_metrics.get('i2t_accuracy_top1', 0.0):.2f} | "
                f"train={train_seconds:.1f}s val={validation_seconds:.1f}s "
                f"save={checkpoint_save_seconds:.1f}s | "
                f"GPU_mean/peak={epoch_gpu.get('gpu_utilization_mean_pct')}/"
                f"{epoch_gpu.get('gpu_utilization_peak_pct')}% "
                f"VRAM_device_peak={epoch_gpu.get('memory_used_peak_mib')}MiB "
                f"CUDA_alloc_peak={cuda_alloc_peak_mib}MiB"
            )
            epoch_row: list[object] = [
                epoch,
                epoch_started_at_utc,
                epoch_finished_at_utc,
                round(train_metrics["loss_total"], 5),
                round(train_metrics.get("loss_clip", 0.0), 5),
                round(train_metrics.get("loss_siglip", 0.0), 5),
                round(train_metrics.get("loss_text_pair", 0.0), 5),
                round(val_metrics["mean_recall"], 2),
                round(text_pair_val_metrics.get("mean_recall", 0.0), 2),
                round(text_pair_val_metrics.get("i2t_R@1", 0.0), 2),
                round(text_pair_val_metrics.get("t2i_R@1", 0.0), 2),
                precision_mode,
                "torch.float32",
                len(val_records),
                len(val_records),
                len(set(val_image_ids)),
            ]
            epoch_row.extend(round(val_metrics[name], 2) for name in retrieval_metric_names)
            epoch_row.extend(
                [
                    round(train_seconds, 3),
                    round(validation_seconds, 3),
                    round(checkpoint_save_seconds, 3),
                    str(epoch_checkpoint_path) if epoch_checkpoint_path else "",
                    epoch_checkpoint_sha256 or "",
                    epoch_checkpoint_size_bytes if epoch_checkpoint_size_bytes is not None else "",
                    round(epoch_seconds, 3),
                    round(elapsed_seconds, 3),
                    int(train_metrics.get("image_examples_seen", 0)),
                    int(train_metrics.get("text_pair_examples_seen", 0)),
                    int(train_metrics.get("training_microbatches", 0)),
                    int(train_metrics.get("optimizer_steps", 0)),
                    round(
                        train_metrics.get("image_examples_seen", len(train_records))
                        / max(train_seconds, 1e-12),
                        3,
                    ),
                    round(
                        train_metrics.get("text_pair_examples_seen", 0)
                        / max(train_seconds, 1e-12),
                        3,
                    ),
                    telemetry_cell("gpu_utilization_mean_pct"),
                    telemetry_cell("gpu_utilization_peak_pct"),
                    telemetry_cell("memory_utilization_mean_pct"),
                    telemetry_cell("memory_utilization_peak_pct"),
                    telemetry_cell("memory_used_mean_mib"),
                    telemetry_cell("memory_used_peak_mib"),
                    telemetry_cell("power_mean_w"),
                    telemetry_cell("power_peak_w"),
                    epoch_gpu.get("sample_count", 0),
                    round(cuda_memory["peak_allocated_bytes"] / (1024**2), 2)
                    if cuda_memory["peak_allocated_bytes"] is not None
                    else "",
                    round(cuda_memory["peak_reserved_bytes"] / (1024**2), 2)
                    if cuda_memory["peak_reserved_bytes"] is not None
                    else "",
                ]
            )
            writer.writerow(epoch_row)
            f.flush()
            epoch_records.append(
                {
                    "epoch": epoch,
                    "started_at_utc": epoch_started_at_utc,
                    "finished_at_utc": epoch_finished_at_utc,
                    "loss_total": round(train_metrics["loss_total"], 5),
                    "loss_text_pair": round(train_metrics.get("loss_text_pair", 0.0), 5),
                    "examples_seen": {
                        "image_text": int(train_metrics.get("image_examples_seen", 0)),
                        "romanized_text_pairs": int(train_metrics.get("text_pair_examples_seen", 0)),
                    },
                    "training_microbatches": int(train_metrics.get("training_microbatches", 0)),
                    "optimizer_steps": int(train_metrics.get("optimizer_steps", 0)),
                    "training_precision_mode": precision_mode,
                    "validation_precision_mode": "torch.float32",
                    "validation_metrics": {
                        name: round(val_metrics[name], 4) for name in retrieval_metric_names
                    },
                    "text_pair_validation_metrics": {
                        name: round(value, 4) for name, value in text_pair_val_metrics.items()
                    },
                    "timing_seconds": {
                        "train": round(train_seconds, 3),
                        "validation": round(validation_seconds, 3),
                        "checkpoint_save": round(checkpoint_save_seconds, 3),
                        "epoch": round(epoch_seconds, 3),
                        "elapsed": round(elapsed_seconds, 3),
                    },
                    "throughput_examples_per_second": {
                        "image_text": round(
                            train_metrics.get("image_examples_seen", len(train_records))
                            / max(train_seconds, 1e-12),
                            3,
                        ),
                        "romanized_text_pairs": round(
                            train_metrics.get("text_pair_examples_seen", 0)
                            / max(train_seconds, 1e-12),
                            3,
                        ),
                    },
                    "checkpoint": {
                        "path": str(epoch_checkpoint_path) if epoch_checkpoint_path else None,
                        "sha256": epoch_checkpoint_sha256,
                        "size_bytes": epoch_checkpoint_size_bytes,
                    },
                    "cuda_memory": cuda_memory,
                    "gpu_usage": epoch_gpu,
                }
            )
            run_metadata["per_epoch_metrics"] = epoch_records
            run_metadata["latest_epoch"] = epoch
            run_metadata["best_epoch"] = best_epoch
            run_metadata["best_validation_mean_recall"] = best_recall
            if best_checkpoint_path is not None:
                run_metadata["best_checkpoint"] = {
                    "path": str(best_checkpoint_path),
                    "sha256": best_checkpoint_sha256,
                }
            metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    total_elapsed_seconds = time.perf_counter() - run_started
    gpu_usage = gpu_sampler.stop()
    run_metadata["resources"] = {
        "total_elapsed_seconds": round(total_elapsed_seconds, 3),
        "total_elapsed_minutes": round(total_elapsed_seconds / 60.0, 3),
        "setup_elapsed_seconds": round(training_started - run_started, 3),
        "training_loop_elapsed_seconds": round(time.perf_counter() - training_started, 3),
        "cuda_memory": cuda_memory_summary(device),
        "gpu_usage": gpu_usage,
    }
    run_metadata["status"] = "complete"
    run_metadata["per_epoch_metrics"] = epoch_records
    run_metadata["best_epoch"] = best_epoch
    run_metadata["best_validation_mean_recall"] = best_recall
    if best_checkpoint_path is not None:
        run_metadata["best_checkpoint"] = {
            "path": str(best_checkpoint_path),
            "sha256": best_checkpoint_sha256 or sha256_file(best_checkpoint_path),
        }
    metadata_path.write_text(json.dumps(run_metadata, indent=2), encoding="utf-8")
    print(f"Run metadata saved -> {metadata_path}")
    print(
        "Run resources:",
        json.dumps(run_metadata["resources"], ensure_ascii=False),
    )


if __name__ == "__main__":
    main()
