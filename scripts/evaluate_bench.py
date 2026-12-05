"""Evaluate a saved BanglaCLIP model and write reproducible retrieval metadata."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path

import torch
from torch.utils.data import DataLoader

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from banglaclip import BanglaCLIPModel
from banglaclip.datasets.pipeline import BanglaImageTextDataset, image_identity_ids
from banglaclip.evaluation.benchmark import compute_retrieval_recall
from banglaclip.evaluation.metric_suites import compute_paired_image_text_metric_suites
from banglaclip.utilities.telemetry import (
    GpuUsageSampler,
    cuda_memory_summary,
    hardware_summary,
)
from scripts.train_stage1 import load_manifest_split


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_model_bundle(model_dir: Path) -> dict[str, object]:
    """Return a stable fingerprint for every file included in the exported model."""
    digest = hashlib.sha256()
    file_count = 0
    for path in sorted(p for p in model_dir.rglob("*") if p.is_file()):
        relative = path.relative_to(model_dir).as_posix()
        digest.update(relative.encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
        file_count += 1
    return {"sha256": digest.hexdigest(), "file_count": file_count}


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but this PyTorch runtime has no available CUDA device.")
    if requested == "mps":
        mps = getattr(torch.backends, "mps", None)
        if mps is None or not mps.is_available():
            raise RuntimeError("MPS was requested, but this PyTorch runtime has no available MPS device.")
    return torch.device(requested)


def synchronize(device: torch.device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    elif device.type == "mps":
        mps = getattr(torch, "mps", None)
        sync = getattr(mps, "synchronize", None) if mps is not None else None
        if callable(sync):
            sync()


def device_name(device: torch.device) -> str:
    if device.type == "cuda":
        return torch.cuda.get_device_name(device)
    if device.type == "mps":
        return "Apple Metal Performance Shaders"
    return platform.processor() or platform.machine() or "CPU"


@torch.inference_mode()
def evaluate_manifest_test(
    model: BanglaCLIPModel,
    manifest_path: Path,
    device: torch.device,
    split: str = "test",
    batch_size: int = 32,
    num_workers: int = 0,
    caption_prefix: str = "",
) -> dict[str, object]:
    records = load_manifest_split(manifest_path, split)
    if not records:
        raise RuntimeError(f"No '{split}' records found in {manifest_path}")
    image_ids = image_identity_ids(records)
    dims = tuple(model.config.matryoshka_dims)
    if not dims:
        raise RuntimeError("The exported model config has no Matryoshka embedding dimensions.")

    dataset = BanglaImageTextDataset(
        records,
        image_size=model.config.image_size,
        pretrained_vision_name_or_path=(
            model.config.pretrained_vision_name_or_path or model.config.pretrained_clip_name_or_path
        ),
        trust_remote_code=model.config.pretrained_trust_remote_code,
    )
    loader = DataLoader(
        dataset,
        batch_size=batch_size,
        shuffle=False,
        num_workers=num_workers,
        pin_memory=device.type == "cuda",
    )

    model.to(device)
    model.eval()
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_sampler = GpuUsageSampler(device)
    gpu_sampler.start()

    image_chunks = {dim: [] for dim in dims}
    text_chunks = {dim: [] for dim in dims}
    image_encode_ms = 0.0
    text_preprocessing_ms = 0.0
    text_encode_ms = 0.0
    evaluation_start = time.perf_counter()

    for pixel_values, captions in loader:
        pixel_values = pixel_values.to(device, non_blocking=device.type == "cuda")
        synchronize(device)
        started = time.perf_counter()
        image_output = model.core.encode_image(pixel_values)
        synchronize(device)
        image_encode_ms += (time.perf_counter() - started) * 1000.0
        image_embeddings = image_output["embeddings"]
        for dim in dims:
            image_chunks[dim].append(image_embeddings[dim].float().cpu())  # type: ignore[index]
        del image_output, image_embeddings

        started = time.perf_counter()
        text_inputs = model.processor(
            text=[f"{caption_prefix}{caption}" for caption in captions],
            return_tensors="pt",
        )
        text_preprocessing_ms += (time.perf_counter() - started) * 1000.0
        text_inputs = {
            key: text_inputs[key].to(device, non_blocking=device.type == "cuda")
            for key in ("input_ids", "attention_mask", "char_ids", "morph_ids")
        }
        synchronize(device)
        started = time.perf_counter()
        text_output = model.core.encode_text(**text_inputs)
        synchronize(device)
        text_encode_ms += (time.perf_counter() - started) * 1000.0
        text_embeddings = text_output["embeddings"]
        for dim in dims:
            text_chunks[dim].append(text_embeddings[dim].float().cpu())  # type: ignore[index]
        del text_output, text_embeddings, text_inputs, pixel_values

    synchronize(device)
    inference_wall_ms = (time.perf_counter() - evaluation_start) * 1000.0
    gpu_usage = gpu_sampler.stop()
    cuda_memory = cuda_memory_summary(device)
    metric_start = time.perf_counter()
    retrieval = {
        str(dim): compute_retrieval_recall(
            torch.cat(image_chunks[dim], dim=0),
            torch.cat(text_chunks[dim], dim=0),
            image_ids=image_ids,
            text_ids=image_ids,
        )
        for dim in dims
    }
    percentage_metrics = {
        str(dim): compute_paired_image_text_metric_suites(
            torch.cat(image_chunks[dim], dim=0),
            torch.cat(text_chunks[dim], dim=0),
            image_ids=image_ids,
            text_ids=image_ids,
        )
        for dim in dims
    }
    metric_compute_ms = (time.perf_counter() - metric_start) * 1000.0

    report: dict[str, object] = {
        "split": split,
        "num_samples": len(records),
        "num_unique_images": len(set(image_ids)),
        "batch_size": batch_size,
        "num_workers": num_workers,
        "caption_prefix": caption_prefix,
        "matryoshka_retrieval": retrieval,
        "percentage_retrieval_and_alignment": percentage_metrics,
        "timing": {
            "image_encoder_ms": round(image_encode_ms, 2),
            "text_preprocessing_ms": round(text_preprocessing_ms, 2),
            "text_encoder_ms": round(text_encode_ms, 2),
            "inference_pipeline_wall_ms": round(inference_wall_ms, 2),
            "metric_compute_ms": round(metric_compute_ms, 2),
            "paired_records_per_second": round(len(records) / max(inference_wall_ms / 1000.0, 1e-12), 3),
        },
    }
    if device.type == "cuda":
        report["cuda_peak_allocated_bytes"] = cuda_memory["peak_allocated_bytes"]
        report["cuda_peak_reserved_bytes"] = cuda_memory["peak_reserved_bytes"]
    else:
        report["cuda_peak_allocated_bytes"] = None
        report["cuda_peak_reserved_bytes"] = None
    report["resources"] = {
        "hardware": hardware_summary(device),
        "cuda_memory": cuda_memory,
        "gpu_usage": gpu_usage,
    }
    return report


def main() -> None:
    parser = argparse.ArgumentParser(description="Run a reproducible BanglaCLIP retrieval benchmark")
    parser.add_argument("--model-dir", type=Path, required=True, help="Exported, trained BanglaCLIP model directory")
    parser.add_argument("--manifest", type=Path, required=True)
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument(
        "--caption-prefix",
        type=str,
        default="",
        help="Optional fixed prefix for every caption; report prefixed and raw runs separately.",
    )
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/bench_report.json"))
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive")
    if args.num_workers < 0:
        parser.error("--num-workers must be non-negative")
    if not args.model_dir.is_dir():
        parser.error(f"--model-dir must be an existing exported model directory: {args.model_dir}")
    if not args.manifest.is_file():
        parser.error(f"--manifest must be an existing JSONL manifest: {args.manifest}")

    command_started = time.perf_counter()
    device = resolve_device(args.device)
    model_load_started = time.perf_counter()
    model = BanglaCLIPModel.from_pretrained(args.model_dir)
    model_load_seconds = time.perf_counter() - model_load_started
    report = evaluate_manifest_test(
        model,
        args.manifest,
        device=device,
        split=args.split,
        batch_size=args.batch_size,
        num_workers=args.num_workers,
        caption_prefix=args.caption_prefix,
    )
    report["model"] = {
        "directory": str(args.model_dir.resolve()),
        "bundle_sha256": hash_model_bundle(args.model_dir),
        "config": dict(model.config.__dict__),
    }
    report["dataset"] = {
        "manifest": str(args.manifest.resolve()),
        "manifest_sha256": sha256_file(args.manifest),
    }
    report["runtime"] = {
        "python": platform.python_version(),
        "torch": torch.__version__,
        "platform": platform.platform(),
        "device": str(device),
        "device_name": device_name(device),
        "cuda_runtime_version": torch.version.cuda,
        "torch_num_threads": torch.get_num_threads(),
    }
    timing = report["timing"]
    if isinstance(timing, dict):
        timing["model_load_seconds"] = round(model_load_seconds, 3)
        timing["benchmark_command_wall_seconds"] = round(time.perf_counter() - command_started, 3)

    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved retrieval benchmark -> {args.output}")


if __name__ == "__main__":
    main()
