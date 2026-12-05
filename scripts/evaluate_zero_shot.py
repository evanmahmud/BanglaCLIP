"""Evaluate BanglaCLIP zero-shot classification with cached prompt ensembles."""

from __future__ import annotations

import argparse
import hashlib
import json
import platform
import sys
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from banglaclip import BanglaCLIPModel
from banglaclip.evaluation.zeroshot import BANGLA_PROMPT_TEMPLATES, compute_classification_metrics
from banglaclip.utilities.telemetry import GpuUsageSampler, cuda_memory_summary, hardware_summary


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def hash_model_bundle(model_dir: Path) -> str:
    digest = hashlib.sha256()
    for path in sorted(p for p in model_dir.rglob("*") if p.is_file()):
        digest.update(path.relative_to(model_dir).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
    return digest.hexdigest()


def load_labels(path: Path) -> dict[str, str]:
    payload = json.loads(path.read_text(encoding="utf-8"))
    if isinstance(payload, dict):
        labels = {str(key): str(value) for key, value in payload.items()}
    elif isinstance(payload, list):
        labels = {
            str(row["id"]): str(row["name"])
            for row in payload
            if isinstance(row, dict) and "id" in row and "name" in row
        }
    else:
        raise ValueError("The labels file must be a JSON object or a list of {id, name} records.")
    if not labels:
        raise ValueError("The labels file must define at least one class.")
    return labels


def load_classification_split(manifest_path: Path, split: str) -> list[dict[str, str]]:
    rows: list[dict[str, str]] = []
    with manifest_path.open("r", encoding="utf-8") as file_obj:
        for line_number, line in enumerate(file_obj, start=1):
            if not line.strip():
                continue
            row: Any = json.loads(line)
            if row.get("split") != split:
                continue
            if "image_path" not in row or "label" not in row:
                raise ValueError(f"Manifest row {line_number} needs image_path and label fields.")
            image_path = Path(str(row["image_path"]))
            if not image_path.is_absolute() and not image_path.is_file():
                image_path = manifest_path.parent / image_path
            rows.append({"image_path": str(image_path), "label": str(row["label"])})
    return rows


class LabeledImages(Dataset):
    def __init__(self, rows: list[dict[str, str]], label_to_index: dict[str, int]) -> None:
        self.rows = rows
        self.label_to_index = label_to_index

    def __len__(self) -> int:
        return len(self.rows)

    def __getitem__(self, index: int) -> tuple[Image.Image, int]:
        row = self.rows[index]
        with Image.open(row["image_path"]) as image:
            rgb = image.convert("RGB").copy()
        return rgb, self.label_to_index[row["label"]]


def collate_images(batch: list[tuple[Image.Image, int]]) -> tuple[list[Image.Image], torch.Tensor]:
    images, labels = zip(*batch)
    return list(images), torch.tensor(labels, dtype=torch.long)


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluate BanglaCLIP zero-shot image classification")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--manifest", type=Path, required=True,
                        help="JSONL rows with image_path, label, and split fields")
    parser.add_argument("--labels", type=Path, required=True,
                        help="JSON mapping label IDs to Bangla class names, or [{id,name}, ...]")
    parser.add_argument("--split", type=str, default="test")
    parser.add_argument("--template", action="append", default=None,
                        help="Prompt containing {} for the Bangla class name; repeat to ensemble")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--dim", type=int, default=None,
                        help="Matryoshka embedding dimension; defaults to the largest configured size")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--output", type=Path, default=Path("results/zero_shot_report.json"))
    args = parser.parse_args()

    if args.batch_size < 1 or args.num_workers < 0:
        parser.error("--batch-size must be positive and --num-workers must be non-negative")
    if not args.model_dir.is_dir() or not args.manifest.is_file() or not args.labels.is_file():
        parser.error("--model-dir, --manifest, and --labels must point to existing paths")

    command_started = time.perf_counter()
    if args.device == "auto":
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
        if device.type == "cpu" and getattr(torch.backends, "mps", None) is not None:
            if torch.backends.mps.is_available():
                device = torch.device("mps")
    else:
        device = torch.device(args.device)
    if device.type == "cuda" and not torch.cuda.is_available():
        parser.error("CUDA was requested, but this PyTorch runtime has no available CUDA device.")

    label_names = load_labels(args.labels)
    class_ids = sorted(label_names)
    label_to_index = {label: idx for idx, label in enumerate(class_ids)}
    rows = load_classification_split(args.manifest, args.split)
    if not rows:
        raise RuntimeError(f"No '{args.split}' rows found in {args.manifest}.")
    unknown = sorted({row["label"] for row in rows} - set(label_to_index))
    if unknown:
        raise ValueError(f"Labels missing from --labels mapping: {unknown[:10]}")

    templates = args.template or BANGLA_PROMPT_TEMPLATES
    if any("{}" not in template for template in templates):
        parser.error("Each --template must include {} as the class-name placeholder")

    model_started = time.perf_counter()
    model = BanglaCLIPModel.from_pretrained(args.model_dir).to(device)
    model.eval()
    model_load_seconds = time.perf_counter() - model_started
    dim = args.dim or model.default_dim
    if dim not in model.config.matryoshka_dims:
        parser.error(f"--dim must be one of {model.config.matryoshka_dims}")

    gpu_sampler = GpuUsageSampler(device)
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_sampler.start()
    prompts = [template.format(label_names[class_id]) for class_id in class_ids for template in templates]
    prompt_embeddings = model.encode_texts(prompts, batch_size=args.batch_size, dim=dim)
    class_embeddings = prompt_embeddings.reshape(len(class_ids), len(templates), -1).mean(dim=1)
    class_embeddings = F.normalize(class_embeddings, dim=-1)

    loader = DataLoader(
        LabeledImages(rows, label_to_index),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=args.num_workers,
        collate_fn=collate_images,
        pin_memory=False,
    )
    predictions: list[torch.Tensor] = []
    targets: list[torch.Tensor] = []
    top5_correct = 0
    inference_started = time.perf_counter()
    scale = model.core.logit_scale.exp().clamp(max=100.0)
    with torch.inference_mode():
        for images, batch_targets in loader:
            image_embeddings = model.encode_images(images, batch_size=len(images), dim=dim)
            logits = scale * (image_embeddings @ class_embeddings.t())
            k = min(5, len(class_ids))
            top_indices = logits.topk(k=k, dim=-1).indices.cpu()
            predictions.append(top_indices[:, 0])
            targets.append(batch_targets)
            top5_correct += int((top_indices == batch_targets[:, None]).any(dim=-1).sum().item())
    inference_seconds = time.perf_counter() - inference_started
    gpu_usage = gpu_sampler.stop()
    cuda_memory = cuda_memory_summary(device)

    pred = torch.cat(predictions)
    target = torch.cat(targets)
    metrics = compute_classification_metrics(pred, target, num_classes=len(class_ids))
    metrics["top5_accuracy"] = top5_correct / len(rows) * 100.0
    report: dict[str, Any] = {
        "task": "zero-shot image classification",
        "split": args.split,
        "num_examples": len(rows),
        "num_classes": len(class_ids),
        "class_names": {class_id: label_names[class_id] for class_id in class_ids},
        "prompt_templates": templates,
        "embedding_dim": dim,
        "metrics": metrics,
        "model": {
            "directory": str(args.model_dir.resolve()),
            "bundle_sha256": hash_model_bundle(args.model_dir),
            "config": dict(model.config.__dict__),
        },
        "dataset": {
            "manifest": str(args.manifest.resolve()),
            "manifest_sha256": sha256_file(args.manifest),
            "labels_file": str(args.labels.resolve()),
            "labels_sha256": sha256_file(args.labels),
        },
        "runtime": {
            "python": platform.python_version(),
            "torch": torch.__version__,
            "platform": platform.platform(),
            "device": str(device),
            "hardware": hardware_summary(device),
            "cuda_runtime_version": torch.version.cuda,
            "batch_size": args.batch_size,
            "num_workers": args.num_workers,
        },
        "timing": {
            "model_load_seconds": round(model_load_seconds, 3),
            "inference_seconds": round(inference_seconds, 3),
            "examples_per_second": round(len(rows) / max(inference_seconds, 1e-12), 3),
            "command_wall_seconds": round(time.perf_counter() - command_started, 3),
        },
        "resources": {"cuda_memory": cuda_memory, "gpu_usage": gpu_usage},
    }
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"Saved zero-shot classification report -> {args.output}")


if __name__ == "__main__":
    main()
