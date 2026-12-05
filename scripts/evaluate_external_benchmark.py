"""Evaluate BanglaCLIP on local retrieval or semantic-similarity benchmark manifests."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import platform
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

import torch
import torch.nn.functional as F
from PIL import Image

REPO_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(REPO_ROOT))

from banglaclip import BanglaCLIPModel
from banglaclip.evaluation.metric_suites import (
    compute_retrieval_at_cutoffs,
    compute_retrieval_at_fractions,
    compute_spearman_correlation,
)
from banglaclip.utilities.telemetry import (
    GpuUsageSampler,
    cuda_memory_summary,
    hardware_summary,
)


def sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as file_obj:
        for chunk in iter(lambda: file_obj.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def sha256_bundle(model_dir: Path) -> dict[str, object]:
    digest = hashlib.sha256()
    count = 0
    for path in sorted(candidate for candidate in model_dir.rglob("*") if candidate.is_file()):
        digest.update(path.relative_to(model_dir).as_posix().encode("utf-8"))
        digest.update(b"\0")
        digest.update(bytes.fromhex(sha256_file(path)))
        count += 1
    return {"sha256": digest.hexdigest(), "file_count": count}


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    rows: list[dict[str, Any]] = []
    with path.open(encoding="utf-8") as file_obj:
        for line_number, line in enumerate(file_obj, start=1):
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except json.JSONDecodeError as exc:
                raise ValueError(f"Invalid JSON in {path}, line {line_number}: {exc}") from exc
            if not isinstance(row, dict):
                raise TypeError(f"Expected a JSON object in {path}, line {line_number}.")
            rows.append(row)
    if not rows:
        raise ValueError(f"No records found in {path}.")
    return rows


def select_split(rows: list[dict[str, Any]], split: str) -> list[dict[str, Any]]:
    if any("split" in row for row in rows):
        rows = [row for row in rows if row.get("split") == split]
    if not rows:
        raise ValueError(f"No records found for split '{split}'.")
    return rows


def resolve_device(requested: str) -> torch.device:
    if requested == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        mps = getattr(torch.backends, "mps", None)
        if mps is not None and mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    if requested == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA was requested, but PyTorch does not see an available CUDA device.")
    return torch.device(requested)


def encode_texts(model: BanglaCLIPModel, texts: list[str], batch_size: int, dim: int | None) -> torch.Tensor:
    if any(not isinstance(text, str) or not text.strip() for text in texts):
        raise ValueError("Every text record must contain a non-empty string.")
    chunks = [model.encode_texts(texts[index : index + batch_size], batch_size=batch_size, dim=dim).float().cpu()
              for index in range(0, len(texts), batch_size)]
    return torch.cat(chunks, dim=0)


def encode_images(
    model: BanglaCLIPModel,
    records: list[dict[str, Any]],
    manifest_path: Path,
    batch_size: int,
    dim: int | None,
) -> torch.Tensor:
    chunks: list[torch.Tensor] = []
    for start in range(0, len(records), batch_size):
        images: list[Image.Image] = []
        try:
            for row in records[start : start + batch_size]:
                relative = row.get("image")
                if not isinstance(relative, str) or not relative:
                    raise ValueError("Image-corpus records require an 'image' path.")
                image_path = Path(relative)
                if not image_path.is_absolute():
                    image_path = manifest_path.parent / image_path
                with Image.open(image_path) as source:
                    images.append(source.convert("RGB"))
            chunks.append(model.encode_images(images, batch_size=len(images), dim=dim).float().cpu())
        finally:
            for image in images:
                image.close()
    return torch.cat(chunks, dim=0)


def evaluate_retrieval(
    model: BanglaCLIPModel,
    queries_path: Path,
    corpus_path: Path,
    qrels_path: Path,
    split: str,
    corpus_modality: str,
    batch_size: int,
    dim: int | None,
) -> dict[str, object]:
    queries = select_split(read_jsonl(queries_path), split)
    corpus = select_split(read_jsonl(corpus_path), split)
    qrels = read_jsonl(qrels_path)
    if any("split" in row for row in qrels):
        qrels = select_split(qrels, split)

    query_ids = [str(row.get("id", "")) for row in queries]
    corpus_ids = [str(row.get("id", "")) for row in corpus]
    if any(not identity for identity in query_ids + corpus_ids):
        raise ValueError("Query and corpus records must have non-empty 'id' fields.")
    if len(set(query_ids)) != len(query_ids) or len(set(corpus_ids)) != len(corpus_ids):
        raise ValueError("Query IDs and corpus IDs must be unique within the selected split.")

    query_embeds = encode_texts(model, [row.get("text", "") for row in queries], batch_size, dim)
    if corpus_modality == "text":
        corpus_embeds = encode_texts(model, [row.get("text", "") for row in corpus], batch_size, dim)
    else:
        corpus_embeds = encode_images(model, corpus, corpus_path, batch_size, dim)
    query_embeds = F.normalize(query_embeds.to(model.device), dim=-1)
    corpus_embeds = F.normalize(corpus_embeds.to(model.device), dim=-1)

    query_position = {identity: index for index, identity in enumerate(query_ids)}
    corpus_position = {identity: index for index, identity in enumerate(corpus_ids)}
    relevance = torch.zeros((len(query_ids), len(corpus_ids)), dtype=torch.float32)
    for row in qrels:
        query_id, corpus_id = str(row.get("query_id", "")), str(row.get("document_id", ""))
        if query_id not in query_position or corpus_id not in corpus_position:
            continue
        try:
            score = float(row.get("relevance", 0))
        except (TypeError, ValueError) as exc:
            raise ValueError("Each qrel 'relevance' must be numeric.") from exc
        if not math.isfinite(score) or score < 0:
            raise ValueError("Qrel relevance must be a finite, non-negative number.")
        target = (query_position[query_id], corpus_position[corpus_id])
        relevance[target] = max(relevance[target].item(), score)
    similarities = query_embeds @ corpus_embeds.t()
    relevance = relevance.to(device=model.device)
    metrics = {
        **compute_retrieval_at_cutoffs(similarities, relevance, cutoffs=(5, 10)),
        **compute_retrieval_at_fractions(similarities, relevance, fractions=(0.05, 0.10)),
    }
    return {
        "task": "retrieval",
        "split": split,
        "query_modality": "text",
        "corpus_modality": corpus_modality,
        "num_queries": len(queries),
        "num_documents": len(corpus),
        "metrics": metrics,
    }


def evaluate_sts(
    model: BanglaCLIPModel,
    pairs_path: Path,
    split: str,
    batch_size: int,
    dim: int | None,
) -> dict[str, object]:
    pairs = select_split(read_jsonl(pairs_path), split)
    text_a = [row.get("text_a", "") for row in pairs]
    text_b = [row.get("text_b", "") for row in pairs]
    if any(not isinstance(text, str) or not text.strip() for text in text_a + text_b):
        raise ValueError("Each STS record needs non-empty 'text_a' and 'text_b' strings.")
    try:
        reference = [float(row["score"]) for row in pairs]
    except (KeyError, TypeError, ValueError) as exc:
        raise ValueError("Each STS record needs a numeric 'score'.") from exc
    if not all(math.isfinite(value) for value in reference):
        raise ValueError("STS reference scores must be finite.")
    embeds_a = F.normalize(encode_texts(model, text_a, batch_size, dim).to(model.device), dim=-1)
    embeds_b = F.normalize(encode_texts(model, text_b, batch_size, dim).to(model.device), dim=-1)
    predicted = (embeds_a * embeds_b).sum(dim=-1).float().cpu().tolist()
    return {
        "task": "semantic_textual_similarity",
        "split": split,
        "num_pairs": len(pairs),
        "metrics": compute_spearman_correlation(predicted, reference),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Run standard retrieval/STS metrics on local benchmark manifests.")
    parser.add_argument("--model-dir", type=Path, required=True)
    parser.add_argument("--task", choices=("retrieval", "sts"), required=True)
    parser.add_argument("--benchmark-name", default="custom", help="Dataset or benchmark label stored in the report.")
    parser.add_argument("--split", default="test")
    parser.add_argument("--batch-size", type=int, default=16)
    parser.add_argument("--dim", type=int, default=None, help="Matryoshka embedding width; defaults to the model's largest width.")
    parser.add_argument("--device", choices=("auto", "cpu", "cuda", "mps"), default="auto")
    parser.add_argument("--queries", type=Path)
    parser.add_argument("--corpus", type=Path)
    parser.add_argument("--qrels", type=Path)
    parser.add_argument("--corpus-modality", choices=("text", "image"), default="text")
    parser.add_argument("--pairs", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.batch_size < 1:
        parser.error("--batch-size must be positive.")
    if not args.model_dir.is_dir():
        parser.error(f"--model-dir must be an exported model directory: {args.model_dir}")
    if args.task == "retrieval" and any(path is None for path in (args.queries, args.corpus, args.qrels)):
        parser.error("Retrieval requires --queries, --corpus, and --qrels JSONL files.")
    if args.task == "sts" and args.pairs is None:
        parser.error("STS requires --pairs JSONL.")

    started = time.perf_counter()
    started_at = datetime.now(timezone.utc).isoformat()
    device = resolve_device(args.device)
    load_started = time.perf_counter()
    model = BanglaCLIPModel.from_pretrained(args.model_dir)
    load_seconds = time.perf_counter() - load_started
    model.to(device)
    model.eval()
    if args.dim is not None and args.dim not in model.config.matryoshka_dims:
        parser.error(f"--dim {args.dim} is not supported by this model: {model.config.matryoshka_dims}")
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    sampler = GpuUsageSampler(device)
    sampler.start()
    eval_started = time.perf_counter()
    if args.task == "retrieval":
        result = evaluate_retrieval(
            model, args.queries, args.corpus, args.qrels, args.split, args.corpus_modality, args.batch_size, args.dim
        )
        input_paths = {"queries": args.queries, "corpus": args.corpus, "qrels": args.qrels}
    else:
        result = evaluate_sts(model, args.pairs, args.split, args.batch_size, args.dim)
        input_paths = {"pairs": args.pairs}
    if device.type == "cuda":
        torch.cuda.synchronize(device)
    eval_seconds = time.perf_counter() - eval_started
    gpu_usage = sampler.stop()
    cuda_memory = cuda_memory_summary(device)

    report: dict[str, object] = {
        "benchmark_name": args.benchmark_name,
        "model": {"directory": str(args.model_dir.resolve()), "bundle_sha256": sha256_bundle(args.model_dir),
                  "embedding_dim": args.dim or model.default_dim, "config": dict(model.config.__dict__)},
        "datasets": {key: {"path": str(path.resolve()), "sha256": sha256_file(path)}
                     for key, path in input_paths.items()},
        "result": result,
        "timing": {"started_at_utc": started_at, "model_load_seconds": round(load_seconds, 3),
                   "evaluation_seconds": round(eval_seconds, 3),
                   "benchmark_command_wall_seconds": round(time.perf_counter() - started, 3)},
        "runtime": {"python": platform.python_version(), "torch": torch.__version__,
                    "platform": platform.platform(), "device": str(device),
                    "device_name": torch.cuda.get_device_name(device) if device.type == "cuda" else str(device),
                    "cuda_runtime_version": torch.version.cuda, "torch_num_threads": torch.get_num_threads()},
        "resources": {"hardware": hardware_summary(device), "cuda_memory": cuda_memory, "gpu_usage": gpu_usage},
    }
    if device.type == "cuda":
        report["cuda_peak_allocated_bytes"] = cuda_memory["peak_allocated_bytes"]
        report["cuda_peak_reserved_bytes"] = cuda_memory["peak_reserved_bytes"]
    else:
        report["cuda_peak_allocated_bytes"] = None
        report["cuda_peak_reserved_bytes"] = None
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved benchmark report -> {args.output}")
    print(f"Benchmark elapsed: {report['timing']['benchmark_command_wall_seconds']} seconds")


if __name__ == "__main__":
    main()
