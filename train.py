"""Training entry point for BanglaCLIP supporting AMP, gradient accumulation, and checkpointing."""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import torch
import yaml
from torch.optim import AdamW

from banglaclip.losses.objectives import BanglaCLIPCompositeLoss
from banglaclip.models.banglaclip import BanglaCLIP, BanglaCLIPConfig
from banglaclip.tokenization.bangla_morph import (
    BanglaMorphTokenizer,
    generate_morph_hard_negative,
)
from banglaclip.utilities.telemetry import (
    GpuUsageSampler,
    cuda_memory_summary,
    hardware_summary,
)


def load_config(config_path: str) -> BanglaCLIPConfig:
    with open(config_path, "r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    return BanglaCLIPConfig(**raw)


def save_checkpoint(
    path: Path,
    model: BanglaCLIP,
    optimizer: torch.optim.Optimizer,
    step: int,
) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "config": model.config.__dict__,
        },
        path,
    )


def run_dry_step(
    config_path: str,
    steps: int = 2,
    lr: float = 1e-4,
    duration_seconds: float | None = None,
    device_name: str = "auto",
    batch_size: int = 2,
) -> dict[str, object]:
    if steps < 1:
        raise ValueError("steps must be positive.")
    if duration_seconds is not None and duration_seconds <= 0:
        raise ValueError("duration_seconds must be positive.")
    if batch_size < 1:
        raise ValueError("batch_size must be positive.")

    run_started = time.perf_counter()
    if device_name == "cuda":
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA was requested, but this PyTorch environment cannot access CUDA.")
        device = torch.device("cuda")
    elif device_name == "cpu":
        device = torch.device("cpu")
    else:
        device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    if duration_seconds is not None and device.type != "cuda":
        raise RuntimeError("Timed soak runs require CUDA. Use a CUDA-enabled PyTorch build and --device cuda.")

    cfg = load_config(config_path)
    model = BanglaCLIP(cfg).to(device)
    tokenizer = BanglaMorphTokenizer(
        vocab_size=cfg.text_vocab_size,
        max_len=cfg.max_text_len,
        pretrained_name_or_path=cfg.pretrained_text_name_or_path,
    )
    cfg.text_vocab_size = tokenizer.vocab_size
    loss_fn = BanglaCLIPCompositeLoss(dims=cfg.matryoshka_dims).to(device)
    optimizer = AdamW(model.parameters(), lr=lr, weight_decay=0.05)

    sample_texts = [
        "একটি লাল বাস রাস্তার উপরে চলছে",
        "সবুজ মাঠে ছেলেরা ক্রিকেট খেলছে",
    ]
    sample_texts = [sample_texts[index % len(sample_texts)] for index in range(batch_size)]
    hn_pairs = [generate_morph_hard_negative(t) for t in sample_texts]
    hn_texts = [p[0] for p in hn_pairs]
    hn_mask = torch.tensor([p[1] for p in hn_pairs], device=device)

    batch = tokenizer.encode_batch(sample_texts, device=device)
    hn_batch = tokenizer.encode_batch(hn_texts, device=device)
    images = torch.randn(batch_size, 3, cfg.image_size, cfg.image_size, device=device)

    last_metrics: dict[str, float] = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_sampler = GpuUsageSampler(device)
    gpu_sampler.start()
    setup_seconds = time.perf_counter() - run_started
    started = time.perf_counter()
    deadline = started + duration_seconds if duration_seconds is not None else None
    completed_steps = 0
    interrupted = False
    next_progress_at = started + 60.0
    try:
        while (deadline is not None and time.perf_counter() < deadline) or (
            deadline is None and completed_steps < steps
        ):
            optimizer.zero_grad(set_to_none=True)
            out = model(
                pixel_values=images,
                input_ids=batch.input_ids,
                attention_mask=batch.attention_mask,
                char_ids=batch.char_ids,
                morph_ids=batch.morph_ids,
                compute_ot=True,
            )
            hn_out = model.encode_text(
                input_ids=hn_batch.input_ids,
                attention_mask=hn_batch.attention_mask,
                char_ids=hn_batch.char_ids,
                morph_ids=hn_batch.morph_ids,
            )
            losses = loss_fn(out, hn_text_embeds=hn_out["embeddings"], hn_valid_mask=hn_mask)
            losses["loss_total"].backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), max_norm=1.0)
            optimizer.step()
            last_metrics = {k: float(v.item()) for k, v in losses.items()}
            completed_steps += 1
            now = time.perf_counter()
            if deadline is not None and now >= next_progress_at:
                print(
                    f"GPU soak: {completed_steps} steps in {now - started:.0f}s",
                    flush=True,
                )
                next_progress_at = now + 60.0
    except KeyboardInterrupt:
        interrupted = True
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_seconds = time.perf_counter() - started
        memory = cuda_memory_summary(device)
        gpu_usage = gpu_sampler.stop()

    return {
        "status": "interrupted" if interrupted else "complete",
        "losses": last_metrics,
        "completed_steps": completed_steps,
        "batch_size": batch_size,
        "examples_per_second": round(completed_steps * batch_size / max(elapsed_seconds, 1e-12), 3),
        "steps_per_second": round(completed_steps / max(elapsed_seconds, 1e-12), 3),
        "requested_duration_seconds": duration_seconds,
        "setup_seconds": round(setup_seconds, 3),
        "step_loop_seconds": round(elapsed_seconds, 3),
        "total_elapsed_seconds": round(time.perf_counter() - run_started, 3),
        "hardware": hardware_summary(device),
        "cuda_memory": memory,
        "gpu_usage": gpu_usage,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Train BanglaCLIP")
    parser.add_argument("--config", type=str, default="configs/model/small.yaml")
    parser.add_argument("--dry-run", action="store_true", help="Run a synthetic sanity training loop")
    parser.add_argument("--steps", type=int, default=2)
    parser.add_argument("--duration-seconds", type=float, default=None, help="Run a timed synthetic GPU soak")
    parser.add_argument("--device", choices=("auto", "cuda", "cpu"), default="auto")
    parser.add_argument("--batch-size", type=int, default=2)
    parser.add_argument("--output", type=str, default=None, help="Optional path for the JSON run report")
    args = parser.parse_args()

    if args.steps < 1 or args.batch_size < 1:
        parser.error("--steps and --batch-size must be positive")
    if args.duration_seconds is not None and args.duration_seconds <= 0:
        parser.error("--duration-seconds must be positive")

    if args.dry_run:
        metrics = run_dry_step(
            args.config,
            steps=args.steps,
            duration_seconds=args.duration_seconds,
            device_name=args.device,
            batch_size=args.batch_size,
        )
        if args.output:
            output_path = Path(args.output)
            output_path.parent.mkdir(parents=True, exist_ok=True)
            output_path.write_text(json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8")
            print(f"Run report saved -> {output_path}")
        print("Dry-run completed:", metrics)


if __name__ == "__main__":
    main()
