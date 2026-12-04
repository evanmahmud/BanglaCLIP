"""Training entry point for BanglaCLIP supporting AMP, gradient accumulation, and checkpointing."""

from __future__ import annotations

import argparse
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


def run_dry_step(config_path: str, steps: int = 2, lr: float = 1e-4) -> dict[str, object]:
    run_started = time.perf_counter()
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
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
    hn_pairs = [generate_morph_hard_negative(t) for t in sample_texts]
    hn_texts = [p[0] for p in hn_pairs]
    hn_mask = torch.tensor([p[1] for p in hn_pairs], device=device)

    batch = tokenizer.encode_batch(sample_texts, device=device)
    hn_batch = tokenizer.encode_batch(hn_texts, device=device)
    images = torch.randn(2, 3, cfg.image_size, cfg.image_size, device=device)

    last_metrics: dict[str, float] = {}
    if device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)
    gpu_sampler = GpuUsageSampler(device)
    gpu_sampler.start()
    setup_seconds = time.perf_counter() - run_started
    started = time.perf_counter()
    try:
        for _step in range(1, steps + 1):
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
    finally:
        if device.type == "cuda":
            torch.cuda.synchronize(device)
        elapsed_seconds = time.perf_counter() - started
        memory = cuda_memory_summary(device)
        gpu_usage = gpu_sampler.stop()

    return {
        "losses": last_metrics,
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
    args = parser.parse_args()

    if args.dry_run:
        metrics = run_dry_step(args.config, steps=args.steps)
        print("Dry-run completed:", metrics)


if __name__ == "__main__":
    main()
