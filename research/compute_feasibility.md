# Compute Feasibility

Assessment date: 2026-12-04.

## Available host

- Apple M3, 10-core GPU, Metal 4, 16 GiB unified memory.
- Python 3.15.2 in the active interpreter.
- PyTorch, Transformers, and pytest are not installed there; MPS availability through PyTorch cannot be confirmed.
- No CUDA device.
- About 15 GiB free disk space at assessment time; the disk was nearly full.

This host is suitable for source editing and, after installing a supported stack, small Nano smoke tests or reduced-batch experiments. It is not evidence that Base/Large/XL training is feasible locally. Installing a large framework stack should use an isolated temporary environment and clean up caches afterwards.

## Known model size evidence

The existing `artifacts/banglaclip_mps/architecture_summary.json` records 42,727,492 parameters for the MPS development profile (384 width, 8 vision layers, 6 text layers). Treat this as a parameter-count record for that artifact, not as validation of training or quality.

For other profiles, this environment has no installed PyTorch to instantiate and count parameters. The `base`, `large`, and `xl` configuration names are shape descriptions only; no measured memory or throughput is available.

## Approximate memory planning

For AdamW full-parameter training, a rough lower bound before activations, temporary workspaces, or input batches is several bytes per parameter for weights, gradients, and optimizer states. BF16 weights with FP32 optimizer states still require substantial additional memory. Vision/text activations, OT cost/plan tensors, and optimizer implementation can dominate. The OT path scales with batch × text tokens × visual patches and should be profiled separately.

Do not convert the rough parameter-based estimate into a promised GPU size. Measure one training step, peak memory, step time, and data-loader throughput at each scale. Use gradient checkpointing, mixed precision, accumulation, or distributed sharding only after baseline measurements.

## Recommended sequence

1. Use a clean Python 3.11–3.13 environment with a PyTorch release supported by the project dependencies; confirm MPS on this host.
2. Run static checks and the complete small test suite.
3. Profile Nano with synthetic inputs, then a small legally cleared data subset.
4. Compare OT on/off and report memory and throughput.
5. Use rented or institutional GPUs for Base/Large only after a data, budget, and runtime plan has been approved.
6. Treat XL as a future distributed systems project until a measured scaling plan exists.
