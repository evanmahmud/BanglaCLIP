# Repository Assessment

Assessment date: 2026-12-04. Scope: the BanglaCLIP workspace and its `bangla-clip` source directory.

## Layout and reusable work

The source project already contains a Python package, dual-encoder model, image and text towers, projection and alignment modules, tokenizer, contrastive objectives, dataset manifest pipeline, benchmark helpers, SDK, CLI, training scripts, YAML profiles, tests, and staged VLM examples. The `research/`, `docs/`, and `examples/` folders are useful and were retained.

The local assets include a ten-row synthetic manifest, an XM3600 Bengali evaluation download, a 42.7M-parameter MPS artifact, and epoch checkpoint files. These are experimental artifacts. Their complete data lineage and evaluation provenance are not recorded, so they are not release candidates. They were retained rather than deleted.

## Findings that change the research plan

1. The standalone tokenizer previously used Python `hash()`, which changes across processes. That made its token IDs incompatible across training and reload. It now uses stable BLAKE2 IDs; the fallback remains unsuitable for real representation learning because it hashes whole whitespace-delimited words and has collisions.
2. The character CNN previously returned convolution bias for all-zero special and padding tokens. It now masks empty character sequences to zero.
3. The text tower’s suffix IDs use a small list of string-ending rules; this is not a morphological parser or root/inflection factorization.
4. The visual path fuses local convolution features with ViT tokens and mixes two depths at one patch resolution. This is not a multi-resolution pyramid, nor is its scene-text performance established.
5. Optimal transport is optional during the model forward pass and is off by default for retrieval. Training opts into it.
6. The pretrained SigLIP/BanglaBERT configs require matching processors and tokenizer revisions. Training entry points now pass the configured text tokenizer path.
7. `logs/stage1_metrics.csv` has five epochs with 100% retrieval on a one-example validation split from a ten-example synthetic fixture. This is a pipeline record, not evidence of generalization.

## Cleanup

Removed disposable `.DS_Store`, `.pytest_cache`, and `__pycache__` entries from the project workspace. Added a project `.gitignore` for caches, downloaded evaluation data, checkpoints, and exported model weights. Retained model/checkpoint files and dataset records for traceability.

## Repository boundary

The BanglaCLIP source is nested in a broader Downloads Git checkout that has no commits and many unrelated files. Work was kept inside this CLIP workspace. This layout should be corrected into a dedicated repository before a public release.

## Environment and validation limits

The current host is an Apple M3 with 16 GiB RAM. Python is 3.15.2; PyTorch, Transformers, and pytest are not installed in the active interpreter. There is no CUDA device. Therefore PyTorch tests and training could not run in that interpreter. See `compute_feasibility.md` for the next validation setup.
