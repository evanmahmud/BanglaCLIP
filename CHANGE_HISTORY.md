# Change History

## 2026-12-05 — Add metric suites from multimodal embedding benchmarks

- Added reusable fixed-rank and percentage-rank retrieval metrics (nDCG, recall, and query hit rate), STS Spearman correlation, and paired image-text cosine alignment.
- Extended manifest-based image-caption evaluation to report Recall@5%/10%, nDCG@5%/10%, and cross-modal alignment in both retrieval directions alongside existing Recall@1/5/10.
- Added a local JSONL benchmark runner for text-text and text-image retrieval plus STS, with per-run model/data hashes, timing, and GPU telemetry.
- Documented the Jina Embeddings v4 table task families, metric differences, local data formats, commands, and missing official benchmark data requirements. No external benchmark datasets were downloaded and no official leaderboard claims were added.
- Validation: changed Python files compiled successfully, Ruff passed, and `git diff --check` passed. No dataset benchmark or training run was started.

## 2026-12-05 — Add multilingual pretrained CLIP foundation path

- Added optional Jina CLIP v2 initialization with frozen 512-pixel multilingual image/text towers and zero-initialized BanglaCLIP residual adapters; Matryoshka output sizes follow the foundation model's trained dimensions.
- Added image identity-aware positive pairs to the contrastive loss so multiple captions for the same image are not treated as negatives.
- Matched the pretrained path to a symmetric, multi-positive CLIP softmax objective initialized with the foundation model's temperature; kept the Matryoshka SigLIP objective for scratch models and added per-epoch loss columns.
- Kept per-epoch saving while storing adapter-only checkpoints that reference the frozen foundation by model ID, avoiding repeated multi-gigabyte copies.
- Removed the unused SigLIP/BanglaBERT model configurations and changed the full-pipeline default to the multilingual CLIP configuration. No BanglaBERT text encoder is used in this path.
- Documented upstream custom-code loading and the foundation model's non-commercial license. This configuration has not yet been run or benchmarked; no performance claim is made.
- Added `requests` to the Jina optional dependencies after the first pretrained startup revealed that Transformers' downloaded Jina model code imports it.
- Constrained the Jina optional extra to Transformers 4.x after the installed Transformers 5.26.0 removed the `clip_loss` symbol imported by Jina's remote model code; added an early compatibility check and updated the benchmark install command.

## 2026-12-04 — Add joint three-source BanglaCLIP experiment

- Added joint BanglaLekha image-text and BanglaTLit paired-text training objectives, with XM3600 kept for final held-out retrieval evaluation.
- Added Romanized-Bangla character IDs, a paired-text manifest/preparation workflow, and separate per-epoch text-pair loss and validation retrieval diagnostics. Kept raw and derived corpora out of Git.
- Added reproducible pilot caps, UTC epoch timestamps, per-epoch full-checkpoint saving, checkpoint hashes/sizes/save times, example and optimizer-step counts, and expanded GPU/VRAM telemetry in CSV/JSON logs.
- External corpora have not been downloaded and no training run has used them yet; local data still consists of the ten-record synthetic fixture and 100-record XM3600 pilot.

## 2026-12-04 — Avoid duplicate tied checkpoints

- Keep the existing best checkpoint when a later epoch ties its validation mean recall. This prevents repeated large checkpoint files when the tiny validation fixture produces the same score each epoch.

## 2026-12-04 — Per-epoch GPU and retrieval metrics

- Corrected the run workflow to use a short epoch-based Nano run rather than a timed GPU soak. Restored the fixed-step dry-run CLI and documented the stage-one command.
- Added top-1 retrieval accuracy and bidirectional Precision@K, macro Recall@K, and F1@K while preserving the existing Recall@K and mean-recall values.
- Added per-epoch sampled GPU utilization, device VRAM and power summaries, CUDA peak allocated/reserved memory, and training precision mode to CSV and run metadata.
- The project's `.venv` now reports CUDA 13.2 and `NVIDIA GeForce RTX 5070`; a previous soak report was interrupted after 474 seconds and is kept separate from the requested short run.
- Ran the requested two-epoch Nano check with batch size 4 on the 8-record synthetic train split and one validation record. Total time was **3.060 s**, training-loop time **1.851 s**, and loss changed from **2.61433** to **2.56592**. Training used bfloat16 autocast with float32 parameters; validation ran in float32. Device-wide sampled GPU utilization averaged **9.60%** (peak **17%**), device VRAM peaked at **1724 MiB**, CUDA peak allocated/reserved memory was **416/454 MiB**, and sampled power averaged **32.53 W** (peak **36.94 W**). All validation retrieval scores were 100% on the single validation image, so they are not quality evidence. See the paired CSV and `.run.json` records in `logs/`.
- Validation after the metric changes: **33 tests passed**, Ruff passed, and build verification passed (**68/68** files compiled).

## 2026-12-04 — Private GitHub publication and timed GPU soak option

- Created and pushed the initial source/docs commit to the private `evanmahmud/BanglaCLIP` repository on GitHub. Local checkpoints, downloaded data, and the held-out XM3600 test manifest were excluded by `.gitignore`.
- Added a duration-limited synthetic GPU soak mode to `train.py`, with an explicit CUDA requirement, configurable synthetic batch size, periodic progress, throughput/resource telemetry, and optional JSON output. Documented the command and its limits in the training guide.
- Validation: Ruff passed, `compileall` passed, and a one-step CPU dry run produced its JSON report. The local `.venv` still has CPU-only PyTorch, so the one-hour CUDA command has not been run here; CUDA execution must be verified in the chosen environment before starting it.

## 2026-12-04 — Repository publishing preparation and run telemetry

### README and repository hygiene

- Replaced the brief README with a structured project overview covering the CLIP-style dual encoder, implemented modules, research status, Windows/CUDA smoke check, training/evaluation flow, benchmark methodology, and data/license limits.
- Generalized the Windows setup guide so it no longer contains a personal local directory path.
- Extended `.gitignore` for generated package metadata, downloaded/held-out XM3600 files, curated private data, result outputs, and model weight artifacts.
- Kept the ten synthetic image-caption examples as a pipeline fixture; held-out evaluation files and local checkpoint weights are excluded from the source upload.

### Run telemetry

- Added run timing and throughput fields, hardware/driver identification, CUDA peak allocated/reserved memory, and optional sampled NVIDIA GPU utilization, memory use, and power to smoke, stage-one, and evaluation reports.
- Added telemetry helper coverage. Focused telemetry tests: **4 passed**. Build verification: **68/68 files present and compiled**.
- A prior one-step Nano synthetic dry run completed on CPU with finite losses. It checks tensor flow only and is not a quality result or CUDA validation.
