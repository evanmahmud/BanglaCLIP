<div align="center">

# BanglaCLIP

### Bangla image–text retrieval, built as a CLIP-style dual encoder

Research code for learning a shared embedding space for Bangla captions and images.

[![Python](https://img.shields.io/badge/Python-3.10%2B-3776AB?logo=python&logoColor=white)](https://www.python.org/)
[![PyTorch](https://img.shields.io/badge/PyTorch-2.2%2B-EE4C2C?logo=pytorch&logoColor=white)](https://pytorch.org/)
[![License](https://img.shields.io/badge/License-Apache--2.0-4C8C4A.svg)](LICENSE)
[![Research status](https://img.shields.io/badge/status-research%20prototype-6B7280.svg)](docs/MODEL_CARD.md)

[Architecture](docs/ARCHITECTURE.md) · [Training](docs/TRAINING.md) · [Benchmarking](docs/BENCHMARKING.md) · [Experiments](docs/EXPERIMENTS_AND_RELEASE.md)

</div>

> [!IMPORTANT]
> **Research prototype.** The repository includes a pretrained multilingual CLIP fine-tuning path and custom scratch towers. Neither BanglaCLIP path has yet been shown to beat a strong baseline on a full, held-out Bangla benchmark. The included ten-example dataset is synthetic and is only for pipeline checks. No released or validated BanglaCLIP checkpoint is provided.

## What it does

BanglaCLIP encodes an image and a Bangla caption independently, then compares their normalized vectors. The design keeps the familiar two-tower contrastive-learning structure of CLIP and adds Bangla-oriented text features, local/global feature routing, and optional fine-grained alignment.

```mermaid
flowchart LR
    I[Image] --> V[Vision tower<br/>patches + local/global blocks]
    V --> VP[Visual pooling and projection]
    T[Bangla or Romanized-Bangla text] --> N[Normalization and tokenizer]
    N --> X[Text tower<br/>graphemes + suffix features]
    X --> TP[Phrase memory, pooling and projection]
    VP --> E[Normalized image embedding]
    TP --> F[Normalized text embedding]
    E --> S[Similarity for retrieval]
    F --> S
    X -. training only .-> OT[Optional token–patch alignment]
    V -. training only .-> OT
```

### Current design

- **Vision:** patch embeddings, a lightweight convolutional stem, routed local and global attention blocks, feature fusion, and attentive pooling.
- **Text:** Unicode normalization, token embeddings, character-CNN and heuristic suffix features, routed Transformer blocks, phrase convolutions, learned memory slots, and attentive pooling.
- **Shared space:** nonlinear projection heads expose nested embedding sizes for compact retrieval.
- **Training objective:** pairwise sigmoid contrastive loss, with optional Sinkhorn token–patch alignment, embedding-uniformity regularization, and rule-generated hard negatives.
- **Backbone options:** scratch-built towers, independent pretrained towers, or a fully aligned multilingual CLIP foundation model with compact residual adapters. Configurations define model shapes; they are not trained checkpoints.

These are hypotheses to test. The hashed offline tokenizer is intended for smoke checks only, and the suffix rules are not a validated Bangla morphological analyzer. See the [architecture notes](docs/ARCHITECTURE.md) for the implementation details and open research questions.

## Quick start: Windows and NVIDIA GPU

Use Python 3.12 and install a CUDA-enabled PyTorch wheel selected for your system from the [official PyTorch installer](https://pytorch.org/get-started/locally/). The RTX 5070 is supported by a compatible CUDA build; verify that PyTorch can see the card before running the smoke check.

```powershell
py -3.12 -m venv .venv
& .\.venv\Scripts\python.exe -m pip install --upgrade pip

# Install the Windows / Pip / Python / CUDA command from the official selector first.
& .\.venv\Scripts\python.exe -m pip install -e ".[dev]"

& .\.venv\Scripts\python.exe -c "import torch; print('PyTorch:', torch.__version__); print('CUDA runtime:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none')"

& .\.venv\Scripts\python.exe train.py `
  --config configs\model\nano.yaml `
  --dry-run `
  --steps 1
```

The dry run uses random tensors and synthetic Bangla text. It checks the forward pass, losses, backward pass, and optimizer step; it does **not** measure retrieval quality. The command reports elapsed time, hardware details, CUDA peak allocated/reserved memory, and sampled NVIDIA utilization/power when `nvidia-smi` is available. If CUDA is unavailable, install the CUDA wheel rather than continuing with a CPU build.

For repository checks:

```powershell
& .\.venv\Scripts\python.exe scripts\verify_build.py
& .\.venv\Scripts\python.exe -m pytest -v tests
```

## Train and evaluate

`scripts/train_stage1.py` is the manifest-based image–text training runner. Start with Nano or Small and a reviewed dataset manifest. For example:

```powershell
& .\.venv\Scripts\python.exe scripts\train_stage1.py `
  --config configs\model\nano.yaml `
  --manifest data\curated\manifest.jsonl `
  --epochs 1 --batch-size 2 --grad-accum 2 `
  --seed 17 --ablation full --device cuda --disable-ot
```

The example is a small pilot command, not a recommended research schedule. The checked-in `data/manifest.jsonl` is a ten-record synthetic fixture (eight train, one validation, one test); do not use it for quality claims. Keep benchmark data out of training and checkpoint selection.

The joint Bangla and Romanized-Bangla protocol trains with BanglaLekha image-caption batches and BanglaTLit text-pair batches in one run. XM3600 stays held out for final image-text retrieval evaluation. See the [three-dataset preparation and run guide](docs/DATASET_USE_PLAN.md) for manifest instructions and a full example.

### Recommended pretrained starting point

For a strong multilingual baseline on the RTX 5070, use the Jina CLIP v2 configuration. It starts from an already aligned multilingual image/text model with 512-pixel images and nested 64–1024 dimensional embeddings. BanglaCLIP freezes that large foundation and trains small zero-initialized residual adapters, which keeps GPU memory and per-epoch checkpoint files much smaller than full fine-tuning. The adapter run can use BanglaLekha and BanglaTLit together; XM3600 remains a held-out evaluation set.

Install the extra runtime libraries and run the manifest-based trainer:

```powershell
& .\.venv\Scripts\python.exe -m pip install --upgrade -e ".[jina-clip]"

& .\.venv\Scripts\python.exe scripts\train_stage1.py `
  --config configs\model\pretrained_jina_clip_v2.yaml `
  --manifest data\manifests\banglalekha_v2_train_val.jsonl `
  --text-pairs-manifest data\auxiliary\banglatlit\pairs.jsonl `
  --epochs 10 --batch-size 4 --grad-accum 4 --lr 0.0003 `
  --seed 17 --device cuda --disable-ot --save-every-epoch
```

Replace the example manifest paths with the manifests produced by the dataset preparation guide. The model weights are downloaded from Hugging Face on first use. This model repository uses custom Transformers code, so the configuration explicitly enables `trust_remote_code`; inspect the upstream publisher and model card before running it. The upstream weights are licensed CC BY-NC 4.0, which does not permit commercial use under that license. The BanglaCLIP source code remains Apache-2.0; review data and upstream model terms separately. The pretrained path has not yet been benchmarked on the local XM3600 split, and no score guarantee is implied.

The stage-one runner records configuration and manifest hashes, per-epoch timing, throughput, device details, peak CUDA allocated/reserved memory, and sampled GPU utilization, VRAM use, and power when available. Missing hardware telemetry is reported as unavailable. See [data and training constraints](docs/TRAINING.md) before using real data.

Export a reviewed checkpoint, then evaluate the exported model on a held-out manifest split:

```powershell
& .\.venv\Scripts\python.exe scripts\export_to_hf.py `
  --checkpoint checkpoints\<run-name>_epoch<best-epoch>.pt `
  --output-dir artifacts\<model-version>

& .\.venv\Scripts\python.exe scripts\evaluate_bench.py `
  --model-dir artifacts\<model-version> `
  --manifest data\curated\manifest.jsonl `
  --split test --batch-size 32 --device cuda `
  --output results\<model-version>-test.json
```

The benchmark reports image-to-text and text-to-image Recall@1/5/10 for each configured embedding size, data/model fingerprints, encoder timing, throughput, and GPU resource telemetry. A meaningful comparison still needs an adequate held-out set, matched baselines, repeated seeds, and uncertainty estimates.

OpenAI CLIP's evaluation included zero-shot classification, frozen-feature linear probes, few-shot transfer, image-text retrieval, and robustness across varied vision tasks. BanglaCLIP currently provides its XM3600 retrieval benchmark and a Bangla prompt-ensemble zero-shot classification command; the broader evaluation protocol and limits are described in [OpenAI CLIP evaluation methods](docs/EXPERIMENTS_AND_RELEASE.md#openai-clip-evaluation-methods-for-banglaclip).

## Research benchmark plan

The first study should compare a conventional CLIP-style dual encoder against the upgraded model using the same data split, preprocessing, training budget, and evaluation code. Then use controlled ablations to measure each proposed component. Report both retrieval directions, multiple independent seeds, confidence intervals, parameter count, throughput, wall-clock time, GPU model and CUDA version, GPU utilization, and peak memory. Add compositional, dialect, cultural, and OCR-focused subsets only when their construction and rights are documented.

The BanglaCLIP retrieval benchmark is distinct from text-only Bangla language-understanding benchmarks. Detailed controls and release criteria are in [Experiments and release](docs/EXPERIMENTS_AND_RELEASE.md).

## Project map

- `banglaclip/models/` — dual encoder, towers, routed blocks, projections, and alignment.
- `banglaclip/datasets/` — manifest loading, validation, deduplication, and split helpers.
- `banglaclip/training/` — losses, optimization, and checkpoint writing.
- `banglaclip/evaluation/` — retrieval and task-specific evaluation helpers.
- `scripts/` — stage-one training, export, evaluation, data preparation, and exploratory VLM stages.
- `scripts/evaluate_zero_shot.py` — prompt-ensemble Bangla zero-shot classification with accuracy, macro-F1, and run telemetry.
- `configs/model/` — Nano through XL architecture profiles.
- `docs/` — architecture, data, experiments, model card, and setup guidance.
- `research/` — literature review, feasibility notes, and architecture hypotheses.
- `CHANGE_HISTORY.md` — dated implementation and validation notes.

## Data, weights, and license

The included manifest and images are synthetic pipeline fixtures. XM3600 files and its held-out manifest are kept out of this source repository; use them only under their applicable terms and keep the final evaluation split held out. Local checkpoints and exported weight files are experimental artifacts with incomplete provenance and are not published here.

The source code is licensed under [Apache-2.0](LICENSE). That license does not grant rights to third-party images, captions, benchmark data, pretrained backbones, or model weights; review each separately before use or redistribution.

## Citation

There is not yet a validated BanglaCLIP model paper to cite. For reproducible use, cite the relevant upstream model and dataset papers listed in [`research/literature_review.md`](research/literature_review.md), and record the exact code, data, tokenizer, and checkpoint versions used.
