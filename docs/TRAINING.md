# Training Guide

## Current training boundary

The checked-in `data/manifest.jsonl` has ten synthetic image–caption records: eight train, one validation, and one test. It is for pipeline checks. The five reported epochs in `logs/stage1_metrics.csv` each show 100% recall on the one-item validation split, so those numbers cannot estimate model quality.

Do not start large-scale training from this fixture. Do not use `data/hf_downloads/xm3600_bn` for training; keep XM3600 held out for evaluation and record the annotation and image licenses separately.

## Tokenizer and pretrained backbones

For a scratch smoke test, `BanglaMorphTokenizer` uses deterministic hashed word IDs. This gives stable IDs but has collisions and no learned subword semantics. It is not a research tokenizer.

When `pretrained_text_name_or_path` is set, use the matching tokenizer from that same model. Stage 1 already passes this setting; the generic `train.py` and VQA entry point do too. The image processor and model revision, tokenizer revision, and license must be recorded with each run. Pretrained encoders may be used as initialization or baselines; they do not by themselves establish an independently trained BanglaCLIP model.

For the full aligned multilingual foundation, use `configs/model/pretrained_jina_clip_v2.yaml` and install `.[jina-clip]`. This profile freezes the bfloat16 foundation and tunes small BanglaCLIP residual adapters with symmetric multi-positive CLIP loss. Per-epoch checkpoints contain adapter and temperature weights plus the foundation model ID, instead of repeating the large frozen backbone. It enables custom Transformers code and the upstream model is non-commercially licensed; see the README before use. This new path has not yet been benchmarked.

## Small smoke run

```bash
python -m pip install -e ".[dev]"
python train.py --config configs/model/nano.yaml --dry-run --steps 1
```

This runs synthetic tensors through forward, loss, and gradient flow. It is not a quality experiment.

## Short GPU run with per-epoch metrics

```powershell
python scripts/train_stage1.py --config configs/model/nano.yaml `
  --manifest data/manifest.jsonl --epochs 2 --batch-size 4 --grad-accum 1 `
  --seed 17 --device cuda --log-csv logs/rtx5070-nano-2epoch.csv
```

The runner writes one CSV row per epoch and a matching `.run.json` record. Each row includes train/validation time, throughput, CUDA peak allocated/reserved memory, sampled device GPU/VRAM/power, AMP precision mode, and bidirectional retrieval Recall@K, Precision@K, macro Recall@K, F1@K, and top-1 accuracy. With the checked-in fixture, validation has one image and one caption, so the scores only check the evaluation pipeline; they are not model-quality measurements.

The same runner logs `loss_clip` for the pretrained aligned-CLIP objective and `loss_siglip` for the scratch/custom-tower objective. Retrieval and classification evaluation methods, including the Bangla prompt-ensemble evaluator, are described in [Experiments and release](EXPERIMENTS_AND_RELEASE.md#openai-clip-evaluation-methods-for-banglaclip).

## Controlled research run

Before training, create a versioned manifest with image provenance, caption language, source license, image attribution, stable content hashes, and a group-aware train/validation/test split. Remove exact and near duplicates before splitting. Fit or select the tokenizer using training data only. Keep benchmark test captions and images out of training and model selection.

Begin with a conventional dual-encoder baseline and a Nano or Small profile. Record random seed, code revision, data manifest hash, model and tokenizer revisions, batch size, optimizer, scheduler, hardware, precision, elapsed time, checkpoint hash, and evaluation script version. Compare each proposed component with a parameter- and data-matched ablation. Repeat runs with multiple seeds before making an improvement claim.

## Dataset licensing status

The dataset directory contains an example source registry, not permission to download or redistribute its contents. See `research/bangla_multimodal_landscape.md` for verified source-level terms and unresolved image rights. Do not train on a source marked **hold** until the dataset-specific terms have been checked.

## Scaling

The five YAML profiles are shape definitions. Their runtime memory, speed, and achievable batch size have not been measured in this environment. Establish a measured Nano/Small baseline and use an external GPU plan for Base, Large, or XL. Do not launch a costly run without an approved budget and a reproducible acceptance plan.
