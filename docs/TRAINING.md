# Training Guide

## Current training boundary

The checked-in `data/manifest.jsonl` has ten synthetic image–caption records: eight train, one validation, and one test. It is for pipeline checks. The five reported epochs in `logs/stage1_metrics.csv` each show 100% recall on the one-item validation split, so those numbers cannot estimate model quality.

Do not start large-scale training from this fixture. Do not use `data/hf_downloads/xm3600_bn` for training; keep XM3600 held out for evaluation and record the annotation and image licenses separately.

## Tokenizer and pretrained backbones

For a scratch smoke test, `BanglaMorphTokenizer` uses deterministic hashed word IDs. This gives stable IDs but has collisions and no learned subword semantics. It is not a research tokenizer.

When `pretrained_text_name_or_path` is set, use the matching tokenizer from that same model. Stage 1 already passes this setting; the generic `train.py` and VQA entry point do too. The image processor and model revision, tokenizer revision, and license must be recorded with each run. Pretrained encoders may be used as initialization or baselines; they do not by themselves establish an independently trained BanglaCLIP model.

## Small smoke run

```bash
python -m pip install -e ".[dev]"
python train.py --config configs/model/nano.yaml --dry-run --steps 1
```

This runs synthetic tensors through forward, loss, and gradient flow. It is not a quality experiment.

## Timed GPU soak run

Use the timed dry run to check sustained GPU execution and estimate throughput for one fixed model profile and batch size:

```powershell
python train.py --config configs/model/small.yaml --dry-run `
  --duration-seconds 3600 --device cuda --batch-size 4 `
  --output logs/rtx5070-soak-1h.json
```

The timed run uses synthetic tensors, not the image pipeline or a research dataset. It records setup and loop time, steps and examples per second, CUDA peak allocated/reserved memory, and sampled GPU utilization, VRAM, and power. It prints progress once per minute and saves a partial report if interrupted with Ctrl+C. This is a GPU stability/throughput check, not a quality benchmark or a reliable estimate of full-dataset training time. CUDA must be available in the selected Python environment; `--device cuda` fails early rather than falling back to CPU.

## Controlled research run

Before training, create a versioned manifest with image provenance, caption language, source license, image attribution, stable content hashes, and a group-aware train/validation/test split. Remove exact and near duplicates before splitting. Fit or select the tokenizer using training data only. Keep benchmark test captions and images out of training and model selection.

Begin with a conventional dual-encoder baseline and a Nano or Small profile. Record random seed, code revision, data manifest hash, model and tokenizer revisions, batch size, optimizer, scheduler, hardware, precision, elapsed time, checkpoint hash, and evaluation script version. Compare each proposed component with a parameter- and data-matched ablation. Repeat runs with multiple seeds before making an improvement claim.

## Dataset licensing status

The dataset directory contains an example source registry, not permission to download or redistribute its contents. See `research/bangla_multimodal_landscape.md` for verified source-level terms and unresolved image rights. Do not train on a source marked **hold** until the dataset-specific terms have been checked.

## Scaling

The five YAML profiles are shape definitions. Their runtime memory, speed, and achievable batch size have not been measured in this environment. Establish a measured Nano/Small baseline and use an external GPU plan for Base, Large, or XL. Do not launch a costly run without an approved budget and a reproducible acceptance plan.
