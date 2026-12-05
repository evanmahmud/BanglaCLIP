# Selected Dataset Use Plan

The completed 50-epoch Nano pilot used reproducible caps of 512 BanglaLekha train records and 128 validation records, plus 512 BanglaTLit train pairs and 128 validation pairs. The full 3,600-record Bengali XM3600 split was used only for final retrieval evaluation. This pilot started from random initialization and is not a full-data or competitive benchmark; the available BanglaLekha image archive is partial. The new multilingual pretrained configuration has not yet been trained or benchmarked.

## 1. BanglaLekhaImageCaptions v2 — training and development

Use the official Mendeley v2 release for Bengali image-text training and grouped train/validation splits. It provides `captions.json` and an `images.zip`; the dataset record describes 9,154 images and lists CC BY 4.0. The current `Download All` archive in this checkout contains all 9,154 caption rows but its image archive is truncated: only 1,442 complete images were recoverable. The pilot manifest keeps validated image-caption pairs, producing 2,840 records across 1,440 images. This is enough for a short pipeline pilot, but it is not the full BanglaLekha training set. Keep the image source/attribution audit separate from the annotation license and do not put raw images in GitHub. [Mendeley v2 record](https://data.mendeley.com/datasets/rxxch9vw59/2), [version comparison](https://data.mendeley.com/datasets/compare/rxxch9vw59).

Before splitting, deduplicate repeated and near-duplicate images. Check image overlap against XM3600 and remove any matching BanglaLekha records from train/validation so held-out test images cannot leak into training. The BanglaLekha manifest should contain only `train` and `val` rows; use `--test-ratio 0` when preparing it because XM3600 is the final retrieval test.

## 2. XM3600 Bengali — locked retrieval test

Use the official Bengali captions and corresponding image IDs for final image-to-text and text-to-image retrieval evaluation only. XM3600 contains 3,600 geographically diverse images with human captions across 36 languages. Its annotations are CC BY 4.0; retain the official image-attribution file and follow each image's source terms. [Official dataset page](https://google.github.io/crossmodal-3600/), [Google Research announcement](https://research.google/blog/crossmodal-3600-multilingual-reference-captions-for-geographically-diverse-images/).

The local `data/xm3600_bn_test.jsonl` is a 100-record pilot subset. The full official Bengali assets are now downloaded and `data/manifests/xm3600_bn_test.jsonl` contains 3,600 image-caption test records. Use this full manifest only for final evaluation; never use XM3600 for training, tuning, or checkpoint selection.

## 3. BanglaTLit — auxiliary Romanized-Bangla text track

Use BanglaTLit's paired Romanized-Bangla/Bengali sentences in the same training run as BanglaLekha. The trainer encodes both scripts and applies a symmetric text-to-text contrastive alignment loss alongside the image-text loss. Romanized characters have dedicated character IDs in the text encoder. The downloaded CSV uses the columns `text_transliterated` and `text_bengali`; the preparation script creates deterministic, grouped `train`/`val`/`test` splits. The local manifest contains 42,817 unique pairs: only `train` pairs contribute to optimization, while `val` pairs produce separate text-to-text retrieval diagnostics. This does not measure the original generative back-transliteration task. BanglaTLit contains no images. Verify dataset-level and upstream-source terms before redistribution; the repository's software license is not automatically a data license. [ACL Anthology paper and data](https://aclanthology.org/2024.findings-emnlp.859/), [author repository](https://github.com/farhanishmam/BanglaTLit).

## Banglish retrieval gap

All three sources now participate in one coordinated experiment: BanglaLekha and BanglaTLit provide the two training objectives, and XM3600 supplies the final image-text test. XM3600 must stay out of training, validation, and checkpoint selection to preserve a meaningful benchmark score. BanglaTLit improves text-side script alignment but cannot by itself measure image retrieval from natural Banglish captions; that requires human-authored Romanized-Bangla captions paired with separate held-out, rights-cleared images. Keep Romanized Bangla separate from English/Bangla code-mixing.

## Download and recordkeeping

- Store raw downloads under `data/raw/`; these are ignored by Git.
- Store image-text manifests separately under `data/manifests/` and text-only auxiliary data under `data/auxiliary/`; both raw and derived datasets are ignored by Git.
- Record release/version, source URL, checksums, caption license, image license/attribution, preprocessing, split policy, and duplicate audit in each run record.
- Raw downloads and derived manifests are Git-ignored. Current files are `data/raw/banglalekha/v2/`, `data/hf_downloads/banglalekha_v2/`, `data/manifests/banglalekha_v2_train_val.jsonl`, `data/raw/banglatlit/BanglaTLit_train.csv`, `data/auxiliary/banglatlit/pairs.jsonl`, and the full XM3600 assets/manifest. BanglaLekha is partial as described above. No training run has used these external data yet.

## Preparing and running the joint experiment

Rebuild the three local manifests with:

```powershell
python scripts/prepare_bangla_datasets.py --config configs/datasets/banglalekha_v2.json --output data/manifests/banglalekha_v2_train_val.jsonl --val-ratio 0.1 --test-ratio 0 --min-resolution 128
python scripts/prepare_banglatlit_pairs.py --input data/raw/banglatlit/BanglaTLit_train.csv --romanized-column text_transliterated --bengali-column text_bengali
python scripts/prepare_xm3600_manifest.py
```

After preparing the BanglaLekha train/validation manifest and the BanglaTLit pair manifest, run a small three-epoch pilot. The caps make this a short smoke benchmark while keeping a reproducible subset. It saves a full checkpoint after every epoch, along with CSV and JSON telemetry.

```powershell
& .\.venv\Scripts\python.exe scripts\train_stage1.py `
  --config configs\model\nano.yaml `
  --manifest data\manifests\banglalekha_v2_train_val.jsonl `
  --text-pairs-manifest data\auxiliary\banglatlit\pairs.jsonl `
  --text-pair-weight 0.1 `
  --epochs 3 `
  --max-train-records 512 --max-val-records 128 `
  --max-text-pairs 512 --max-text-pair-val 128 `
  --batch-size 8 --grad-accum 1 --seed 17 --device cuda `
  --save-every-epoch `
  --checkpoint-dir checkpoints\joint-small-3epoch `
  --log-csv logs\joint-small-3epoch.csv
```

Each epoch records start/end UTC, training and validation duration, checkpoint save duration/path/hash/size, examples seen, microbatches, optimizer steps, throughput, all bidirectional image-text retrieval metrics at R/P/recall/F1@1/5/10, text-pair validation retrieval diagnostics, sampled GPU utilization/power/VRAM peaks, and CUDA allocated/reserved memory peaks. Files are `logs/joint-small-3epoch.csv`, `logs/joint-small-3epoch.run.json`, and one full `.pt` checkpoint per epoch under `checkpoints/joint-small-3epoch/`.

After reviewing validation, export the best checkpoint and evaluate against the full 3,600-image Bengali XM3600 test. The score remains a partial-data pilot result until the complete BanglaLekha image archive is available.

```powershell
$run = Get-Content logs\joint-small-3epoch.run.json -Raw | ConvertFrom-Json
$bestCheckpoint = $run.best_checkpoint.path
& .\.venv\Scripts\python.exe scripts\export_to_hf.py `
  --checkpoint $bestCheckpoint `
  --output-dir artifacts\joint-small-3epoch
& .\.venv\Scripts\python.exe scripts\evaluate_bench.py `
  --model-dir artifacts\joint-small-3epoch `
  --manifest data\manifests\xm3600_bn_test.jsonl --split test `
  --batch-size 8 --device cuda `
  --output results\xm3600_bn_pilot.json
```
