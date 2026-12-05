# BanglaCLIP Training and Benchmarking

This guide runs the pretrained BanglaCLIP path on the NVIDIA GPU, records per-epoch metrics and resource use, exports the best checkpoint, and measures retrieval on the held-out Bengali XM3600 set.

## Jina CLIP v2 license and research use

The Jina model card licenses the downloadable weights under [CC BY-NC 4.0](https://huggingface.co/jinaai/jina-clip-v2). That license permits use for noncommercial purposes. Creative Commons defines “NonCommercial” as use not primarily intended for or directed toward commercial advantage or monetary compensation ([license text](https://creativecommons.org/licenses/by-nc/4.0/legalcode.en)).

For this independent research project, the local Jina weights may be used while the work remains noncommercial. Keep the Jina attribution and license with research outputs, and do not describe the Jina weights as Apache-2.0. If the work later becomes tied to a commercial product, paid service, or commercial objective, get permission from Jina or replace the backbone before that use. Dataset and image rights still need their own review.

## How the three datasets are used

The run brings all three dataset sources into one experiment, with the test data kept out of training:

1. **BanglaLekha v2** provides Bangla image-caption batches for training and validation. The local image archive is partial, so results describe only the available images.
2. **BanglaTLit** provides paired Romanized-Bangla and Bengali text batches for an auxiliary text-alignment objective and validation diagnostics. It has no images.
3. **XM3600 Bengali** is the held-out image-caption retrieval benchmark. Keep its full 3,600-record test manifest out of training, validation, prompt selection, and checkpoint choice.

The short pilot below uses deterministic caps of 512 BanglaLekha training records and 128 validation records, plus 512 BanglaTLit training pairs and 128 validation pairs. It is for measuring the new path and checking the end-to-end run; it is not a final leaderboard result.

## RTX 5070 three-epoch pilot

Run these commands in PowerShell from the repository root. They create unique log, checkpoint, model, and report paths for this run. The training runner samples `nvidia-smi` once per second when available and records GPU/VRAM utilization, device memory and power, CUDA peak allocated/reserved memory, elapsed time, throughput, losses, validation metrics, and checkpoint hashes.

```powershell
$ErrorActionPreference = "Stop"
$Python = if (Test-Path ".\.venv\Scripts\python.exe") { ".\.venv\Scripts\python.exe" } else { "python" }
$Run = "jina-clip-pilot-" + (Get-Date -Format "yyyyMMdd_HHmmss")
$LogCsv = "logs\$Run.csv"
$CheckpointDir = "checkpoints\$Run"
$ModelDir = "artifacts\$Run"
$Report = "results\$Run-xm3600-retrieval.json"

$RequiredFiles = @(
  "configs\model\pretrained_jina_clip_v2.yaml",
  "data\manifests\banglalekha_v2_train_val.jsonl",
  "data\auxiliary\banglatlit\pairs.jsonl",
  "data\manifests\xm3600_bn_test.jsonl"
)
foreach ($Path in $RequiredFiles) {
  if (-not (Test-Path $Path)) { throw "Required file is missing: $Path" }
}

# Keep a compatible CUDA-enabled PyTorch install. Jina's remote code needs requests and Transformers 4.x.
& $Python -m pip install --upgrade -e ".[jina-clip]"
if ($LASTEXITCODE -ne 0) { throw "Dependency installation failed." }

nvidia-smi
& $Python -c "import torch; print('PyTorch:', torch.__version__); print('CUDA:', torch.version.cuda); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'unavailable'); assert torch.cuda.is_available(), 'CUDA is required for this run'"
if ($LASTEXITCODE -ne 0) { throw "PyTorch cannot use CUDA. Stop and install the matching CUDA-enabled PyTorch build." }

$RunClock = [System.Diagnostics.Stopwatch]::StartNew()
& $Python scripts\train_stage1.py `
  --config configs\model\pretrained_jina_clip_v2.yaml `
  --manifest data\manifests\banglalekha_v2_train_val.jsonl `
  --text-pairs-manifest data\auxiliary\banglatlit\pairs.jsonl `
  --text-pair-weight 0.1 `
  --epochs 3 `
  --max-train-records 512 --max-val-records 128 `
  --max-text-pairs 512 --max-text-pair-val 128 `
  --batch-size 4 --grad-accum 4 --lr 0.0003 `
  --seed 17 --device cuda --disable-ot --save-every-epoch `
  --checkpoint-dir $CheckpointDir `
  --log-csv $LogCsv
if ($LASTEXITCODE -ne 0) { throw "Training failed. Check the run CSV/JSON and terminal error before retrying." }

# Export the checkpoint with the best BanglaLekha validation retrieval score.
$MetadataPath = $LogCsv -replace '\.csv$', '.run.json'
$RunInfo = Get-Content $MetadataPath -Raw | ConvertFrom-Json
if ($RunInfo.status -ne "complete" -or -not $RunInfo.best_checkpoint) {
  throw "Run metadata does not contain a completed run and best checkpoint: $MetadataPath"
}
$BestCheckpoint = $RunInfo.best_checkpoint.path
if (-not (Test-Path $BestCheckpoint)) { throw "Best checkpoint is missing: $BestCheckpoint" }

& $Python scripts\export_to_hf.py --checkpoint $BestCheckpoint --output-dir $ModelDir
if ($LASTEXITCODE -ne 0) { throw "Checkpoint export failed." }

# Final evaluation uses the full XM3600 Bengali test set, never the training manifest.
& $Python scripts\evaluate_bench.py `
  --model-dir $ModelDir `
  --manifest data\manifests\xm3600_bn_test.jsonl `
  --split test --batch-size 4 --device cuda `
  --output $Report
if ($LASTEXITCODE -ne 0) { throw "XM3600 retrieval evaluation failed." }

$RunClock.Stop()
"Overall elapsed time (training + export + evaluation): $($RunClock.Elapsed)"
"Training CSV: $LogCsv"
"Run metadata: $MetadataPath"
"Checkpoints: $CheckpointDir"
"Exported model: $ModelDir"
"XM3600 report: $Report"
nvidia-smi
```

The Transformers 4.x constraint is needed because Jina's remote modeling code imports `clip_loss` from the Transformers CLIP module, an API no longer exported by Transformers 5.x. The checkpoints for this frozen-foundation configuration contain the trainable adapters and temperature weights plus the foundation model reference; they do not copy the full foundation into each epoch checkpoint. Exporting the selected checkpoint downloads/reconstructs the foundation if it is not already cached.

## What the run reports

- **Each epoch:** total and CLIP loss, auxiliary BanglaTLit alignment loss, BanglaLekha validation retrieval metrics in both directions, text-pair validation diagnostics, training/validation/checkpoint time, examples and optimizer steps, throughput, checkpoint path/hash/size, sampled GPU utilization, VRAM, power, and CUDA peak memory.
- **Run metadata:** dataset/config hashes, hardware and software details, total elapsed time, best validation epoch, and checkpoint hash.
- **XM3600 report:** image-to-text and text-to-image Recall@1/5/10 across configured embedding dimensions, dataset/model hashes, timing, throughput, and GPU/VRAM telemetry.

Files use the timestamped run name, for example `logs/jina-clip-pilot-<timestamp>.csv`, `logs/jina-clip-pilot-<timestamp>.run.json`, and checkpoints under `checkpoints/jina-clip-pilot-<timestamp>/`.

## Scale to a longer experiment

After reviewing the pilot logs and confirming that the run completes, rerun with a new timestamp and remove the four `--max-*` caps to use all available BanglaLekha and BanglaTLit training/validation rows. Increase `--epochs` only after measuring the pilot duration and checking GPU memory. Keep the seed, data manifests, model revision, batch settings, and evaluation protocol recorded for every comparison. A research claim should use repeated seeds and confidence intervals; the three-epoch pilot alone is not enough.

The zero-shot classification command is separate and requires a labeled Bangla image-classification manifest and class-name mapping. Retrieval datasets do not supply those class labels. Linear-probe and few-shot classification also require a labeled classification split; see [OpenAI CLIP evaluation methods](EXPERIMENTS_AND_RELEASE.md#openai-clip-evaluation-methods-for-banglaclip).

## Metrics from the Jina Embeddings v4 benchmark tables

The supplied tables compare embedding models on different tasks. A score is meaningful only with its task, split, metric, and cutoff: for example, 80 on Recall@5% is not the same measurement as 80 on nDCG@10 or Spearman correlation. The paper's summary table averages results within benchmark suites; it does not put all tasks on one shared scale.

| Track in the tables | What is being tested | Metric used in the paper | BanglaCLIP input mode |
| --- | --- | --- | --- |
| CLIPB (Flickr30K, MSCOCO Captions, Crossmodal3600, XTD10) | Match a text query to its paired image across a gallery | Recall@5% of the gallery | Text query → image gallery |
| JVDR / Jina VDR and ViDoRe | Find the page or visual document that answers a text query | nDCG@5 in the paper's aggregate | Text query → page-image gallery; OCR/text extraction baselines require separate inputs |
| MTEB / MMTEB retrieval, MTEB-en, MTEB-CoIR, LongEmbed | Text search, multilingual search, code search, or long-document search | nDCG@10 in the paper's aggregate | Text query → text/code/document gallery |
| STS (English and multilingual) | Rank sentence pairs according to human similarity judgments | Spearman correlation, shown as a percentage | Text pair → cosine similarity |
| Cross-modal alignment (Table A10) | Average cosine similarity of matched image and text embeddings | Mean paired cosine similarity (not accuracy) | Matched image–text pairs |

The appendices also break results down by dataset, language, and domain (for example Wikimedia Commons, GitHub README, Tweet Stock, and Airbnb retrieval). These are retrieval tasks that use the same nDCG/Recall family, but they need their own official data and query relevance judgments. A leaderboard value from a screenshot is a result for the named model and benchmark; it is not a BanglaCLIP result. Table A10's cross-modal alignment numbers use 1,000 random examples from Flickr30K, MSCOCO, and CIFAR-100; our paired-manifest report averages all matched pairs supplied to it, so reproduce A10 only with the same 1,000-example sampling protocol and datasets.

### What is implemented

- `scripts/evaluate_bench.py` still evaluates the project's paired image–caption manifest and reports the established Recall@1/5/10 metrics. It now also reports bidirectional hit rate/recall/nDCG at 5% and 10% of the candidate gallery plus mean, median, and standard deviation of paired image–text cosine similarity.
- `scripts/evaluate_external_benchmark.py` evaluates prepared local retrieval manifests with nDCG/recall/hit rate at fixed ranks 5 and 10 **and** at 5% and 10% of the gallery. It supports text-query/text-gallery tracks such as MTEB, MMTEB, CoIR, LongEmbed, and README retrieval, and text-query/image-gallery tracks such as CLIPB, JVDR, ViDoRe, and visual Wikimedia retrieval.
- The same script evaluates STS pair files and reports Spearman rho and rho × 100, matching the table's percentage display.
- The evaluators write JSON reports with model and manifest hashes, runtime details, wall time, sampled GPU/VRAM/power telemetry, and CUDA peak allocated/reserved memory where available.

These are metric and input-format implementations; official benchmark data is not bundled or downloaded by these commands. Prepare each suite's official split and relevance judgments according to its license and original protocol, then normalize it to the JSONL formats below. The runner exposes fixed-rank and percentage-rank variants because published tasks use different cutoffs; use the precise one in each benchmark's protocol. We have not claimed official MTEB, COIR, LongEmbed, JVDR, or ViDoRe results until their exact datasets, splits, and protocol settings are supplied and run. LongEmbed scores also depend on the model's configured maximum text length; short CLIP text context may limit that track.

### Local retrieval manifest format

All three files are JSON Lines (`.jsonl`). IDs must be unique in their respective query/corpus file, and each query needs at least one positive qrel. Include `split` on rows if a file contains multiple splits. Relative image paths are resolved from the corpus JSONL's directory.

`queries.jsonl`:

```json
{"id":"q1","text":"একটি লাল ফুলের ছবি","split":"test"}
```

`corpus.jsonl` for text retrieval (use `text` for full documents or code):

```json
{"id":"d1","text":"লাল ফুলের বর্ণনা","split":"test"}
```

`corpus.jsonl` for image or visual-document retrieval:

```json
{"id":"d1","image":"images/page-001.png","split":"test"}
```

`qrels.jsonl` uses graded or binary relevance (`0` means not relevant):

```json
{"query_id":"q1","document_id":"d1","relevance":1,"split":"test"}
```

For MTEB/MMTEB/CoIR/LongEmbed-style text retrieval:

```powershell
& $Python scripts\evaluate_external_benchmark.py `
  --task retrieval --benchmark-name "MTEB task name" `
  --model-dir $ModelDir --queries data\benchmark\queries.jsonl `
  --corpus data\benchmark\corpus.jsonl --qrels data\benchmark\qrels.jsonl `
  --corpus-modality text --split test --batch-size 16 --device cuda `
  --output results\mteb-task.json
```

For CLIPB, JVDR, or ViDoRe-style text-to-image retrieval, use the same command with `--corpus-modality image` and a corpus file whose rows contain local `image` paths. The report includes both fixed-rank and percentage-rank metrics. To match a published metric, use the exact dataset split, query direction, and cutoff specified by that benchmark.

### STS input and command

`sts-pairs.jsonl` contains the two sentences and their gold similarity score (any consistent numeric scale is accepted):

```json
{"text_a":"আমি বই পড়ি","text_b":"আমি একটি বই পড়ছি","score":4.5,"split":"test"}
```

```powershell
& $Python scripts\evaluate_external_benchmark.py `
  --task sts --benchmark-name "STS task name" --model-dir $ModelDir `
  --pairs data\benchmark\sts-pairs.jsonl --split test --batch-size 32 `
  --device cuda --output results\sts-task.json
```

Re-run the existing full Bengali XM3600 command above to add Recall@5%/10%, nDCG, and paired cosine alignment to the report. In the paper, Jina CLIP v2 scores 63.78 Recall@5% on Bengali Crossmodal3600; the existing BanglaCLIP pilot's Recall@1/5/10 numbers are different cutoffs and cannot be compared to 63.78. The newly reported `text_to_image.hit_rate@5pct` is the closest direct comparison when each query has one relevant image.
