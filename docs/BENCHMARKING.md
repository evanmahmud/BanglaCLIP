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
