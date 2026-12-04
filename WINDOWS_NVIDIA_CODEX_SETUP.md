# BanglaCLIP on Windows: RTX 5070 and Codex Setup

This guide is for the Windows desktop with an NVIDIA RTX 5070 (12 GB VRAM) and Codex. It maps the project, gives PowerShell setup and smoke-test commands, and describes the path from experiments to a reviewable release.

## 1. Which folder to open

Open the repository root: the directory containing `AGENTS.md`, `pyproject.toml`, `train.py`, and `banglaclip\`.

```text
BanglaCLIP/                       # repository root
├── AGENTS.md
├── pyproject.toml
├── train.py
├── banglaclip/
├── configs/
├── data/
├── docs/
├── scripts/
└── tests/
```

Use the same repository root as the working directory in Codex and PowerShell. The commands below use `C:\path\to\BanglaCLIP` as a placeholder; replace it with the path on your computer.

Quick folder check:

```powershell
Set-Location 'C:\path\to\BanglaCLIP'
Get-Location
Test-Path .\pyproject.toml
Test-Path .\banglaclip\models\banglaclip.py
Test-Path .\AGENTS.md
```

All three `Test-Path` commands should print `True`.

## 2. Codex on the Windows desktop

1. Install or update the official ChatGPT desktop app for Windows and sign in.
2. Create a **Local** project and choose the BanglaCLIP repository root as its folder.
3. Start a PowerShell local session in that folder. Codex supports native Windows and PowerShell; WSL is optional.
4. Codex reads the repository's `AGENTS.md` as project guidance. Use a new local session after copying the project so it reads the Windows setup instructions.

Useful first prompt:

> Read `AGENTS.md`, `README.md`, `WINDOWS_NVIDIA_CODEX_SETUP.md`, `docs/ARCHITECTURE.md`, and `docs/EXPERIMENTS_AND_RELEASE.md`. Summarize the architecture, project entry points, Windows setup, and current research limits. Do not start training or download datasets.

Keep confidential datasets, credentials, and private material on the intended local drive. Do not paste secrets into Codex or commit private images/captions. The repo ignores common checkpoints and Hugging Face downloads, but review `git status` and `.gitignore` before sharing anything.

OpenAI's current instructions: [Codex on Windows](https://learn.chatgpt.com/docs/windows/windows-app), [local projects](https://learn.chatgpt.com/docs/projects), and [project `AGENTS.md` guidance](https://learn.chatgpt.com/docs/agent-configuration/agents-md).

## 3. Project map and current status

| Path | Purpose |
| --- | --- |
| `banglaclip/models/` | Dual encoder, vision/text towers, routed local/global blocks, projection heads, LoRA, and alignment modules. |
| `banglaclip/datasets/` | JSONL manifest records, image loading, deduplication, and leakage-aware split helpers. Image paths are opened relative to the current working directory. |
| `banglaclip/tokenization/` | Bangla normalization, tokenizer integration, character features, and suffix heuristics. The offline hashed tokenizer is only for smoke checks. |
| `banglaclip/training/` | Training loop, gradient accumulation, losses, and checkpoint writing. |
| `banglaclip/evaluation/` | Retrieval and related benchmark metrics. |
| `banglaclip/processors/`, `banglaclip/sdk/`, `banglaclip/cli/` | Input processing and public inference interfaces. |
| `configs/model/` | Architecture shape/config profiles. They are not pretrained checkpoints. Start with `nano.yaml`, then test `small.yaml`. |
| `configs/training/` | Example training/distributed settings. See the warning below before relying on these values. |
| `scripts/train_stage1.py` | Current image–text stage-one training and validation runner. Use this for seeded runs. |
| `scripts/evaluate_bench.py` | Evaluates an exported model on one manifest split and writes a JSON report. |
| `scripts/export_to_hf.py` | Exports a stage-one checkpoint to a model directory that the evaluator can load. |
| `scripts/run_ablations.py` | Older exploratory A0–A5 runner; inspect its split and run-record behavior before using it for research claims. |
| `train.py` | Synthetic dry-run entry point. It is not the full dataset training CLI. |
| `data/manifest.jsonl` | Ten synthetic examples: eight train, one validation, one test. Pipeline checks only. |
| `docs/ARCHITECTURE.md` | Implemented architecture and open hypotheses. |
| `docs/TRAINING.md`, `docs/EXPERIMENTS_AND_RELEASE.md` | Data, experiment, testing, benchmark, and release requirements. |
| `research/` | Literature, feasibility, novelty, and data-source notes. |

**Research status:** this is an unvalidated prototype. No architecture superiority or novelty claim is established, and the synthetic manifest is not suitable for quality measurement or a paper result.

### 12 GB VRAM notes

- Begin with `configs/model/nano.yaml`; use `small.yaml` only after a successful short pilot. A model's actual memory use depends on batch size, OT alignment, precision, sequence lengths, and the selected backbone.
- Start the CUDA smoke training at physical batch size 2, gradient accumulation 2–4, and `--disable-ot`. These are cautious test settings, not validated performance recommendations. Watch GPU memory with `nvidia-smi`; increase one setting at a time.
- The trainer currently enables bfloat16 autocast on CUDA. Check `torch.cuda.is_bf16_supported()` and verify a short run before launching a long experiment. The runner does not currently expose a precision CLI switch.
- `configs/training/rtx4070_12gb.yaml` is named for the 12 GB RTX 4070 and lists batch size 32 / accumulation 4. **The current `train_stage1.py` does not load this training YAML**; its model config comes from `--config` and training settings come from its CLI/defaults. Do not assume that the YAML's large batch size is safe on the RTX 5070.
- `configs/training/accelerate_ddp.yaml` specifies four processes. It is not the setup for this single-GPU desktop.
- The model profiles `base`, `large`, and `xl` are shapes, not proven to fit 12 GB. Do not start with them.

## 4. Install Windows, NVIDIA, Python, and PyTorch

1. Install a current Windows driver for the installed GeForce GPU from [NVIDIA Driver Downloads](https://www.nvidia.com/Download/index.aspx), then restart Windows.
2. Open PowerShell and confirm the driver sees the GPU:

   ```powershell
   nvidia-smi
   ```

3. Install 64-bit Python 3.12. The current PyTorch Windows instructions require checking supported Python versions for the selected release; use the live selector if you choose a different version.
4. From the project root, create a virtual environment and update pip:

   ```powershell
   py -3.12 -m venv .venv
   .\.venv\Scripts\python.exe -m pip install --upgrade pip
   ```

5. Open the official [PyTorch installation selector](https://pytorch.org/get-started/locally/), choose **Stable → Windows → Pip → Python → a CUDA build compatible with the installed driver**, and run the exact command it gives in this PowerShell window. Do not select CPU-only or a Mac/Linux build. The CUDA choices can change, so do not copy an old CUDA wheel command from a tutorial.
6. Install BanglaCLIP and developer/test tools:

   ```powershell
   .\.venv\Scripts\python.exe -m pip install -e ".[dev]"
   ```

Optional: keep Hugging Face downloads outside the source tree and on the E: drive for this PowerShell session:

```powershell
$env:HF_HOME = 'E:\hf-cache'
New-Item -ItemType Directory -Force $env:HF_HOME | Out-Null
```

The driver and PyTorch wheel are separate pieces: `nvidia-smi` checks the driver, while `torch.version.cuda` shows the CUDA runtime associated with the installed PyTorch build.

## 5. Verify CUDA and run project checks

Check PyTorch's CUDA view of the device:

```powershell
& .\.venv\Scripts\python.exe -c "import torch; print('torch:', torch.__version__); print('wheel CUDA:', torch.version.cuda); print('CUDA available:', torch.cuda.is_available()); print('GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none'); print('BF16:', torch.cuda.is_bf16_supported() if torch.cuda.is_available() else False)"
```

Expected: `CUDA available: True`, the RTX 5070 name, and (for this training path) BF16 support. If CUDA is false, stop here: check `nvidia-smi`, confirm the Python interpreter is the project `.venv`, and reinstall using the official Windows CUDA selector.

Run the static project check, tests, and the synthetic model smoke run:

```powershell
& .\.venv\Scripts\python.exe scripts\verify_build.py
& .\.venv\Scripts\python.exe -m pytest -v tests
& .\.venv\Scripts\python.exe train.py --config configs\model\nano.yaml --dry-run --steps 1
```

These checks do not demonstrate useful retrieval quality. `verify_build.py` compiles package/scripts/tests and checks required files; pytest exercises the tests; `train.py` uses synthetic tensors.

## 6. Check the full CUDA train/export/evaluate path

First run the short pipeline check using the synthetic fixture. From the project root:

```powershell
& .\.venv\Scripts\python.exe scripts\train_stage1.py `
  --config configs\model\nano.yaml `
  --manifest data\manifest.jsonl `
  --epochs 1 --batch-size 2 --grad-accum 2 `
  --seed 17 --ablation full --device cuda --disable-ot
```

This should create a log under `logs\` and a checkpoint under `checkpoints\`. It is a CUDA and file-path smoke check, not a useful training result. The current synthetic validation split has only one record.

Then export and evaluate that smoke checkpoint:

```powershell
& .\.venv\Scripts\python.exe scripts\export_to_hf.py `
  --checkpoint checkpoints\banglaclip-nano-full-seed17_epoch1.pt `
  --output-dir artifacts\windows-cuda-smoke

& .\.venv\Scripts\python.exe scripts\evaluate_bench.py `
  --model-dir artifacts\windows-cuda-smoke `
  --manifest data\manifest.jsonl --split test `
  --batch-size 1 --device cuda `
  --output results\windows-cuda-smoke.json
```

The report includes retrieval point estimates, data/model fingerprints, runtime/device details, timings, and CUDA peak allocated memory. It is one evaluation pass, not a statistically reliable benchmark. For publication-quality speed comparisons, warm up, repeat runs under identical conditions, and report the measurement protocol.

## 7. Real-data training and meaningful benchmark

Do not train for research on `data\manifest.jsonl`. Prepare a cleared manifest with train/val/test splits, image hashes, source provenance, and source-specific licenses; put image paths in the JSONL relative to the project root and use forward slashes in the JSON values (for example `data/images/example.png`). The loader opens paths from the current working directory, so launch commands from the project root.

Example pilot command after placing an approved dataset at `data\curated\manifest.jsonl`:

```powershell
& .\.venv\Scripts\python.exe scripts\train_stage1.py `
  --config configs\model\nano.yaml `
  --manifest data\curated\manifest.jsonl `
  --epochs 1 --batch-size 2 --grad-accum 4 `
  --seed 17 --ablation full --device cuda
```

Once the pilot fits and behaves correctly, set the planned schedule and repeat the chosen variants across several seeds. Keep the test split out of checkpoint selection and prompt tuning. Compare the same test images with strong multilingual and Bangla image–text baselines using documented preprocessing. The current benchmark runner reports aggregate point estimates; confidence intervals and paired image-identity bootstrap analysis are still needed for publication claims. Use `docs\EXPERIMENTS_AND_RELEASE.md` for the full experiment matrix and statistical plan.

## 8. Release checklist

Before releasing a model or paper artifact:

1. Complete the software tests, one clean Windows install, stage-one train/export/load round trip, and held-out benchmark from a fixed source revision.
2. Resolve training and redistribution rights for each dataset, pretrained backbone, tokenizer, image processor, and checkpoint. Do not include confidential or non-redistributable images in the release.
3. Run controlled ablations, multiple seeds, credible baselines, leakage checks, confidence intervals, and error analysis. Report negative results and limitations.
4. Include a versioned source revision, exact configs and commands, seed/run metadata, data description, base-model revisions, checkpoint hashes, environment/package versions, and evaluation report.
5. Update the model card with intended use, limitations, training-data summary, benchmark protocol, and license terms. Publish only weights with clear provenance and redistribution rights.
6. Before submitting to a journal, verify its scope and current Q1 category/year in the official ranking database. Q1 status and acceptance are separate outcomes.

For detailed scientific positioning, ablations, and release requirements, see `docs\EXPERIMENTS_AND_RELEASE.md`, `docs\MODEL_CARD.md`, and the files under `research\`.

## Official setup references

- [PyTorch: Start Locally](https://pytorch.org/get-started/locally/) — choose the current Windows/Pip/CUDA command and verify supported Python versions.
- [PyTorch: CUDA availability](https://docs.pytorch.org/docs/main/generated/torch.cuda.is_available.html) — `torch.cuda.is_available()` reports whether CUDA is usable by this PyTorch environment.
- [PyTorch: Automatic Mixed Precision](https://docs.pytorch.org/docs/stable/accelerator/amp.html) — background on float16/bfloat16 autocast.
- [NVIDIA: driver downloads](https://www.nvidia.com/Download/index.aspx).
- [OpenAI: Codex Windows app](https://learn.chatgpt.com/docs/windows/windows-app) and [AGENTS.md discovery](https://learn.chatgpt.com/docs/agent-configuration/agents-md).
