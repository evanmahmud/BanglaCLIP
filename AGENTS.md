# BanglaCLIP project instructions

- Use **BanglaCLIP** consistently. Do not introduce alternate family names.
- Record every change, research finding, validation result, and known limitation in the repository-root `CHANGE_HISTORY.md`; add new entries at the top and do not rewrite earlier entries.
- For code discovery, prefer the `codebase-memory-mcp` graph. Check graph coverage for candidate paths and read source directly when coverage is partial or a file is excluded.
- Treat architecture components as hypotheses until matched-data experiments and ablations support them. Never invent results, citations, rights, or novelty claims.
- Before dataset use, record provenance and check annotation and image rights separately. Keep evaluation data held out from training.
- Keep tokenizer, model, processor, and checkpoint revisions aligned. The deterministic hash tokenizer is for smoke tests only.
- For every training or evaluation run, record wall-clock and per-epoch timing, hardware/device identity, peak CUDA allocated and reserved memory, and sampled GPU utilization/VRAM/power when available. Clearly report when CUDA or `nvidia-smi` telemetry is unavailable.
- Do not start expensive training, publish artifacts, or make public research disclosures without explicit user authorization.
- Add typed code, shape validation, documentation, and focused tests for model changes. Report tests that could not run because required dependencies are unavailable.

## Project map and Windows workstation

- The Python repository root is the directory containing this `AGENTS.md`, `pyproject.toml`, `train.py`, and `banglaclip/`.
- Read `WINDOWS_NVIDIA_CODEX_SETUP.md` for the Windows RTX 5070 setup, PowerShell test commands, CUDA smoke training, export/evaluation steps, and release checklist.
- Read `docs/ARCHITECTURE.md` for implemented model flow, `docs/TRAINING.md` for data/training constraints, and `docs/EXPERIMENTS_AND_RELEASE.md` before planning research benchmarks or public release.
- `train.py --dry-run` uses synthetic tensors. `scripts/train_stage1.py` is the current manifest-based stage-one training runner. `scripts/evaluate_bench.py` expects an exported model directory.
- `configs/model/*.yaml` files define model shapes, not trained checkpoints. `configs/training/rtx4070_12gb.yaml` is not read by `scripts/train_stage1.py`; use that runner's explicit CLI flags and a measured memory-safe batch size.
- The checked-in manifest has ten synthetic examples and is only for pipeline checks. Do not claim quality, novelty, or release readiness from it or from unvalidated local checkpoints.
