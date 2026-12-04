# Change History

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
