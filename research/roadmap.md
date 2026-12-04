# BanglaCLIP Roadmap

| Phase | Work | Acceptance criteria |
|---|---|---|
| 0. Repository audit | Consolidate project files, record environment, data, modules, and cleanup | Assessment and complete current change history; no unexplained destructive cleanup |
| 1. Research foundation | Literature/model/data landscape, gap review, five or more hypotheses, rights matrix | Sources verified; no first/novelty claims; held-out benchmark specified |
| 2. Architecture design | Freeze a small candidate, math/tensor spec, parameter/compute plan | Five family configs validate; H1/H4/H5 ablations and controls documented |
| 3. Baseline | Reproduce conventional dual encoder and evaluate external baselines | Same splits and preprocessing; reproducible metrics and code revision |
| 4. Novel modules | Implement selected mechanism, focused shape/unit tests, ablation switches | Tests pass; no unexplained shape or gradient issues |
| 5. Data engineering | Source adapters, per-source licensing, normalization, deduplication, split grouping | Manifest has provenance, rights, checksums, and zero benchmark leakage |
| 6. Controlled experiments | Small-scale runs and ablations | Multiple seeds, confidence intervals, negative results, timing and memory |
| 7. Scaling | Train larger profiles only after evidence and resource plan | Approved compute budget, measured throughput, checkpoint/resume checks |
| 8. Benchmark | Retrieval, morphology/composition, dialect, OCR, and cultural tracks | Versioned test set, contamination audit, clear metrics and permissions |
| 9. Production SDK | Stable processor/tokenizer/config, save/load, CLI, packaging | Offline mocked-backbone relocation test plus a real pinned local-checkpoint round trip, supported versions, API docs |
| 10. VLM | Connector, captioning, VQA and OCR-aware transfer studies | Baselines, held-out data, limitations, and independent evaluation |
| 11. Release preparation | Model cards, artifact hashes, licenses, CI, security, distribution packages | All gates pass and user explicitly authorizes release |
| 12. Maintenance | Versioning, roadmap, changelog, benchmark updates, contributor process | Every change recorded; compatibility and data updates reviewed |

## Immediate next development tasks

1. Create a supported isolated Python environment and run static checks plus the full suite.
2. Run the SDK round trip with one pinned real pretrained checkpoint; the existing offline test uses mocked backbones and does not prove compatibility with a particular Hub model.
3. Replace the smoke tokenizer for research use with a versioned, trained Bangla tokenizer.
4. Resolve data permissions for candidate cultural sets and establish one license-cleared small retrieval training split and held-out benchmark.
5. Run a conventional baseline before combining proposed mechanisms.
