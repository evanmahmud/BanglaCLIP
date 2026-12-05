---
language:
  - bn
  - en
license: apache-2.0
library_name: banglaclip
tags:
  - vision-language
  - bangla
  - bengali
  - image-text-retrieval
---

# BanglaCLIP (research prototype)

## Status

This repository contains model code and experimental artifacts. It does not currently contain a validated public checkpoint. A local 50-epoch Nano pilot used capped BanglaLekha and BanglaTLit subsets and evaluated on the full Bengali XM3600 split; the best full-size retrieval results were approximately 0.11% image-to-text R@1 and 0.06% text-to-image R@1. That random-initialized, partial-data run is weak and is not evidence of a competitive model. The new multilingual pretrained adapter configuration has not yet been run.

## Intended use

Research on Bangla image–text retrieval, representation learning, and controlled architecture ablations. Do not use the current weights for decisions or present them as a trained foundation model.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the scratch dual encoder, deterministic offline tokenizer fallback, suffix heuristic, local visual path, nested projection heads, and optional training-time alignment loss. A separate pretrained path can initialize from an already aligned multilingual CLIP model and tune small residual adapters. The proposed BanglaCLIP components have not been validated against a baseline.

The optional `jinaai/jina-clip-v2` foundation weights are upstream assets; its model card lists a CC BY-NC 4.0 license. This repository does not redistribute those weights. That foundation is frozen during adapter fine-tuning and is referenced by its model ID in compact per-epoch checkpoints.

## Data

The included manifest is synthetic. XM3600 is used as evaluation material only. Candidate training sets require provenance, license, attribution, duplicate, language-quality, and split-leakage review. Dataset licenses do not automatically grant rights to underlying images or remove upstream terms.

## Limitations

- No validated retrieval or zero-shot scores are available.
- The standalone tokenizer uses stable hashed whole-word IDs and is not a learned vocabulary.
- Suffix extraction is rule-based and incomplete.
- Dialect, Banglish, OCR, and cultural coverage are unmeasured.
- Checkpoint provenance and training-data lineage need to be recorded before any artifact can be released.
- The code license does not grant rights to third-party training data or pretrained backbones.

## Citation

There is no research citation for a validated BanglaCLIP model yet. Cite the relevant prior work and dataset papers listed in `research/literature_review.md` when discussing those systems.
