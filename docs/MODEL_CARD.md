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

This repository contains model code and experimental artifacts. It does not currently contain a validated public checkpoint. The existing local checkpoint files have incomplete provenance, and the recorded five-epoch validation log reports 100% retrieval on a ten-example synthetic fixture; that is not evidence of generalization.

## Intended use

Research on Bangla image–text retrieval, representation learning, and controlled architecture ablations. Do not use the current weights for decisions or present them as a trained foundation model.

## Architecture

See [ARCHITECTURE.md](ARCHITECTURE.md) for the implemented dual encoder, the deterministic offline tokenizer fallback, suffix heuristic, local visual path, nested projection heads, and optional training-time alignment loss. The proposed components have not been validated against a baseline.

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
