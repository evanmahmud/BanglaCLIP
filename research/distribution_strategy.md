# Distribution Strategy

This is a release-preparation plan only. No repository, model, dataset, paper, or package has been published from this task.

## Release order

1. **Source repository:** dedicated Git root, CI, LICENSE, contribution rules, citation, changelog, dependency lock, and provenance docs.
2. **Python package:** `banglaclip` package on PyPI only after API and save/reload tests pass; use versioned dependencies and signed build artifacts.
3. **Model Hub:** publish one validated checkpoint and model card with dataset/backbone revisions, licenses, hashes, metrics, and limitations.
4. **Benchmark and data metadata:** release scripts and metadata first; distribute images only when rights permit. Keep XM3600 as external held-out test material and cite upstream attribution.
5. **Research paper:** report architecture, prior art, data, compute, ablations, statistical results, and failures; coordinate any IP review before public disclosure.
6. **Examples:** Colab/Kaggle/Spaces examples should download immutable model revisions and never bundle restricted datasets.

## Release gates

- Correct license for source, pretrained weights, tokenizer, datasets, and exported checkpoint.
- Reproducible checkpoint load and inference with versioned preprocessing.
- Benchmark results generated from held-out data with leakage review.
- Security scan, artifact checksum, model card, dataset statement, and citations.
- Explicit user authorization for publication, upload, or public disclosure.

## Not yet prepared

There is no validated model release, PyPI release, Hub upload, Zenodo archive, Kaggle notebook, official website, or paper submission. Avoid language implying these exist.
