# Preliminary Technical Invention Note

**Status:** research outline only, updated 2026-12-04. This is not a patent application, legal opinion, patentability assessment, or freedom-to-operate search. No novelty, ownership, or filing claim is made here.

## Working title

**Bangla orthography-aware signals for image–text retrieval**

This title describes a research direction, not an established invention.

## Problem and research question

Bangla captions contain conjuncts, Unicode sequences, and productive suffixes. A useful question is whether character-level and suffix-aware signals improve Bangla image–text retrieval over strong multilingual and Bangla-text baselines, when data, parameter count, and training compute are controlled. This is a hypothesis; the project has not established that these signals solve a demonstrated failure mode.

## What the current repository implements

- A dual encoder with independently normalized image and text embeddings.
- A text path that combines pretrained or local token embeddings with character-CNN features and a small rule-based suffix ID. The suffix rules are not a morphological parser.
- An image transformer with a local convolutional stem and optional pretrained Hugging Face vision backbone.
- Optional token-to-patch Sinkhorn alignment and nested-dimension projection heads. Their benefit and inference trade-offs have not been measured.

See [the architecture notes](../docs/ARCHITECTURE.md), [the contribution hypotheses](research_contributions.md), and [the prior-art notes](patent_prior_art.md) for implementation details, experiments still needed, and source links.

## Candidate claim to test

The research candidate is that adding lightweight character and suffix signals to a Bangla text encoder can improve retrieval on native Bangla captions, while retaining a dual-encoder retrieval interface. It must be compared against multilingual transfer and Bangla-BERT-based baselines, with ablations for each added signal, matched training data, and a held-out test set. The candidate may fail; no comparative result exists yet.

## Evidence needed before any novelty statement

1. Reproduce a public Bangla image–text retrieval baseline and multilingual transfer baselines.
2. Build a documented, rights-reviewed train/validation/test dataset with leakage checks.
3. Run preregistered ablations and report retrieval metrics, confidence intervals, compute, and parameter counts.
4. Search papers, public code, and patent claims for the exact mechanism and relevant dates; preserve the search scope and records.
5. Have any later invention or filing decision reviewed by a qualified professional.

## Prior-art records checked for this note

These records are pointers for further review, not a conclusion that their claims cover or do not cover this project:

- [US11238278B1, “File matching with rationale alignment using neural networks and an optimal transport algorithm”](https://patents.google.com/patent/US11238278B1/en). It concerns file matching and rationale alignment; it is not a Bangla vision-language patent.
- [US20240144651A1, “Method and apparatus for vision-language understanding”](https://patents.google.com/patent/US20240144651A1/en).
- [US12124932B1, “Systems and methods for aligning large multimodal models (LMMs) or large language models (LLMs) with domain-specific principles”](https://patents.google.com/patent/US12124932B1/en).
- [US20250111569A1, “Engaging Multimodal Content Generation System”](https://patents.google.com/patent/US20250111569A1/en).

The cited patent pages state that their displayed legal-status information is not a legal conclusion. Their titles and summaries alone do not establish relevance, claim scope, validity, or freedom to operate.
