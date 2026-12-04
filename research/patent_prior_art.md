# Patent Prior-Art Notes

Status: preliminary technical landscape only, reviewed 2026-12-04. This is not a legal opinion, patentability assessment, freedom-to-operate search, or professional patent search.

## Relevant published work and public implementations

- CLIP dual encoders and symmetric contrastive training: [Radford et al. (2021)](https://arxiv.org/abs/2103.00020).
- Pairwise sigmoid image–text loss: [Zhai et al. (2023)](https://arxiv.org/abs/2303.15343).
- Multilingual image–text encoders and dense features: [SigLIP 2 (2025)](https://arxiv.org/abs/2502.14786).
- Multilingual text-encoder transfer for retrieval: [NLLB-CLIP (2023)](https://arxiv.org/abs/2309.01859).
- Bangla-specific text pretraining: [BanglaBERT (Findings of NAACL 2022)](https://aclanthology.org/2022.findings-naacl.98/).
- Bangla image-caption datasets and systems: [Chittron (2019)](https://doi.org/10.1016/j.procs.2019.06.100), [BAN-Cap (LREC 2022)](https://aclanthology.org/2022.lrec-1.740/), and the public [Bangla-CLIP implementation](https://github.com/zabir-nabil/bangla-CLIP).
- Transport-based local alignment, morphology-aware representations, gated projection heads, and visual/text memory mechanisms are established broad research directions and require separate paper/patent searches before any claim is made.

## Candidate technical questions

1. Is there a precisely specified, implementation-level combination of Bangla orthographic signals and image–text alignment that is materially different from earlier systems?
2. Does it produce a repeatable technical effect over a parameter- and data-matched baseline?
3. Are any claimed mechanisms already described in papers, patents, open-source code, or public releases?
4. Do pretrained backbone, tokenizer, and dataset licenses permit the intended implementation and distribution?

## Required next steps before any invention or public-disclosure decision

- Search patent databases and scholarly indexes by mechanism, inventor, assignee, and relevant classification; retain dates and query records.
- Compare exact claim elements against each located document with a patent professional.
- Document inventorship, contribution dates, open-source plans, funding, employer/university obligations, and third-party licenses.
- Do not describe the current architecture as patentable. No application or public disclosure is authorized by this document.
