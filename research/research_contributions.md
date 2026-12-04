# Candidate Research Contributions

The statements below are possible contributions to investigate. None is claimed as achieved.

| Candidate | Evidence needed | Current state |
|---|---|---|
| Bangla-conditioned dual-encoder architecture | Exact module definitions, strong baseline, ablations, statistical results, reproducible configs | Prototype code exists; research value unvalidated |
| Orthography/suffix-aware text features | Curated morphology minimal pairs, expert-reviewed rules/annotations, baseline tokenizer comparisons, error analysis | Character CNN and small suffix heuristic exist; tokenizer is only a fallback |
| Local/global visual fusion for Bangla scenes | Held-out Bangla image/text data, OCR-aware diagnostics, path ablations, runtime comparison | Lightweight local branch and ViT depth fusion exist; no validated effect |
| Optional token–patch transport loss | Correctness tests, convergence data, OT/no-OT ablation, transfer and cost results | Implementation exists; no validated gain or measured cost |
| Bangla retrieval benchmark protocol | Versioned examples, clear splits/metrics, language and domain strata, contamination audit, contributor/rights review | Existing evaluation helpers need protocol and dataset review |
| Reproducible data ecosystem | Per-source license and attribution manifests, content hashes, deduplication, documented source revisions | Example registry exists; several sources remain on hold |

## Claim discipline

Describe a mechanism as implemented only when the code path is present. Describe an experiment as completed only when its run record exists. Report a contribution only after comparison and review. A model name, larger parameter count, synthetic smoke test, or one-example validation score is not evidence of superiority.
