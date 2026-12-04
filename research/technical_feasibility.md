# Technical Feasibility

## Current implementation

The repository has the main software paths needed for a research prototype: image/text encoders, nonlinear nested projections, sigmoid contrastive loss, optional Sinkhorn alignment, manifest-based data loading, a trainer, retrieval metrics, processor, SDK, CLI, and staged VLM code. The current implementation is suitable for code-level inspection and controlled small experiments once dependencies are installed.

## Feasible next experiments

1. Validate tensor shapes, normalization, finite loss, and gradient flow on CPU/MPS using Nano.
2. Replace the hash fallback with a trained or carefully selected Bangla tokenizer for research runs.
3. Start with a plain dual-encoder baseline, then add one of H1/H4/H5 at a time.
4. Measure memory, step time, data throughput, and checkpoint size before scaling.
5. Run retrieval and text-compositionality evaluation with leakage-resistant splits and multiple seeds.

## Blockers and risks

- The current runtime has no PyTorch, Transformers, or pytest installed, so the test suite has not run in this environment.
- No full-size, legally cleared, versioned Bangla image–text training mixture is established in the repository.
- The local metric log uses one validation example; its 100% values are not meaningful model evidence.
- The fallback tokenizer has hash collisions and no learned subword vocabulary. The suffix feature is a heuristic.
- The `large` and `xl` profiles have no measured parameter, memory, or throughput results.
- Current checkpoint lineage is incomplete. Backbone revision, dataset manifest, and evaluation provenance are not enough to qualify a released model.
- VLM stage scripts need separate integration and evaluation; they do not establish a working generative Bangla VLM.

## Quality gates

| Gate | Acceptance evidence |
|---|---|
| Code integrity | Clean static checks and full unit tests on a supported Python/PyTorch combination |
| Baseline | Reproducible conventional dual encoder and at least one Bangla/multilingual pretrained baseline |
| Data | Source/version/rights manifest, attribution, deduplication, split isolation, and language labels |
| Architecture | Tensor validation and controlled component ablations |
| Research | Multiple seeds, confidence intervals, benchmark protocol, error analysis, and negative results |
| Inference | Processor/tokenizer/model revision compatibility and save/reload test |
| Release | Model card, artifact hashes, license review, security review, and explicit release approval |

## Current decision

Proceed with Nano/Small shape and pipeline validation after setting up an isolated supported environment. Keep large-scale pretraining, public release, and novelty claims blocked until their gates are met.
