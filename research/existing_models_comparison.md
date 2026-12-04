# Existing Model Comparison

This is an initial research comparison. It does not imply a completed benchmark run.

| System | Visual/text path | Training or supervision | Bangla relevance | Role in experiments |
|---|---|---|---|---|
| Original CLIP | Independent image and text encoders with normalized global embeddings | Symmetric batch contrastive objective on 400M image–text pairs | Strong general zero-shot baseline; language and data mix are not Bangla-first | Reproduce as the conceptual and retrieval baseline |
| SigLIP | Dual encoders with pairwise sigmoid loss | Large-scale language–image data | Better small-batch loss behavior is a useful comparison; language capability depends on the checkpoint/data | Compare objective and/or use permitted initialization |
| SigLIP 2 | Multilingual encoders and dense visual features | Sigmoid plus captioning, self-distillation, masked prediction, and data curation | Strong contemporary multilingual baseline; Bengali-specific performance must be measured | Primary external multilingual model baseline |
| NLLB-CLIP | CLIP-style image tower with NLLB multilingual text encoder | Multilingual captions derived from LAION-COCO and cross-lingual training | Prior demonstrates low-resource transfer, including Bengali as a language to test | Compare Bangla-native text features against multilingual transfer |
| BanglaBERT + image encoder | Bangla-specific text encoder paired with a visual model | Bangla language pretraining; image–text alignment must be trained separately | Useful language initialization; not by itself a vision–language model | Text baseline / permitted initialization |
| `zabir-nabil/bangla-CLIP` | Repository describes EfficientNet or ResNet with BERT text encoder | Bangla image–text sources described in its public code | Existing Bangla CLIP implementation and retrieval demo | Direct prior-art baseline; verify exact data, weights, and reproducibility |
| Current BanglaCLIP prototype | Local convolution + ViT depth fusion; character/suffix features + text Transformer/memory; nested projections; optional OT | Current scripts; local metrics are only on a ten-example synthetic fixture | Architectural candidate, but tokenizer and morphology remain incomplete and quality is unvalidated | Research system to compare by ablation, not a validated model |

## Required comparison protocol

Use the same image splits, captions, preprocessing, candidate pool, metrics, and random seeds. Compare image-to-text and text-to-image Recall@1/5/10 and median rank. Include native-Bangla and translated-caption slices, morphology minimal pairs, code-mixed text, and domain-stratified retrieval. Report checkpoint/license revisions and confidence intervals. No comparison is complete until baseline artifacts and evaluation code are versioned.
