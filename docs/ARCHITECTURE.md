# BanglaCLIP Architecture

This document describes the code as it exists. The components are research hypotheses; no quality improvement is claimed until controlled experiments support it.

## Tensor flow

```mermaid
flowchart LR
    I[Image] --> PE[Patch embedding and local pixel stem]
    PE --> VB[Repeated multi-scale 2D local-global blocks]
    VB --> VF[Penultimate and final feature fusion]
    VF --> P[Attentive visual pooling]
    P --> AV[Nonlinear nested projection]
    T[Bangla text] --> N[NFC and tokenizer]
    N --> E[Subword embeddings plus character and suffix features]
    E --> TB[Repeated multi-scale 1D local-global blocks]
    TB --> M[Phrase convolutions and learned memory]
    M --> PT[Attentive text pooling]
    PT --> AT[Nonlinear nested projection]
    AV --> S[Normalized image-text similarity]
    AT --> S
    F -. training only .-> OT[Optional Sinkhorn token-patch alignment]
    M -. training only .-> OT
```

The retrieval path encodes images and text independently. The core model’s `forward` method skips optimal transport by default; the trainer opts in during training.

## Aligned multilingual CLIP foundation

The `pretrained_clip_name_or_path` path loads a complete, already aligned multilingual CLIP model. The provided profile uses Jina CLIP v2 with its matching tokenizer and 512-pixel image processor. The 0.9B-parameter foundation is loaded in bfloat16 and frozen; BanglaCLIP adds separate zero-initialized residual adapters to the 1024-dimensional image and text vectors. At initialization, those adapters preserve the foundation embeddings. Fine-tuning updates the adapters and CLIP temperature, not the large towers.

This path uses symmetric multi-positive CLIP softmax loss across the configured Matryoshka dimensions. Records sharing one image identity are all treated as positive matches. The scratch/custom-tower path continues to use the Matryoshka SigLIP objective, morphology features, and optional token-patch optimal transport. The foundation path currently has global embeddings only, so token-patch OT is skipped. Jina CLIP v2 requires `trust_remote_code`; inspect upstream code and terms before loading it. Its weight license is CC BY-NC 4.0, while this repository's source remains Apache-2.0.

## Routed local-global Transformer block

The scratch-built image and text towers replace each standard Transformer encoder layer with `BanglaLocalGlobalBlock`. Each block computes two local depthwise branches: a narrow 3-position/3-by-3 neighborhood and a dilation-2 branch with a wider effective receptive field. A compact per-token or per-patch scale router mixes the branches before a shared pointwise projection. The existing channel-wise local/global router then combines that local result with global multi-head self-attention. A SwiGLU-style feed-forward residual follows. The image branch operates on the 2D patch grid; text uses 1D token order.

Each residual branch has a learned channel-wise LayerScale gain initialized from `layer_scale_init_value`; those gains remain active at inference. During training, stochastic depth independently drops residual updates per example, with rates increasing linearly from the first to the last scratch block; stochastic depth is disabled in evaluation mode. Older checkpoint configs without these switches load without LayerScale and with zero drop path.

In the text tower, both routers receive the token's gated grapheme-CNN and heuristic suffix embedding. The same morphology context is added to the input representation. This lets token form condition the choice of local receptive field and the balance between local and global features. In the vision tower, both choices are learned from image features at each patch. The local pixel stem remains active as a separate front-end.

For a Hugging Face backbone, the pretrained Transformer stack stays intact and one routed local-global block is applied to its patch or token outputs. The hybrid block is therefore a repeated replacement in scratch models and a trainable architectural adapter in pretrained models. The legacy standard-layer path remains available with `use_hybrid_blocks: false`; old serialized configs without this field load through that path.

This is a concrete architecture hypothesis, not a measured improvement or established novelty claim. Convolution-attention and multi-scale feature designs already exist; the research question is whether adaptive receptive-field routing, especially when conditioned on Bangla token morphology, improves image-text retrieval over parameter-matched fixed fusion, one-scale routing, and a standard Transformer.

## Bangla text path

Input is Unicode NFC-normalized and whitespace is collapsed. In offline mode, each whitespace-delimited token receives an ID from a stable BLAKE2 hash into a fixed vocabulary. This fallback has collisions and does not learn subwords. It is only suitable for shape and pipeline checks. When a pretrained text model is configured, the matching Hugging Face tokenizer must also be used.

For each token, the encoder combines its token embedding with a masked max-pooled character CNN feature and an embedding for a suffix ID. The suffix ID comes from a short ordered list of string-ending rules. It is a heuristic, not a Bangla morphological analyzer, and does not produce a root/inflection parse. Special and padded tokens now receive a zero character feature.

Transformer token states are refined by multi-scale routed local-global blocks, depthwise phrase convolutions, and cross-attention to a learnable memory bank, then pooled with a learned query. The suffix ID remains a heuristic, not a learned or linguistically validated morphological parse. Whether scale routing or other paths improve morphology, phrase meaning, code-mixing, or dialect robustness remains to be tested.

## Vision path

In scratch mode, image patches pass through repeated blocks with dilation-selected 2D depthwise convolution and global self-attention. A learned per-patch, per-channel scale gate combines narrow and wider local context, then another gate mixes local and global features. A separate lightweight convolutional pixel stem is added through a scalar gate. The code combines penultimate and final block features at the same patch resolution and uses attentive pooling for a global vector. This is not a demonstrated Bangla OCR system or a multi-resolution pyramid.

## Shared embedding heads

Each modality has its own SwiGLU-style residual projection. Prefixes of the projected vector are L2-normalized at the configured Matryoshka dimensions. Image–text similarity is a dot product between normalized embeddings.

## Training losses

The configured objective is a weighted sum:

\[
\mathcal{L}=\mathcal{L}_{\text{sigmoid}}+\lambda_{\text{OT}}\mathcal{L}_{\text{OT}}+\lambda_{\text{HN}}\mathcal{L}_{\text{HN}}+\lambda_{\text{uniformity}}\mathcal{L}_{\text{uniformity}}.
\]

The sigmoid term classifies paired and unpaired entries in the batch similarity matrix at each configured embedding dimension. Highly similar text embeddings are downweighted as a simple false-negative heuristic. The optional OT path builds a cosine-cost matrix between text token states and image patch states, then performs a fixed number of log-domain Sinkhorn updates. Hard negatives are generated by a short list of spatial-word and suffix substitutions; they are not linguistically validated for every sentence.

## Research questions

1. Does morphology-conditioned scale and local/global routing help over a standard Transformer, one-scale routing, and an unconditioned learned gate on minimal pairs involving *juktakhor*, inflection, and code-mixing?
2. Does adaptive 2D receptive-field routing improve region-grounded retrieval on Bangla signage and cultural images beyond the existing pixel stem?
3. Does phrase memory help beyond a parameter-matched text encoder?
4. Does training-time OT improve compositional retrieval or downstream transfer enough to justify its compute cost?
5. Do nested embeddings retain useful retrieval quality at smaller dimensions?

Answer these with a shared data split, a credible baseline, repeated seeds, ablations, and confidence intervals. Until then, describe the architecture as implemented but unvalidated.
