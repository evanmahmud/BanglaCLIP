# BanglaCLIP: 5-Stage VLM Integration Plan & Publication Blueprint

## 1. Five-Stage VLM Integration Roadmap
* **Stage 1 — BanglaCLIP Pretraining:** Train `Small` (68M) -> `Base` (215M) on LaBSE-verified Bangla image-text corpora (Chittron, BanglaLekha, BNATURE, BAN-Cap, Bornon, filtered CC3M-BN + synthetic Bangla scene-text).
* **Stage 2 — Bangla Image-Captioning Integration:** Connect `BanglaVisionTower` dense patches $V_{\text{patch}} \in \mathbb{R}^{M \times D_v}$ via a 2-layer SwiGLU/MLP connector to a Bangla-native decoder (e.g., mBART-50 `bn_IN` or instruction-tuned Bangla LLM).
* **Stage 3 — Bangla Visual Question Answering:** Fine-tune on BVQA, Balanced Bengali VQA, and Bangla-Bayanno (52K QA pairs) while keeping `BanglaVisionTower` frozen or LoRA-adapted.
* **Stage 4 — Bangla Visual Instruction Tuning:** Multi-task instruction tuning covering Bangla OCR-in-the-wild, cultural reasoning (BanglaProtha / BanglaVerse), and multi-turn visual dialogue.
* **Stage 5 — Unified BanglaCLIP-Bench & VLM Evaluation:** Report retrieval (`R@1/5/10`), Winoground-BN Group Score, zero-shot cultural accuracy, and downstream VQA/captioning metrics with 95% bootstrap confidence intervals.

## 2. Target Publication Structure (CVPR / ICCV / ACL / Q1 Journal)
1. Abstract & Introduction (positioning vs. `zabir-nabil/bangla-CLIP` and `NLLB-CLIP`)
2. Related Work & Research Gap Analysis
3. BanglaCLIP Architecture & Mathematical Formulation
4. Dataset Engineering, Unicode Normalization & Contamination Control
5. BanglaCLIP-Bench (6-Track Evaluation Protocol)
6. Controlled Baselines (CLIP, OpenCLIP, SigLIP 2, NLLB-CLIP) & Mandatory Ablations (Tokenizer, Morpho-Adapter, ConvNeXt Stem, Sinkhorn OT, Morph-HN, Matryoshka Dims)
7. Downstream Bangla VLM Transfer & Limitations / Ethics Statement
