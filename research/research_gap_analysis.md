# Research Gap Analysis

## Established context

Bangla image caption datasets and systems predate this project: Chittron, BanglaLekha, Bornon, and BAN-Cap are documented examples. A public Bangla CLIP implementation also exists. Multilingual dual encoders such as NLLB-CLIP and SigLIP 2 provide relevant transfer baselines. Therefore, “first Bangla CLIP” or “no Bangla multimodal work exists” are not supportable claims.

The 2026 landscape adds culturally grounded and dialect-aware evaluation (BanglaVerse, BanglaProtha), metaphor-rich meme interpretation (BanglaMemeX), document packet splitting (Khondo), and in-the-wild scene-text recognition (BanglaWild). These broaden VLM evaluation but do not supply a directly comparable Bangla image–text retrieval benchmark. Their rights and tasks differ, so they should not be folded into one training set or one retrieval score.

## Candidate gaps to test

1. **Bangla-conditioned image–text retrieval:** measure Bangla-native retrieval, dialect/code-mixing slices, and compositional pairs against multilingual encoders using matched splits.
2. **Orthographic and lexical features:** test whether character sequences and explicit suffix signals improve rare orthographic forms or inflection minimal pairs over BanglaBERT and multilingual tokenization.
3. **Fine-grained grounding:** test whether token-to-patch transport improves compositional retrieval or VLM transfer, with added runtime and memory measured.
4. **Cultural coverage:** evaluate images and captions from diverse Bangladeshi settings without treating one fixed category list as a complete account of culture.
5. **Data integrity:** publish reproducible provenance, rights, duplicate, and split procedures for each component dataset.

## Evidence required before claiming a gap is filled

- A scoped search of papers, preprints, repositories, model cards, and dataset cards with dates and query logs.
- Clear operational definitions for native Bangla, translated Bangla, code-mixed text, morphology minimal pairs, cultural coverage, and retrieval.
- Strong multilingual and Bangla text baselines on the same test examples.
- Component ablations, multiple seeds, confidence intervals, and error analysis.
- Dataset and checkpoint licenses/provenance reviewed before release.

No gap above is claimed as novel or solved by the current repository.
