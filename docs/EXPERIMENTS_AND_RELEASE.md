# Experiments, Benchmarking, and Release Plan

This document describes how to validate BanglaCLIP. The current repository is a research prototype, not a validated or released model. Its checked-in manifest contains ten synthetic records (eight train, one validation, one test); scores on it are pipeline checks only.

## 1. Check the code and tensor flow

Use a clean Python environment supported by the PyTorch version you install. From the `bangla-clip` directory:

```bash
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install -e ".[dev]"
make check
make test
python train.py --config configs/model/nano.yaml --dry-run --steps 1
```

Choose a Python version with wheels for the PyTorch version and device backend you need; use `python3.12` above as an example and substitute another supported interpreter if needed. These checks cover repository checks, the test suite, and a one-step synthetic tensor-flow run. They do not show that the model learns useful image–text representations. The evaluation CLI now requires `--model-dir` so it cannot accidentally benchmark random initialization.

## 2. Prepare research data before quality training

Create a versioned JSONL manifest with at least `image_path`, `caption`, `source`, `license_name`, stable image checksum, and split. Preserve source URLs/attribution and the terms that allow training and any redistribution of images, captions, checkpoints, and derived artifacts. A dataset card or annotation license does not automatically grant rights to each underlying image.

Before training:

1. Audit permissions and document provenance for every source. Exclude sources whose use is unclear.
2. Normalize captions with a recorded policy; retain original text and Bangla/English/dialect labels where appropriate.
3. Deduplicate exact and near-duplicate images and group all captions or crops for the same source image before splitting.
4. Build train, validation, and test splits by image identity and, where possible, source/domain. Keep all final test images and captions out of training, checkpoint selection, and prompt tuning.
5. Record dataset version, manifest hash, tokenizer and image processor revisions, and any filtering or synthetic-data steps.

Keep each benchmark test set evaluation-only. Do not use XM3600 or another public benchmark as training data if its split is being used to make a generalization claim.

## 3. Run controlled architecture experiments

Use one config, data version, tokenizer, optimizer, schedule, effective batch size, training budget, and validation rule for every comparison. Start with a small cleared subset to estimate runtime; run the full controlled experiments only after the data and hardware plan is ready.

Record random seed, code revision, data manifest hash, model and tokenizer revisions, physical and effective batch size, optimizer, scheduler, precision, checkpoint hash, and evaluation script version. For accelerator runs, record wall-clock and per-epoch time, GPU name, driver/CUDA versions, sampled mean/peak GPU utilization, sampled memory utilization and power when available, plus process-level CUDA peak allocated/reserved memory and device-level peak memory from `nvidia-smi`. Mark unavailable measurements explicitly; do not record them as zero.

Example command (replace the manifest, config, epoch count, and device with the reviewed experiment settings):

```bash
python scripts/train_stage1.py \
  --config configs/model/small.yaml \
  --manifest data/curated/manifest.jsonl \
  --epochs 20 --batch-size 32 --grad-accum 1 \
  --seed 17 --ablation baseline --device cuda
```

The runner requires a validation split for checkpoint selection and writes a CSV, a `.run.json` record with seed/config/manifest/checkpoint hashes and runtime details, and a seed/ablation-specific checkpoint. Re-run the selected variants with several independent seeds; use at least three for screening and preferably five for the final comparison. CUDA cuDNN deterministic settings are enabled, but accelerator kernels and software versions can still prevent bit-for-bit reproducibility. Preserve the run record and environment for every result.

| Variant | Controlled change |
| --- | --- |
| `baseline` | Scratch-built towers use standard Transformer layers; disables hybrid blocks, multi-scale local routing, LayerScale, and stochastic depth. Other BanglaCLIP components remain as configured. |
| `single_scale` | Adds the local/global hybrid blocks, with one local scale and no LayerScale or stochastic depth. |
| `multiscale` | Enables hybrid blocks and multi-scale local routing, with LayerScale and stochastic depth off. |
| `no_layer_scale` | Multi-scale hybrid model with LayerScale off and configured stochastic depth retained. |
| `no_drop_path` | Multi-scale hybrid model with LayerScale on and stochastic depth off. |
| `no_morphology` | Disables the morphology adapter while retaining the rest of the configured model. |
| `full` | Uses all architecture switches in the selected YAML config. |

The useful comparisons are `baseline` vs `single_scale`, `single_scale` vs `multiscale`, `multiscale` vs `no_drop_path`, `no_layer_scale` vs `full`, and `no_morphology` vs `full`. Run `--disable-ot` as a separate matched comparison; keep OT treatment identical when attributing gains to architecture components. Compare parameter counts and training/inference cost too, and include parameter-matched controls when a variant changes model size.

These are ablations of this implementation, not substitutes for external baselines. At minimum compare a plain CLIP-style Transformer baseline, a strong multilingual image–text model such as a suitable SigLIP 2 or OpenCLIP checkpoint, and any directly comparable Bangla image–text model that can legally be evaluated. Use the same held-out examples and compatible, documented preprocessing. Report pretrained checkpoints and licenses; distinguish zero-shot transfer from models trained on the BanglaCLIP training data.

## 4. Export and run the retrieval benchmark

### OpenAI CLIP evaluation methods for BanglaCLIP

OpenAI did not evaluate CLIP with one score. The paper tested zero-shot transfer across more than 30 datasets, frozen-feature linear probes, few-shot classification, image–text retrieval on Flickr30K and MS COCO, and robustness across distribution-shifted and specialized vision tasks such as OCR, action recognition, and geo-localization. The official repository includes runnable examples for zero-shot classification and linear probing. [CLIP paper](https://arxiv.org/abs/2103.00020), [official OpenAI CLIP repository](https://github.com/openai/CLIP).

The methods work as follows:

- **Zero-shot classification:** Turn each candidate class name into one or more natural-language prompts. Encode prompts and images, L2-normalize both, score cosine similarity with the model's temperature, and choose the highest-scoring class. OpenAI found prompt wording and template ensembles matter; their ImageNet evaluation ensembled 80 prompts. BanglaCLIP now includes a cached Bangla prompt ensemble and reports Top-1 accuracy, Top-5 accuracy, and Macro-F1.
- **Linear probe:** Freeze the image encoder, extract train and test image vectors, fit a logistic-regression classifier on train vectors, select regularization using validation data, and report held-out classification accuracy. This measures how linearly useful the image representation is without changing the encoder. The OpenAI README demonstrates this workflow and explicitly recommends selecting regularization on a validation split.
- **Few-shot transfer:** Repeat the frozen-feature classification experiment using a fixed small number of labeled examples per class, such as 1, 2, 4, 8, and 16. Use multiple seeds and report the mean and spread; do not tune on the test split.
- **Image–text retrieval:** Encode a gallery of images and captions, rank by normalized cross-modal similarity, and report Recall@1/5/10 in both image-to-text and text-to-image directions. The CLIP paper reports Flickr30K and MS COCO retrieval and prefixes captions with “a photo of”; BanglaCLIP's evaluator keeps raw captions as the primary result and supports a separately reported fixed Bangla caption prefix.
- **Robustness and transfer:** Evaluate on distinct task/domain splits (for example, OCR-heavy, fine-grained, or culturally specific images) and on relevant distribution shifts. Keep these separate from the main retrieval score and publish each test set's construction and rights.

For this project, retrieval is the primary task: use the full Bengali XM3600 split only for final evaluation, with repeated image-caption identities marked as multiple positives. `scripts/evaluate_zero_shot.py` is a secondary classification check for a labeled image manifest. The BanglaCLIP SDK also supports single-image zero-shot predictions. The generic linear-probe and few-shot protocols are documented for future labeled Bangla classification sets; this repository does not yet ship a CLI for them or a labeled classification benchmark. Do not imply that current retrieval metrics include those experiments.

Zero-shot classification inputs use JSONL rows such as `{"image_path":"images/1.jpg","label":"cat","split":"test"}` plus a JSON map such as `{"cat":"বিড়াল"}`. Run it after exporting a trained checkpoint:

```bash
python scripts/evaluate_zero_shot.py \
  --model-dir artifacts/<model-version> \
  --manifest data/curated/labeled_images.jsonl \
  --labels data/curated/class_names_bn.json \
  --split test --batch-size 16 --device cuda \
  --output results/<model-version>-zero-shot.json
```

Use Bangla class names and templates, select any prompt wording using validation data, and freeze it before running the test split. The evaluator caches the class-prompt embeddings, writes model/data hashes and prompt templates, and records wall time, throughput, GPU utilization, and peak GPU memory.

For retrieval, the evaluator defaults to the original caption text. To run a prompt-prefix variant separately, pass a fixed Bangla phrase with a trailing space, for example `--caption-prefix "ছবিতে দেখা যাচ্ছে: "`. Select the primary prompt policy on validation data and keep the XM3600 test result locked.

Export the selected checkpoint. For a frozen pretrained backbone, the export process reconstructs the configured base model and combines it with the trainable checkpoint state; make sure the pinned base weights are available and record their exact revision.

```bash
python scripts/export_to_hf.py \
  --checkpoint checkpoints/<run-name>_epoch<best-epoch>.pt \
  --output-dir artifacts/<model-version>

python scripts/evaluate_bench.py \
  --model-dir artifacts/<model-version> \
  --manifest data/curated/manifest.jsonl \
  --split test --batch-size 32 --device cuda \
  --output results/<model-version>-test.json
```

The benchmark encodes each batch once for all configured Matryoshka dimensions and reports image-to-text and text-to-image Recall@1/5/10 plus mean recall. It stores model-bundle and manifest SHA-256 fingerprints, runtime/device metadata, sample and unique-image counts, preprocessing and encoder timings, throughput, CUDA peak allocated/reserved memory, and sampled GPU utilization, memory use, and power when available. The timing is a single evaluation pass; use repeated runs with warm-up, a fixed device/precision/batch size, and a quiet machine for a publication-grade latency comparison. The current report gives point estimates; add query-level paired bootstrap confidence intervals before making statistical claims.

Do not report a meaningful score from the checked-in one-item test split. A retrieval benchmark needs enough independent image identities for stable estimates and should report results by relevant slices, such as source/domain, dialect/script style, OCR-heavy vs non-OCR, and compositional or culturally specific cases. Include failure examples and the evaluation-set construction rules.

## 5. What a research paper must establish

The paper needs a precise, falsifiable contribution and evidence that separates it from known CNN/Transformer hybrids, routing, morphology-aware text models, and multilingual CLIP work. Combining established blocks is not, by itself, proof of novelty. Before describing any module as novel, complete a focused literature and patent-prior-art search and explain exactly what operation or learning behavior differs.

For a credible architecture claim, report:

- Multiple-seed mean and standard deviation, plus 95% confidence intervals from a pre-specified paired, image-identity-clustered bootstrap on the held-out test set.
- Full ablations, parameter/FLOP or measured runtime comparisons, peak memory, training cost, and inference latency.
- Strong baselines under a fair protocol, the same test split, and exact checkpoint/preprocessing versions.
- Data sources, rights, demographic/cultural scope, exclusions, leakage/contamination audit, and known representation risks.
- Error analysis and limitations, including negative results. Avoid “first,” “state of the art,” or superiority claims unless the evidence directly supports them.
- Reproducibility materials: code revision, config, seeds, manifests or permitted manifest metadata, tokenizer/processor, checkpoint hashes, command lines, environment, and evaluation script.

A journal’s “Q1” label is a ranking outcome for a particular database, subject category, and year. Check the current official JCR category/rank or Scopus CiteScore category/percentile for each target journal; the same journal can have different category positions. Quartile status does not guarantee acceptance. Choose a journal for scope and rigor, follow its current article and data policies, and submit only after the experiments and rights review are complete. [Clarivate explains JCR quartile rankings](https://support.clarivate.com/s/article/Journal-Citation-Reports-Quartile-rankings-and-other-metrics?language=en_US); [Elsevier explains CiteScore](https://service.elsevier.com/app/answers/detail/a_id/14880/supporthub/scopus/).

## 6. Release checklist

Before publishing code or weights:

- Select a release version and tag the exact source revision; keep the change history and add a reproducibility record.
- Audit the project, pretrained backbone, tokenizer, image processor, training data, and evaluation-data licenses independently. State what each license does and does not permit.
- Release only weights whose training provenance and redistribution rights are clear. Include the exact base model revisions if the artifact depends on them.
- Bundle a complete config, tokenizer/processor, model card, intended use, limitations, known failure modes, training-data summary, evaluation protocol, and benchmark report.
- Publish SHA-256 checksums for artifacts and cite the dataset/model versions used. Use a durable release/archive identifier if available.
- Confirm a clean-environment install, test suite, export/load round trip, and held-out benchmark from the tagged revision. Keep logs and run metadata with the release.
- Remove credentials, private paths, personal data, and data that cannot legally be redistributed.

## Current status

The code now supports seeded run records, architecture ablation switches, checkpoint-required batch evaluation, model/data fingerprints, and frozen-backbone checkpoint export. No new training run, test suite, or benchmark has been run for these changes. The current synthetic data, local checkpoint artifacts, and architecture hypotheses do not establish model quality, novelty, release readiness, or a Q1 paper result.
