# Selected Dataset Use Plan

The 50-epoch run used the ten-record synthetic fixture in `data/manifest.jsonl`. It did not use any external benchmark corpus. The project now plans three separate data tracks; they must not be merged into one score.

## 1. BanglaLekhaImageCaptions v1 — training and development

Use the v1 Mendeley release for Bengali image-text training and grouped train/validation splits. The dataset record describes 9,154 images with human Bengali annotations and lists CC BY 4.0. Version 2 currently lists metadata without downloadable files, so use v1. Keep the image source/attribution audit separate from the annotation license and do not put raw images in GitHub. [Mendeley v1 record](https://data.mendeley.com/datasets/rxxch9vw59/1), [version comparison](https://data.mendeley.com/datasets/compare/rxxch9vw59).

Before splitting, deduplicate repeated and near-duplicate images. Check image overlap against XM3600 and remove any matching BanglaLekha records from train/validation so the held-out test images cannot leak into training.

## 2. XM3600 Bengali — locked retrieval test

Use the official Bengali captions and corresponding image IDs for final image-to-text and text-to-image retrieval evaluation only. XM3600 contains 3,600 geographically diverse images with human captions across 36 languages. Its annotations are CC BY 4.0; retain the official image-attribution file and follow each image's source terms. [Official dataset page](https://google.github.io/crossmodal-3600/), [Google Research announcement](https://research.google/blog/crossmodal-3600-multilingual-reference-captions-for-geographically-diverse-images/).

The local `data/xm3600_bn_test.jsonl` is a 100-record pilot subset. Do not report it as the full benchmark. The full evaluation manifest belongs at `data/manifests/xm3600_bn_test.jsonl` and must never be used for training, tuning, or checkpoint selection.

## 3. BanglaTLit — auxiliary Romanized-Bangla text track

Use the Romanized Bangla/Bengali pairs for a separately reported transliteration/back-transliteration text track and to study spelling variation. The paper reports 42.7k transliteration pairs and a 245.7k Romanized-Bangla pretraining corpus, but contains no images. Do not count it as image-text retrieval data or mix its text-only scores with retrieval metrics. Verify dataset-level and upstream-source terms before redistribution; the repository's software license is not automatically a data license. [ACL Anthology paper and data](https://aclanthology.org/2024.findings-emnlp.859/), [author repository](https://github.com/farhanishmam/BanglaTLit).

## Banglish retrieval gap

BanglaTLit cannot by itself measure whether BanglaCLIP retrieves images from natural Banglish captions. That requires human-authored Romanized-Bangla captions paired with held-out, rights-cleared images. Keep a Romanized-Bangla track separate from an English/Bangla code-mixed track, and do not create reference captions by machine transliteration alone.

## Download and recordkeeping

- Store raw downloads under `data/raw/`; these are ignored by Git.
- Store image-text manifests separately under `data/manifests/` and text-only auxiliary data under `data/auxiliary/`.
- Record release/version, source URL, checksums, caption license, image license/attribution, preprocessing, split policy, and duplicate audit in each run record.
- The selected external sources are not yet downloaded into this checkout. The only local sources at this point are the synthetic fixture and the 100-record XM3600 pilot.
