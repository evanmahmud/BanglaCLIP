"""Tests for Bangla dataset validation, dHash deduplication, and leakage-free splitting."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from banglaclip.datasets.pipeline import (
    BanglaImageTextDataset,
    DatasetRecord,
    assign_leakage_free_splits,
    compute_dhash,
    is_valid_bangla_caption,
    validate_and_deduplicate_records,
)


def test_caption_validation() -> None:
    assert is_valid_bangla_caption("একটি লাল বাস রাস্তায় চলছে") is True
    assert is_valid_bangla_caption("A red bus on the road") is False
    assert is_valid_bangla_caption("ক") is False


def test_dedup_and_leakage_free_split(tmp_path: Path) -> None:
    img1 = tmp_path / "img1.png"
    img2 = tmp_path / "img2.png"

    im1 = Image.new("RGB", (160, 160), color=(200, 40, 40))
    ImageDraw.Draw(im1).rectangle([20, 20, 90, 90], fill=(255, 255, 255))
    im1.save(img1)

    im2 = Image.new("RGB", (160, 160), color=(40, 40, 200))
    ImageDraw.Draw(im2).rectangle([70, 70, 140, 140], fill=(20, 220, 80))
    im2.save(img2)

    # Identical image+caption duplicate should be filtered
    records = [
        DatasetRecord(str(img1), "একটি লাল বর্গক্ষেত্র দেখা যাচ্ছে", "test_src", "CC-BY-4.0"),
        DatasetRecord(str(img1), "একটি লাল বর্গক্ষেত্র দেখা যাচ্ছে", "test_src", "CC-BY-4.0"),
        DatasetRecord(str(img2), "একটি নীল বর্গক্ষেত্র দেখা যাচ্ছে", "test_src", "CC-BY-4.0"),
    ]
    cleaned = validate_and_deduplicate_records(records, min_resolution=128)
    assert len(cleaned) == 2
    assert compute_dhash(Image.open(img1)) == cleaned[0].dhash

    splits = assign_leakage_free_splits(cleaned, val_ratio=0.5, test_ratio=0.0, seed=42)
    assert len(splits) == 2
    assert {r.split for r in splits} == {"train", "val"}

    ds = BanglaImageTextDataset(splits, image_size=64)
    tensor, cap = ds[0]
    assert tuple(tensor.shape) == (3, 64, 64)
    assert isinstance(cap, str)


def test_near_duplicate_hash_clusters_stay_in_one_split() -> None:
    records = [
        DatasetRecord("image-a", "একটি ছবির বর্ণনা", "source", "test", image_sha256="sha-a", dhash="0000000000000000"),
        DatasetRecord("image-b", "একটি ছবির বর্ণনা", "source", "test", image_sha256="sha-b", dhash="0000000000000001"),
        DatasetRecord("image-c", "একটি ছবির বর্ণনা", "source", "test", image_sha256="sha-c", dhash="0000000000000003"),
        DatasetRecord("image-c-copy", "একটি ছবির বর্ণনা", "source", "test", image_sha256="sha-c"),
        DatasetRecord("image-a-copy", "একটি ছবির বর্ণনা", "source", "test", image_sha256="sha-a-copy", dhash="0000000000000000"),
        DatasetRecord("image-d", "একটি ছবির বর্ণনা", "source", "test", dhash="ffffffffffffffff"),
        DatasetRecord("image-d", "একটি ছবির বর্ণনা", "source", "test"),
    ]

    splits = assign_leakage_free_splits(
        records,
        val_ratio=0.5,
        test_ratio=0.5,
        seed=42,
        near_dup_threshold=1,
    )
    split_by_image = {record.image_path: record.split for record in splits}
    far_hash_records = [record for record in splits if record.image_path == "image-d"]

    assert (
        split_by_image["image-a"]
        == split_by_image["image-b"]
        == split_by_image["image-c"]
        == split_by_image["image-c-copy"]
        == split_by_image["image-a-copy"]
    )
    assert split_by_image["image-a"] != split_by_image["image-d"]
    assert len(far_hash_records) == 2
    assert far_hash_records[0].split == far_hash_records[1].split
