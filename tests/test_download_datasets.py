"""Offline unit tests for scripts/download_bangla_datasets.py."""

from __future__ import annotations

from pathlib import Path

from PIL import Image, ImageDraw

from banglaclip.datasets.pipeline import validate_and_deduplicate_records
from scripts.download_bangla_datasets import extract_hf_generic_records, extract_xm3600_bn_records


def _make_img(color: tuple[int, int, int]) -> Image.Image:
    im = Image.new("RGB", (160, 160), color=color)
    ImageDraw.Draw(im).rectangle([30, 30, 110, 110], fill=(255, 255, 255))
    return im


def test_extract_xm3600_bn_records(tmp_path: Path) -> None:
    mock_rows = [
        {
            "image_id": "xm_01",
            "image": _make_img((20, 120, 200)),
            "captions": {"bn": ["একটি নীল আকাশের নিচে সবুজ মাঠ"]},
        },
        {
            "image_id": "xm_02",
            "image": _make_img((200, 80, 40)),
            "captions": {"en": ["A red car"]},  # no bn caption -> skipped
        },
    ]
    records = extract_xm3600_bn_records(mock_rows, tmp_path / "xm_imgs")
    assert len(records) == 1
    assert records[0].split == "test"
    cleaned = validate_and_deduplicate_records(records, min_resolution=128)
    assert len(cleaned) == 1


def test_extract_hf_generic_records(tmp_path: Path) -> None:
    mock_rows = [
        {"image": _make_img((80, 180, 60)), "caption": "সবুজ ধানক্ষেতে কৃষক কাজ করছেন"},
    ]
    records = extract_hf_generic_records(
        mock_rows,
        tmp_path / "gen_imgs",
        source_name="mock_hf",
        license_name="CC-BY-4.0",
    )
    assert len(records) == 1
    assert records[0].source == "mock_hf"
