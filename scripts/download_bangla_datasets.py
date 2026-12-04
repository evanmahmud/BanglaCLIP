"""Download and format public Bangla image-text datasets from Hugging Face into data/manifest.jsonl."""

from __future__ import annotations

import argparse
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any, Dict, Iterable, List, Optional

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from PIL import Image

from banglaclip.datasets.pipeline import (
    DatasetRecord,
    assign_leakage_free_splits,
    validate_and_deduplicate_records,
)


def _save_pil_image(img_obj: Any, out_path: Path) -> bool:
    if img_obj is None:
        return False
    out_path.parent.mkdir(parents=True, exist_ok=True)
    if isinstance(img_obj, Image.Image):
        img_obj.convert("RGB").save(out_path, format="JPEG", quality=95)
        return True
    if isinstance(img_obj, dict) and "bytes" in img_obj and img_obj["bytes"] is not None:
        from io import BytesIO

        with Image.open(BytesIO(img_obj["bytes"])) as im:
            im.convert("RGB").save(out_path, format="JPEG", quality=95)
        return True
    return False


def extract_xm3600_bn_records(
    dataset_iter: Iterable[Dict[str, Any]],
    images_dir: Path,
    max_samples: Optional[int] = None,
) -> List[DatasetRecord]:
    """Extract Bengali (bn) captions from Crossmodal-3600 (strictly assigned to split='test')."""
    records: List[DatasetRecord] = []
    for idx, row in enumerate(dataset_iter):
        if max_samples is not None and len(records) >= max_samples:
            break
        captions_bn: List[str] = []
        raw_caps = row.get("captions")
        if isinstance(raw_caps, dict):
            val = raw_caps.get("bn", [])
            captions_bn = [val] if isinstance(val, str) else list(val or [])
        elif isinstance(raw_caps, list):
            # In floschne/xm3600 split='bn', row['captions'] is directly a List[str] of Bengali captions
            captions_bn = [str(c) for c in raw_caps if c]
        elif isinstance(raw_caps, str):
            captions_bn = [raw_caps]
        elif "bn" in row:
            val = row["bn"]
            captions_bn = [val] if isinstance(val, str) else list(val or [])
        elif "caption" in row and isinstance(row["caption"], str):
            captions_bn = [row["caption"]]

        if not captions_bn:
            continue

        img_id = str(row.get("image_id", row.get("id", f"xm3600_{idx:05d}")))
        img_path = images_dir / f"{img_id}.jpg"
        if not img_path.is_file():
            if not _save_pil_image(row.get("image"), img_path):
                continue

        for cap in captions_bn:
            if isinstance(cap, str) and cap.strip():
                records.append(
                    DatasetRecord(
                        image_path=str(img_path),
                        caption=cap.strip(),
                        source="crossmodal_3600_bn",
                        license_name="CC-BY-4.0",
                        split="test",
                    )
                )
    return records


def extract_hf_generic_records(
    dataset_iter: Iterable[Dict[str, Any]],
    images_dir: Path,
    source_name: str,
    license_name: str,
    image_col: str = "image",
    caption_col: str = "caption",
    assign_split: str = "train",
    max_samples: Optional[int] = None,
) -> List[DatasetRecord]:
    """Extract image-caption pairs from a generic Hugging Face dataset."""
    records: List[DatasetRecord] = []
    for idx, row in enumerate(dataset_iter):
        if max_samples is not None and idx >= max_samples:
            break
        raw_cap = row.get(caption_col)
        caps = [raw_cap] if isinstance(raw_cap, str) else list(raw_cap or [])
        if not caps:
            continue

        img_path = images_dir / f"{source_name}_{idx:06d}.jpg"
        if not img_path.is_file():
            if not _save_pil_image(row.get(image_col), img_path):
                continue

        for cap in caps:
            if isinstance(cap, str) and cap.strip():
                records.append(
                    DatasetRecord(
                        image_path=str(img_path),
                        caption=cap.strip(),
                        source=source_name,
                        license_name=license_name,
                        split=assign_split,
                    )
                )
    return records


def write_manifest(records: List[DatasetRecord], output_path: Path, append: bool = False) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if append and output_path.is_file() else "w"
    with open(output_path, mode, encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.__dict__, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Download & format Bangla datasets from Hugging Face")
    parser.add_argument("--preset", choices=["xm3600_bn", "hf_generic"], default="xm3600_bn")
    parser.add_argument("--hf-dataset", type=str, default="floschne/xm3600")
    parser.add_argument("--hf-split", type=str, default=None, help="Split name (defaults to 'bn' for xm3600_bn)")
    parser.add_argument("--image-col", type=str, default="image")
    parser.add_argument("--caption-col", type=str, default="caption")
    parser.add_argument("--license", type=str, default="CC-BY-4.0")
    parser.add_argument("--max-samples", type=int, default=200)
    parser.add_argument("--min-resolution", type=int, default=128)
    parser.add_argument("--data-dir", type=str, default="data/hf_downloads")
    parser.add_argument("--output", type=str, default="data/manifest.jsonl")
    parser.add_argument("--append", action="store_true")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    args = parser.parse_args()

    from datasets import load_dataset  # type: ignore[import-not-found]

    split_name = args.hf_split or ("bn" if args.preset == "xm3600_bn" else "train")
    ds = load_dataset(args.hf_dataset, split=split_name, streaming=True)
    out_img_dir = Path(args.data_dir) / args.preset

    if args.preset == "xm3600_bn":
        raw_records = extract_xm3600_bn_records(ds, out_img_dir, max_samples=args.max_samples)
        cleaned = validate_and_deduplicate_records(raw_records, min_resolution=args.min_resolution)
        final_records = [DatasetRecord(**{**r.__dict__, "split": "test"}) for r in cleaned]
    else:
        source_name = args.hf_dataset.replace("/", "_")
        raw_records = extract_hf_generic_records(
            ds,
            out_img_dir,
            source_name=source_name,
            license_name=args.license,
            image_col=args.image_col,
            caption_col=args.caption_col,
            max_samples=args.max_samples,
        )
        cleaned = validate_and_deduplicate_records(raw_records, min_resolution=args.min_resolution)
        final_records = assign_leakage_free_splits(
            cleaned, val_ratio=args.val_ratio, test_ratio=args.test_ratio
        )

    write_manifest(final_records, Path(args.output), append=args.append)
    counts = Counter(r.split for r in final_records)
    print(f"Saved {len(final_records)} verified records -> {args.output} | splits={dict(counts)}")


if __name__ == "__main__":
    main()
