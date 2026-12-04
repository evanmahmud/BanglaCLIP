"""Build a unified, deduplicated, leakage-free JSONL manifest from Bangla image-text datasets."""

from __future__ import annotations

import argparse
import csv
import json
import sys
from collections import Counter
from pathlib import Path
from typing import List

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from banglaclip.datasets.pipeline import (
    DatasetRecord,
    assign_leakage_free_splits,
    validate_and_deduplicate_records,
)


def load_csv_source(
    csv_path: Path,
    images_dir: Path,
    source_name: str,
    license_name: str,
    image_col: str = "image",
    caption_col: str = "caption",
) -> List[DatasetRecord]:
    records: List[DatasetRecord] = []
    with open(csv_path, "r", encoding="utf-8") as f:
        reader = csv.DictReader(f)
        for row in reader:
            img_name = row.get(image_col, "").strip()
            cap = row.get(caption_col, "").strip()
            if img_name and cap:
                records.append(
                    DatasetRecord(
                        image_path=str(images_dir / img_name),
                        caption=cap,
                        source=source_name,
                        license_name=license_name,
                    )
                )
    return records


def load_json_source(
    json_path: Path,
    images_dir: Path,
    source_name: str,
    license_name: str,
) -> List[DatasetRecord]:
    records: List[DatasetRecord] = []
    with open(json_path, "r", encoding="utf-8") as f:
        data = json.load(f)
    items = data if isinstance(data, list) else data.get("annotations", [])
    for item in items:
        img_name = str(item.get("image", item.get("filename", ""))).strip()
        caps = item.get("captions")
        if caps is None or caps == []:
            caps = item.get("caption", [])
        if isinstance(caps, str):
            caps = [caps]
        elif not isinstance(caps, (list, tuple)):
            caps = []
        for cap in caps:
            if img_name and str(cap).strip():
                records.append(
                    DatasetRecord(
                        image_path=str(images_dir / img_name),
                        caption=str(cap).strip(),
                        source=source_name,
                        license_name=license_name,
                    )
                )
    return records


def export_manifest(records: List[DatasetRecord], output_path: Path) -> None:
    output_path.parent.mkdir(parents=True, exist_ok=True)
    with open(output_path, "w", encoding="utf-8") as f:
        for rec in records:
            f.write(json.dumps(rec.__dict__, ensure_ascii=False) + "\n")


def main() -> None:
    parser = argparse.ArgumentParser(description="Prepare unified BanglaCLIP dataset manifest")
    parser.add_argument("--config", type=str, required=True, help="JSON list of dataset source specs")
    parser.add_argument("--output", type=str, default="data/manifest.jsonl")
    parser.add_argument("--val-ratio", type=float, default=0.05)
    parser.add_argument("--test-ratio", type=float, default=0.05)
    parser.add_argument("--min-resolution", type=int, default=128)
    args = parser.parse_args()

    with open(args.config, "r", encoding="utf-8") as f:
        sources = json.load(f)

    raw_records: List[DatasetRecord] = []
    for src in sources:
        fmt = src.get("format", "csv").lower()
        if fmt == "csv":
            raw_records.extend(
                load_csv_source(
                    csv_path=Path(src["annotations"]),
                    images_dir=Path(src["images_dir"]),
                    source_name=src["name"],
                    license_name=src.get("license", "research-only"),
                    image_col=src.get("image_col", "image"),
                    caption_col=src.get("caption_col", "caption"),
                )
            )
        elif fmt == "json":
            raw_records.extend(
                load_json_source(
                    json_path=Path(src["annotations"]),
                    images_dir=Path(src["images_dir"]),
                    source_name=src["name"],
                    license_name=src.get("license", "research-only"),
                )
            )

    cleaned = validate_and_deduplicate_records(raw_records, min_resolution=args.min_resolution)
    split_records = assign_leakage_free_splits(cleaned, val_ratio=args.val_ratio, test_ratio=args.test_ratio)
    export_manifest(split_records, Path(args.output))

    counts = Counter(r.split for r in split_records)
    print(f"Exported {len(split_records)} verified records -> {args.output} | splits={dict(counts)}")


if __name__ == "__main__":
    main()
