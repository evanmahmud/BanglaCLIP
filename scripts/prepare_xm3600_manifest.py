"""Build the held-out Bengali XM3600 retrieval manifest from official files."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

from PIL import Image

from banglaclip.datasets.pipeline import compute_dhash


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--captions", type=Path, default=Path("data/raw/xm3600/captions.jsonl"))
    parser.add_argument("--images-dir", type=Path, default=Path("data/hf_downloads/xm3600_bn"))
    parser.add_argument("--output", type=Path, default=Path("data/manifests/xm3600_bn_test.jsonl"))
    parser.add_argument("--min-resolution", type=int, default=128)
    args = parser.parse_args()

    if not args.captions.is_file():
        parser.error(f"captions file does not exist: {args.captions}")
    if not args.images_dir.is_dir():
        parser.error(f"images directory does not exist: {args.images_dir}")

    records: list[dict[str, str]] = []
    image_metadata: dict[str, tuple[str, str]] = {}
    for line_number, line in enumerate(args.captions.open("r", encoding="utf-8"), start=1):
        if not line.strip():
            continue
        row = json.loads(line)
        image_id = str(row.get("image/key", "")).strip()
        bn = row.get("bn") or {}
        captions = bn.get("caption", []) if isinstance(bn, dict) else []
        captions = [str(c).strip() for c in captions if str(c).strip()]
        if not image_id or not captions:
            continue

        image_path = args.images_dir / f"{image_id}.jpg"
        if not image_path.is_file():
            raise FileNotFoundError(f"line {line_number}: missing image {image_path}")
        if image_id not in image_metadata:
            with Image.open(image_path) as image:
                image.verify()
            with Image.open(image_path) as image:
                if min(image.size) < args.min_resolution:
                    raise ValueError(f"image below minimum resolution: {image_path} ({image.size})")
                dhash = compute_dhash(image)
            with image_path.open("rb") as image_file:
                digest = hashlib.sha256()
                for chunk in iter(lambda: image_file.read(1024 * 1024), b""):
                    digest.update(chunk)
                image_sha256 = digest.hexdigest()
            image_metadata[image_id] = (image_sha256, dhash)
        image_sha256, dhash = image_metadata[image_id]

        for caption in captions:
            records.append(
                {
                    "image_path": image_path.as_posix(),
                    "caption": caption,
                    "source": "crossmodal_3600_bn",
                    "license_name": "CC-BY-4.0",
                    "image_sha256": image_sha256,
                    "dhash": dhash,
                    "split": "test",
                }
            )

    if not records:
        raise ValueError("No Bengali XM3600 caption records were found")

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", encoding="utf-8", newline="\n") as output:
        for record in records:
            output.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"Wrote {len(records)} records for {len(image_metadata)} images to {args.output} (split=test)")


if __name__ == "__main__":
    main()
