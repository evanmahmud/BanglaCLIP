"""Generate a local synthetic Bangla dataset to test the full pipeline end-to-end without external downloads."""

from __future__ import annotations

import argparse
import csv
import json
from pathlib import Path

from PIL import Image

SYNTHETIC_SAMPLES = [
    ("img_001.png", (210, 45, 45), "একটি লাল রিকশা রাস্তার উপরে দাঁড়িয়ে আছে"),
    ("img_002.png", (45, 160, 60), "সবুজ ধানক্ষেতে কৃষক কাজ করছেন"),
    ("img_003.png", (40, 90, 210), "নদীর উপরে একটি কাঠের নৌকা ভাসছে"),
    ("img_004.png", (220, 180, 50), "পহেলা বৈশাখের উৎসবে মানুষ আনন্দ করছে"),
    ("img_005.png", (150, 60, 180), "টেবিলের নিচে একটি কালো বিড়াল বসে আছে"),
    ("img_006.png", (60, 180, 180), "মেয়েটি জামদানি শাড়ি পরে দাঁড়িয়ে আছে"),
    ("img_007.png", (190, 110, 50), "লালবাগ কেল্লার সামনে পর্যটকরা হাঁটছেন"),
    ("img_008.png", (90, 140, 90), "মাঠের বামে ছেলেরা ক্রিকেট খেলছে"),
    ("img_009.png", (120, 80, 60), "গ্রামীণ হাটে মাটির কলসি বিক্রি হচ্ছে"),
    ("img_010.png", (70, 70, 160), "শহীদ মিনারের সামনে ফুল দেওয়া হচ্ছে"),
]


def generate_synthetic_data(root_dir: Path) -> None:
    images_dir = root_dir / "images"
    images_dir.mkdir(parents=True, exist_ok=True)
    csv_path = root_dir / "captions.csv"

    with open(csv_path, "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["image", "caption"])
        for idx, (fname, color, caption) in enumerate(SYNTHETIC_SAMPLES):
            img = Image.new("RGB", (160, 160), color=color)
            # Vary a center patch so perceptual dHash is distinct per sample
            for x in range(20 + idx * 5, 60 + idx * 5):
                for y in range(20, 80):
                    img.putpixel((x, y), (255 - color[0], 255 - color[1], 255 - color[2]))
            img.save(images_dir / fname)
            writer.writerow([fname, caption])

    sources_cfg = [
        {
            "name": "synthetic_banglavision",
            "format": "csv",
            "annotations": str(csv_path),
            "images_dir": str(images_dir),
            "image_col": "image",
            "caption_col": "caption",
            "license": "Apache-2.0",
        }
    ]
    cfg_path = root_dir / "sources.json"
    cfg_path.write_text(json.dumps(sources_cfg, indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"Generated {len(SYNTHETIC_SAMPLES)} synthetic Bangla samples in {root_dir} (config: {cfg_path})")


def main() -> None:
    parser = argparse.ArgumentParser(description="Generate synthetic Bangla dataset for end-to-end testing")
    parser.add_argument("--output-dir", default="data/synthetic_bangla", type=str)
    args = parser.parse_args()
    generate_synthetic_data(Path(args.output_dir))


if __name__ == "__main__":
    main()
