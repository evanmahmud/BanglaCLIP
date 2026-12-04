"""Generate minimal-pair Bangla compositional stress-test pairs (Winoground-BN) from a test manifest."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, List

from banglaclip.tokenization.bangla_morph import generate_morph_hard_negative


def build_compositional_pairs(manifest_path: Path, split: str = "test", max_pairs: int = 500) -> List[Dict[str, str]]:
    pairs: List[Dict[str, str]] = []
    with open(manifest_path, "r", encoding="utf-8") as f:
        for line in f:
            if not line.strip():
                continue
            item = json.loads(line)
            if item.get("split") != split:
                continue
            cap_pos = item["caption"]
            cap_neg, modified = generate_morph_hard_negative(cap_pos)
            if modified and cap_neg != cap_pos:
                pairs.append(
                    {
                        "image_path": item["image_path"],
                        "caption_pos": cap_pos,
                        "caption_neg": cap_neg,
                        "source": item.get("source", "unknown"),
                    }
                )
            if len(pairs) >= max_pairs:
                break
    return pairs


def main() -> None:
    parser = argparse.ArgumentParser(description="Build Winoground-BN compositional stress-test pairs")
    parser.add_argument("--manifest", required=True, type=str)
    parser.add_argument("--split", default="test", type=str)
    parser.add_argument("--max-pairs", default=500, type=int)
    parser.add_argument("--output", default="data/winoground_bn.jsonl", type=str)
    args = parser.parse_args()

    pairs = build_compositional_pairs(Path(args.manifest), split=args.split, max_pairs=args.max_pairs)
    out_path = Path(args.output)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_path, "w", encoding="utf-8") as f:
        for row in pairs:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    print(f"Exported {len(pairs)} Winoground-BN compositional pairs -> {out_path}")


if __name__ == "__main__":
    main()
