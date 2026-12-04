"""Convert BanglaTLit paired text into a split-safe BanglaCLIP JSONL manifest."""

from __future__ import annotations

import argparse
import csv
import json
import random
import re
import unicodedata
from pathlib import Path
from typing import Any


def normalize(value: Any) -> str:
    text = unicodedata.normalize("NFC", str(value or "").strip())
    return re.sub(r"\s+", " ", text)


def read_rows(path: Path, file_format: str) -> list[dict[str, Any]]:
    if file_format == "auto":
        suffix = path.suffix.lower()
        file_format = {".csv": "csv", ".tsv": "tsv", ".json": "json", ".jsonl": "jsonl"}.get(suffix, "")
    if file_format == "jsonl":
        with path.open("r", encoding="utf-8") as stream:
            return [json.loads(line) for line in stream if line.strip()]
    if file_format == "json":
        payload = json.loads(path.read_text(encoding="utf-8"))
        if isinstance(payload, list):
            return payload
        if isinstance(payload, dict):
            for key in ("pairs", "data", "records", "annotations"):
                if isinstance(payload.get(key), list):
                    return payload[key]
        raise ValueError("JSON input must be a list or contain a list under pairs/data/records/annotations")
    if file_format in {"csv", "tsv"}:
        delimiter = "," if file_format == "csv" else "\t"
        with path.open("r", encoding="utf-8-sig", newline="") as stream:
            return list(csv.DictReader(stream, delimiter=delimiter))
    raise ValueError("Input format must be CSV, TSV, JSON, or JSONL (or inferable from the file extension)")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True, help="Local BanglaTLit paired-data file")
    parser.add_argument("--format", choices=("auto", "csv", "tsv", "json", "jsonl"), default="auto")
    parser.add_argument("--romanized-column", default="romanized")
    parser.add_argument("--bengali-column", default="bengali")
    parser.add_argument("--output", type=Path, default=Path("data/auxiliary/banglatlit/pairs.jsonl"))
    parser.add_argument("--val-ratio", type=float, default=0.1)
    parser.add_argument("--test-ratio", type=float, default=0.1)
    parser.add_argument("--seed", type=int, default=17)
    args = parser.parse_args()

    if not args.input.is_file():
        parser.error(f"--input file does not exist: {args.input}")
    if args.val_ratio < 0 or args.test_ratio < 0 or args.val_ratio + args.test_ratio >= 1:
        parser.error("validation and test ratios must be non-negative and sum to less than 1")

    rows = read_rows(args.input, args.format)
    pairs: dict[tuple[str, str], dict[str, str]] = {}
    for row in rows:
        romanized = normalize(row.get(args.romanized_column))
        bengali = normalize(row.get(args.bengali_column))
        if romanized and bengali:
            pairs.setdefault(
                (romanized.casefold(), bengali),
                {"romanized": romanized, "bengali": bengali},
            )
    if len(pairs) < 3:
        raise ValueError("At least three valid unique text pairs are required for grouped train/val/test splits")

    grouped: dict[str, list[dict[str, str]]] = {}
    for (romanized_key, _), pair in pairs.items():
        grouped.setdefault(romanized_key, []).append(pair)
    group_keys = list(grouped)
    random.Random(args.seed).shuffle(group_keys)
    n_test = max(1, round(len(group_keys) * args.test_ratio)) if args.test_ratio else 0
    n_val = max(1, round(len(group_keys) * args.val_ratio)) if args.val_ratio else 0
    while n_test + n_val >= len(group_keys):
        if n_val:
            n_val -= 1
        elif n_test:
            n_test -= 1
    split_by_group = {
        key: ("test" if idx < n_test else "val" if idx < n_test + n_val else "train")
        for idx, key in enumerate(group_keys)
    }

    args.output.parent.mkdir(parents=True, exist_ok=True)
    counts = {"train": 0, "val": 0, "test": 0}
    with args.output.open("w", encoding="utf-8", newline="\n") as stream:
        for key in group_keys:
            split = split_by_group[key]
            for pair in grouped[key]:
                stream.write(json.dumps({**pair, "split": split}, ensure_ascii=False) + "\n")
                counts[split] += 1
    print(f"Wrote {sum(counts.values())} unique pairs to {args.output} | splits={counts}")
    print("Split grouping uses normalized Romanized-Bangla text to keep repeated prompts together.")


if __name__ == "__main__":
    main()
