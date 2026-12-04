"""Text-only paired datasets used for Romanized-Bangla alignment training."""

from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from torch.utils.data import Dataset


@dataclass(frozen=True)
class RomanizedBanglaPair:
    romanized: str
    bengali: str
    split: str


def load_text_pair_split(manifest_path: Path, split: str) -> list[RomanizedBanglaPair]:
    """Load normalized JSONL rows with romanized, bengali, and split fields."""
    pairs: list[RomanizedBanglaPair] = []
    with manifest_path.open("r", encoding="utf-8") as file_obj:
        for line_no, line in enumerate(file_obj, start=1):
            if not line.strip():
                continue
            row = json.loads(line)
            romanized = str(row.get("romanized", "")).strip()
            bengali = str(row.get("bengali", "")).strip()
            row_split = str(row.get("split", ""))
            if not romanized or not bengali or row_split not in {"train", "val", "test"}:
                raise ValueError(f"Invalid text-pair row at {manifest_path}:{line_no}")
            if row_split == split:
                pairs.append(RomanizedBanglaPair(romanized, bengali, row_split))
    return pairs


class RomanizedBanglaPairDataset(Dataset[tuple[str, str]]):
    """Yield paired Romanized-Bangla and Bengali sentences."""

    def __init__(self, pairs: list[RomanizedBanglaPair]) -> None:
        self.pairs = pairs

    def __len__(self) -> int:
        return len(self.pairs)

    def __getitem__(self, index: int) -> tuple[str, str]:
        pair = self.pairs[index]
        return pair.romanized, pair.bengali
