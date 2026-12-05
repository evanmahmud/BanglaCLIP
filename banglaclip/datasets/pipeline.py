"""BanglaCLIP Dataset Engineering: validation, dHash deduplication, and leakage-free splitting."""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional, Sequence, Set, Tuple

import torch
from PIL import Image, UnidentifiedImageError
from torch.utils.data import Dataset

from banglaclip.tokenization.bangla_morph import normalize_bangla

BANGLA_CHAR_RE = re.compile(r"[\u0980-\u09FF]")


@dataclass
class DatasetRecord:
    image_path: str
    caption: str
    source: str
    license_name: str
    image_sha256: str = ""
    dhash: str = ""
    split: str = "train"


def image_identity_ids(records: Sequence[DatasetRecord]) -> List[str]:
    """Return stable IDs that join records sharing an exact path or SHA-256 image hash."""
    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    first_by_path: Dict[str, int] = {}
    first_by_sha: Dict[str, int] = {}
    for index, record in enumerate(records):
        previous_path = first_by_path.setdefault(record.image_path, index)
        union(index, previous_path)
        if record.image_sha256:
            previous_sha = first_by_sha.setdefault(record.image_sha256, index)
            union(index, previous_sha)

    paths_by_group: Dict[int, List[str]] = {}
    hashes_by_group: Dict[int, List[str]] = {}
    for index, record in enumerate(records):
        root = find(index)
        paths_by_group.setdefault(root, []).append(record.image_path)
        if record.image_sha256:
            hashes_by_group.setdefault(root, []).append(record.image_sha256)

    identity_by_group = {
        root: f"sha256:{min(hashes)}" if hashes else f"path:{min(paths_by_group[root])}"
        for root, hashes in hashes_by_group.items()
    }
    for root, paths in paths_by_group.items():
        identity_by_group.setdefault(root, f"path:{min(paths)}")
    return [identity_by_group[find(index)] for index in range(len(records))]


@dataclass
class _BKNode:
    value: int
    children: Dict[int, "_BKNode"] = field(default_factory=dict)


class _DHashBKTree:
    """Index perceptual hashes for radius queries without scanning every prior record."""

    def __init__(self) -> None:
        self.root: Optional[_BKNode] = None

    def add(self, value: int) -> None:
        if self.root is None:
            self.root = _BKNode(value)
            return
        node = self.root
        while True:
            distance = (value ^ node.value).bit_count()
            if distance == 0:
                return
            child = node.children.get(distance)
            if child is None:
                node.children[distance] = _BKNode(value)
                return
            node = child

    def query(self, value: int, radius: int) -> List[int]:
        if self.root is None:
            return []
        matches: List[int] = []
        pending = [self.root]
        while pending:
            node = pending.pop()
            distance = (value ^ node.value).bit_count()
            if distance <= radius:
                matches.append(node.value)
            lower = distance - radius
            upper = distance + radius
            pending.extend(
                child for edge, child in node.children.items() if lower <= edge <= upper
            )
        return matches


def is_valid_bangla_caption(text: str, min_chars: int = 6, min_bangla_ratio: float = 0.5) -> bool:
    """Validate normalized caption length and Bangla script proportion."""
    norm = normalize_bangla(text)
    if len(norm) < min_chars:
        return False
    non_space = [c for c in norm if not c.isspace()]
    if not non_space:
        return False
    bangla_count = sum(1 for c in non_space if BANGLA_CHAR_RE.match(c))
    return (bangla_count / len(non_space)) >= min_bangla_ratio


def compute_dhash(image: Image.Image, hash_size: int = 8) -> str:
    """Compute a 64-bit difference hash (dHash) for near-duplicate image detection."""
    gray = image.convert("L").resize((hash_size + 1, hash_size), Image.Resampling.BILINEAR)
    get_flattened_data = getattr(gray, "get_flattened_data", None)
    pixels = list(get_flattened_data() if callable(get_flattened_data) else gray.getdata())
    bits: List[str] = []
    for row in range(hash_size):
        row_start = row * (hash_size + 1)
        for col in range(hash_size):
            bits.append("1" if pixels[row_start + col] < pixels[row_start + col + 1] else "0")
    return f"{int(''.join(bits), 2):0{hash_size * hash_size // 4}x}"


def hamming_distance_hex(h1: str, h2: str) -> int:
    """Compute Hamming distance between two hex-encoded perceptual hashes."""
    return (int(h1, 16) ^ int(h2, 16)).bit_count()


def validate_and_deduplicate_records(
    records: Iterable[DatasetRecord],
    min_resolution: int = 128,
    near_dup_threshold: int = 4,
) -> List[DatasetRecord]:
    """Filter corrupted images, non-Bangla captions, and near-duplicate image-caption pairs."""
    kept: List[DatasetRecord] = []
    seen_hashes: List[str] = []
    seen_captions: Set[str] = set()

    for rec in records:
        if not is_valid_bangla_caption(rec.caption):
            continue
        norm_cap = normalize_bangla(rec.caption)
        path = Path(rec.image_path)
        if not path.is_file():
            continue

        try:
            with Image.open(path) as img:
                img.verify()
            with Image.open(path) as img:
                rgb = img.convert("RGB")
                if min(rgb.size) < min_resolution:
                    continue
                dhash = compute_dhash(rgb)
        except (UnidentifiedImageError, OSError, ValueError):
            continue

        # Check near-duplicate image + identical caption
        is_dup = any(hamming_distance_hex(dhash, h) <= near_dup_threshold for h in seen_hashes)
        if is_dup and norm_cap in seen_captions:
            continue

        sha = hashlib.sha256(path.read_bytes()).hexdigest()
        seen_hashes.append(dhash)
        seen_captions.add(norm_cap)
        kept.append(
            DatasetRecord(
                image_path=str(path),
                caption=norm_cap,
                source=rec.source,
                license_name=rec.license_name,
                image_sha256=sha,
                dhash=dhash,
                split=rec.split,
            )
        )
    return kept


def assign_leakage_free_splits(
    records: Sequence[DatasetRecord],
    val_ratio: float = 0.05,
    test_ratio: float = 0.05,
    seed: int = 42,
    near_dup_threshold: int = 4,
) -> List[DatasetRecord]:
    """Keep exact and near-duplicate image groups inside a single split."""
    if not 0 <= near_dup_threshold <= 64:
        raise ValueError("near_dup_threshold must be between 0 and 64 bits.")

    parent = list(range(len(records)))

    def find(index: int) -> int:
        while parent[index] != index:
            parent[index] = parent[parent[index]]
            index = parent[index]
        return index

    def union(left: int, right: int) -> None:
        left_root = find(left)
        right_root = find(right)
        if left_root != right_root:
            parent[right_root] = left_root

    first_by_sha: Dict[str, int] = {}
    first_by_path: Dict[str, int] = {}
    records_by_hash: Dict[int, List[int]] = {}
    for index, rec in enumerate(records):
        previous_path_record = first_by_path.setdefault(rec.image_path, index)
        union(index, previous_path_record)
        if rec.image_sha256:
            previous = first_by_sha.setdefault(rec.image_sha256, index)
            union(index, previous)
        try:
            hash_value = int(rec.dhash, 16) if rec.dhash else None
        except ValueError:
            hash_value = None
        if hash_value is not None:
            records_by_hash.setdefault(hash_value, []).append(index)

    hash_values = sorted(records_by_hash)
    hash_tree = _DHashBKTree()
    for value in hash_values:
        same_hash_records = records_by_hash[value]
        for duplicate_index in same_hash_records[1:]:
            union(same_hash_records[0], duplicate_index)
        for neighbor in hash_tree.query(value, near_dup_threshold):
            union(same_hash_records[0], records_by_hash[neighbor][0])
        hash_tree.add(value)

    components: Dict[int, List[int]] = {}
    for index in range(len(records)):
        components.setdefault(find(index), []).append(index)
    groups: Dict[str, List[DatasetRecord]] = {}
    for member_indices in components.values():
        stable_keys: List[str] = []
        for index in member_indices:
            rec = records[index]
            if rec.image_sha256:
                stable_keys.append(f"sha:{rec.image_sha256}")
            if rec.dhash:
                try:
                    stable_keys.append(f"dhash:{int(rec.dhash, 16):016x}")
                except ValueError:
                    pass
            if not rec.image_sha256 and not rec.dhash:
                stable_keys.append(f"path:{rec.image_path}")
        group_key = min(stable_keys) if stable_keys else f"record:{min(member_indices)}"
        groups[group_key] = [records[index] for index in member_indices]

    keys = sorted(groups.keys())
    gen = torch.Generator().manual_seed(seed)
    perm = torch.randperm(len(keys), generator=gen).tolist()
    ordered_keys = [keys[i] for i in perm]

    n_total = len(ordered_keys)
    n_test = int(n_total * test_ratio)
    n_val = int(n_total * val_ratio)

    assigned: List[DatasetRecord] = []
    for idx, k in enumerate(ordered_keys):
        if idx < n_test:
            split = "test"
        elif idx < n_test + n_val:
            split = "val"
        else:
            split = "train"
        for rec in groups[k]:
            assigned.append(
                DatasetRecord(
                    image_path=rec.image_path,
                    caption=rec.caption,
                    source=rec.source,
                    license_name=rec.license_name,
                    image_sha256=rec.image_sha256,
                    dhash=rec.dhash,
                    split=split,
                )
            )
    return assigned


class BanglaImageTextDataset(Dataset):
    """PyTorch Dataset yielding normalized image tensors and Bangla captions."""

    def __init__(
        self,
        records: Sequence[DatasetRecord],
        image_size: int = 224,
        pretrained_vision_name_or_path: Optional[str] = None,
        trust_remote_code: bool = False,
        return_image_ids: bool = False,
    ) -> None:
        self.records = list(records)
        self.image_size = image_size
        self.return_image_ids = return_image_ids
        self.image_ids = image_identity_ids(self.records) if return_image_ids else []
        self.image_processor = None
        if pretrained_vision_name_or_path:
            from transformers import AutoImageProcessor

            self.image_processor = AutoImageProcessor.from_pretrained(
                pretrained_vision_name_or_path,
                trust_remote_code=trust_remote_code,
            )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> Tuple[torch.Tensor, str] | Tuple[torch.Tensor, str, str]:
        rec = self.records[idx]
        with Image.open(rec.image_path) as img:
            rgb = img.convert("RGB")
            if self.image_processor is not None:
                tensor = self.image_processor(images=rgb, return_tensors="pt")["pixel_values"][0]
            else:
                rgb = rgb.resize((self.image_size, self.image_size), Image.Resampling.BICUBIC)
                get_flattened_data = getattr(rgb, "get_flattened_data", None)
                pixels = get_flattened_data() if callable(get_flattened_data) else rgb.getdata()
                tensor = torch.tensor(list(pixels), dtype=torch.float32)
                tensor = tensor.view(self.image_size, self.image_size, 3).permute(2, 0, 1) / 255.0
                mean = torch.tensor([0.48145466, 0.4578275, 0.40821073]).view(3, 1, 1)
                std = torch.tensor([0.26862954, 0.26130258, 0.27577711]).view(3, 1, 1)
                tensor = (tensor - mean) / std
        if self.return_image_ids:
            return tensor, rec.caption, self.image_ids[idx]
        return tensor, rec.caption
