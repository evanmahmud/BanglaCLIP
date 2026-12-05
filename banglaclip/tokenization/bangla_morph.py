"""Unicode-normalized Bangla morphology processor, HF tokenizer bridge, and hard-negative generator."""

from __future__ import annotations

import hashlib
import re
import unicodedata
from dataclasses import dataclass
from typing import Any, List, Optional, Tuple

import torch

# Common Bangla inflectional suffixes & case markers (bibhokti / determiners)
BANGLA_SUFFIXES: Tuple[str, ...] = (
    "গুলোর",
    "গুলোকে",
    "গুলোতে",
    "গুলো",
    "গুলি",
    "দেরকে",
    "দের",
    "টার",
    "টাকে",
    "টাতে",
    "টির",
    "টিকে",
    "টিতে",
    "খানার",
    "খানা",
    "কে",
    "রে",
    "তে",
    "ের",
    "রা",
    "টা",
    "টি",
    "য়",
    "ে",
    "র",
)

# Spatial / relational swap pairs for morphological & compositional hard negatives
SPATIAL_SWAP_PAIRS: Tuple[Tuple[str, str], ...] = (
    ("উপরে", "নিচে"),
    ("নিচে", "উপরে"),
    ("বামে", "ডানে"),
    ("ডানে", "বামে"),
    ("সামনে", "পিছনে"),
    ("পিছনে", "সামনে"),
    ("ভিতরে", "বাইরে"),
    ("বাইরে", "ভিতরে"),
    ("বড়", "ছোট"),
    ("ছোট", "বড়"),
)

BANGLA_CHAR_START = 0x0980
BANGLA_CHAR_END = 0x09FF


def normalize_bangla(text: str) -> str:
    """Apply Unicode NFC normalization and collapse whitespace."""
    nfc = unicodedata.normalize("NFC", text.strip())
    return re.sub(r"\s+", " ", nfc)


def extract_suffix_id(word: str) -> int:
    """Return 1-indexed suffix ID (0 = no matched inflectional suffix)."""
    clean = word.lstrip("#▁")
    for idx, suffix in enumerate(BANGLA_SUFFIXES, start=1):
        if len(clean) > len(suffix) + 1 and clean.endswith(suffix):
            return idx
    return 0


def word_to_char_ids(word: str, max_chars: int = 12) -> List[int]:
    """Map Bangla graphemes and Romanized-Bangla ASCII characters to compact IDs."""
    clean = word.lstrip("#▁")
    ids: List[int] = []
    for ch in clean[:max_chars]:
        cp = ord(ch)
        if BANGLA_CHAR_START <= cp <= BANGLA_CHAR_END:
            ids.append(cp - BANGLA_CHAR_START + 2)  # 2..129
        elif 0x41 <= cp <= 0x5A:
            ids.append(cp - 0x41 + 130)  # A-Z: 130..155
        elif 0x61 <= cp <= 0x7A:
            ids.append(cp - 0x61 + 156)  # a-z: 156..181
        elif 0x30 <= cp <= 0x39:
            ids.append(cp - 0x30 + 182)  # 0-9: 182..191
        else:
            ids.append(1)  # non-Bangla / punctuation
    while len(ids) < max_chars:
        ids.append(0)  # pad
    return ids


def generate_morph_hard_negative(text: str) -> Tuple[str, bool]:
    """Synthesize a compositional hard negative by swapping spatial postpositions or case markers."""
    norm = normalize_bangla(text)
    words = norm.split(" ")

    for i, w in enumerate(words):
        for src, tgt in SPATIAL_SWAP_PAIRS:
            if w == src:
                perturbed = words.copy()
                perturbed[i] = tgt
                return " ".join(perturbed), True

    for i, w in enumerate(words):
        if w.endswith("টিকে") and len(w) > 5:
            perturbed = words.copy()
            perturbed[i] = w[:-2]
            return " ".join(perturbed), True
        if w.endswith("টি") and len(w) > 3:
            perturbed = words.copy()
            perturbed[i] = w + "কে"
            return " ".join(perturbed), True

    return norm, False


@dataclass
class BanglaMorphBatch:
    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    char_ids: torch.Tensor
    morph_ids: torch.Tensor


class BanglaMorphTokenizer:
    """Bangla morphology tokenizer supporting both standalone mode and Hugging Face AutoTokenizer."""

    def __init__(
        self,
        vocab_size: int = 32000,
        max_len: int = 96,
        max_chars: int = 12,
        pretrained_name_or_path: Optional[str] = None,
        hf_tokenizer: Optional[Any] = None,
        trust_remote_code: bool = False,
    ) -> None:
        if vocab_size < 4:
            raise ValueError("vocab_size must leave IDs for padding, special tokens, and lexical tokens.")
        if max_len < 2:
            raise ValueError("max_len must be at least 2 for start and end tokens.")
        if max_chars < 1:
            raise ValueError("max_chars must be positive.")
        self.vocab_size = vocab_size
        self.max_len = max_len
        self.max_chars = max_chars
        self.pad_id = 0
        self.cls_id = 1
        self.eos_id = 2
        self.hf_tokenizer = hf_tokenizer

        if pretrained_name_or_path and self.hf_tokenizer is None:
            from transformers import AutoTokenizer

            self.hf_tokenizer = AutoTokenizer.from_pretrained(
                pretrained_name_or_path,
                trust_remote_code=trust_remote_code,
            )
            self.vocab_size = len(self.hf_tokenizer)

    @property
    def num_morph_tags(self) -> int:
        return len(BANGLA_SUFFIXES) + 1

    def encode_batch(self, texts: List[str], device: torch.device | None = None) -> BanglaMorphBatch:
        norm_texts = [normalize_bangla(t) for t in texts]
        bsz = len(norm_texts)

        if self.hf_tokenizer is not None:
            encoded = self.hf_tokenizer(
                norm_texts,
                padding="max_length",
                truncation=True,
                max_length=self.max_len,
                return_tensors="pt",
            )
            input_ids = encoded["input_ids"]
            attention_mask = encoded["attention_mask"]
            char_ids = torch.zeros((bsz, self.max_len, self.max_chars), dtype=torch.long)
            morph_ids = torch.zeros((bsz, self.max_len), dtype=torch.long)

            for b in range(bsz):
                tokens = self.hf_tokenizer.convert_ids_to_tokens(input_ids[b].tolist())
                for idx, tok_str in enumerate(tokens[: self.max_len]):
                    if attention_mask[b, idx].item() == 0 or tok_str is None:
                        continue
                    morph_ids[b, idx] = extract_suffix_id(tok_str)
                    char_ids[b, idx] = torch.tensor(
                        word_to_char_ids(tok_str, self.max_chars), dtype=torch.long
                    )
        else:
            input_ids = torch.zeros((bsz, self.max_len), dtype=torch.long)
            attention_mask = torch.zeros((bsz, self.max_len), dtype=torch.long)
            char_ids = torch.zeros((bsz, self.max_len, self.max_chars), dtype=torch.long)
            morph_ids = torch.zeros((bsz, self.max_len), dtype=torch.long)

            for b, raw in enumerate(norm_texts):
                words = raw.split(" ")[: self.max_len - 2]
                seq = [self.cls_id]
                seq_morph = [0]
                seq_chars = [[0] * self.max_chars]

                for w in words:
                    digest = hashlib.blake2b(
                        w.encode("utf-8"), digest_size=8, person=b"BanglaCLIP-v1"
                    ).digest()
                    tid = 3 + (int.from_bytes(digest, "big") % (self.vocab_size - 3))
                    seq.append(tid)
                    seq_morph.append(extract_suffix_id(w))
                    seq_chars.append(word_to_char_ids(w, self.max_chars))

                seq.append(self.eos_id)
                seq_morph.append(0)
                seq_chars.append([0] * self.max_chars)

                length = len(seq)
                input_ids[b, :length] = torch.tensor(seq, dtype=torch.long)
                attention_mask[b, :length] = 1
                morph_ids[b, :length] = torch.tensor(seq_morph, dtype=torch.long)
                char_ids[b, :length] = torch.tensor(seq_chars, dtype=torch.long)

        if device is not None:
            input_ids = input_ids.to(device)
            attention_mask = attention_mask.to(device)
            char_ids = char_ids.to(device)
            morph_ids = morph_ids.to(device)

        return BanglaMorphBatch(
            input_ids=input_ids,
            attention_mask=attention_mask,
            char_ids=char_ids,
            morph_ids=morph_ids,
        )
