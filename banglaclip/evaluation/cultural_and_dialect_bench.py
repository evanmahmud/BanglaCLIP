"""BanglaCLIP-Bench Tracks 3 & 4: Cultural Taxonomy, Dialect Robustness, and Bootstrap 95% CIs."""

from __future__ import annotations

from typing import Callable, Dict, List, Sequence, Tuple

import torch

# Track 3: Bangladeshi Cultural Understanding Taxonomy (9 domains)
BANGLA_CULTURAL_TAXONOMY: Dict[str, List[str]] = {
    "clothing": ["জামদানি শাড়ি", "লুঙ্গি", "পাঞ্জাবি", "ফতুয়া", "নকশিকাঁথা"],
    "food": ["পান্তা ইলিশ", "বিরিয়ানি", "পিঠা", "রসগোল্লা", "ফুচকা"],
    "architecture": ["লালবাগ কেল্লা", "জাতীয় সংসদ ভবন", "ষাট গম্বুজ মসজিদ", "আহসান মঞ্জিল"],
    "transportation": ["রিকশা", "নৌকা", "সিএনজি অটোরিকশা", "লঞ্চ", "ভ্যানগাড়ি"],
    "festivals": ["পহেলা বৈশাখ", "ঈদ উৎসব", "দুর্গাপূজা", "নবান্ন উৎসব", "বইমেলা"],
    "rural_life": ["ধানক্ষেত", "মাছ ধরা", "গ্রামীণ হাট", "মাটির ঘর", "গরুর গাড়ি"],
    "urban_life": ["ঢাকার যানজট", "ফুটওভার ব্রিজ", "চায়ের দোকান", "কাঁচাবাজার"],
    "landmarks": ["শহীদ মিনার", "জাতীয় স্মৃতিসৌধ", "সুন্দরবন", "কক্সবাজার সমুদ্র সৈকত"],
    "traditional_objects": ["হারিকেন", "হাতপাখা", "মাটির কলসি", "ঢেঁকি", "একতারা"],
}

# Track 4: Bangla Linguistic & Dialectal Robustness Perturbations
DIALECT_AND_STYLE_VARIANTS: List[Dict[str, str]] = [
    {
        "formal_bn": "একজন মানুষ নদীর তীরে নৌকা চালাচ্ছেন।",
        "colloquial_bn": "একটা লোক নদীর পাড়ে নৌকা বাইতেছে।",
        "regional_dialect": "একজন মানু গাঙের পাড়ে নাও বাইতাছে।",
        "morphological_variant": "নৌকাটিকে নদীর তীরের মানুষটি চালাচ্ছেন।",
        "banglish": "Ekjon manush nodir pare nouka chalachche.",
    },
    {
        "formal_bn": "শিশুরা সবুজ মাঠে ফুটবল খেলছে।",
        "colloquial_bn": "বাচ্চারা সবুজ মাঠে ফুটবল খেলতেছে।",
        "regional_dialect": "পোলাপাইন সবুজ ক্ষেতে বল খেলতাছে।",
        "morphological_variant": "সবুজ মাঠটিতে শিশুদেরকে ফুটবল খেলতে দেখা যাচ্ছে।",
        "banglish": "Bacchara sobuj mathe football khelche.",
    },
]


def bootstrap_confidence_interval(
    scores: torch.Tensor,
    num_resamples: int = 1000,
    alpha: float = 0.05,
    seed: int = 42,
) -> Tuple[float, float, float]:
    """Compute (mean, ci_low, ci_high) via non-parametric bootstrap resampling."""
    n = scores.numel()
    if n == 0:
        return 0.0, 0.0, 0.0
    gen = torch.Generator(device=scores.device).manual_seed(seed)
    idx = torch.randint(0, n, (num_resamples, n), generator=gen, device=scores.device)
    boot_means = scores[idx].float().mean(dim=1).sort().values
    low_idx = int((alpha / 2.0) * num_resamples)
    high_idx = min(num_resamples - 1, int((1.0 - alpha / 2.0) * num_resamples))
    return (
        float(scores.float().mean().item()),
        float(boot_means[low_idx].item()),
        float(boot_means[high_idx].item()),
    )


def evaluate_dialect_consistency(
    encode_fn: Callable[[Sequence[str]], torch.Tensor],
    variant_groups: Sequence[Dict[str, str]] = DIALECT_AND_STYLE_VARIANTS,
) -> Dict[str, float]:
    """Measure cosine similarity retention of colloquial, dialectal, and Banglish forms vs formal Bangla."""
    keys = ["colloquial_bn", "regional_dialect", "morphological_variant", "banglish"]
    totals = {k: 0.0 for k in keys}
    count = max(1, len(variant_groups))

    for group in variant_groups:
        anchor = encode_fn([group["formal_bn"]])  # (1, D)
        for k in keys:
            cand = encode_fn([group[k]])  # (1, D)
            sim = float((anchor * cand).sum(dim=-1).item())
            totals[k] += sim

    return {f"sim_vs_formal_{k}": round(v / count, 4) for k, v in totals.items()}
