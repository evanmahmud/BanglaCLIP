"""Tests for BanglaCLIP retrieval benchmark metrics."""

from __future__ import annotations

import pytest
import torch

from banglaclip.datasets.pipeline import DatasetRecord, image_identity_ids
from banglaclip.evaluation.benchmark import compute_retrieval_recall


def test_retrieval_recall_deduplicates_image_gallery_for_multiple_captions() -> None:
    image_embeds = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    text_embeds = torch.tensor([[1.0, 0.0], [1.0, 0.0], [0.95, 0.31]])

    metrics = compute_retrieval_recall(
        image_embeds,
        text_embeds,
        ks=(1, 2),
        image_ids=("image-a", "image-a", "image-b"),
        text_ids=("image-a", "image-a", "image-b"),
    )

    assert metrics["i2t_R@1"] == 100.0
    assert metrics["t2i_R@1"] == pytest.approx(200.0 / 3.0)
    assert metrics["t2i_R@2"] == 100.0
    assert metrics["i2t_accuracy_top1"] == metrics["i2t_R@1"]
    assert metrics["t2i_accuracy_top1"] == metrics["t2i_R@1"]
    assert metrics["i2t_precision@1"] == 100.0
    assert metrics["t2i_precision@1"] == pytest.approx(200.0 / 3.0)
    assert metrics["t2i_f1@1"] == pytest.approx(200.0 / 3.0)


def test_retrieval_recall_keeps_paired_api_and_validates_inputs() -> None:
    embeddings = torch.eye(3)
    metrics = compute_retrieval_recall(embeddings, embeddings, ks=(1,))

    assert metrics["i2t_R@1"] == 100.0
    assert metrics["t2i_R@1"] == 100.0

    with pytest.raises(ValueError, match="equal image and text counts"):
        compute_retrieval_recall(torch.ones((2, 3)), torch.ones((3, 3)))
    with pytest.raises(ValueError, match="supplied together"):
        compute_retrieval_recall(embeddings, embeddings, image_ids=("a", "b", "c"))


def test_image_identity_ids_join_paths_and_sha256_values() -> None:
    records = [
        DatasetRecord("a.png", "caption a", "source", "license", image_sha256="hash-a"),
        DatasetRecord("a.png", "caption b", "source", "license"),
        DatasetRecord("copy.png", "caption c", "source", "license", image_sha256="hash-a"),
        DatasetRecord("b.png", "caption d", "source", "license", image_sha256="hash-b"),
        DatasetRecord("c.png", "caption e", "source", "license"),
    ]

    identities = image_identity_ids(records)

    assert identities[0] == identities[1] == identities[2] == "sha256:hash-a"
    assert identities[3] == "sha256:hash-b"
    assert identities[4] == "path:c.png"
