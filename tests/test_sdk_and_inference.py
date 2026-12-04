"""End-to-end tests for BanglaCLIPModel SDK, BanglaCLIPProcessor, and zero-shot evaluation."""

from __future__ import annotations

import json
from pathlib import Path

import torch
from PIL import Image

from banglaclip import BanglaCLIPConfig, BanglaCLIPModel, BanglaCLIPProcessor
from banglaclip.evaluation.zeroshot import BANGLA_PROMPT_TEMPLATES, compute_classification_metrics


def _nano_cfg() -> BanglaCLIPConfig:
    return BanglaCLIPConfig(
        model_name="banglaclip-nano-test",
        image_size=64,
        patch_size=16,
        vision_dim=64,
        vision_layers=2,
        vision_heads=4,
        text_vocab_size=1024,
        text_dim=64,
        text_layers=2,
        text_heads=4,
        max_text_len=24,
        matryoshka_dims=[16, 32, 64],
        ot_dim=32,
    )


def test_sdk_save_load_and_inference_apis(tmp_path: Path) -> None:
    cfg = _nano_cfg()
    model = BanglaCLIPModel(cfg)
    save_dir = tmp_path / "banglaclip-nano"
    model.save_pretrained(save_dir)

    loaded = BanglaCLIPModel.from_pretrained(save_dir)
    proc = BanglaCLIPProcessor.from_pretrained(save_dir)

    img = Image.new("RGB", (96, 96), color=(120, 180, 60))
    img_inputs = proc(images=img, return_tensors="pt")
    txt_inputs = proc(text=["একটি নদীর পাশে একটি নৌকা"], return_tensors="pt")

    img_emb = loaded.encode_image(**img_inputs)
    txt_emb = loaded.encode_text(**txt_inputs)
    assert img_emb.shape == (1, 64)
    assert txt_emb.shape == (1, 64)

    sim = loaded.compute_similarity(img_emb, txt_emb)
    assert sim.shape == (1, 1)

    # Batch & convenience search APIs
    gallery = loaded.encode_images([img, img], batch_size=2)
    hits = loaded.search_images("নৌকা", gallery, top_k=2)
    assert len(hits) == 2

    ranked = loaded.zero_shot_classify(img, ["নৌকা", "গাড়ি", "পাখি"])
    assert len(ranked) == 3
    assert abs(sum(score for _, score in ranked) - 1.0) < 1e-4


def test_processor_bundled_resources_use_movable_relative_paths(tmp_path: Path, monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    import banglaclip.processors.processor as processor_module

    loaded_paths: list[str] = []

    class _SavedResource:
        def save_pretrained(self, directory: str | Path) -> None:
            target = Path(directory)
            target.mkdir(parents=True, exist_ok=True)
            (target / "resource.marker").write_text("saved", encoding="utf-8")

    class _FakeTokenizer:
        def __init__(self, vocab_size, max_len, pretrained_name_or_path=None) -> None:
            self.vocab_size = vocab_size
            self.max_len = max_len
            if pretrained_name_or_path:
                loaded_paths.append(pretrained_name_or_path)
            self.hf_tokenizer = _SavedResource() if pretrained_name_or_path else None

    class _FakeImageProcessor:
        @classmethod
        def from_pretrained(cls, path: str):
            loaded_paths.append(path)
            return _SavedResource()

    monkeypatch.setattr(processor_module, "BanglaMorphTokenizer", _FakeTokenizer)
    monkeypatch.setitem(sys.modules, "transformers", SimpleNamespace(AutoImageProcessor=_FakeImageProcessor))

    original = BanglaCLIPProcessor(
        pretrained_text_name_or_path="remote-text-model",
        pretrained_vision_name_or_path="remote-vision-model",
    )
    saved = tmp_path / "saved-model"
    original.save_pretrained(saved)
    cfg = json.loads((saved / "processor_config.json").read_text(encoding="utf-8"))
    assert cfg["pretrained_text_name_or_path"] == "tokenizer"
    assert cfg["pretrained_vision_name_or_path"] == "image_processor"

    moved = tmp_path / "moved-model"
    saved.rename(moved)
    loaded_paths.clear()
    BanglaCLIPProcessor.from_pretrained(moved)
    assert loaded_paths == [
        str((moved / "image_processor").resolve()),
        str((moved / "tokenizer").resolve()),
    ]


def test_sdk_pretrained_backbones_round_trip_after_moving_bundle(tmp_path: Path, monkeypatch) -> None:
    import sys
    from types import SimpleNamespace

    class _FakeBackbone(torch.nn.Module):
        def __init__(self) -> None:
            super().__init__()
            self.config = SimpleNamespace(hidden_size=48)
            self.encoder = torch.nn.Module()
            self.encoder.layers = torch.nn.ModuleList([torch.nn.Linear(48, 48)])

        def save_pretrained(self, directory: str | Path, safe_serialization: bool = False) -> None:
            target = Path(directory)
            target.mkdir(parents=True, exist_ok=True)
            torch.save(self.state_dict(), target / "pytorch_model.bin")
            (target / "config.json").write_text('{"hidden_size": 48}', encoding="utf-8")

    class _FakeAutoModel:
        @classmethod
        def from_pretrained(cls, path: str | Path, **kwargs):
            backbone = _FakeBackbone()
            weights = Path(path) / "pytorch_model.bin"
            if weights.is_file():
                backbone.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
            return backbone

    class _FakeSavedResource:
        def save_pretrained(self, directory: str | Path) -> None:
            target = Path(directory)
            target.mkdir(parents=True, exist_ok=True)
            (target / "resource.marker").write_text("saved", encoding="utf-8")

    class _FakeImageProcessor(_FakeSavedResource):
        @classmethod
        def from_pretrained(cls, path: str | Path):
            assert Path(path).is_dir() or str(path) == "mock-vision"
            return cls()

    class _FakeTokenizer(_FakeSavedResource):
        def __len__(self) -> int:
            return 1024

    class _FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, path: str | Path):
            assert Path(path).is_dir() or str(path) == "mock-text"
            return _FakeTokenizer()

    monkeypatch.setitem(
        sys.modules,
        "transformers",
        SimpleNamespace(
            AutoModel=_FakeAutoModel,
            AutoImageProcessor=_FakeImageProcessor,
            AutoTokenizer=_FakeAutoTokenizer,
        ),
    )

    cfg = _nano_cfg()
    cfg.pretrained_text_name_or_path = "mock-text"
    cfg.pretrained_vision_name_or_path = "mock-vision"
    processor = BanglaCLIPProcessor(
        image_size=cfg.image_size,
        vocab_size=cfg.text_vocab_size,
        max_text_len=cfg.max_text_len,
        pretrained_text_name_or_path=cfg.pretrained_text_name_or_path,
        pretrained_vision_name_or_path=cfg.pretrained_vision_name_or_path,
    )
    model = BanglaCLIPModel(cfg, processor=processor)

    saved = tmp_path / "saved-model"
    model.save_pretrained(saved)
    moved = tmp_path / "moved-model"
    saved.rename(moved)
    loaded = BanglaCLIPModel.from_pretrained(moved)

    assert (moved / "vision_backbone" / "pytorch_model.bin").is_file()
    assert (moved / "text_backbone" / "pytorch_model.bin").is_file()
    assert (moved / "tokenizer" / "resource.marker").is_file()
    assert (moved / "image_processor" / "resource.marker").is_file()
    original_state = model.core.state_dict()
    loaded_state = loaded.core.state_dict()
    assert original_state.keys() == loaded_state.keys()
    for key, value in original_state.items():
        torch.testing.assert_close(value, loaded_state[key])


def test_zeroshot_metrics() -> None:
    assert len(BANGLA_PROMPT_TEMPLATES) >= 5
    preds = torch.tensor([0, 1, 2, 1])
    targets = torch.tensor([0, 1, 1, 1])
    metrics = compute_classification_metrics(preds, targets, num_classes=3)
    assert metrics["top1_accuracy"] == 75.0
    assert 0.0 < metrics["macro_f1"] <= 100.0
