"""Command-line interface for BanglaCLIP inference and diagnostics."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from PIL import Image

from banglaclip import BanglaCLIPConfig, BanglaCLIPModel


def _load_model(model_dir: str | None) -> BanglaCLIPModel:
    if model_dir:
        return BanglaCLIPModel.from_pretrained(model_dir)
    return BanglaCLIPModel(BanglaCLIPConfig())


def main() -> None:
    parser = argparse.ArgumentParser(prog="banglaclip", description="BanglaCLIP CLI")
    sub = parser.add_subparsers(dest="command", required=True)

    p_img = sub.add_parser("embed-image", help="Extract normalized embedding for an image")
    p_img.add_argument("--image", required=True, type=str)
    p_img.add_argument("--model-dir", default=None, type=str)
    p_img.add_argument("--dim", default=None, type=int)

    p_txt = sub.add_parser("embed-text", help="Extract normalized embedding for Bangla text")
    p_txt.add_argument("--text", required=True, type=str)
    p_txt.add_argument("--model-dir", default=None, type=str)
    p_txt.add_argument("--dim", default=None, type=int)

    p_cls = sub.add_parser("classify", help="Zero-shot classify an image with Bangla labels")
    p_cls.add_argument("--image", required=True, type=str)
    p_cls.add_argument("--labels", nargs="+", required=True)
    p_cls.add_argument("--model-dir", default=None, type=str)

    args = parser.parse_args()
    model = _load_model(args.model_dir)

    if args.command == "embed-image":
        img = Image.open(Path(args.image))
        emb = model.get_image_embedding(img, dim=args.dim)
        print(json.dumps({"dim": emb.numel(), "norm": float(emb.norm().item()), "embedding": emb.tolist()[:8]}))
    elif args.command == "embed-text":
        emb = model.get_text_embedding(args.text, dim=args.dim)
        print(json.dumps({"dim": emb.numel(), "norm": float(emb.norm().item()), "embedding": emb.tolist()[:8]}))
    elif args.command == "classify":
        img = Image.open(Path(args.image))
        ranked = model.zero_shot_classify(img, args.labels)
        print(json.dumps([{"label": lbl, "probability": round(prob, 4)} for lbl, prob in ranked], ensure_ascii=False))


if __name__ == "__main__":
    main()
