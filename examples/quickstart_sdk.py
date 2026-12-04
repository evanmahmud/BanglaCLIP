"""Quickstart example demonstrating the BanglaCLIP Python SDK."""

from __future__ import annotations

from PIL import Image

from banglaclip import BanglaCLIPConfig, BanglaCLIPModel, BanglaCLIPProcessor


def main() -> None:
    config = BanglaCLIPConfig(
        model_name="banglaclip-nano-demo",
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
    model = BanglaCLIPModel(config)
    processor = model.processor

    image = Image.new("RGB", (128, 128), color=(30, 144, 255))
    image_inputs = processor(images=image, return_tensors="pt")
    text_inputs = processor(text=["একটি নদীর পাশে একটি নৌকা"], return_tensors="pt")

    image_embeddings = model.encode_image(**image_inputs)
    text_embeddings = model.encode_text(**text_inputs)
    similarity = model.compute_similarity(image_embeddings, text_embeddings)

    print("Image embedding shape:", tuple(image_embeddings.shape))
    print("Text embedding shape:", tuple(text_embeddings.shape))
    print("Similarity score:", float(similarity.item()))


if __name__ == "__main__":
    main()
