"""Interactive Gradio demo for BanglaCLIP (Hugging Face Spaces compatible)."""

from __future__ import annotations

import argparse
from typing import Dict

from PIL import Image

from banglaclip import BanglaCLIPConfig, BanglaCLIPModel


def build_demo(model: BanglaCLIPModel):
    import gradio as gr  # Lazy import so core SDK stays dependency-light

    def run_zero_shot(image: Image.Image, labels_csv: str, dim: int) -> Dict[str, float]:
        labels = [lbl.strip() for lbl in labels_csv.split(",") if lbl.strip()]
        if image is None or not labels:
            return {}
        ranked = model.zero_shot_classify(image, labels, dim=dim)
        return {lbl: round(prob, 4) for lbl, prob in ranked}

    return gr.Interface(
        fn=run_zero_shot,
        inputs=[
            gr.Image(type="pil", label="Input Image"),
            gr.Textbox(
                value="নৌকা, রিকশা, মসজিদ, চা বাগান, বই",
                label="Bangla Candidate Labels (comma-separated)",
            ),
            gr.Dropdown(choices=model.config.matryoshka_dims, value=model.default_dim, label="Matryoshka Dim"),
        ],
        outputs=gr.Label(num_top_classes=5, label="Zero-Shot Bangla Predictions"),
        title="BanglaCLIP Demo",
        description="Bangla-focused image-text retrieval research prototype.",
    )


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-dir", type=str, default=None)
    args = parser.parse_args()
    model = BanglaCLIPModel.from_pretrained(args.model_dir) if args.model_dir else BanglaCLIPModel(BanglaCLIPConfig())
    demo = build_demo(model)
    demo.launch()


if __name__ == "__main__":
    main()
