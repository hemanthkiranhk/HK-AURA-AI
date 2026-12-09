
from pathlib import Path
import json
import os

import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor


BASE_DIR = Path(__file__).resolve().parent
FRAME_DIR = BASE_DIR / "storage" / "frames"

MODEL_NAME = os.getenv(
    "AURA_CLIP_MODEL",
    "openai/clip-vit-base-patch32"
)

_model = None
_processor = None


def load_model():
    global _model, _processor

    if _model is None:
        _processor = CLIPProcessor.from_pretrained(MODEL_NAME)
        _model = CLIPModel.from_pretrained(MODEL_NAME)
        _model.eval()

    return _model, _processor


def search_visual_content(query: str, limit: int = 20) -> list:
    query = query.strip()

    if not query:
        return []

    model, processor = load_model()
    results = []

    text_inputs = processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    with torch.no_grad():
        text_features = model.get_text_features(**text_inputs)
        text_features = text_features / text_features.norm(
            dim=-1, keepdim=True
        )

    for index_file in FRAME_DIR.glob("*/index.json"):
        try:
            with index_file.open("r", encoding="utf-8") as file:
                data = json.load(file)

            video_id = data.get("video_id")
            video_folder = index_file.parent

            for frame in data.get("frames", []):
                image_path = video_folder / frame["image_file"]

                if not image_path.is_file():
                    continue

                try:
                    with Image.open(image_path) as image:
                        image = image.convert("RGB")

                        inputs = processor(
                            images=image,
                            return_tensors="pt"
                        )

                    with torch.no_grad():
                        image_features = model.get_image_features(
                            **inputs
                        )

                        image_features = image_features / image_features.norm(
                            dim=-1, keepdim=True
                        )

                        similarity = (
                            image_features @ text_features.T
                        ).item()

                    results.append({
                        "video_id": video_id,
                        "timestamp_seconds": frame.get(
                            "timestamp_seconds", 0
                        ),
                        "frame_number": frame.get("frame_number"),
                        "image_file": frame["image_file"],
                        "confidence": round(float(similarity), 4)
                    })

                except (OSError, ValueError, KeyError):
                    continue

        except (OSError, ValueError, TypeError):
            continue

    results.sort(
        key=lambda item: item["confidence"],
        reverse=True
    )

    return results[:max(1, min(limit, 100))]
  
