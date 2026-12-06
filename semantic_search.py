
import streamlit as st
import cv2
import torch
import numpy as np

from PIL import Image
from transformers import CLIPProcessor, CLIPModel


MODEL_NAME = "openai/clip-vit-base-patch32"


@st.cache_resource
def load_clip_model():
    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME)

    model.to(device)
    model.eval()

    return processor, model, device


def convert_frame(frame):
    """Convert an OpenCV BGR frame into a PIL RGB image."""
    rgb_frame = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    return Image.fromarray(rgb_frame)


def search_video_frames(query, frames, top_k=5):
    """
    Search extracted video frames using a text description.

    frames format:
    [
        {
            "image": opencv_frame,
            "video": "video_name.mp4",
            "timestamp": 5.0
        }
    ]
    """

    if not query or not query.strip():
        return []

    if not frames:
        return []

    processor, model, device = load_clip_model()

    images = [
        convert_frame(item["image"])
        for item in frames
    ]

    image_inputs = processor(
        images=images,
        return_tensors="pt",
        padding=True
    )

    text_inputs = processor(
        text=[query],
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    image_inputs = {
        key: value.to(device)
        for key, value in image_inputs.items()
    }

    text_inputs = {
        key: value.to(device)
        for key, value in text_inputs.items()
    }

    with torch.inference_mode():
        image_features = model.get_image_features(
            **image_inputs
        )

        text_features = model.get_text_features(
            **text_inputs
        )

        image_features = image_features / image_features.norm(
            dim=-1, keepdim=True
        )

        text_features = text_features / text_features.norm(
            dim=-1, keepdim=True
        )

        similarities = (
            image_features @ text_features.T
        ).squeeze(1)

    scores = similarities.cpu().numpy()

    results = []

    for index, score in enumerate(scores):
        results.append({
            "video": frames[index]["video"],
            "timestamp": frames[index]["timestamp"],
            "similarity": round(float(score), 4),
            "image": frames[index]["image"]
        })

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]
      
