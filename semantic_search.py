
import streamlit as st
import cv2
import torch
import numpy as np

from PIL import Image
from typing import List, Dict, Any
import torch.nn.functional as F

MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE = 8


@st.cache_resource(show_spinner="Loading HK AURA AI visual intelligence model...")
def load_clip_model():
    from transformers import CLIPProcessor, CLIPModel

    torch.set_num_threads(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)
    model = CLIPModel.from_pretrained(MODEL_NAME)

    model.to(device)
    model.eval()

    return processor, model, device


def convert_frame(frame):

    if frame is None:
        return None

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")

    if not isinstance(frame, np.ndarray):
        return None

    if frame.size == 0:
        return None

    if len(frame.shape) == 2:
        return Image.fromarray(frame).convert("RGB")

    if len(frame.shape) == 3:

        if frame.shape[2] == 3:
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            return Image.fromarray(rgb)

        if frame.shape[2] == 4:
            rgba = cv2.cvtColor(frame, cv2.COLOR_BGRA2RGBA)
            return Image.fromarray(rgba).convert("RGB")

    return None


def extract_image_features(model, inputs):
    """
    Extract projected image features directly.
    Avoids incompatible model-output wrappers.
    """

    vision_output = model.vision_model(
        pixel_values=inputs["pixel_values"],
        return_dict=True
    )

    pooled = vision_output.pooler_output

    features = model.visual_projection(pooled)

    return F.normalize(features, p=2, dim=-1)


def extract_text_features(model, inputs):
    """
    Extract projected text features directly.
    """

    text_output = model.text_model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        return_dict=True
    )

    pooled = text_output.pooler_output

    features = model.text_projection(pooled)

    return F.normalize(features, p=2, dim=-1)


def search_video_frames(
    query: str,
    frames: List[Dict[str, Any]],
    top_k: int = 5
):
    """
    Search sampled video frames using natural-language descriptions.

    Expected frame format:
    {
        "video": "video.mp4",
        "timestamp": 5.5,
        "image": frame_image
    }

    Returns:
        video, timestamp, similarity, image
    """

    if not query or not query.strip():
        return []

    if not frames or top_k <= 0:
        return []

    valid_frames = []
    pil_images = []

    for item in frames:

        if not isinstance(item, dict):
            continue

        image = convert_frame(item.get("image"))

        if image is None:
            continue

        valid_frames.append(item)
        pil_images.append(image)

    if not pil_images:
        return []

    processor, model, device = load_clip_model()

    image_embeddings = []

    with torch.inference_mode():

        # Process image batches
        for start in range(0, len(pil_images), BATCH_SIZE):

            batch = pil_images[start:start + BATCH_SIZE]

            inputs = processor(
                images=batch,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            features = extract_image_features(model, inputs)

            image_embeddings.append(features.cpu())

        image_embeddings = torch.cat(
            image_embeddings,
            dim=0
        )

        # Process natural-language query
        text_inputs = processor(
            text=[query.strip()],
            return_tensors="pt",
            padding=True,
            truncation=True
        )

        text_inputs = {
            key: value.to(device)
            for key, value in text_inputs.items()
        }

        text_features = extract_text_features(
            model,
            text_inputs
        )

        text_features = text_features.cpu()

        # Calculate cosine similarity
        similarities = torch.matmul(
            image_embeddings,
            text_features.T
        ).squeeze(1)

    scores = similarities.numpy()

    results = []

    for index, score in enumerate(scores):

        item = valid_frames[index]

        results.append({
            "video": item.get("video", "Unknown video"),
            "timestamp": item.get("timestamp", 0),
            "similarity": round(float(score), 4),
            "image": item.get("image")
        })

    results.sort(
        key=lambda result: result["similarity"],
        reverse=True
    )

    return results[:top_k]
        
