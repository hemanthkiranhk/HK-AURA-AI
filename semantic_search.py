
import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np

from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from typing import Any, Dict, List, Optional


# =========================================================
# HK AURA AI — UNIVERSAL SEMANTIC VISUAL SEARCH
# =========================================================

MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE = 8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


# Common object names for optional compatibility with
# the existing YOLO object-detection module.
# CLIP semantic search itself is not restricted to this list.

OBJECT_GROUPS = {
    "person": ["person", "people", "human", "man", "woman"],
    "car": ["car", "vehicle", "automobile"],
    "bus": ["bus"],
    "truck": ["truck", "lorry"],
    "bicycle": ["bicycle", "bike", "cycle"],
    "motorcycle": ["motorcycle", "motorbike"],
    "dog": ["dog"],
    "cat": ["cat"],
    "backpack": ["backpack", "rucksack"],
    "handbag": ["handbag", "purse", "bag"],
    "suitcase": ["suitcase", "luggage"],
    "bottle": ["bottle", "water bottle"],
    "chair": ["chair"],
    "laptop": ["laptop", "computer"],
    "cell phone": ["phone", "mobile", "cell phone"],
    "sports ball": ["ball", "sports ball"],
    "train": ["train"],
}


# =========================================================
# MODEL LOADING
# =========================================================

@st.cache_resource(show_spinner="Loading HK AURA AI visual intelligence...")
def load_clip_model():

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    model = CLIPModel.from_pretrained(MODEL_NAME)

    model.to(DEVICE)

    model.eval()

    return processor, model


# =========================================================
# IMAGE PREPARATION
# =========================================================

def prepare_image(image: Any) -> Optional[Image.Image]:

    if image is None:
        return None

    try:

        if isinstance(image, Image.Image):
            return image.convert("RGB")

        if isinstance(image, np.ndarray):

            if image.size == 0:
                return None

            array = image

            if array.ndim == 2:
                return Image.fromarray(array).convert("RGB")

            if array.ndim != 3:
                return None

            if array.shape[2] == 4:
                array = array[:, :, :3]

            # OpenCV frames are normally BGR.
            # Convert to RGB for CLIP.
            array = array[:, :, ::-1]

            array = np.ascontiguousarray(array)

            return Image.fromarray(array).convert("RGB")

        return None

    except Exception:
        return None


# =========================================================
# FRAME EXTRACTION
# =========================================================

def get_frame_image(frame: Any) -> Optional[Any]:

    if isinstance(frame, dict):

        for key in (
            "image",
            "frame",
            "img",
            "original_frame",
            "annotated_image"
        ):

            if frame.get(key) is not None:
                return frame[key]

        return None

    return frame


def get_frame_metadata(frame: Any) -> Dict[str, Any]:

    if not isinstance(frame, dict):
        return {}

    return {
        "video": frame.get(
            "video",
            frame.get("video_name", "Unknown video")
        ),
        "timestamp": frame.get(
            "timestamp",
            frame.get("time", 0)
        )
    }


# =========================================================
# NATURAL LANGUAGE QUERY PROMPTS
# =========================================================

def build_search_prompts(query: str) -> List[str]:

    query = str(query).strip()

    if not query:
        return []

    return [
        query,
        f"A video frame showing {query}",
        f"A photograph showing {query}",
        f"A scene containing {query}",
        f"A camera image showing {query}",
    ]


# =========================================================
# TEXT EMBEDDINGS
# =========================================================

def encode_text_prompts(
    prompts: List[str],
    processor,
    model
):

    inputs = processor(
        text=prompts,
        return_tensors="pt",
        padding=True,
        truncation=True
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        features = model.get_text_features(**inputs)

        features = F.normalize(features, p=2, dim=-1)

    return features


# =========================================================
# IMAGE EMBEDDINGS
# =========================================================

def encode_image_batch(
    images: List[Image.Image],
    processor,
    model
):

    inputs = processor(
        images=images,
        return_tensors="pt"
    )

    inputs = {
        key: value.to(DEVICE)
        for key, value in inputs.items()
    }

    with torch.no_grad():

        features = model.get_image_features(**inputs)

        features = F.normalize(features, p=2, dim=-1)

    return features


# =========================================================
# OPTIONAL OBJECT GROUP COMPATIBILITY
# =========================================================

def get_required_object_groups(query: str) -> List[str]:

    query_words = set(
        str(query).lower().replace(",", " ").split()
    )

    required = []

    for label, synonyms in OBJECT_GROUPS.items():

        if any(
            synonym in query_words
            for synonym in synonyms
        ):

            required.append(label)

    return required


# =========================================================
# MAIN SEMANTIC SEARCH
# =========================================================

def search_video_frames(
    query: str,
    frames: List[Any],
    top_k: int = 50,
    minimum_similarity: float = 0.0
) -> List[Dict[str, Any]]:

    query = str(query).strip()

    if not query or not frames:
        return []

    if not 0.0 <= minimum_similarity <= 1.0:
        minimum_similarity = 0.0

    try:

        processor, model = load_clip_model()

    except Exception as error:

        st.error(
            f"Visual search model could not load: {error}"
        )

        return []

    prompts = build_search_prompts(query)

    if not prompts:
        return []

    try:

        text_features = encode_text_prompts(
            prompts,
            processor,
            model
        )

    except Exception as error:

        st.error(
            f"Text understanding failed: {error}"
        )

        return []

    results = []

    valid_frames = []

    valid_images = []

    # Prepare frames without losing their original metadata.
    for index, frame in enumerate(frames):

        raw_image = get_frame_image(frame)

        image = prepare_image(raw_image)

        if image is None:
            continue

        valid_frames.append((index, frame))

        valid_images.append(image)

    if not valid_images:
        return []

    # Process images in batches to reduce memory use.
    for start in range(0, len(valid_images), BATCH_SIZE):

        batch_images = valid_images[
            start:start + BATCH_SIZE
        ]

        batch_frames = valid_frames[
            start:start + BATCH_SIZE
        ]

        try:

            image_features = encode_image_batch(
                batch_images,
                processor,
                model
            )

            # Compare each frame with all query prompts.
            similarities = image_features @ text_features.T

            # Use the strongest prompt match for each frame.
            best_scores = similarities.max(dim=1).values

            for position, score in enumerate(best_scores):

                similarity = float(score.item())

                if similarity < minimum_similarity:
                    continue

                original_index, original_frame = batch_frames[position]

                metadata = get_frame_metadata(
                    original_frame
                )

                results.append({
                    "frame_index": original_index,
                    "video": metadata.get("video"),
                    "timestamp": metadata.get("timestamp"),
                    "similarity": similarity,
                    "image": original_frame.get("image")
                    if isinstance(original_frame, dict)
                    else original_frame,
                    "query": query,
                    "verification_status": (
                        "Semantic match — object and posture "
                        "verification not yet performed"
                    ),
                    "verified_objects": [],
                    "semantic_match": True
                })

        except Exception as error:

            st.warning(
                f"Some frames could not be processed: {error}"
            )

    # Highest similarity first.
    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:max(1, int(top_k))]
    
