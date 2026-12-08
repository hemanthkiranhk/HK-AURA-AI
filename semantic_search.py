
# ============================================================
# HK HYPERTECH — AURA AI
# UNIVERSAL SEMANTIC VISUAL SEARCH ENGINE
# VERSION 4.0
# ============================================================

import streamlit as st
import torch
import torch.nn.functional as F
import numpy as np

from PIL import Image
from transformers import CLIPModel, CLIPProcessor
from typing import Any, Dict, List, Optional


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "openai/clip-vit-base-patch32"

BATCH_SIZE = 8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


OBJECT_GROUPS = {
    "person": [
        "person", "people", "human", "man",
        "woman", "girl", "boy", "pedestrian"
    ],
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


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading AURA visual intelligence...")
def load_clip_model():

    processor = CLIPProcessor.from_pretrained(
        MODEL_NAME
    )

    model = CLIPModel.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)
    model.eval()

    return processor, model


# ============================================================
# IMAGE PREPARATION
# ============================================================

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
                return Image.fromarray(
                    array.astype(np.uint8)
                ).convert("RGB")

            if array.ndim != 3:
                return None

            if array.shape[2] == 1:
                array = array[:, :, 0]

                return Image.fromarray(
                    array.astype(np.uint8)
                ).convert("RGB")

            if array.shape[2] == 4:
                array = array[:, :, :3]

            if array.shape[2] != 3:
                return None

            # OpenCV images are BGR.
            # Convert to RGB for CLIP.
            array = array[:, :, ::-1]

            array = np.ascontiguousarray(array)

            if array.dtype != np.uint8:
                array = np.clip(
                    array, 0, 255
                ).astype(np.uint8)

            return Image.fromarray(array).convert("RGB")

        return None

    except Exception:
        return None


# ============================================================
# FRAME EXTRACTION
# ============================================================

def get_frame_image(
    frame: Any
) -> Optional[Any]:

    if isinstance(frame, dict):

        for key in (
            "image",
            "frame",
            "img",
            "original_frame",
            "annotated_image"
        ):

            value = frame.get(key)

            if value is not None:
                return value

        return None

    return frame


def get_frame_metadata(
    frame: Any
) -> Dict[str, Any]:

    if not isinstance(frame, dict):
        return {
            "video": "Unknown video",
            "timestamp": 0
        }

    return {
        "video": frame.get(
            "video",
            frame.get(
                "video_name",
                "Unknown video"
            )
        ),
        "timestamp": frame.get(
            "timestamp",
            frame.get("time", 0)
        )
    }


# ============================================================
# NATURAL LANGUAGE PROMPT ENGINE
# ============================================================

def build_search_prompts(
    query: str
) -> List[str]:

    query = str(query or "").strip()

    if not query:
        return []

    return [
        query,
        f"A video frame showing {query}",
        f"A photograph of {query}",
        f"A scene containing {query}",
        f"A camera image showing {query}"
    ]


# ============================================================
# TEXT EMBEDDINGS
# ============================================================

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

    with torch.inference_mode():

        features = model.get_text_features(
            **inputs
        )

        features = F.normalize(
            features.float(),
            p=2,
            dim=-1
        )

    return features


# ============================================================
# IMAGE EMBEDDINGS
# ============================================================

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

    with torch.inference_mode():

        features = model.get_image_features(
            **inputs
        )

        features = F.normalize(
            features.float(),
            p=2,
            dim=-1
        )

    return features


# ============================================================
# OBJECT GROUP COMPATIBILITY
# ============================================================

def get_required_object_groups(
    query: str
) -> List[str]:

    query = str(query or "").lower()

    required = []

    for label, synonyms in OBJECT_GROUPS.items():

        for synonym in synonyms:

            if synonym in query:

                required.append(label)
                break

    return list(dict.fromkeys(required))


# ============================================================
# TEXT FEATURE ENSEMBLE
# ============================================================

def create_query_embedding(
    query: str,
    processor,
    model
):

    prompts = build_search_prompts(query)

    if not prompts:
        return None

    text_features = encode_text_prompts(
        prompts,
        processor,
        model
    )

    # Average prompt embeddings to reduce dependence
    # on a single wording template.
    query_embedding = text_features.mean(
        dim=0,
        keepdim=True
    )

    return F.normalize(
        query_embedding,
        p=2,
        dim=-1
    )


# ============================================================
# FRAME BATCH PROCESSING
# ============================================================

def process_frame_batch(
    images,
    processor,
    model,
    query_embedding
):

    image_features = encode_image_batch(
        images,
        processor,
        model
    )

    similarities = (
        image_features @ query_embedding.T
    )

    return similarities.squeeze(-1)


# ============================================================
# MAIN SEMANTIC SEARCH
# ============================================================

def search_video_frames(
    query: str,
    frames: List[Any],
    top_k: int = 50,
    minimum_similarity: float = 0.0
) -> List[Dict[str, Any]]:

    query = str(query or "").strip()

    if not query or not isinstance(frames, list):
        return []

    if not frames:
        return []

    try:

        top_k = max(
            1,
            min(int(top_k), len(frames))
        )

        minimum_similarity = float(
            minimum_similarity
        )

        if not np.isfinite(minimum_similarity):
            return []

        # Cosine similarity can be negative.
        if not -1.0 <= minimum_similarity <= 1.0:
            return []

    except (TypeError, ValueError):
        return []

    # --------------------------------------------------------
    # LOAD MODEL
    # --------------------------------------------------------

    try:

        processor, model = load_clip_model()

    except Exception as error:

        st.error(
            f"AURA visual model could not load: {error}"
        )

        return []

    # --------------------------------------------------------
    # CREATE QUERY EMBEDDING
    # --------------------------------------------------------

    try:

        query_embedding = create_query_embedding(
            query,
            processor,
            model
        )

        if query_embedding is None:
            return []

    except Exception as error:

        st.error(
            f"AURA query processing failed: {error}"
        )

        return []

    # --------------------------------------------------------
    # PREPARE ORIGINAL FRAMES
    # --------------------------------------------------------

    valid_frames = []

    valid_images = []

    for index, frame in enumerate(frames):

        raw_image = get_frame_image(frame)

        image = prepare_image(raw_image)

        if image is None:
            continue

        valid_frames.append({
            "index": index,
            "frame": frame,
            "raw_image": raw_image
        })

        valid_images.append(image)

    if not valid_images:
        return []

    # --------------------------------------------------------
    # BATCH IMAGE PROCESSING
    # --------------------------------------------------------

    results = []

    for start in range(
        0,
        len(valid_images),
        BATCH_SIZE
    ):

        batch_images = valid_images[
            start:start + BATCH_SIZE
        ]

        batch_frames = valid_frames[
            start:start + BATCH_SIZE
        ]

        try:

            scores = process_frame_batch(
                batch_images,
                processor,
                model,
                query_embedding
            )

            for position, score in enumerate(scores):

                similarity = float(score.item())

                if not np.isfinite(similarity):
                    continue

                if similarity < minimum_similarity:
                    continue

                frame_info = batch_frames[position]

                original_index = frame_info["index"]

                original_frame = frame_info["frame"]

                metadata = get_frame_metadata(
                    original_frame
                )

                results.append({

                    # Both keys are retained for compatibility.
                    "index": original_index,
                    "frame_index": original_index,

                    "video": metadata["video"],

                    "timestamp": metadata["timestamp"],

                    "similarity": similarity,

                    # Keep the actual source frame.
                    # Search engine can analyse PIL or ndarray.
                    "image": frame_info["raw_image"],

                    "query": query,

                    "verification_status": (
                        "Semantic candidate — "
                        "independent verification pending"
                    ),

                    "verified_objects": [],

                    "semantic_match": True,

                    "object_verified": False,

                    "posture_verified": False,

                    "activity_verified": False

                })

        except Exception as error:

            # Recover individual frames if a batch fails.
            for position, image in enumerate(batch_images):

                try:

                    scores = process_frame_batch(
                        [image],
                        processor,
                        model,
                        query_embedding
                    )

                    similarity = float(
                        scores[0].item()
                    )

                    if not np.isfinite(similarity):
                        continue

                    if similarity < minimum_similarity:
                        continue

                    frame_info = batch_frames[position]

                    metadata = get_frame_metadata(
                        frame_info["frame"]
                    )

                    results.append({

                        "index": frame_info["index"],
                        "frame_index": frame_info["index"],

                        "video": metadata["video"],
                        "timestamp": metadata["timestamp"],

                        "similarity": similarity,

                        "image": frame_info["raw_image"],

                        "query": query,

                        "verification_status": (
                            "Semantic candidate — "
                            "independent verification pending"
                        ),

                        "verified_objects": [],

                        "semantic_match": True,

                        "object_verified": False,
                        "posture_verified": False,
                        "activity_verified": False

                    })

                except Exception:
                    continue

    # --------------------------------------------------------
    # RANK RESULTS
    # --------------------------------------------------------

    results.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return results[:top_k]
                
