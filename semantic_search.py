
# ============================================================
# HK HYPERTECH — AURA AI
# ADVANCED SEMANTIC VISUAL RETRIEVAL ENGINE
# VERSION 5.0
# ============================================================

from __future__ import annotations

import re
from typing import Any, Dict, List, Optional, Tuple

import numpy as np
import streamlit as st
import torch
import torch.nn.functional as F

from PIL import Image
from transformers import CLIPModel, CLIPProcessor


# ============================================================
# CONFIGURATION
# ============================================================

MODEL_NAME = "openai/clip-vit-base-patch32"

BATCH_SIZE = 8

DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

ENGINE_NAME = "AURA CLIP Semantic Retrieval"
ENGINE_VERSION = "5.0"


# ============================================================
# OBJECT VOCABULARY
# ============================================================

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
# TEXT NORMALIZATION
# ============================================================

def normalize_query(query: Any) -> str:
    """Normalize a natural-language search query."""

    if query is None:
        return ""

    query = str(query).strip().lower()

    query = re.sub(r"\s+", " ", query)

    return query


# ============================================================
# MODEL LOADING
# ============================================================

@st.cache_resource(show_spinner="Loading AURA visual intelligence...")
def load_clip_model() -> Tuple[Any, Any]:
    """
    Load and cache the CLIP model.

    Model downloads require an available network connection
    on the first load.
    """

    processor = CLIPProcessor.from_pretrained(
        MODEL_NAME
    )

    model = CLIPModel.from_pretrained(
        MODEL_NAME
    )

    model.to(DEVICE)
    model.eval()

    return processor, model


def get_engine_status() -> Dict[str, Any]:
    """Return model configuration and runtime information."""

    return {
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,
        "model": MODEL_NAME,
        "device": DEVICE,
        "batch_size": BATCH_SIZE,
        "available": True
    }


# ============================================================
# IMAGE PREPARATION
# ============================================================

def prepare_image(
    image: Any
) -> Optional[Image.Image]:
    """
    Convert supported image formats into RGB PIL images.

    NumPy arrays are interpreted as OpenCV BGR/BGRA images.
    PIL images are interpreted as normal RGB-compatible images.
    """

    if image is None:
        return None

    try:

        if isinstance(image, Image.Image):

            return image.convert("RGB")

        if not isinstance(image, np.ndarray):
            return None

        if image.size == 0:
            return None

        array = image

        if array.ndim == 2:

            if array.dtype != np.uint8:

                if np.issubdtype(array.dtype, np.floating):
                    if np.nanmax(array) <= 1.0:
                        array = array * 255.0

                array = np.nan_to_num(
                    array,
                    nan=0.0,
                    posinf=255.0,
                    neginf=0.0
                )

                array = np.clip(
                    array, 0, 255
                ).astype(np.uint8)

            return Image.fromarray(array).convert("RGB")

        if array.ndim != 3:
            return None

        if array.shape[2] == 1:

            array = array[:, :, 0]

            return prepare_image(array)

        if array.shape[2] == 4:

            array = array[:, :, :3]

        if array.shape[2] != 3:
            return None

        if array.dtype != np.uint8:

            if np.issubdtype(array.dtype, np.floating):

                finite_values = array[
                    np.isfinite(array)
                ]

                if finite_values.size == 0:
                    return None

                if finite_values.max() <= 1.0:
                    array = array * 255.0

            array = np.nan_to_num(
                array,
                nan=0.0,
                posinf=255.0,
                neginf=0.0
            )

            array = np.clip(
                array, 0, 255
            ).astype(np.uint8)

        # OpenCV BGR -> RGB.
        array = array[:, :, ::-1]

        array = np.ascontiguousarray(array)

        return Image.fromarray(array).convert("RGB")

    except Exception:
        return None


# ============================================================
# FRAME EXTRACTION
# ============================================================

def get_frame_image(
    frame: Any
) -> Optional[Any]:
    """Extract the original image from supported frame formats."""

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
    """Extract source video and timestamp information."""

    if not isinstance(frame, dict):

        return {
            "video": "Unknown video",
            "timestamp": 0
        }

    video = frame.get(
        "video",
        frame.get(
            "video_name",
            "Unknown video"
        )
    )

    timestamp = frame.get(
        "timestamp",
        frame.get("time", 0)
    )

    if video is None:
        video = "Unknown video"

    if timestamp is None:
        timestamp = 0

    return {
        "video": str(video),
        "timestamp": timestamp
    }


# ============================================================
# NATURAL LANGUAGE PROMPT ENGINE
# ============================================================

def build_search_prompts(
    query: str
) -> List[str]:
    """
    Generate multiple semantic descriptions.

    This helps CLIP compare the query against different
    natural-language descriptions of a visual scene.
    """

    query = normalize_query(query)

    if not query:
        return []

    prompts = [
        query,
        f"A video frame showing {query}",
        f"A photograph of {query}",
        f"A scene containing {query}",
        f"A camera image showing {query}"
    ]

    return list(dict.fromkeys(prompts))


# ============================================================
# TEXT EMBEDDINGS
# ============================================================

def encode_text_prompts(
    prompts: List[str],
    processor,
    model
) -> torch.Tensor:
    """Convert text prompts into normalized CLIP embeddings."""

    if not prompts:
        raise ValueError("No valid text prompts supplied.")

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
) -> torch.Tensor:
    """Generate normalized image embeddings for a batch."""

    if not images:
        raise ValueError("No valid images supplied.")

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
    """
    Identify object categories using phrase-aware matching.

    Word boundaries prevent accidental matches such as
    matching 'car' inside an unrelated word.
    """

    query = normalize_query(query)

    if not query:
        return []

    required = []

    for label, synonyms in OBJECT_GROUPS.items():

        for synonym in synonyms:

            escaped = re.escape(synonym.lower())

            pattern = (
                r"(?<!\w)"
                + escaped
                + r"(?!\w)"
            )

            if re.search(pattern, query):

                required.append(label)
                break

    return list(dict.fromkeys(required))


# ============================================================
# QUERY EMBEDDING ENSEMBLE
# ============================================================

def create_query_embedding(
    query: str,
    processor,
    model
) -> Optional[torch.Tensor]:
    """
    Build one normalized query representation from
    multiple natural-language prompt embeddings.
    """

    prompts = build_search_prompts(query)

    if not prompts:
        return None

    text_features = encode_text_prompts(
        prompts,
        processor,
        model
    )

    query_embedding = text_features.mean(
        dim=0,
        keepdim=True
    )

    return F.normalize(
        query_embedding.float(),
        p=2,
        dim=-1
    )


# ============================================================
# FRAME BATCH PROCESSING
# ============================================================

def process_frame_batch(
    images: List[Image.Image],
    processor,
    model,
    query_embedding: torch.Tensor
) -> torch.Tensor:
    """
    Compare a batch of images against the query embedding.

    Returned values are cosine similarities, not calibrated
    probabilities or verified detection confidence.
    """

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
# RESULT CONSTRUCTION
# ============================================================

def build_candidate_result(
    query: str,
    frame_info: Dict[str, Any],
    similarity: float
) -> Dict[str, Any]:
    """Create a backward-compatible semantic candidate."""

    original_frame = frame_info["frame"]

    metadata = get_frame_metadata(
        original_frame
    )

    original_index = frame_info["index"]

    return {

        "index": original_index,

        "frame_index": original_index,

        "video": metadata["video"],

        "timestamp": metadata["timestamp"],

        "similarity": float(similarity),

        # Preserve the original source image.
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

        "activity_verified": False,

        "attribute_verified": False,

        "relationship_verified": False,

        "retrieval_engine": ENGINE_NAME,

        "retrieval_version": ENGINE_VERSION,

        "score_type": "cosine_similarity"

    }


# ============================================================
# SAFE SINGLE-FRAME RECOVERY
# ============================================================

def process_single_frame(
    image: Image.Image,
    processor,
    model,
    query_embedding: torch.Tensor
) -> Optional[float]:
    """Recover a frame when batch inference fails."""

    try:

        scores = process_frame_batch(
            [image],
            processor,
            model,
            query_embedding
        )

        score = float(scores[0].item())

        if not np.isfinite(score):
            return None

        return score

    except Exception:
        return None


# ============================================================
# MAIN SEMANTIC VISUAL SEARCH
# ============================================================

def search_video_frames(
    query: str,
    frames: List[Any],
    top_k: int = 50,
    minimum_similarity: float = 0.0
) -> List[Dict[str, Any]]:
    """
    Search video frames using natural-language CLIP retrieval.

    Pipeline:
        1. Validate query and input.
        2. Load cached CLIP model.
        3. Generate query embedding.
        4. Prepare source frames batch by batch.
        5. Calculate cosine similarities.
        6. Recover failed batches frame by frame.
        7. Rank and return candidates.

    Important:
        This engine performs semantic retrieval.
        It does not independently prove objects, actions,
        clothing attributes, or relationships.
    """

    query = normalize_query(query)

    if not query:
        return []

    if not isinstance(frames, list):
        return []

    if not frames:
        return []

    # --------------------------------------------------------
    # VALIDATE SEARCH SETTINGS
    # --------------------------------------------------------

    try:

        top_k = int(top_k)

        top_k = max(
            1,
            min(top_k, len(frames))
        )

        minimum_similarity = float(
            minimum_similarity
        )

        if not np.isfinite(minimum_similarity):
            return []

        if not -1.0 <= minimum_similarity <= 1.0:
            return []

    except (TypeError, ValueError, OverflowError):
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
    # GENERATE QUERY EMBEDDING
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
    # PREPARE FRAME REFERENCES
    # --------------------------------------------------------

    valid_frames = []

    for index, frame in enumerate(frames):

        raw_image = get_frame_image(frame)

        if raw_image is None:
            continue

        valid_frames.append({

            "index": index,

            "frame": frame,

            "raw_image": raw_image

        })

    if not valid_frames:
        return []

    # --------------------------------------------------------
    # BATCH PROCESSING
    # --------------------------------------------------------

    results = []

    for start in range(
        0,
        len(valid_frames),
        BATCH_SIZE
    ):

        batch_frames = valid_frames[
            start:start + BATCH_SIZE
        ]

        batch_images = []

        batch_valid_frames = []

        # Convert only the current batch.
        for frame_info in batch_frames:

            image = prepare_image(
                frame_info["raw_image"]
            )

            if image is None:
                continue

            batch_images.append(image)

            batch_valid_frames.append(frame_info)

        if not batch_images:
            continue

        # ----------------------------------------------------
        # NORMAL BATCH INFERENCE
        # ----------------------------------------------------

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

                result = build_candidate_result(
                    query,
                    batch_valid_frames[position],
                    similarity
                )

                results.append(result)

        except Exception:

            # ------------------------------------------------
            # INDIVIDUAL FRAME RECOVERY
            # ------------------------------------------------

            for position, image in enumerate(batch_images):

                similarity = process_single_frame(
                    image,
                    processor,
                    model,
                    query_embedding
                )

                if similarity is None:
                    continue

                if similarity < minimum_similarity:
                    continue

                result = build_candidate_result(
                    query,
                    batch_valid_frames[position],
                    similarity
                )

                results.append(result)

    # --------------------------------------------------------
    # RANK CANDIDATES
    # --------------------------------------------------------

    results.sort(
        key=lambda item: (
            item["similarity"],
            -item["frame_index"]
        ),
        reverse=True
    )

    # --------------------------------------------------------
    # FINAL RESULTS
    # --------------------------------------------------------

    return results[:top_k]


# ============================================================
# ENGINE DIAGNOSTICS
# ============================================================

def semantic_search_status() -> Dict[str, Any]:
    """Return semantic search engine diagnostics."""

    return {

        "success": True,

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "model": MODEL_NAME,

        "device": DEVICE,

        "batch_size": BATCH_SIZE,

        "supported_input": [
            "PIL RGB images",
            "NumPy OpenCV BGR images",
            "NumPy grayscale images",
            "Video frame dictionaries"
        ],

        "retrieval_method": (
            "CLIP text-image embedding similarity"
        ),

        "verification": (
            "Independent verification required"
        ),

        "score_interpretation": (
            "Cosine similarity; not a probability"
        )

    }


# ============================================================
# END OF AURA SEMANTIC SEAR
