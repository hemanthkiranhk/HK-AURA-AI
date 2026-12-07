
import re
import hashlib
import streamlit as st
import cv2
import torch
import numpy as np
import torch.nn.functional as F

from PIL import Image
from typing import List, Dict, Any

from object_detection import detect_objects


# ==================================================
# HK AURA AI — SEMANTIC SEARCH ENGINE V2
# ==================================================

MODEL_NAME = "openai/clip-vit-base-patch32"

BATCH_SIZE = 8
DETECTION_CONFIDENCE = 0.30
MIN_SIMILARITY = 0.20

OBJECT_GROUPS = {
    "person": {"person"},
    "people": {"person"},
    "human": {"person"},
    "car": {"car"},
    "bus": {"bus"},
    "truck": {"truck"},
    "bicycle": {"bicycle"},
    "bike": {"bicycle"},
    "motorcycle": {"motorcycle"},
    "motorbike": {"motorcycle"},
    "dog": {"dog"},
    "cat": {"cat"},
    "bottle": {"bottle"},
    "chair": {"chair"},
    "laptop": {"laptop"},
    "phone": {"cell phone"},
    "handbag": {"handbag"},
    "backpack": {"backpack"},
    "suitcase": {"suitcase"},
    "bag": {"handbag", "backpack", "suitcase"},
    "ball": {"sports ball"},
    "sports ball": {"sports ball"},
    "train": {"train"}
}


# ==================================================
# MODEL LOADING
# ==================================================

@st.cache_resource(
    show_spinner="Loading HK AURA AI semantic intelligence..."
)
def load_clip_model():

    from transformers import CLIPProcessor, CLIPModel

    torch.set_num_threads(1)

    device = "cuda" if torch.cuda.is_available() else "cpu"

    processor = CLIPProcessor.from_pretrained(MODEL_NAME)

    model = CLIPModel.from_pretrained(MODEL_NAME)

    model.to(device)
    model.eval()

    return processor, model, device


# ==================================================
# FRAME CONVERSION
# ==================================================

def convert_frame(frame):

    if frame is None:
        return None

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")

    if not isinstance(frame, np.ndarray):
        return None

    if frame.size == 0:
        return None

    try:

        if frame.ndim == 2:
            return Image.fromarray(frame).convert("RGB")

        if frame.ndim == 3 and frame.shape[2] == 3:

            return Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )

        if frame.ndim == 3 and frame.shape[2] == 4:

            return Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            )

    except Exception:
        return None

    return None


# ==================================================
# IMAGE EMBEDDINGS
# ==================================================

def extract_image_features(model, inputs):

    output = model.vision_model(
        pixel_values=inputs["pixel_values"],
        return_dict=True
    )

    features = model.visual_projection(
        output.pooler_output
    )

    return F.normalize(features, p=2, dim=-1)


# ==================================================
# TEXT EMBEDDINGS
# ==================================================

def extract_text_features(model, inputs):

    output = model.text_model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        return_dict=True
    )

    features = model.text_projection(
        output.pooler_output
    )

    return F.normalize(features, p=2, dim=-1)


# ==================================================
# OBJECT REQUIREMENTS
# ==================================================

def get_required_object_groups(query):

    query = query.lower()

    groups = []

    phrases = sorted(
        OBJECT_GROUPS.keys(),
        key=len,
        reverse=True
    )

    for phrase in phrases:

        pattern = r"\b" + re.escape(phrase) + r"\b"

        if re.search(pattern, query):

            group = OBJECT_GROUPS[phrase]

            if group not in groups:
                groups.append(group)

            query = re.sub(pattern, " ", query)

    return groups


# ==================================================
# STRICT OBJECT VERIFICATION
# ==================================================

def verify_frame_objects(image, required_groups):

    if not required_groups:
        return True, []

    rgb = np.asarray(image.convert("RGB"))

    bgr = cv2.cvtColor(
        rgb,
        cv2.COLOR_RGB2BGR
    )

    detections = detect_objects(
        bgr,
        confidence=DETECTION_CONFIDENCE
    )

    detected = {
        str(item.get("object", "")).lower()
        for item in detections
    }

    matched_objects = []

    for group in required_groups:

        matches = group.intersection(detected)

        if not matches:
            return False, []

        matched_objects.extend(matches)

    return True, sorted(set(matched_objects))


# ==================================================
# MULTI-PROMPT SEARCH
# ==================================================

def build_search_prompts(query):

    query = query.strip()

    prompts = [
        query,
        f"A photograph of {query}.",
        f"A video frame showing {query}.",
        f"A clear visual scene containing {query}."
    ]

    return list(dict.fromkeys(prompts))


# ==================================================
# FRAME DUPLICATE CHECK
# ==================================================

def frame_fingerprint(image):

    small = image.resize((32, 32)).convert("RGB")

    data = np.asarray(
        small,
        dtype=np.uint8
    )

    return hashlib.sha256(
        data.tobytes()
    ).hexdigest()


# ==================================================
# MAIN SEMANTIC SEARCH
# ==================================================

def search_video_frames(
    query: str,
    frames: List[Dict[str, Any]],
    top_k: int = 50,
    minimum_similarity: float = MIN_SIMILARITY
):

    if not isinstance(query, str) or not query.strip():
        return []

    if not isinstance(frames, list) or top_k <= 0:
        return []

    minimum_similarity = max(
        0.0,
        min(float(minimum_similarity), 1.0)
    )

    valid_frames = []
    pil_images = []

    seen_fingerprints = set()

    # ----------------------------------------------
    # PREPARE FRAMES
    # ----------------------------------------------

    for item in frames:

        if not isinstance(item, dict):
            continue

        image = convert_frame(item.get("image"))

        if image is None:
            continue

        fingerprint = frame_fingerprint(image)

        if fingerprint in seen_fingerprints:
            continue

        seen_fingerprints.add(fingerprint)

        valid_frames.append(item)
        pil_images.append(image)

    if not pil_images:
        return []

    # ----------------------------------------------
    # LOAD MODEL
    # ----------------------------------------------

    processor, model, device = load_clip_model()

    image_embeddings = []

    # ----------------------------------------------
    # IMAGE FEATURE EXTRACTION
    # ----------------------------------------------

    with torch.inference_mode():

        for start in range(
            0,
            len(pil_images),
            BATCH_SIZE
        ):

            batch = pil_images[
                start:start + BATCH_SIZE
            ]

            inputs = processor(
                images=batch,
                return_tensors="pt"
            )

            inputs = {
                key: value.to(device)
                for key, value in inputs.items()
            }

            features = extract_image_features(
                model,
                inputs
            )

            image_embeddings.append(
                features.cpu()
            )

        image_embeddings = torch.cat(
            image_embeddings,
            dim=0
        )

        # ------------------------------------------
        # TEXT FEATURE EXTRACTION
        # ------------------------------------------

        prompts = build_search_prompts(query)

        text_inputs = processor(
            text=prompts,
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
        ).cpu()

        text_embedding = F.normalize(
            text_features.mean(
                dim=0,
                keepdim=True
            ),
            p=2,
            dim=-1
        )

        # ------------------------------------------
        # SEMANTIC SIMILARITY
        # ------------------------------------------

        similarities = torch.matmul(
            image_embeddings,
            text_embedding.T
        ).squeeze(1)

    scores = similarities.numpy()

    # ----------------------------------------------
    # REQUIRED OBJECTS
    # ----------------------------------------------

    required_groups = get_required_object_groups(
        query
    )

    ranked_indices = np.argsort(scores)[::-1]

    results = []

    rejected_count = 0
    verification_errors = 0

    # ----------------------------------------------
    # VERIFY CANDIDATES
    # ----------------------------------------------

    for index in ranked_indices:

        score = float(scores[int(index)])

        # Reject weak semantic matches.
        if score < minimum_similarity:
            continue

        item = valid_frames[int(index)]
        image = pil_images[int(index)]

        matched_objects = []

        if required_groups:

            try:

                verified, matched_objects = verify_frame_objects(
                    image,
                    required_groups
                )

                if not verified:
                    rejected_count += 1
                    continue

            except Exception:

                verification_errors += 1
                continue

            verification_status = (
                "Required objects detected"
            )

        else:

            verification_status = (
                "Semantic similarity only — not independently verified"
            )

        # ------------------------------------------
        # RESULT
        # ------------------------------------------

        results.append({

            "video": item.get(
                "video",
                "Unknown video"
            ),

            "timestamp": item.get(
                "timestamp",
                0
            ),

            "similarity": round(
                score,
                4
            ),

            "image": item.get("image"),

            "verified_objects": matched_objects,

            "verification_status": verification_status,

            "verification_error": None

        })

        if len(results) >= int(top_k):
            break

    # ----------------------------------------------
    # SORT RESULTS
    # ----------------------------------------------

    results.sort(
        key=lambda result: result["similarity"],
        reverse=True
    )

    # ----------------------------------------------
    # SEARCH REPORT
    # ----------------------------------------------

    if rejected_count:
        st.info(
            f"{rejected_count} candidate frame(s) rejected "
            "because required objects were not detected."
        )

    if verification_errors:
        st.warning(
            f"Object verification failed for "
            f"{verification_errors} candidate frame(s). "
            "Those frames were excluded."
        )

    return results[:int(top_k)]
    
