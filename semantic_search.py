
import re
import streamlit as st
import cv2
import torch
import numpy as np
import torch.nn.functional as F

from PIL import Image
from typing import List, Dict, Any

from object_detection import detect_objects


MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE = 8
DETECTION_CONFIDENCE = 0.25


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
    "train": {"train"},
}


@st.cache_resource(
    show_spinner="Loading HK AURA AI visual intelligence..."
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


def convert_frame(frame):

    if frame is None:
        return None

    if isinstance(frame, Image.Image):
        return frame.convert("RGB")

    if not isinstance(frame, np.ndarray):
        return None

    if frame.size == 0:
        return None

    if frame.ndim == 2:
        return Image.fromarray(frame).convert("RGB")

    if frame.ndim == 3:

        if frame.shape[2] == 3:
            return Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            )

        if frame.shape[2] == 4:
            return Image.fromarray(
                cv2.cvtColor(frame, cv2.COLOR_BGRA2RGB)
            )

    return None


def extract_image_features(model, inputs):

    output = model.vision_model(
        pixel_values=inputs["pixel_values"],
        return_dict=True
    )

    features = model.visual_projection(
        output.pooler_output
    )

    return F.normalize(features, p=2, dim=-1)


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

        matched_objects.extend(sorted(matches))

    return True, sorted(set(matched_objects))


def build_search_prompts(query):

    query = query.strip()

    prompts = [
        query,
        f"A photo showing {query}.",
        f"A video frame containing {query}.",
        f"A clear scene of {query}."
    ]

    return list(dict.fromkeys(prompts))


def search_video_frames(
    query: str,
    frames: List[Dict[str, Any]],
    top_k: int = 50
):

    if not isinstance(query, str) or not query.strip():
        return []

    if not isinstance(frames, list) or top_k <= 0:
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

            features = extract_image_features(
                model,
                inputs
            )

            image_embeddings.append(features.cpu())

        image_embeddings = torch.cat(
            image_embeddings,
            dim=0
        )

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
            text_features.mean(dim=0, keepdim=True),
            p=2,
            dim=-1
        )

        similarities = torch.matmul(
            image_embeddings,
            text_embedding.T
        ).squeeze(1)

    scores = similarities.numpy()

    required_groups = get_required_object_groups(query)

    ranked_indices = np.argsort(scores)[::-1][:top_k]

    results = []
    verification_errors = 0

    for index in ranked_indices:

        item = valid_frames[int(index)]
        image = pil_images[int(index)]

        matched_objects = []
        verification_status = "Semantic match only"
        verification_error = None

        if required_groups:

            try:

                verified, matched_objects = verify_frame_objects(
                    image,
                    required_groups
                )

                if verified:
                    verification_status = "Required objects detected"
                else:
                    verification_status = "Object verification not confirmed"

            except Exception as error:

                verification_errors += 1

                verification_status = "Verification unavailable"
                verification_error = str(error)

                print(
                    "HK AURA verification error:",
                    error
                )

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
                float(scores[int(index)]),
                4
            ),

            "image": item.get("image"),

            "verified_objects": matched_objects,

            "verification_status": verification_status,

            "verification_error": verification_error

        })

    if verification_errors:
        st.warning(
            f"Object verification was unavailable for "
            f"{verification_errors} candidate frame(s). "
            "These frames remain visible as possible matches."
        )

    results.sort(
        key=lambda result: result["similarity"],
        reverse=True
    )

    return results
        
