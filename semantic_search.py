
import streamlit as st
import cv2
import torch
import numpy as np

from PIL import Image
from typing import List, Dict, Any
import torch.nn.functional as F

from object_detection import detect_objects


MODEL_NAME = "openai/clip-vit-base-patch32"
BATCH_SIZE = 8

# COCO object classes supported by the YOLO model
OBJECT_ALIASES = {
    "person": {"person"},
    "people": {"person"},
    "car": {"car"},
    "cars": {"car"},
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
    "cell phone": {"cell phone"},
    "handbag": {"handbag"},
    "backpack": {"backpack"},
    "suitcase": {"suitcase"},
    "bag": {"handbag", "backpack", "suitcase"},
    "ball": {"sports ball"},
    "sports ball": {"sports ball"},
}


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

    vision_output = model.vision_model(
        pixel_values=inputs["pixel_values"],
        return_dict=True
    )

    pooled = vision_output.pooler_output
    features = model.visual_projection(pooled)

    return F.normalize(features, p=2, dim=-1)


def extract_text_features(model, inputs):

    text_output = model.text_model(
        input_ids=inputs["input_ids"],
        attention_mask=inputs.get("attention_mask"),
        return_dict=True
    )

    pooled = text_output.pooler_output
    features = model.text_projection(pooled)

    return F.normalize(features, p=2, dim=-1)


def get_required_objects(query):

    query_lower = query.lower()
    required = set()

    for phrase, classes in OBJECT_ALIASES.items():

        if phrase in query_lower:
            required.update(classes)

    return required


def verify_frame_objects(image, required_objects):

    if not required_objects:
        return True, []

    try:

        rgb = np.asarray(image.convert("RGB"))
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)

        detections = detect_objects(
            bgr,
            confidence=0.25
        )

        detected_objects = {
            item.get("object", "").lower()
            for item in detections
        }

        matched = sorted(
            required_objects.intersection(detected_objects)
        )

        verified = required_objects.issubset(
            detected_objects
        )

        return verified, matched

    except Exception as error:

        print("Object verification error:", error)

        return False, []


def search_video_frames(
    query: str,
    frames: List[Dict[str, Any]],
    top_k: int = 5
):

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
        ).cpu()

        similarities = torch.matmul(
            image_embeddings,
            text_features.T
        ).squeeze(1)

    scores = similarities.numpy()

    required_objects = get_required_objects(query)

    results = []

    for index, score in enumerate(scores):

        item = valid_frames[index]
        image = pil_images[index]

        # Verify required object classes using YOLO
        if required_objects:

            verified, matched_objects = verify_frame_objects(
                image,
                required_objects
            )

            if not verified:
                continue

        else:
            matched_objects = []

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
                float(score),
                4
            ),

            "image": item.get("image"),

            "verified_objects": matched_objects,

            "verification_status": (
                "Object verified"
                if required_objects
                else "Semantic match only"
            )

        })

    results.sort(
        key=lambda result: result["similarity"],
        reverse=True
    )

    return results[:top_k]
    
