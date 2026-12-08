
# ============================================================
# HK HYPERTECH — AURA AI
# UNIFIED VISUAL SEARCH ENGINE
# VERSION 4.0
# ============================================================

from typing import Any, Dict, List
import numpy as np

from PIL import Image

from semantic_search import (
    search_video_frames,
    get_frame_image
)

from aura_intelligence import (
    understand_search_request,
    analyze_image
)

from relationship_analysis import analyze_relationships
from pose_verification import PoseVerifier


_pose_verifier = None


# ============================================================
# SHARED UTILITIES
# ============================================================

def get_pose_verifier():
    global _pose_verifier

    if _pose_verifier is None:
        _pose_verifier = PoseVerifier()

    return _pose_verifier


def normalize_image(image):
    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, np.ndarray):
        if image.size == 0:
            return None
        return image

    return None


def get_frame_at(frames, index):
    try:
        if 0 <= int(index) < len(frames):
            return get_frame_image(frames[int(index)])
    except (TypeError, ValueError, IndexError):
        pass

    return None


def normalize_labels(detections):
    labels = set()

    for item in detections:
        if not isinstance(item, dict):
            continue

        label = item.get(
            "object",
            item.get("label", "")
        )

        if label:
            labels.add(str(label).lower().strip())

    return labels


# ============================================================
# QUERY UNDERSTANDING
# ============================================================

def prepare_search_request(query):

    try:
        request = understand_search_request(query)
    except Exception:
        request = {}

    if not isinstance(request, dict):
        request = {}

    objects = request.get("requested_objects", [])
    activities = request.get("requested_activities", [])

    if not isinstance(objects, list):
        objects = []

    if not isinstance(activities, list):
        activities = []

    words = set(str(query).lower().split())

    person_terms = {
        "person", "people", "human", "man", "woman",
        "girl", "girls", "boy", "boys", "someone",
        "somebody", "pedestrian"
    }

    standing_terms = {
        "standing", "stand", "stands", "standstill"
    }

    if words.intersection(person_terms):
        if "person" not in objects:
            objects.append("person")

    return {
        "objects": list(dict.fromkeys(objects)),
        "activities": list(dict.fromkeys(activities)),
        "standing": bool(words.intersection(standing_terms))
    }


# ============================================================
# OBJECT VERIFICATION
# ============================================================

OBJECT_ALIASES = {
    "people": {"person"},
    "human": {"person"},
    "man": {"person"},
    "woman": {"person"},
    "girl": {"person"},
    "boy": {"person"},
    "pedestrian": {"person"},
    "bag": {"handbag", "backpack", "suitcase"},
    "vehicle": {
        "car", "bus", "truck",
        "motorcycle", "bicycle"
    }
}


def verify_objects_from_detections(
    detections,
    requested_objects
):

    detected = normalize_labels(detections)
    missing = []

    for requested in requested_objects:

        requested = str(requested).lower().strip()

        accepted = OBJECT_ALIASES.get(
            requested,
            {requested}
        )

        if not detected.intersection(accepted):
            missing.append(requested)

    return {
        "verified": not missing,
        "detected": sorted(detected),
        "missing": missing,
        "reason": (
            "Requested objects detected"
            if not missing
            else "Some requested objects were not detected"
        )
    }


# ============================================================
# POSTURE VERIFICATION
# ============================================================

def verify_posture(image, standing_requested):

    if not standing_requested:
        return {
            "verified": False,
            "checked": False,
            "reason": "Standing posture not requested"
        }

    try:
        image = normalize_image(image)

        if image is None:
            raise ValueError("Invalid image")

        if isinstance(image, Image.Image):
            image = np.array(
                image.convert("RGB")
            )[:, :, ::-1].copy()

        verifier = get_pose_verifier()
        result = verifier.verify_standing(image)

        return {
            "verified": bool(
                result.get("verified", False)
            ),
            "checked": True,
            "reason": result.get(
                "reason",
                "Posture verification completed"
            )
        }

    except Exception as error:
        return {
            "verified": False,
            "checked": True,
            "reason": (
                "Posture verification unavailable: "
                + str(error)
            )
        }


# ============================================================
# IMAGE ANALYSIS
# One object-detection pass per candidate
# ============================================================

def inspect_candidate_image(image):

    try:
        analysis = analyze_image(image)

        if not isinstance(analysis, dict):
            return {
                "success": False,
                "objects": [],
                "relationships": [],
                "error": "Invalid analysis response"
            }

        if not analysis.get("success", True):
            return {
                "success": False,
                "objects": [],
                "relationships": [],
                "error": analysis.get(
                    "error",
                    "Image analysis failed"
                )
            }

        detections = analysis.get("objects", [])

        if not isinstance(detections, list):
            detections = []

        try:
            relationships = analyze_relationships(
                detections
            )
        except Exception:
            relationships = []

        return {
            "success": True,
            "objects": detections,
            "relationships": relationships,
            "summary": analysis.get("summary", {})
        }

    except Exception as error:
        return {
            "success": False,
            "objects": [],
            "relationships": [],
            "error": str(error)
        }


# ============================================================
# UNIFIED VISUAL SEARCH
# ============================================================

def unified_visual_search(
    query: str,
    frames: List[Any],
    maximum_results: int = 10,
    minimum_similarity: float = 0.20,
    required_objects=None,
    require_standing=None
) -> List[Dict[str, Any]]:

    query = str(query or "").strip()

    if not query or not isinstance(frames, list) or not frames:
        return []

    try:
        maximum_results = max(
            1,
            min(int(maximum_results), 100)
        )

        minimum_similarity = float(
            minimum_similarity
        )

        if not np.isfinite(minimum_similarity):
            return []

    except (TypeError, ValueError):
        return []

    request = prepare_search_request(query)

    objects = list(request["objects"])

    if isinstance(required_objects, (list, tuple, set)):
        for item in required_objects:
            item = str(item).lower().strip()

            if item and item not in objects:
                objects.append(item)

    standing_requested = request["standing"]

    if require_standing is not None:
        standing_requested = bool(require_standing)

    # --------------------------------------------------------
    # SEMANTIC SEARCH
    # --------------------------------------------------------

    try:
        candidates = search_video_frames(
            query=query,
            frames=frames,
            top_k=len(frames),
            minimum_similarity=minimum_similarity
        )
    except Exception:
        return []

    if not isinstance(candidates, list):
        return []

    final_results = []

    # --------------------------------------------------------
    # CANDIDATE VERIFICATION
    # --------------------------------------------------------

    for candidate in candidates:

        if not isinstance(candidate, dict):
            continue

        try:
            # Recover original frame if the search result
            # does not contain its image.
            image = candidate.get("image")

            if image is None:
                image = get_frame_at(
                    frames,
                    candidate.get("index", -1)
                )

            image = normalize_image(image)

            if image is None:
                continue

            similarity = float(
                candidate.get("similarity", 0)
            )

            if not np.isfinite(similarity):
                continue

            # One image-analysis pass.
            image_analysis = inspect_candidate_image(
                image
            )

            detections = image_analysis["objects"]

            # Object verification.
            if objects:

                if not image_analysis["success"]:
                    continue

                object_result = (
                    verify_objects_from_detections(
                        detections,
                        objects
                    )
                )

                if not object_result["verified"]:
                    continue

            else:
                object_result = {
                    "verified": True,
                    "detected": sorted(
                        normalize_labels(detections)
                    ),
                    "missing": [],
                    "reason": "No object filter requested"
                }

            # Standing verification.
            posture_result = verify_posture(
                image,
                standing_requested
            )

            if (
                standing_requested
                and not posture_result["verified"]
            ):
                continue

            # Activity requests are not independently
            # verified by the current installed models.
            activities = request["activities"]

            activity_result = {
                "requested": activities,
                "verified": False,
                "checked": False,
                "reason": (
                    "Requires a dedicated temporal "
                    "action-recognition model"
                    if activities
                    else "No activity verification requested"
                )
            }

            # Preserve the original result structure.
            result = dict(candidate)

            result["image"] = image
            result["similarity"] = similarity

            result["object_verification"] = object_result
            result["object_verified"] = bool(
                objects and object_result["verified"]
            )

            result["posture"] = posture_result
            result["posture_verified"] = bool(
                standing_requested
                and posture_result["verified"]
            )

            result["activity_verification"] = (
                activity_result
            )

            result["relationships"] = (
                image_analysis["relationships"]
            )

            result["visual_summary"] = (
                image_analysis.get("summary", {})
            )

            if activities:
                result["verification_status"] = (
                    "Activity is a semantic candidate; "
                    "not independently verified"
                )
            elif objects and standing_requested:
                result["verification_status"] = (
                    "Object and posture checks passed"
                )
            elif objects:
                result["verification_status"] = (
                    "Object checks passed"
                )
            elif standing_requested:
                result["verification_status"] = (
                    "Posture check passed"
                )
            else:
                result["verification_status"] = (
                    "Semantic candidate — "
                    "not independently verified"
                )

            final_results.append(result)

        except Exception:
            # A single bad frame must not stop the search.
            continue

    # --------------------------------------------------------
    # RANKING
    # --------------------------------------------------------

    final_results.sort(
        key=lambda item: item.get("similarity", 0),
        reverse=True
    )

    return final_results[:maximum_results]
