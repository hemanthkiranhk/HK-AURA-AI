
# ============================================================
# HK HYPERTECH — AURA AI
# UNIFIED VISUAL SEARCH ENGINE
# VERSION 5.0
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from typing import Any, Dict, List

import numpy as np

from PIL import Image

from semantic_search import (
    search_video_frames,
    get_frame_image
)

from aura_intelligence import (
    understand_search_request
)

from visual_understanding import (
    analyze_visual_content
)

from pose_verification import PoseVerifier


ENGINE_NAME = "AURA UNIFIED VISUAL SEARCH"
ENGINE_VERSION = "5.0"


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

        index = int(index)

        if 0 <= index < len(frames):
            return get_frame_image(frames[index])

    except (TypeError, ValueError, IndexError):
        pass

    return None


def normalize_labels(detections):

    labels = set()

    if not isinstance(detections, list):
        return labels

    for item in detections:

        if not isinstance(item, dict):
            continue

        label = item.get(
            "object",
            item.get("label", "")
        )

        if label:

            labels.add(
                str(label).lower().strip()
            )

    return labels


# ============================================================
# QUERY UNDERSTANDING
# ============================================================

def prepare_search_request(query):

    try:

        request = understand_search_request(query)

        if not isinstance(request, dict):
            request = {}

    except Exception:

        request = {}

    objects = request.get(
        "requested_objects", []
    )

    activities = request.get(
        "requested_activities", []
    )

    attributes = request.get(
        "requested_attributes", []
    )

    relationships = request.get(
        "requested_relations", []
    )

    if not isinstance(objects, list):
        objects = []

    if not isinstance(activities, list):
        activities = []

    if not isinstance(attributes, list):
        attributes = []

    if not isinstance(relationships, list):
        relationships = []

    standing_requested = (
        "standing" in activities
    )

    return {

        "objects": list(dict.fromkeys(objects)),

        "activities": list(dict.fromkeys(activities)),

        "attributes": list(dict.fromkeys(attributes)),

        "relationships": list(dict.fromkeys(relationships)),

        "standing": standing_requested,

        "query_type": request.get(
            "query_type",
            "general_visual_search"
        ),

        "raw_request": request

    }


# ============================================================
# OBJECT ALIASES
# ============================================================

OBJECT_ALIASES = {

    "people": {"person"},
    "human": {"person"},
    "man": {"person"},
    "woman": {"person"},
    "girl": {"person"},
    "boy": {"person"},
    "pedestrian": {"person"},

    "bag": {
        "handbag",
        "backpack",
        "suitcase"
    },

    "vehicle": {
        "car",
        "bus",
        "truck",
        "motorcycle",
        "bicycle"
    },

    "phone": {"cell phone"},
    "mobile": {"cell phone"},
    "computer": {"laptop"}

}


# ============================================================
# OBJECT VERIFICATION
# ============================================================

def verify_objects_from_detections(
    detections,
    requested_objects
):

    detected = normalize_labels(detections)

    missing = []

    for requested in requested_objects:

        requested = str(
            requested
        ).lower().strip()

        accepted = OBJECT_ALIASES.get(
            requested,
            {requested}
        )

        accepted = set(accepted)
        accepted.add(requested)

        if not detected.intersection(accepted):
            missing.append(requested)

    return {

        "verified": not missing,

        "detected": sorted(detected),

        "missing": missing,

        "reason": (
            "Requested object classes detected"
            if not missing
            else "Some requested object classes were not detected"
        )

    }


# ============================================================
# POSTURE VERIFICATION
# ============================================================

def verify_posture(
    image,
    standing_requested
):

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

        if not isinstance(result, dict):

            raise TypeError(
                "Invalid pose verification response"
            )

        return {

            "verified": bool(
                result.get("verified", False)
            ),

            "checked": True,

            "reason": result.get(
                "reason",
                "Standing posture heuristic completed"
            ),

            "verification_type": "single_frame_pose_heuristic"

        }

    except Exception as error:

        return {

            "verified": False,

            "checked": True,

            "reason": (
                "Posture verification unavailable: "
                + str(error)
            ),

            "verification_type": "unavailable"

        }


# ============================================================
# UNIFIED IMAGE INSPECTION
# One visual-engine call per candidate
# ============================================================

def inspect_candidate_image(
    image,
    query=None
):

    try:

        analysis = analyze_visual_content(
            image,
            query=query
        )

        if not isinstance(analysis, dict):

            raise TypeError(
                "Invalid visual analysis response"
            )

        if not analysis.get("success", False):

            return {

                "success": False,

                "objects": [],

                "relationships": [],

                "summary": {},

                "error": analysis.get(
                    "error",
                    "Visual analysis failed"
                )

            }

        detections = analysis.get(
            "objects", []
        )

        relationships = analysis.get(
            "relationships", []
        )

        return {

            "success": True,

            "objects": (
                detections
                if isinstance(detections, list)
                else []
            ),

            "relationships": (
                relationships
                if isinstance(relationships, list)
                else []
            ),

            "summary": analysis.get(
                "summary", {}
            ),

            "diagnostics": analysis.get(
                "diagnostics", {}
            )

        }

    except Exception as error:

        return {

            "success": False,

            "objects": [],

            "relationships": [],

            "summary": {},

            "error": str(error)

        }


# ============================================================
# SEMANTIC CANDIDATE SEARCH
# ============================================================

def retrieve_semantic_candidates(
    query,
    frames,
    minimum_similarity
):

    try:

        candidates = search_video_frames(

            query=query,

            frames=frames,

            top_k=len(frames),

            minimum_similarity=minimum_similarity

        )

        return (
            candidates
            if isinstance(candidates, list)
            else []
        )

    except Exception:

        return []


# ============================================================
# CANDIDATE IMAGE RECOVERY
# ============================================================

def recover_candidate_image(
    candidate,
    frames
):

    image = candidate.get("image")

    if image is not None:
        return normalize_image(image)

    index = candidate.get(
        "index",
        candidate.get("frame_index", -1)
    )

    image = get_frame_at(
        frames,
        index
    )

    return normalize_image(image)


# ============================================================
# VERIFICATION REPORT
# ============================================================

def build_verification_report(
    request,
    object_result,
    posture_result,
    image_analysis
):

    activities = request["activities"]

    attributes = request["attributes"]

    relationships = request["relationships"]

    activity_result = {

        "requested": activities,

        "verified": False,

        "checked": False,

        "reason": (
            "Requires a dedicated temporal "
            "action-recognition model"
            if activities
            else "No activity requested"
        )

    }

    attribute_result = {

        "requested": attributes,

        "verified": False,

        "checked": False,

        "reason": (
            "Requires a dedicated visual "
            "attribute verification model"
            if attributes
            else "No visual attributes requested"
        )

    }

    relationship_result = {

        "requested": relationships,

        "verified": False,

        "checked": bool(
            image_analysis.get("relationships")
        ),

        "reason": (
            "Spatial observations are available, "
            "but requested relationships are not "
            "independently verified"
            if relationships
            else "No relationship requested"
        )

    }

    return {

        "objects": object_result,

        "posture": posture_result,

        "activities": activity_result,

        "attributes": attribute_result,

        "relationships": relationship_result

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

    query = str(
        query or ""
    ).strip()

    if not query:
        return []

    if not isinstance(frames, (list, tuple)):
        return []

    if not frames:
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

        if not -1.0 <= minimum_similarity <= 1.0:
            return []

    except (TypeError, ValueError):

        return []

    # --------------------------------------------------------
    # QUERY UNDERSTANDING
    # --------------------------------------------------------

    request = prepare_search_request(query)

    objects = list(
        request["objects"]
    )

    if isinstance(
        required_objects,
        (list, tuple, set)
    ):

        for item in required_objects:

            item = str(
                item
            ).lower().strip()

            if item and item not in objects:
                objects.append(item)

    standing_requested = request["standing"]

    if require_standing is not None:

        standing_requested = bool(
            require_standing
        )

    # --------------------------------------------------------
    # SEMANTIC SEARCH
    # --------------------------------------------------------

    candidates = retrieve_semantic_candidates(
        query,
        frames,
        minimum_similarity
    )

    if not candidates:
        return []

    final_results = []

    # --------------------------------------------------------
    # VERIFY CANDIDATES
    # --------------------------------------------------------

    for candidate in candidates:

        if not isinstance(candidate, dict):
            continue

        try:

            image = recover_candidate_image(
                candidate,
                frames
            )

            if image is None:
                continue

            try:

                similarity = float(
                    candidate.get("similarity", 0)
                )

            except (TypeError, ValueError):

                continue

            if not np.isfinite(similarity):
                continue

            # One unified visual analysis.
            image_analysis = inspect_candidate_image(
                image,
                query=query
            )

            # ------------------------------------------------
            # OBJECT VERIFICATION
            # ------------------------------------------------

            detections = image_analysis["objects"]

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

                    "verified": False,

                    "detected": sorted(
                        normalize_labels(detections)
                    ),

                    "missing": [],

                    "reason": (
                        "No requested object classes "
                        "were supplied"
                    )

                }

            # ------------------------------------------------
            # POSTURE VERIFICATION
            # ------------------------------------------------

            posture_result = verify_posture(
                image,
                standing_requested
            )

            if (
                standing_requested
                and not posture_result["verified"]
            ):
                continue

            # ------------------------------------------------
            # OTHER VERIFICATION CONDITIONS
            # ------------------------------------------------

            verification = build_verification_report(

                request,

                object_result,

                posture_result,

                image_analysis

            )

            # ------------------------------------------------
            # RESULT CONSTRUCTION
            # ------------------------------------------------

            result = dict(candidate)

            result["image"] = image

            result["similarity"] = similarity

            result["object_verification"] = object_result

            result["object_verified"] = bool(
                objects
                and object_result["verified"]
            )

            result["verified_objects"] = (
                object_result["detected"]
            )

            result["posture"] = posture_result

            result["posture_verified"] = bool(
                standing_requested
                and posture_result["verified"]
            )

            result["activity_verification"] = (
                verification["activities"]
            )

            result["attribute_verification"] = (
                verification["attributes"]
            )

            result["relationship_verification"] = (
                verification["relationships"]
            )

            result["verification"] = verification

            result["relationships"] = (
                image_analysis["relationships"]
            )

            result["visual_summary"] = (
                image_analysis["summary"]
            )

            result["query_conditions"] = {

                "objects": objects,

                "activities": request["activities"],

                "attributes": request["attributes"],

                "relationships": request["relationships"]

            }

            # ------------------------------------------------
            # TRANSPARENT RESULT STATUS
            # ------------------------------------------------

            unverified_conditions = []

            if request["activities"]:
                unverified_conditions.append("activities")

            if request["attributes"]:
                unverified_conditions.append("attributes")

            if request["relationships"]:
                unverified_conditions.append("relationships")

            if unverified_conditions:

                result["verification_status"] = (
                    "Partial verification: "
                    + ", ".join(unverified_conditions)
                    + " require additional models or evidence."
                )

            elif standing_requested and objects:

                result["verification_status"] = (
                    "Object detection and standing "
                    "posture heuristic passed."
                )

            elif standing_requested:

                result["verification_status"] = (
                    "Standing posture heuristic passed."
                )

            elif objects:

                result["verification_status"] = (
                    "Requested object classes detected."
                )

            else:

                result["verification_status"] = (
                    "Semantic candidate; "
                    "not independently verified."
                )

            result["engine"] = ENGINE_NAME

            result["engine_version"] = ENGINE_VERSION

            final_results.append(result)

        except Exception:
            # A single failed candidate must not
            # terminate the complete search.
            continue

    # --------------------------------------------------------
    # RANKING
    # --------------------------------------------------------

    final_results.sort(

        key=lambda item: item.get(
            "similarity", 0
        ),

        reverse=True

    )

    return final_results[:maximum_results]
        
