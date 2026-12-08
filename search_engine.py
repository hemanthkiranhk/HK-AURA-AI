
# ============================================================
# HK AURA AI — UNIFIED VISUAL SEARCH ENGINE
# VERSION 3.0
# ============================================================

from typing import Any, Dict, List

from semantic_search import search_video_frames
from aura_intelligence import (
    understand_search_request,
    analyze_image,
    evaluate_object_evidence
)
from pose_verification import PoseVerifier


# ============================================================
# INITIALIZATION
# ============================================================

_pose_verifier = None


def get_pose_verifier():

    global _pose_verifier

    if _pose_verifier is None:
        _pose_verifier = PoseVerifier()

    return _pose_verifier


# ============================================================
# QUERY UNDERSTANDING
# ============================================================


def prepare_search_request(query):
    request = understand_search_request(query)

    if not isinstance(request, dict):
        request = {}

    objects = request.get("requested_objects", [])
    activities = request.get("requested_activities", [])

    if not isinstance(objects, list):
        objects = []

    if not isinstance(activities, list):
        activities = []

    query_lower = query.lower()
    words = set(query_lower.split())

    person_terms = {
        "person", "people", "human", "man", "woman",
        "girl", "girls", "boy", "boys", "someone", "somebody"
    }

    standing_terms = {
        "standing", "stand", "stands", "standstill"
    }

    if words.intersection(person_terms) and "person" not in objects:
        objects.append("person")

    standing_requested = bool(words.intersection(standing_terms))

    return {
        "objects": objects,
        "activities": activities,
        "standing": standing_requested
    }
    


# ============================================================
# OBJECT VERIFICATION
# ============================================================

def verify_objects(image, requested_objects):

    if not requested_objects:
        return {
            "verified": True,
            "detected": [],
            "missing": [],
            "reason": "No specific object verification requested"
        }

    analysis = analyze_image(image)

    evidence = evaluate_object_evidence(
        analysis,
        requested_objects
    )

    if not isinstance(evidence, dict):
        return {
            "verified": False,
            "detected": [],
            "missing": requested_objects,
            "reason": "Object evidence unavailable"
        }

    detected = evidence.get(
        "detected_objects",
        evidence.get("detected", [])
    )

    if not isinstance(detected, list):
        detected = []

    detected = [
        str(item).lower()
        for item in detected
    ]

    missing = [
        item for item in requested_objects
        if str(item).lower() not in detected
    ]

    return {
        "verified": len(missing) == 0,
        "detected": detected,
        "missing": missing,
        "reason": evidence.get(
            "reason",
            "Object verification completed"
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
            "reason": f"Posture verification unavailable: {error}"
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

    query = str(query).strip()

    if not query or not frames:
        return []

    request = prepare_search_request(query)

    # Combine automatically identified objects and
    # objects explicitly requested by the caller.
    objects = list(request["objects"])

    if required_objects:

        for item in required_objects:

            item = str(item).lower().strip()

            if item and item not in objects:
                objects.append(item)

    standing_requested = request["standing"]

    if require_standing is not None:
        standing_requested = bool(require_standing)

    # Step 1: Semantic candidate retrieval.
    candidates = search_video_frames(
        query=query,
        frames=frames,
        top_k=len(frames),
        minimum_similarity=minimum_similarity
    )

    final_results = []

    # Step 2: Verify each candidate.
    for candidate in candidates:

        image = candidate.get("image")

        if image is None:
            continue

        # Step 3: Object verification.
        object_result = verify_objects(
            image,
            objects
        )

        # Step 4: Posture verification.
        posture_result = verify_posture(
            image,
            standing_requested
        )

        # Reject candidates that fail requested checks.
        if objects and not object_result["verified"]:
            continue

        if standing_requested and not posture_result["verified"]:
            continue

        result = dict(candidate)

        result["object_verification"] = object_result

        result["posture"] = posture_result

        result["object_verified"] = (
            object_result["verified"]
            if objects else False
        )

        result["posture_verified"] = (
            posture_result["verified"]
            if standing_requested else False
        )

        result["verification_status"] = (
            "Object and posture checks passed"
            if objects and standing_requested
            else "Object checks passed"
            if objects
            else "Posture check passed"
            if standing_requested
            else "Semantic candidate — not independently verified"
        )

        final_results.append(result)

    # Step 5: Sort by semantic similarity.
    final_results.sort(
        key=lambda item: float(
            item.get("similarity", 0)
        ),
        reverse=True
    )

    return final_results[:max(1, int(maximum_results))]
    
