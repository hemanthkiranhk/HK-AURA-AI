
# ==================================================
# HK AURA AI — UNIFIED SEARCH ENGINE
# CONNECTED VISUAL INTELLIGENCE
# ==================================================
from result_filter import filter_candidates
from semantic_search import search_video_frames
from pose_verification import PoseVerifier

from aura_intelligence import (
    understand_search_request,
    analyze_image,
    evaluate_object_evidence
)

# ==================================================
# INITIALISE POSTURE VERIFIER
# ==================================================

_pose_verifier = None


def get_pose_verifier():
    global _pose_verifier

    if _pose_verifier is None:
        _pose_verifier = PoseVerifier()

    return _pose_verifier


# ==================================================
# UNIFIED VISUAL SEARCH
# ==================================================

def unified_visual_search(
    query,
    frames,
    maximum_results=10,
    minimum_similarity=0.20,
    required_objects=None,
    require_standing=False
):

    if not isinstance(query, str) or not query.strip():
        raise ValueError("Search description cannot be empty.")

    if not frames:
        return []

    # STEP 1: UNDERSTAND USER QUERY

    search_request = understand_search_request(query)

    if not search_request.get("success"):
        return []

    detected_requirements = search_request.get(
        "requested_objects", []
    )

    required_objects = list(dict.fromkeys(
        (required_objects or []) + detected_requirements
    ))

    # STEP 2: SEMANTIC VIDEO SEARCH

    candidates = search_video_frames(
        query.strip(),
        frames,
        top_k=len(frames)
    )

    if not candidates:
        return []

    verified_candidates = []

    # STEP 3: VISUAL INTELLIGENCE ANALYSIS

    for candidate in candidates:

        image = candidate.get("image")

        if image is None:
            continue

        try:

            image_analysis = analyze_image(image)

            if not image_analysis.get("success"):
                candidate["verification_status"] = (
                    "Visual analysis unavailable"
                )
                continue

            object_evidence = evaluate_object_evidence(
                image_analysis,
                search_request
            )

            detected_objects = (
                image_analysis
                .get("object_analysis", {})
                .get("objects", [])
            )

            scene_objects = []

            for item in detected_objects:

                box = item.get("bounding_box", [])

                scene_objects.append({
                    "label": item.get("label", "unknown"),
                    "confidence": item.get("confidence", 0),
                    "box": box
                })

            candidate["scene"] = {
                "success": True,
                "objects": scene_objects,
                "object_count": len(scene_objects)
            }

            candidate["object_evidence"] = object_evidence

            candidate["query_understanding"] = search_request

            # STEP 4: OPTIONAL POSTURE ANALYSIS

            if require_standing:

                posture = get_pose_verifier().verify_standing(
                    image
                )

            else:

                posture = {
                    "verified": False,
                    "reason": "Posture verification not requested"
                }

            candidate["posture"] = posture

            # STEP 5: STRICT OBJECT FILTERING

            if required_objects and not object_evidence.get("verified"):
                continue

            if require_standing and not posture.get("verified"):
                continue

            # Activities, attributes and relations are not
            # automatically verified by object detection.

            candidate["unverified_query_parts"] = {
                "activities": search_request.get(
                    "requested_activities", []
                ),
                "attributes": search_request.get(
                    "requested_attributes", []
                ),
                "relations": search_request.get(
                    "requested_relations", []
                )
            }

            verified_candidates.append(candidate)

        except Exception as error:

            candidate["verification_error"] = str(error)
            candidate["verification_status"] = (
                "Verification failed"
            )

    # STEP 6: RANK AND FILTER RESULTS

    results = filter_candidates(
        candidates=verified_candidates,
        minimum_similarity=minimum_similarity,
        require_standing=require_standing,
        required_objects=required_objects,
        maximum_results=maximum_results
    )

    return results
    
