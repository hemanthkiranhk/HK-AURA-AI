
# ============================================================
# HK AURA AI — UNIFIED SEARCH ENGINE
# CONNECTED VISUAL INTELLIGENCE
# ============================================================

from semantic_search import search_video_frames
from result_filter import filter_candidates

from aura_intelligence import (
    understand_search_request,
    analyze_image,
    evaluate_object_evidence
)


# ============================================================
# CONFIGURATION
# ============================================================

AURA_SEARCH_VERSION = "2.1"

DEFAULT_MAXIMUM_RESULTS = 10
DEFAULT_MINIMUM_SIMILARITY = 0.20

_pose_verifier = None


# ============================================================
# LAZY POSTURE VERIFIER
# ============================================================

def get_pose_verifier():

    global _pose_verifier

    if _pose_verifier is None:

        from pose_verification import PoseVerifier

        _pose_verifier = PoseVerifier()

    return _pose_verifier


# ============================================================
# UNIFIED VISUAL SEARCH
# ============================================================

def unified_visual_search(
    query,
    frames,
    maximum_results=DEFAULT_MAXIMUM_RESULTS,
    minimum_similarity=DEFAULT_MINIMUM_SIMILARITY,
    required_objects=None,
    require_standing=False
):

    # --------------------------------------------------------
    # STEP 1: INPUT VALIDATION
    # --------------------------------------------------------

    if not isinstance(query, str) or not query.strip():

        raise ValueError(
            "Search description cannot be empty."
        )

    if not isinstance(frames, list) or not frames:

        return []

    if maximum_results <= 0:

        return []

    query = query.strip()

    # --------------------------------------------------------
    # STEP 2: UNDERSTAND USER QUERY
    # --------------------------------------------------------

    search_request = understand_search_request(query)

    if not search_request.get("success"):

        return []

    requested_objects = (
        search_request.get("requested_objects", [])
    )

    required_objects = list(dict.fromkeys(
        list(required_objects or []) + requested_objects
    ))

    # --------------------------------------------------------
    # STEP 3: SEMANTIC FRAME RETRIEVAL
    # --------------------------------------------------------

    candidates = search_video_frames(
        query,
        frames,
        top_k=len(frames)
    )

    if not candidates:

        return []

    verified_candidates = []

    # --------------------------------------------------------
    # STEP 4: VISUAL INTELLIGENCE
    # --------------------------------------------------------

    for candidate in candidates:

        image = candidate.get("image")

        if image is None:

            continue

        try:

            # AURA IMAGE ANALYSIS

            image_analysis = analyze_image(image)

            if not image_analysis.get("success"):

                continue

            # OBJECT EVIDENCE

            object_evidence = evaluate_object_evidence(
                image_analysis,
                search_request
            )

            detected_objects = (
                image_analysis
                .get("object_analysis", {})
                .get("objects", [])
            )

            # BUILD SCENE INFORMATION

            scene_objects = []

            for item in detected_objects:

                scene_objects.append({

                    "label": item.get(
                        "label",
                        "unknown"
                    ),

                    "confidence": item.get(
                        "confidence",
                        0
                    ),

                    "box": item.get(
                        "bounding_box",
                        []
                    )

                })

            candidate["scene"] = {

                "success": True,

                "objects": scene_objects,

                "object_count": len(scene_objects)

            }

            candidate["object_evidence"] = object_evidence

            candidate["query_understanding"] = search_request

            candidate["aura_version"] = AURA_SEARCH_VERSION

            # ------------------------------------------------
            # STEP 5: STRICT OBJECT VERIFICATION
            # ------------------------------------------------

            if required_objects:

                if not object_evidence.get("verified"):

                    continue

            # ------------------------------------------------
            # STEP 6: OPTIONAL POSTURE VERIFICATION
            # ------------------------------------------------

            if require_standing:

                posture = get_pose_verifier().verify_standing(
                    image
                )

                candidate["posture"] = posture

                if not posture.get("verified"):

                    continue

            else:

                candidate["posture"] = {

                    "verified": False,

                    "reason": "Posture verification not requested"

                }

            # ------------------------------------------------
            # STEP 7: UNVERIFIED QUERY REQUIREMENTS
            # ------------------------------------------------

            candidate["unverified_query_parts"] = {

                "activities": search_request.get(
                    "requested_activities",
                    []
                ),

                "attributes": search_request.get(
                    "requested_attributes",
                    []
                ),

                "relations": search_request.get(
                    "requested_relations",
                    []
                )

            }

            candidate["verification_status"] = (
                "Required object checks passed"
                if required_objects
                else "Visual analysis completed"
            )

            verified_candidates.append(candidate)

        except Exception as error:

            # Keep failed candidates out of verified results.

            continue

    # --------------------------------------------------------
    # STEP 8: FINAL RESULT FILTERING
    # --------------------------------------------------------

    results = filter_candidates(

        candidates=verified_candidates,

        minimum_similarity=minimum_similarity,

        require_standing=require_standing,

        required_objects=required_objects,

        maximum_results=maximum_results

    )

    # --------------------------------------------------------
    # STEP 9: RETURN RESULTS
    # --------------------------------------------------------

    return results
            
