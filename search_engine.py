
# ==================================================
# HK AURA AI — UNIFIED SEARCH ENGINE
# ==================================================

from semantic_search import search_video_frames

from pose_verification import PoseVerifier

from scene_analysis import analyze_scene

from result_filter import filter_candidates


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

    required_objects = required_objects or []

    if not query or not query.strip():

        raise ValueError(
            "Search description cannot be empty."
        )

    if not frames:

        return []

    # ------------------------------------------
    # STEP 1: SEMANTIC RETRIEVAL
    # ------------------------------------------

    candidates = search_video_frames(
        query.strip(),
        frames,
        top_k=len(frames)
    )

    if not candidates:
        return []

    verified_candidates = []

    # ------------------------------------------
    # STEP 2: OBJECT AND POSTURE ANALYSIS
    # ------------------------------------------

    for candidate in candidates:

        image = candidate.get("image")

        if image is None:
            continue

        try:

            # Scene analysis
            scene = analyze_scene(
                image,
                confidence=0.25
            )

            candidate["scene"] = scene

            # Posture analysis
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

            verified_candidates.append(candidate)

        except Exception as error:

            candidate["verification_error"] = str(error)

            candidate["scene"] = {
                "success": False,
                "objects": []
            }

            candidate["posture"] = {
                "verified": False,
                "reason": "Verification failed"
            }

    # ------------------------------------------
    # STEP 3: STRICT FILTERING
    # ------------------------------------------

    results = filter_candidates(
        candidates=verified_candidates,
        minimum_similarity=minimum_similarity,
        require_standing=require_standing,
        required_objects=required_objects,
        maximum_results=maximum_results
    )

    # ------------------------------------------
    # STEP 4: RETURN RESULTS
    # ------------------------------------------

    return results
  
