
# ==================================================
# HK AURA AI — STRICT RESULT FILTER
# ==================================================

import math


def validate_candidate(
    result,
    minimum_similarity=0.20,
    require_standing=False,
    required_objects=None
):

    required_objects = required_objects or []

    if not isinstance(result, dict):
        return False

    image = result.get("image")

    if image is None:
        return False

    try:

        similarity = float(
            result.get("similarity", 0)
        )

    except (TypeError, ValueError):

        return False

    if not math.isfinite(similarity):
        return False

    if similarity < minimum_similarity:
        return False

    # ------------------------------------------
    # OBJECT VERIFICATION
    # ------------------------------------------

    scene = result.get("scene", {})

    if required_objects:

        if not scene.get("success"):
            return False

        detected = {
            str(item.get("label", "")).lower()
            for item in scene.get("objects", [])
        }

        for required in required_objects:

            if required.lower() not in detected:
                return False

    # ------------------------------------------
    # POSTURE VERIFICATION
    # ------------------------------------------

    if require_standing:

        posture = result.get("posture", {})

        if not posture.get("verified", False):
            return False

    return True


# ==================================================
# FILTER AND RANK CANDIDATES
# ==================================================

def filter_candidates(
    candidates,
    minimum_similarity=0.20,
    require_standing=False,
    required_objects=None,
    maximum_results=10
):

    required_objects = required_objects or []

    accepted = []

    for result in candidates:

        if validate_candidate(
            result,
            minimum_similarity=minimum_similarity,
            require_standing=require_standing,
            required_objects=required_objects
        ):

            accepted.append(result)

    accepted.sort(
        key=lambda item: float(
            item.get("similarity", 0)
        ),
        reverse=True
    )

    return accepted[:maximum_results]
