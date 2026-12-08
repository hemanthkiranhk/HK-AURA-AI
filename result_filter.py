
# ============================================================
# HK AURA AI — ADVANCED EVIDENCE-BASED RESULT FILTER
# Version: 2.0
# ============================================================

import math
from typing import Any, Dict, List, Optional, Set


def _safe_similarity(result: Dict[str, Any]) -> Optional[float]:
    try:
        score = float(result.get("similarity", 0))
        if not math.isfinite(score):
            return None
        return score
    except (TypeError, ValueError, OverflowError):
        return None


def _extract_verified_labels(result: Dict[str, Any]) -> Set[str]:
    labels = set()

    sources = [
        result.get("verified_objects", []),
        result.get("scene", {}).get("objects", [])
            if isinstance(result.get("scene"), dict) else [],
        result.get("object_verification", {}).get("detected", [])
            if isinstance(result.get("object_verification"), dict) else []
    ]

    for source in sources:
        if not isinstance(source, (list, tuple, set)):
            continue

        for item in source:
            if isinstance(item, str):
                label = item
            elif isinstance(item, dict):
                label = item.get(
                    "label",
                    item.get("object", "")
                )
            else:
                continue

            if isinstance(label, str) and label.strip():
                labels.add(label.strip().lower())

    return labels


def _standing_verified(result: Dict[str, Any]) -> bool:
    if result.get("posture_verified") is True:
        return True

    posture = result.get("posture", {})

    if isinstance(posture, dict):
        return posture.get("verified") is True

    return False


def validate_candidate(
    result: Dict[str, Any],
    minimum_similarity: float = 0.20,
    require_standing: bool = False,
    required_objects: Optional[List[str]] = None
) -> bool:

    if not isinstance(result, dict):
        return False

    image = result.get("image")

    if image is None:
        return False

    try:
        minimum_similarity = float(minimum_similarity)
    except (TypeError, ValueError):
        return False

    if not math.isfinite(minimum_similarity):
        return False

    if not 0.0 <= minimum_similarity <= 1.0:
        return False

    similarity = _safe_similarity(result)

    if similarity is None or similarity < minimum_similarity:
        return False

    if required_objects:
        detected = _extract_verified_labels(result)

        for required in required_objects:
            if not isinstance(required, str) or not required.strip():
                return False

            if required.strip().lower() not in detected:
                return False

    if require_standing and not _standing_verified(result):
        return False

    return True


def filter_candidates(
    candidates,
    minimum_similarity: float = 0.20,
    require_standing: bool = False,
    required_objects: Optional[List[str]] = None,
    maximum_results: int = 10
) -> List[Dict[str, Any]]:

    if not isinstance(candidates, (list, tuple)):
        return []

    try:
        maximum_results = int(maximum_results)
    except (TypeError, ValueError):
        return []

    if maximum_results <= 0:
        return []

    accepted = []

    for result in candidates:
        if validate_candidate(
            result=result,
            minimum_similarity=minimum_similarity,
            require_standing=require_standing,
            required_objects=required_objects
        ):
            accepted.append(result)

    accepted.sort(
        key=lambda item: _safe_similarity(item) or 0.0,
        reverse=True
    )

    return accepted[:maximum_results]
    
