# ============================================================
# HK HYPERTECH — AURA AI
# UNIFIED VISUAL SEARCH ENGINE
# VERSION 7.2
# ============================================================

from __future__ import annotations

import logging
import math
import re
import threading

from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

from semantic_search import (
    search_video_frames,
    get_frame_image
)

from aura_intelligence import understand_search_request

from visual_understanding import analyze_visual_content

from pose_verification import (
    PoseVerifier,
    analyze_pose_sequence,
    pose_engine_status
)


# ============================================================
# ENGINE CONFIGURATION
# ============================================================

ENGINE_NAME = "AURA Unified Visual Search"
ENGINE_VERSION = "7.2"

DEFAULT_MAXIMUM_RESULTS = 10
DEFAULT_MINIMUM_SIMILARITY = 0.20

TEMPORAL_WINDOW_SECONDS = 2.0
MAX_TEMPORAL_FRAMES = 24
MIN_TEMPORAL_FRAMES = 3

# Semantic retrieval examines the complete supplied frame set.
# Detailed visual/pose verification is limited to the highest
# ranked candidates to control processing time.
MAX_VERIFICATION_CANDIDATES = 200

LOGGER = logging.getLogger("AURA.SearchEngine")


# ============================================================
# SHARED POSE VERIFIER
# ============================================================

_POSE_VERIFIER = None
_POSE_LOCK = threading.RLock()


def get_pose_verifier():

    global _POSE_VERIFIER

    with _POSE_LOCK:

        if _POSE_VERIFIER is None:

            try:
                _POSE_VERIFIER = PoseVerifier()

            except Exception:
                LOGGER.exception(
                    "Pose verifier initialization failed."
                )
                _POSE_VERIFIER = None

        return _POSE_VERIFIER


def close_pose_verifier():

    global _POSE_VERIFIER

    with _POSE_LOCK:

        if _POSE_VERIFIER is not None:

            try:
                _POSE_VERIFIER.close()

            except Exception:
                LOGGER.exception(
                    "Pose verifier cleanup failed."
                )

            finally:
                _POSE_VERIFIER = None


# ============================================================
# SAFE VALUE HELPERS
# ============================================================

def _safe_float(value, default=0.0):

    try:
        result = float(value)

        if not math.isfinite(result):
            return default

        return result

    except (TypeError, ValueError, OverflowError):
        return default


def _safe_int(value, default=0):

    try:
        return int(value)

    except (TypeError, ValueError, OverflowError):
        return default


def _normalize_text(value):

    if value is None:
        return ""

    text = str(value).lower().strip()

    text = re.sub(
        r"[^a-z0-9_\s-]",
        " ",
        text
    )

    return re.sub(r"\s+", " ", text).strip()


def _get_frame_image(frame):

    if isinstance(frame, dict):

        image = (
            frame.get("image")
            or frame.get("frame")
            or frame.get("original_image")
        )

        if image is not None:
            return image

    return frame


def _get_frame_timestamp(frame):

    if not isinstance(frame, dict):
        return None

    value = (
        frame.get("timestamp")
        or frame.get("time")
        or frame.get("seconds")
    )

    if value is None:
        return None

    timestamp = _safe_float(value, None)

    if timestamp is None or timestamp < 0:
        return None

    return timestamp


def _get_video_name(frame):

    if not isinstance(frame, dict):
        return "Unknown video"

    return str(
        frame.get("video")
        or frame.get("video_name")
        or frame.get("filename")
        or frame.get("source")
        or "Unknown video"
    )


def _is_valid_image(image):

    if image is None:
        return False

    if hasattr(image, "size") and not isinstance(
        image,
        np.ndarray
    ):

        try:
            return image.size > 0

        except Exception:
            return False

    if isinstance(image, np.ndarray):

        return (
            image.ndim in (2, 3)
            and image.size > 0
        )

    return False


# ============================================================
# QUERY UNDERSTANDING
# ============================================================

ACTIVITY_ALIASES = {

    "walking": [
        "walk",
        "walking",
        "walks",
        "strolling"
    ],

    "running": [
        "run",
        "running",
        "jogging",
        "jog"
    ],

    "waving": [
        "wave",
        "waving",
        "waves",
        "waving_like"
    ],

    "standing": [
        "stand",
        "standing",
        "stands"
    ],

    "sitting": [
        "sit",
        "sitting",
        "seated"
    ],

    "lying": [
        "lie",
        "lying",
        "laying"
    ],

    "squatting": [
        "squat",
        "squatting",
        "crouching"
    ],

    "jumping": [
        "jump",
        "jumping"
    ],

    "falling": [
        "fall",
        "falling"
    ]
}


def _extract_activity_phrases(query):

    normalized = _normalize_text(query)
    found = []

    for canonical, aliases in ACTIVITY_ALIASES.items():

        for alias in aliases:

            if re.search(
                r"\b" + re.escape(alias) + r"\b",
                normalized
            ):

                found.append(canonical)
                break

    return list(dict.fromkeys(found))


def prepare_search_request(query):

    query = str(query or "").strip()

    normalized = _normalize_text(query)

    parsed = {}

    try:

        parsed = understand_search_request(query) or {}

    except Exception:

        LOGGER.exception(
            "AURA query understanding failed."
        )

    activities = (
        parsed.get("requested_activities")
        or parsed.get("activities")
        or []
    )

    if isinstance(activities, str):
        activities = [activities]

    activities = [
        _normalize_text(item)
        for item in activities
        if _normalize_text(item)
    ]

    activities.extend(
        _extract_activity_phrases(query)
    )

    activities = list(dict.fromkeys(activities))

    objects = (
        parsed.get("requested_objects")
        or parsed.get("objects")
        or []
    )

    if isinstance(objects, str):
        objects = [objects]

    objects = [
        _normalize_text(item)
        for item in objects
        if _normalize_text(item)
    ]

    return {

        "original_query": query,

        "normalized_query": (
            parsed.get("normalized_query")
            or normalized
        ),

        "activities": activities,

        "required_objects": list(
            dict.fromkeys(objects)
        ),

        "require_standing": (
            "standing" in activities
        ),

        "parsed": parsed,

        "query_type": parsed.get(
            "query_type",
            "combined_visual_search"
        )
    }


# ============================================================
# SEMANTIC RETRIEVAL
# ============================================================

def _run_semantic_search(
    query,
    frames,
    maximum_results,
    minimum_similarity
):

    if not frames:
        return []

    # Search the entire supplied frame collection instead
    # of restricting retrieval to the display result count.
    retrieval_limit = len(frames)

    try:

        candidates = search_video_frames(
            query=query,
            frames=frames,
            top_k=retrieval_limit,
            minimum_similarity=minimum_similarity
        )

    except Exception:

        LOGGER.exception(
            "Semantic frame retrieval failed."
        )

        return []

    if not isinstance(candidates, (list, tuple)):
        return []

    normalized_candidates = []

    for candidate in candidates:

        if not isinstance(candidate, dict):
            continue

        item = dict(candidate)

        similarity = _safe_float(
            item.get("similarity"),
            -1.0
        )

        # Preserve the original cosine similarity.
        # It is not a probability and may be negative.
        item["similarity"] = similarity

        normalized_candidates.append(item)

    normalized_candidates.sort(
        key=lambda item: item.get(
            "similarity",
            -1.0
        ),
        reverse=True
    )

    return normalized_candidates


# ============================================================
# SOURCE FRAME RECOVERY
# ============================================================

def _resolve_frame_index(candidate, frame_count):

    if not isinstance(candidate, dict):
        return None

    possible_indices = (
        candidate.get("index"),
        candidate.get("frame_index"),
        candidate.get("source_index")
    )

    for value in possible_indices:

        if value is None:
            continue

        index = _safe_int(value, -1)

        if 0 <= index < frame_count:
            return index

    return None


def _recover_candidate_image(candidate, frames):

    if not isinstance(candidate, dict):
        return None

    image = candidate.get("image")

    if _is_valid_image(image):
        return image

    try:

        image = get_frame_image(candidate)

        if _is_valid_image(image):
            return image

    except Exception:
        pass

    index = _resolve_frame_index(
        candidate,
        len(frames)
    )

    if index is None:
        return None

    return _get_frame_image(frames[index])


def _get_candidate_metadata(candidate, frames):

    index = _resolve_frame_index(
        candidate,
        len(frames)
    )

    source = (
        frames[index]
        if index is not None
        else {}
    )

    if not isinstance(source, dict):
        source = {}

    candidate_video = (
        candidate.get("video")
        or candidate.get("video_name")
    )

    candidate_timestamp = candidate.get(
        "timestamp"
    )

    video = (
        candidate_video
        or _get_video_name(source)
    )

    timestamp = (
        candidate_timestamp
        if candidate_timestamp is not None
        else _get_frame_timestamp(source)
    )

    return {

        "index": index,

        "video": video,

        "timestamp": timestamp
    }


# ============================================================
# VIDEO FRAME GROUPING
# ============================================================

def _group_frame_indices_by_video(frames):

    groups = defaultdict(list)

    for index, frame in enumerate(frames):

        video = _get_video_name(frame)

        groups[video].append(index)

    return dict(groups)


# ============================================================
# TEMPORAL FRAME SELECTION
# ============================================================

def _select_temporal_window(
    candidate,
    frames,
    video_groups
):

    metadata = _get_candidate_metadata(
        candidate,
        frames
    )

    center_index = metadata.get("index")
    center_timestamp = metadata.get("timestamp")
    video = metadata.get("video")

    if center_index is None:
        return [], [], []

    indices = video_groups.get(video, [])

    if not indices:
        return [], [], []

    selected = []

    for index in indices:

        frame = frames[index]

        timestamp = _get_frame_timestamp(frame)

        # Do not compare frame indices with timestamps.
        # If timestamps are unavailable, use nearby source
        # indices only.
        if (
            center_timestamp is not None
            and timestamp is not None
        ):

            if abs(
                timestamp - center_timestamp
            ) > TEMPORAL_WINDOW_SECONDS:
                continue

        elif abs(index - center_index) > MAX_TEMPORAL_FRAMES:
            continue

        image = _get_frame_image(frame)

        if not _is_valid_image(image):
            continue

        selected.append((
            index,
            frame,
            image,
            timestamp
        ))

    selected.sort(
        key=lambda item: (
            item[3]
            if item[3] is not None
            else item[0]
        )
    )

    if len(selected) > MAX_TEMPORAL_FRAMES:

        selected.sort(
            key=lambda item: abs(
                item[0] - center_index
            )
        )

        selected = selected[:MAX_TEMPORAL_FRAMES]

        selected.sort(
            key=lambda item: (
                item[3]
                if item[3] is not None
                else item[0]
            )
        )

    temporal_frames = [
        item[2]
        for item in selected
    ]

    timestamps = [
        item[3]
        if item[3] is not None
        else float(item[0])
        for item in selected
    ]

    original_indices = [
        item[0]
        for item in selected
    ]

    return (
        temporal_frames,
        timestamps,
        original_indices
    )
    # ============================================================
# VISUAL INSPECTION
# ============================================================

def _inspect_candidate_image(image):

    if not _is_valid_image(image):

        return {
            "success": False,
            "objects": [],
            "relationships": [],
            "limitations": [
                "Invalid or unavailable image."
            ]
        }

    try:

        report = analyze_visual_content(image)

        if not isinstance(report, dict):
            report = {}

        report.setdefault(
            "objects",
            []
        )

        report.setdefault(
            "success",
            False
        )

        return report

    except Exception:

        LOGGER.exception(
            "Visual inspection failed."
        )

        return {
            "success": False,
            "objects": [],
            "relationships": [],
            "limitations": [
                "Visual analysis could not be completed."
            ]
        }


# ============================================================
# OBJECT LABEL EXTRACTION
# ============================================================

def _extract_object_label(item):

    if isinstance(item, str):
        return _normalize_text(item)

    if not isinstance(item, dict):
        return ""

    value = (
        item.get("object")
        or item.get("label")
        or item.get("class_name")
        or item.get("name")
    )

    return _normalize_text(value)


# ============================================================
# OBJECT EVIDENCE NORMALIZATION
# ============================================================

def _normalize_object_evidence(
    visual_report,
    candidate
):

    visual_objects = []
    semantic_objects = []

    raw_visual = visual_report.get(
        "objects",
        []
    )

    if isinstance(raw_visual, (list, tuple)):

        for item in raw_visual:

            label = _extract_object_label(item)

            if not label:
                continue

            if isinstance(item, dict):

                normalized = dict(item)

            else:

                normalized = {
                    "object": label
                }

            normalized["object"] = label

            visual_objects.append(normalized)

    # These are retrieval hints only. They must never be
    # counted as detector-confirmed visual observations.
    raw_semantic = (
        candidate.get("objects")
        or candidate.get("detected_objects")
        or candidate.get("object_labels")
        or []
    )

    if isinstance(raw_semantic, str):
        raw_semantic = [raw_semantic]

    if isinstance(raw_semantic, (list, tuple)):

        for item in raw_semantic:

            label = _extract_object_label(item)

            if label:
                semantic_objects.append(label)

    visual_objects = _deduplicate_object_records(
        visual_objects
    )

    semantic_objects = list(
        dict.fromkeys(semantic_objects)
    )

    return {

        "visual": visual_objects,

        "semantic": semantic_objects
    }


def _deduplicate_object_records(objects):

    result = []
    seen = set()

    for item in objects:

        label = _extract_object_label(item)

        if not label or label in seen:
            continue

        seen.add(label)
        result.append(item)

    return result


# ============================================================
# OBJECT SYNONYM NORMALIZATION
# ============================================================

OBJECT_EQUIVALENTS = {

    "person": {
        "person",
        "people",
        "human",
        "pedestrian"
    },

    "car": {
        "car",
        "automobile",
        "vehicle"
    },

    "bus": {
        "bus"
    },

    "truck": {
        "truck",
        "lorry"
    },

    "bicycle": {
        "bicycle",
        "bike",
        "cycle"
    },

    "motorcycle": {
        "motorcycle",
        "motorbike",
        "scooter"
    },

    "handbag": {
        "handbag",
        "purse",
        "pocketbook",
        "bag"
    },

    "backpack": {
        "backpack",
        "rucksack",
        "schoolbag"
    },

    "suitcase": {
        "suitcase",
        "luggage"
    },

    "cell phone": {
        "cell phone",
        "mobile phone",
        "mobile",
        "phone",
        "smartphone"
    },

    "laptop": {
        "laptop",
        "notebook computer"
    },

    "sunglasses": {
        "sunglasses",
        "cooling glasses",
        "cooling glass",
        "shades"
    },

    "glasses": {
        "glasses",
        "eyeglasses",
        "spectacles"
    }
}


def _object_equivalents(value):

    label = _normalize_text(value)

    if not label:
        return set()

    equivalents = {label}

    for canonical, aliases in OBJECT_EQUIVALENTS.items():

        group = set(aliases)
        group.add(canonical)

        if label in group:
            equivalents.update(group)

    # Broad vehicle request.
    if label in {
        "vehicle",
        "motor vehicle",
        "transport"
    }:

        equivalents.update({
            "car",
            "bus",
            "truck",
            "motorcycle",
            "bicycle",
            "scooter"
        })

    # Broad bag request.
    if label in {
        "bag",
        "luggage"
    }:

        equivalents.update({
            "handbag",
            "backpack",
            "suitcase",
            "purse"
        })

    return equivalents


def _object_labels_match(requested, detected):

    requested_set = _object_equivalents(requested)
    detected_set = _object_equivalents(detected)

    return bool(
        requested_set.intersection(detected_set)
    )


# ============================================================
# OBJECT MATCH REPORT
# ============================================================

def _object_match_report(
    required_objects,
    detected_objects
):

    required = [
        _normalize_text(item)
        for item in (required_objects or [])
        if _normalize_text(item)
    ]

    detected = [
        _extract_object_label(item)
        for item in (detected_objects or [])
    ]

    detected = [
        item for item in detected
        if item
    ]

    if not required:

        return {

            "checked": False,

            "requested": [],

            "matched": [],

            "missing": [],

            "detected": detected,

            "score": None,

            "classification": "not_requested"
        }

    matched = []
    missing = []

    for requested in required:

        found = any(
            _object_labels_match(
                requested,
                observed
            )
            for observed in detected
        )

        if found:
            matched.append(requested)
        else:
            missing.append(requested)

    score = (
        len(matched)
        / max(1, len(required))
    )

    if not missing:
        classification = "matched"

    elif matched:
        classification = "partial_match"

    else:
        classification = "no_detected_match"

    return {

        "checked": True,

        "requested": required,

        "matched": matched,

        "missing": missing,

        "detected": detected,

        "score": round(score, 3),

        "classification": classification,

        "warning": (
            "A missing detection does not prove that "
            "an object is absent from the original scene."
        )
    }


# ============================================================
# POSTURE VERIFICATION
# ============================================================

def _verify_candidate_posture(image):

    verifier = get_pose_verifier()

    if verifier is None:

        return {

            "checked": False,

            "verified": False,

            "posture": "uncertain",

            "confidence": None,

            "reason": "Pose engine unavailable."
        }

    try:

        report = verifier.analyze_pose(image)

        if not isinstance(report, dict):
            report = {}

        posture = (
            report.get("posture")
            or report.get("classification")
            or report.get("label")
            or "uncertain"
        )

        confidence = report.get(
            "confidence",
            report.get("score")
        )

        checked = bool(
            report.get(
                "checked",
                report.get("success", True)
            )
        )

        verified = bool(
            report.get("verified", False)
        )

        return {

            "checked": checked,

            "verified": verified,

            "posture": str(posture),

            "confidence": (
                _safe_float(confidence, None)
                if confidence is not None
                else None
            ),

            "reason": report.get(
                "reason",
                report.get("message")
            ),

            "raw_report": report
        }

    except Exception:

        LOGGER.exception(
            "Candidate posture analysis failed."
        )

        return {

            "checked": False,

            "verified": False,

            "posture": "uncertain",

            "confidence": None,

            "reason": "Pose analysis failed."
        }


# ============================================================
# TEMPORAL ACTIVITY ANALYSIS
# ============================================================

def _analyze_candidate_temporal_activity(
    candidate,
    frames,
    video_groups,
    requested_activities
):

    temporal_frames, timestamps, original_indices = (
        _select_temporal_window(
            candidate,
            frames,
            video_groups
        )
    )

    if len(temporal_frames) < MIN_TEMPORAL_FRAMES:

        return {

            "checked": False,

            "activities": [],

            "primary_activity": None,

            "timestamps": timestamps,

            "original_indices": original_indices,

            "reason": (
                "Insufficient nearby frames for "
                "temporal estimation."
            ),

            "limitations": [
                "Activity cannot be reliably established "
                "from a single frame."
            ]
        }

    verifier = get_pose_verifier()

    if verifier is None:

        return {

            "checked": False,

            "activities": [],

            "primary_activity": None,

            "timestamps": timestamps,

            "original_indices": original_indices,

            "reason": "Pose engine unavailable."
        }

    try:

        report = analyze_pose_sequence(
            frames=temporal_frames,
            timestamps=timestamps,
            verifier=verifier
        )

        if not isinstance(report, dict):
            report = {}

        report["checked"] = bool(
            report.get(
                "checked",
                report.get("success", True)
            )
        )

        report["timestamps"] = timestamps

        report["original_indices"] = original_indices

        report["limitations"] = list(
            report.get("limitations", [])
        )

        report["limitations"].append(
            "Temporal activity labels are heuristic estimates, "
            "not definitive action recognition."
        )

        return report

    except Exception:

        LOGGER.exception(
            "Temporal activity analysis failed."
        )

        return {

            "checked": False,

            "activities": [],

            "primary_activity": None,

            "timestamps": timestamps,

            "original_indices": original_indices,

            "reason": "Temporal analysis failed."
    }

# ============================================================
# ACTIVITY LABEL NORMALIZATION
# ============================================================

def _canonical_activity(value):

    label = _normalize_text(value)

    if not label:
        return ""

    for canonical, aliases in ACTIVITY_ALIASES.items():

        normalized_aliases = {
            _normalize_text(alias)
            for alias in aliases
        }

        if label == canonical:
            return canonical

        if label in normalized_aliases:
            return canonical

    if "waving_like" in label:
        return "waving"

    if "walking_like" in label:
        return "walking"

    if "running_like" in label:
        return "running"

    if "standing_like" in label:
        return "standing"

    if "sitting_like" in label:
        return "sitting"

    return label


# ============================================================
# ACTIVITY MATCH ESTIMATION
# ============================================================

def _activity_match_estimate(
    requested_activities,
    temporal_report
):

    requested = list(
        dict.fromkeys(
            _canonical_activity(item)
            for item in (requested_activities or [])
            if _canonical_activity(item)
        )
    )

    if not requested:

        return {

            "requested": [],

            "matched": [],

            "unmatched": [],

            "score": None,

            "classification": "not_requested"
        }

    if not temporal_report.get("checked"):

        return {

            "requested": requested,

            "matched": [],

            "unmatched": requested,

            "score": None,

            "classification": "not_checked",

            "warning": (
                "Insufficient or unavailable temporal evidence."
            )
        }

    detected = set()

    activities = temporal_report.get(
        "activities",
        []
    )

    if isinstance(activities, (list, tuple)):

        for item in activities:

            if isinstance(item, dict):

                name = _canonical_activity(
                    item.get("name")
                    or item.get("activity")
                    or item.get("label")
                )

            else:

                name = _canonical_activity(item)

            if name:
                detected.add(name)

    primary = _canonical_activity(
        temporal_report.get(
            "primary_activity",
            ""
        )
    )

    if primary:
        detected.add(primary)

    matched = [
        item for item in requested
        if item in detected
    ]

    unmatched = [
        item for item in requested
        if item not in detected
    ]

    score = (
        len(matched)
        / max(1, len(requested))
    )

    if not unmatched:
        classification = "estimated_match"

    elif matched:
        classification = "partial_estimate"

    else:
        classification = "no_estimated_match"

    return {

        "requested": requested,

        "matched": matched,

        "unmatched": unmatched,

        "score": round(score, 3),

        "classification": classification,

        "warning": (
            "This is a heuristic temporal estimate, "
            "not definitive action recognition."
        )
    }


# ============================================================
# POSTURE FILTERING
# ============================================================

def _is_definitely_not_standing(posture_report):

    if not posture_report.get("checked"):
        return False

    posture = _normalize_text(
        posture_report.get("posture")
    )

    if not posture or posture in {
        "uncertain",
        "unknown",
        "not_available",
        "unavailable"
    }:
        return False

    if "uncertain" in posture:
        return False

    if "standing" in posture:
        return False

    # A known non-standing posture can be used to reject
    # a specifically requested standing result.
    known_nonstanding = (
        "sitting",
        "lying",
        "squatting",
        "crouching",
        "kneeling",
        "bending"
    )

    return any(
        item in posture
        for item in known_nonstanding
    )


# ============================================================
# SEMANTIC SCORE NORMALIZATION
# ============================================================

def _semantic_relevance_score(cosine_similarity):

    # Convert cosine similarity [-1, 1] into a ranking value
    # [0, 1]. Keep the original cosine value separately.
    score = (
        _safe_float(cosine_similarity, -1.0) + 1.0
    ) / 2.0

    return max(
        0.0,
        min(1.0, score)
    )


# ============================================================
# RESULT SCORING
# ============================================================

def _calculate_result_score(
    semantic_score,
    object_report,
    activity_report
):

    score = _semantic_relevance_score(
        semantic_score
    )

    # Object evidence contributes only when the requested
    # objects were actually checked against visual detections.
    if object_report.get("checked"):

        object_score = _safe_float(
            object_report.get("score"),
            0.0
        )

        score = (
            0.80 * score
            + 0.20 * object_score
        )

    # Activity evidence contributes only when temporal analysis
    # ran and returned a usable estimate.
    activity_score = activity_report.get("score")

    if activity_score is not None:

        activity_score = _safe_float(
            activity_score,
            0.0
        )

        score = (
            0.90 * score
            + 0.10 * activity_score
        )

    return round(
        max(0.0, min(1.0, score)),
        4
    )


# ============================================================
# RESULT EVIDENCE STATUS
# ============================================================

def _build_verification_status(
    visual_report,
    object_report,
    posture_report,
    temporal_report
):

    checks = []

    if visual_report.get("success"):
        checks.append("visual_analysis")

    if object_report.get("checked"):
        checks.append("object_comparison")

    if posture_report.get("checked"):
        checks.append("posture_estimation")

    if temporal_report.get("checked"):
        checks.append("temporal_estimation")

    if not checks:
        return "not_verified"

    if (
        visual_report.get("success")
        and (
            object_report.get("checked")
            or posture_report.get("checked")
            or temporal_report.get("checked")
        )
    ):
        return "evidence_checked"

    return "partially_checked"


# ============================================================
# RESULT LIMITATIONS
# ============================================================

def _classification_limitations():

    return [

        "Semantic similarity is a ranking signal, not a probability.",

        "Semantic retrieval examines the supplied frames, "
        "but may still miss relevant visual content.",

        "Object detection depends on detector classes, "
        "image quality, and visibility.",

        "Semantic object hints are not detector-confirmed evidence.",

        "Posture estimation is geometric and can be affected "
        "by occlusion or camera angle.",

        "Activity labels are heuristic temporal estimates, "
        "not definitive action recognition.",

        "Spatial proximity does not prove holding, carrying, "
        "ownership, or physical interaction.",

        "Clothing colours and accessories are not verified "
        "unless a dedicated supported analysis module is available.",

        "No real-person identity recognition is performed.",

        "No cross-camera identity tracking is performed."
    ]


# ============================================================
# UNIFIED VISUAL SEARCH
# ============================================================

def unified_visual_search(
    query,
    frames,
    maximum_results=DEFAULT_MAXIMUM_RESULTS,
    minimum_similarity=DEFAULT_MINIMUM_SIMILARITY,
    required_objects=None,
    require_standing=None
):

    if not isinstance(frames, (list, tuple)) or not frames:
        return []

    query = str(query or "").strip()

    if not query:
        return []

    maximum_results = max(
        1,
        _safe_int(
            maximum_results,
            DEFAULT_MAXIMUM_RESULTS
        )
    )

    minimum_similarity = max(
        0.0,
        min(
            1.0,
            _safe_float(
                minimum_similarity,
                DEFAULT_MINIMUM_SIMILARITY
            )
        )
    )

    request = prepare_search_request(query)

    # --------------------------------------------------------
    # REQUESTED OBJECTS
    # --------------------------------------------------------

    if required_objects is None:

        requested_objects = request.get(
            "required_objects",
            []
        )

    else:

        requested_objects = required_objects

    if isinstance(requested_objects, str):
        requested_objects = [requested_objects]

    requested_objects = [
        _normalize_text(item)
        for item in requested_objects
        if _normalize_text(item)
    ]

    requested_objects = list(
        dict.fromkeys(requested_objects)
    )

    # --------------------------------------------------------
    # REQUESTED ACTIVITIES
    # --------------------------------------------------------

    requested_activities = request.get(
        "activities",
        []
    )

    if require_standing is None:

        require_standing = request.get(
            "require_standing"
        )

    # --------------------------------------------------------
    # SEARCH ALL SUPPLIED VIDEOS / FRAMES
    # --------------------------------------------------------

    video_groups = _group_frame_indices_by_video(
        frames
    )

    candidates = _run_semantic_search(
        query=query,
        frames=frames,
        maximum_results=len(frames),
        minimum_similarity=minimum_similarity
    )

    if not candidates:
        return []

    # Semantic retrieval has examined the complete frame set.
    # Expensive visual verification is applied to a larger
    # candidate pool, not just the requested display count.
    verification_limit = min(
        len(candidates),
        max(
            maximum_results * 10,
            50
        ),
        MAX_VERIFICATION_CANDIDATES
    )

    candidates_to_verify = candidates[
        :verification_limit
    ]

    results = []

    # --------------------------------------------------------
    # CANDIDATE VERIFICATION
    # --------------------------------------------------------

    for candidate in candidates_to_verify:

        frame_index = _resolve_frame_index(
            candidate,
            len(frames)
        )

        image = _recover_candidate_image(
            candidate,
            frames
        )

        if not _is_valid_image(image):
            continue

        metadata = _get_candidate_metadata(
            candidate,
            frames
        )

        semantic_score = _safe_float(
            candidate.get("similarity"),
            -1.0
        )

        # ----------------------------------------------------
        # VISUAL OBJECT EVIDENCE
        # ----------------------------------------------------

        visual_report = _inspect_candidate_image(
            image
        )

        object_evidence = _normalize_object_evidence(
            visual_report,
            candidate
        )

        visual_objects = object_evidence["visual"]
        semantic_objects = object_evidence["semantic"]

        object_report = _object_match_report(
            requested_objects,
            visual_objects
        )

        object_verified = bool(
            object_report.get("checked")
            and not object_report.get("missing")
            and object_report.get("matched")
        )

        # ----------------------------------------------------
        # POSTURE ANALYSIS
        # ----------------------------------------------------

        posture_report = _verify_candidate_posture(
            image
        )

        posture_verified = bool(
            posture_report.get("verified")
        )

        # Reject only when the requested standing condition
        # conflicts with a clear non-standing estimate.
        # Uncertain or unavailable posture is retained.
        if (
            require_standing is True
            and _is_definitely_not_standing(
                posture_report
            )
        ):
            continue

        # ----------------------------------------------------
        # TEMPORAL ACTIVITY ANALYSIS
        # ----------------------------------------------------

        temporal_report = (
            _analyze_candidate_temporal_activity(
                candidate,
                frames,
                video_groups,
                requested_activities
            )
        )

        activity_report = _activity_match_estimate(
            requested_activities,
            temporal_report
        )

        # ----------------------------------------------------
        # RESULT SCORING
        # ----------------------------------------------------

        final_score = _calculate_result_score(
            semantic_score,
            object_report,
            activity_report
        )

        # ----------------------------------------------------
        # RESULT METADATA
        # ----------------------------------------------------

        result = dict(candidate)

        result.update({

            "index": frame_index,

            "frame_index": frame_index,

            "image": image,

            "video": metadata.get("video"),

            "timestamp": metadata.get("timestamp"),

            # Original cosine similarity is preserved.
            "similarity": semantic_score,

            # Separate normalized ranking score.
            "final_score": final_score,

            "query": query,

            "semantic_match": (
                semantic_score >= minimum_similarity
            ),

            # Detector/visual-analysis evidence only.
            "verified_objects": visual_objects,

            # Semantic candidate hints are kept separate.
            "object_evidence": {

                "visual_analysis": visual_objects,

                "semantic_candidate": semantic_objects
            },

            "object_verified": object_verified,

            "object_verification": {

                "checked": object_report.get("checked"),

                "detected": visual_objects,

                "requested": requested_objects,

                "matched": object_report.get(
                    "matched",
                    []
                ),

                "missing": object_report.get(
                    "missing",
                    []
                ),

                "score": object_report.get("score"),

                "classification": object_report.get(
                    "classification"
                ),

                "warning": object_report.get("warning")
            },

            "posture_verified": posture_verified,

            "posture": {

                "checked": posture_report.get("checked"),

                "verified": posture_verified,

                "posture": posture_report.get("posture"),

                "confidence": posture_report.get(
                    "confidence"
                ),

                "reason": posture_report.get("reason")
            },

            # The current engine does not claim definitive
            # action recognition.
            "activity_verified": False,

            "activity_match_estimate": activity_report,

            "temporal_analysis": temporal_report,

            # No dedicated clothing/accessory classifier is
            # currently integrated into this search pipeline.
            "attribute_verified": False,

            # Spatial proximity is not proof of interaction.
            "relationship_verified": False,

            "verification_status": (
                _build_verification_status(
                    visual_report,
                    object_report,
                    posture_report,
                    temporal_report
                )
            ),

            "retrieval_engine": ENGINE_NAME,

            "retrieval_version": ENGINE_VERSION,

            "score_type": "normalized_combined_ranking_score",

            "classification_limitations": (
                _classification_limitations()
            )
        })

        results.append(result)

    # --------------------------------------------------------
    # FINAL RANKING
    # --------------------------------------------------------

    results.sort(
        key=lambda item: (
            _safe_float(
                item.get("final_score"),
                0.0
            ),
            _safe_float(
                item.get("similarity"),
                -1.0
            )
        ),
        reverse=True
    )

    return results[:maximum_results]


# ============================================================
# SEARCH ENGINE DIAGNOSTICS
# ============================================================

def search_engine_status():

    try:

        pose_status = pose_engine_status()

    except Exception:

        LOGGER.exception(
            "Pose engine diagnostics failed."
        )

        pose_status = {
            "available": False,
            "error": "Pose diagnostics unavailable."
        }

    return {

        "success": True,

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "semantic_search": "integrated",

        "visual_analysis": "integrated",

        "pose_analysis": pose_status,

        "temporal_analysis": "heuristic_estimation",

        "object_evidence": "visual_and_semantic_sources_separated",

        "identity_recognition": False,

        "cross_camera_identity_tracking": False,

        "retrieval_policy": {

            "semantic_search_scope": "all_supplied_frames",

            "verification_candidate_limit": (
                MAX_VERIFICATION_CANDIDATES
            ),

            "default_display_limit": (
                DEFAULT_MAXIMUM_RESULTS
            )
        },

        "supported_features": [

            "natural_language_visual_search",

            "semantic_frame_retrieval",

            "multi_video_search",

            "source_frame_recovery",

            "video_metadata_preservation",

            "object_synonym_matching",

            "separate_semantic_and_visual_evidence",

            "single_frame_posture_estimation",

            "video_specific_temporal_analysis",

            "candidate_ranking",

            "evidence_reporting",

            "uncertainty_aware_posture_filtering"
        ],

        "limitations": [

            "Semantic retrieval may miss relevant frames.",

            "Detailed visual verification is limited to "
            "the highest-ranked candidate pool.",

            "No dedicated trained action-recognition model.",

            "Temporal analysis depends on sampled frames.",

            "Object evidence depends on detector output.",

            "Clothing and accessory recognition is not "
            "guaranteed by the current detector.",

            "Spatial proximity does not prove physical interaction.",

            "Posture estimates can be affected by occlusion.",

            "No real-person identity recognition.",

            "No cross-camera identity tracking."
        ]
    }


# ============================================================
# END OF HK AURA UNIFIED VISUAL SEARCH ENGINE V7.2
# ============================================================



    
