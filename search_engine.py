# ============================================================
# HK HYPERTECH — AURA AI
# UNIFIED VISUAL SEARCH ENGINE
# VERSION 7.3
# ============================================================

from __future__ import annotations

import logging
import math
import re
import threading

from collections import defaultdict
from typing import Any

import numpy as np

from semantic_search import search_video_frames, get_frame_image
from aura_intelligence import understand_search_request
from query_planner import plan_query
from visual_understanding import analyze_visual_content
from attribute_analysis import analyze_attributes
from search_fusion import fuse_candidate

from pose_verification import (
    PoseVerifier,
    analyze_pose_sequence,
    pose_engine_status
)


# ============================================================
# CONFIGURATION
# ============================================================

ENGINE_NAME = "AURA Unified Visual Search"
ENGINE_VERSION = "7.3"

DEFAULT_MAXIMUM_RESULTS = 10
DEFAULT_MINIMUM_SIMILARITY = 0.20

TEMPORAL_WINDOW_SECONDS = 2.0
MAX_TEMPORAL_FRAMES = 24
MIN_TEMPORAL_FRAMES = 3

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
# SAFE HELPERS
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

    value = str(value).lower().strip()

    value = re.sub(
        r"[^a-z0-9_\s-]",
        " ",
        value
    )

    return re.sub(r"\s+", " ", value).strip()


def _get_frame_image(frame):

    if isinstance(frame, dict):

        for key in (
            "image",
            "frame",
            "original_image"
        ):

            image = frame.get(key)

            if image is not None:
                return image

    return frame


def _get_frame_timestamp(frame):

    if not isinstance(frame, dict):
        return None

    for key in (
        "timestamp",
        "time",
        "seconds"
    ):

        value = frame.get(key)

        if value is not None:

            timestamp = _safe_float(value, None)

            if timestamp is not None and timestamp >= 0:
                return timestamp

    return None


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

    if isinstance(image, np.ndarray):

        return (
            image.ndim in (2, 3)
            and image.size > 0
        )

    if hasattr(image, "size"):

        try:
            return image.size > 0

        except Exception:
            return False

    return False


# ============================================================
# QUERY PLANNING
# ============================================================

def prepare_search_request(query):

    query = str(query or "").strip()
    normalized = _normalize_text(query)

    planner_report = {}
    intelligence_report = {}

    try:
        planner_report = plan_query(query) or {}

    except Exception:
        LOGGER.exception(
            "Query planner failed."
        )

    try:
        intelligence_report = (
            understand_search_request(query) or {}
        )

    except Exception:
        LOGGER.exception(
            "AURA intelligence parsing failed."
        )

    def choose_list(primary, fallback):

        value = planner_report.get(primary)

        if not value:
            value = intelligence_report.get(fallback, [])

        if isinstance(value, str):
            value = [value]

        if not isinstance(value, (list, tuple, set)):
            return []

        return list(dict.fromkeys(
            _normalize_text(item)
            for item in value
            if _normalize_text(item)
        ))

    objects = choose_list(
        "requested_objects",
        "requested_objects"
    )

    activities = choose_list(
        "requested_activities",
        "requested_activities"
    )

    relations = choose_list(
        "requested_relations",
        "requested_relations"
    )

    colors = choose_list(
        "requested_colors",
        "requested_attributes"
    )

    descriptors = choose_list(
        "visible_descriptors",
        "visible_descriptors"
    )

    conditions = planner_report.get(
        "conditions",
        []
    )

    if not isinstance(conditions, (list, tuple)):
        conditions = []

    return {

        "original_query": query,

        "normalized_query": (
            planner_report.get("normalized_query")
            or intelligence_report.get("normalized_query")
            or normalized
        ),

        "required_objects": objects,

        "activities": activities,

        "relations": relations,

        "requested_colors": colors,

        "visible_descriptors": descriptors,

        "conditions": list(conditions),

        "verification_policy": planner_report.get(
            "verification_policy",
            {}
        ),

        "planner": planner_report,

        "intelligence": intelligence_report,

        "require_standing": (
            "standing" in activities
        )
    }


# ============================================================
# SEMANTIC RETRIEVAL
# ============================================================

def _run_semantic_search(
    query,
    frames,
    minimum_similarity
):

    if not frames:
        return []

    try:

        candidates = search_video_frames(
            query=query,
            frames=frames,
            top_k=len(frames),
            minimum_similarity=minimum_similarity
        )

    except Exception:

        LOGGER.exception(
            "Semantic retrieval failed."
        )

        return []

    if not isinstance(candidates, (list, tuple)):
        return []

    output = []

    for candidate in candidates:

        if not isinstance(candidate, dict):
            continue

        item = dict(candidate)

        item["similarity"] = _safe_float(
            item.get("similarity"),
            -1.0
        )

        output.append(item)

    output.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    return output


# ============================================================
# SOURCE FRAME RECOVERY
# ============================================================

def _resolve_frame_index(candidate, frame_count):

    if not isinstance(candidate, dict):
        return None

    for key in (
        "index",
        "frame_index",
        "source_index"
    ):

        value = candidate.get(key)

        if value is None:
            continue

        index = _safe_int(value, -1)

        if 0 <= index < frame_count:
            return index

    return None


def _recover_candidate_image(candidate, frames):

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

    return {

        "index": index,

        "video": (
            candidate.get("video")
            or candidate.get("video_name")
            or _get_video_name(source)
        ),

        "timestamp": (
            candidate.get("timestamp")
            if candidate.get("timestamp") is not None
            else _get_frame_timestamp(source)
        )
    }


# ============================================================
# VIDEO GROUPING
# ============================================================

def _group_frame_indices_by_video(frames):

    groups = defaultdict(list)

    for index, frame in enumerate(frames):
        groups[_get_video_name(frame)].append(index)

    return dict(groups)


# ============================================================
# IMAGE FORMAT CONVERSION
# ============================================================

def _to_bgr_image(image):

    if not _is_valid_image(image):
        return None

    try:

        if isinstance(image, np.ndarray):

            arr = image

            if arr.ndim == 2:

                arr = np.stack(
                    [arr, arr, arr],
                    axis=-1
                )

            if arr.shape[2] == 4:
                arr = arr[:, :, :3]

            return np.ascontiguousarray(
                arr.astype(np.uint8)
            )

        # PIL images are RGB; attribute_analysis expects BGR.
        arr = np.asarray(image.convert("RGB"))

        return np.ascontiguousarray(
            arr[:, :, ::-1].astype(np.uint8)
        )

    except Exception:

        LOGGER.exception(
            "Image conversion for attribute analysis failed."
        )

        return None

# ============================================================
# VISUAL UNDERSTANDING
# ============================================================

def _inspect_candidate_image(image):

    try:

        report = analyze_visual_content(image)

        if isinstance(report, dict):
            return report

    except Exception:
        LOGGER.exception(
            "Visual understanding failed."
        )

    return {
        "success": False,
        "objects": [],
        "relationships": [],
        "limitations": ["Visual analysis unavailable."]
    }


def _extract_object_label(item):

    if isinstance(item, str):
        return _normalize_text(item)

    if not isinstance(item, dict):
        return ""

    return _normalize_text(
        item.get("object")
        or item.get("label")
        or item.get("class_name")
        or item.get("name")
        or ""
    )


def _normalize_object_evidence(
    visual_report,
    candidate
):

    visual_objects = []
    semantic_objects = []

    raw_visual = visual_report.get("objects", [])

    if isinstance(raw_visual, (list, tuple)):

        for item in raw_visual:

            label = _extract_object_label(item)

            if not label:
                continue

            record = (
                dict(item)
                if isinstance(item, dict)
                else {"object": label}
            )

            record["object"] = label
            visual_objects.append(record)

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

    unique_visual = []
    seen = set()

    for item in visual_objects:

        label = _extract_object_label(item)

        if label not in seen:
            seen.add(label)
            unique_visual.append(item)

    return {
        "visual": unique_visual,
        "semantic": list(dict.fromkeys(semantic_objects))
    }


# ============================================================
# OBJECT MATCHING
# ============================================================

OBJECT_EQUIVALENTS = {

    "person": {
        "person", "people", "human", "pedestrian"
    },

    "car": {
        "car", "automobile", "vehicle"
    },

    "handbag": {
        "handbag", "purse", "pocketbook"
    },

    "backpack": {
        "backpack", "rucksack", "schoolbag"
    },

    "suitcase": {
        "suitcase", "luggage"
    },

    "cell phone": {
        "cell phone", "mobile phone", "mobile",
        "phone", "smartphone"
    },

    "sunglasses": {
        "sunglasses", "cooling glasses",
        "cooling glass", "shades"
    },

    "glasses": {
        "glasses", "eyeglasses", "spectacles"
    }
}


def _object_equivalents(value):

    label = _normalize_text(value)

    if not label:
        return set()

    result = {label}

    for canonical, aliases in OBJECT_EQUIVALENTS.items():

        group = set(aliases) | {canonical}

        if label in group:
            result.update(group)

    if label in {"vehicle", "motor vehicle", "transport"}:

        result.update({
            "car", "bus", "truck",
            "motorcycle", "bicycle"
        })

    if label in {"bag", "luggage"}:

        result.update({
            "handbag", "backpack",
            "suitcase", "purse"
        })

    return result


def _object_labels_match(requested, detected):

    return bool(
        _object_equivalents(requested)
        & _object_equivalents(detected)
    )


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

    detected = [item for item in detected if item]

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

        if any(
            _object_labels_match(requested, observed)
            for observed in detected
        ):
            matched.append(requested)
        else:
            missing.append(requested)

    score = len(matched) / max(1, len(required))

    return {
        "checked": True,
        "requested": required,
        "matched": matched,
        "missing": missing,
        "detected": detected,
        "score": round(score, 3),
        "classification": (
            "matched" if not missing
            else "partial_match" if matched
            else "no_detected_match"
        ),
        "warning": (
            "A missing detection does not prove "
            "that an object is absent."
        )
    }


# ============================================================
# ATTRIBUTE ANALYSIS INTEGRATION
# ============================================================

def _find_person_box(visual_objects):

    for item in visual_objects:

        if _extract_object_label(item) != "person":
            continue

        if not isinstance(item, dict):
            continue

        box = item.get("box")

        if (
            isinstance(box, (list, tuple))
            and len(box) == 4
        ):
            return box

    return None


def _attribute_evidence(
    image,
    visual_objects,
    requested_colors
):

    requested_colors = [
        _normalize_text(item)
        for item in (requested_colors or [])
        if _normalize_text(item)
    ]

    if not requested_colors:

        return {
            "available": False,
            "score": None,
            "requested": [],
            "matched": [],
            "warning": "No colour condition was requested."
        }

    bgr_image = _to_bgr_image(image)

    if bgr_image is None:

        return {
            "available": False,
            "score": None,
            "requested": requested_colors,
            "matched": [],
            "warning": "Image conversion failed."
        }

    person_box = _find_person_box(visual_objects)

    try:

        report = analyze_attributes(
            image=bgr_image,
            person_box=person_box
        )

    except Exception:

        LOGGER.exception(
            "Attribute analysis failed."
        )

        return {
            "available": False,
            "score": None,
            "requested": requested_colors,
            "matched": [],
            "warning": "Attribute analysis failed."
        }

    color_report = report.get(
        "color_estimate",
        {}
    )

    if not isinstance(color_report, dict):
        color_report = {}

    estimated_color = _normalize_text(
        color_report.get("color")
    )

    available = bool(
        color_report.get("available")
        and estimated_color
    )

    if not available:

        return {
            "available": False,
            "score": None,
            "requested": requested_colors,
            "matched": [],
            "estimate": color_report,
            "warning": (
                "No sufficiently clear dominant colour estimate."
            )
        }

    matched = [
        color for color in requested_colors
        if color == estimated_color
    ]

    # This score is weak colour evidence only. It does not
    # establish that the colour belongs to a particular garment.
    score = 1.0 if matched else 0.0

    return {
        "available": True,
        "score": score,
        "requested": requested_colors,
        "matched": matched,
        "estimated_color": estimated_color,
        "confidence": color_report.get("confidence"),
        "coverage": color_report.get("coverage"),
        "person_region_used": person_box is not None,
        "warning": (
            "Heuristic dominant-colour estimate. "
            "It does not verify clothing identity or "
            "prove that a person is wearing that colour."
        ),
        "limitations": report.get("limitations", [])
    }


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

    center_index = metadata["index"]
    center_timestamp = metadata["timestamp"]
    video = metadata["video"]

    if center_index is None:
        return [], [], []

    selected = []

    for index in video_groups.get(video, []):

        frame = frames[index]
        timestamp = _get_frame_timestamp(frame)

        if (
            center_timestamp is not None
            and timestamp is not None
        ):

            if abs(timestamp - center_timestamp) > TEMPORAL_WINDOW_SECONDS:
                continue

        elif abs(index - center_index) > MAX_TEMPORAL_FRAMES:
            continue

        image = _get_frame_image(frame)

        if _is_valid_image(image):

            selected.append((
                index,
                image,
                timestamp
            ))

    selected.sort(
        key=lambda item: (
            item[2] if item[2] is not None else item[0]
        )
    )

    if len(selected) > MAX_TEMPORAL_FRAMES:

        selected.sort(
            key=lambda item: abs(item[0] - center_index)
        )

        selected = selected[:MAX_TEMPORAL_FRAMES]

        selected.sort(
            key=lambda item: (
                item[2] if item[2] is not None else item[0]
            )
        )

    temporal_frames = [item[1] for item in selected]

    timestamps = [
        item[2] if item[2] is not None else float(item[0])
        for item in selected
    ]

    indices = [item[0] for item in selected]

    return temporal_frames, timestamps, indices


# ============================================================
# POSTURE ANALYSIS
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

        confidence = report.get(
            "confidence",
            report.get("score")
        )

        return {
            "checked": bool(
                report.get(
                    "checked",
                    report.get("success", True)
                )
            ),
            "verified": bool(report.get("verified", False)),
            "posture": report.get(
                "posture",
                report.get("classification", "uncertain")
            ),
            "confidence": (
                _safe_float(confidence, None)
                if confidence is not None
                else None
            ),
            "reason": report.get("reason")
        }

    except Exception:

        LOGGER.exception(
            "Posture analysis failed."
        )

        return {
            "checked": False,
            "verified": False,
            "posture": "uncertain",
            "confidence": None,
            "reason": "Pose analysis failed."
        }


def _is_definitely_not_standing(report):

    if not report.get("checked"):
        return False

    posture = _normalize_text(
        report.get("posture")
    )

    if not posture or "uncertain" in posture:
        return False

    if "standing" in posture:
        return False

    return any(
        word in posture
        for word in (
            "sitting",
            "lying",
            "squatting",
            "crouching",
            "kneeling",
            "bending"
        )
    )


# ============================================================
# TEMPORAL ACTIVITY ANALYSIS
# ============================================================

def _analyze_candidate_temporal_activity(
    candidate,
    frames,
    video_groups
):

    temporal_frames, timestamps, indices = (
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
            "original_indices": indices,
            "reason": "Insufficient temporal evidence."
        }

    verifier = get_pose_verifier()

    if verifier is None:

        return {
            "checked": False,
            "activities": [],
            "primary_activity": None,
            "timestamps": timestamps,
            "original_indices": indices,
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
        report["original_indices"] = indices

        report["limitations"] = list(
            report.get("limitations", [])
        )

        report["limitations"].append(
            "Activity labels are heuristic estimates, "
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
            "original_indices": indices,
            "reason": "Temporal analysis failed."
        }


# ============================================================
# ACTIVITY MATCH ESTIMATION
# ============================================================

ACTIVITY_ALIASES = {

    "walking": {
        "walk", "walking", "walks", "strolling"
    },

    "running": {
        "run", "running", "jog", "jogging"
    },

    "waving": {
        "wave", "waving", "waves", "waving_like"
    },

    "standing": {
        "stand", "standing", "stands", "standing_like"
    },

    "sitting": {
        "sit", "sitting", "seated", "sitting_like"
    },

    "lying": {
        "lie", "lying", "laying", "lying_like"
    },

    "squatting": {
        "squat", "squatting", "crouching"
    },

    "jumping": {
        "jump", "jumping"
    },

    "falling": {
        "fall", "falling"
    }
}


def _canonical_activity(value):

    label = _normalize_text(value)

    for canonical, aliases in ACTIVITY_ALIASES.items():

        if label == canonical or label in aliases:
            return canonical

    return label


def _activity_match_estimate(
    requested_activities,
    temporal_report
):

    requested = list(dict.fromkeys(
        _canonical_activity(item)
        for item in (requested_activities or [])
        if _canonical_activity(item)
    ))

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
            "warning": "Insufficient temporal evidence."
        }

    detected = set()

    for item in temporal_report.get("activities", []):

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
        temporal_report.get("primary_activity", "")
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

    return {
        "requested": requested,
        "matched": matched,
        "unmatched": unmatched,
        "score": round(
            len(matched) / max(1, len(requested)),
            3
        ),
        "classification": (
            "estimated_match" if not unmatched
            else "partial_estimate" if matched
            else "no_estimated_match"
        ),
        "warning": (
            "Heuristic temporal estimate, not definitive "
            "action recognition."
        )
    }


# ============================================================
# FUSION EVIDENCE BUILDERS
# ============================================================

def _make_evidence(
    available,
    score=None,
    **details
):

    return {
        "available": bool(available),
        "score": score,
        **details
    }


def _build_fusion_candidate(
    semantic_score,
    object_report,
    attribute_report,
    activity_report
):

    object_evidence = _make_evidence(
        object_report.get("checked", False),
        object_report.get("score"),
        matched=object_report.get("matched", []),
        missing=object_report.get("missing", []),
        warning=object_report.get("warning")
    )

    attribute_evidence = _make_evidence(
        attribute_report.get("available", False),
        attribute_report.get("score"),
        estimated_color=attribute_report.get("estimated_color"),
        confidence=attribute_report.get("confidence"),
        warning=attribute_report.get("warning")
    )

    activity_available = (
        activity_report.get("score") is not None
        and activity_report.get("classification") != "not_checked"
    )

    activity_evidence = _make_evidence(
        activity_available,
        activity_report.get("score"),
        matched=activity_report.get("matched", []),
        warning=activity_report.get("warning")
    )

    # No dedicated relationship verifier is currently
    # available. Do not manufacture a relationship score.
    relationship_evidence = _make_evidence(
        False,
        None,
        warning="Relationship verification is not implemented."
    )

    return {

        "similarity": semantic_score,

        "object_evidence": object_evidence,

        "attribute_evidence": attribute_evidence,

        "activity_evidence": activity_evidence,

        "relationship_evidence": relationship_evidence,

        # Deliberately empty: heuristic estimates are not
        # promoted to confirmed conditions.
        "required_conditions": [],

        "confirmed_conditions": []
    }


# ============================================================
# FUSION EXECUTION
# ============================================================

def _fuse_result(
    semantic_score,
    object_report,
    attribute_report,
    activity_report
):

    candidate = _build_fusion_candidate(
        semantic_score,
        object_report,
        attribute_report,
        activity_report
    )

    try:

        return fuse_candidate(candidate)

    except Exception:

        LOGGER.exception(
            "Evidence fusion failed."
        )

        return {
            **candidate,
            "fused_score": (
                (semantic_score + 1.0) / 2.0
            ),
            "evidence_components": {
                "semantic": (
                    semantic_score + 1.0
                ) / 2.0
            },
            "condition_coverage": None,
            "verification_status": "fusion_fallback",
            "score_type": "semantic_fallback_ranking"
        }


# ============================================================
# VERIFICATION STATUS
# ============================================================

def _build_verification_status(
    visual_report,
    object_report,
    attribute_report,
    posture_report,
    temporal_report
):

    checks = []

    if visual_report.get("success"):
        checks.append("visual_analysis")

    if object_report.get("checked"):
        checks.append("object_comparison")

    if attribute_report.get("available"):
        checks.append("attribute_estimation")

    if posture_report.get("checked"):
        checks.append("posture_estimation")

    if temporal_report.get("checked"):
        checks.append("temporal_estimation")

    if not checks:
        return "not_verified"

    return (
        "evidence_checked"
        if visual_report.get("success")
        else "partially_checked"
    )


# ============================================================
# CLASSIFICATION LIMITATIONS
# ============================================================

def _classification_limitations():

    return [

        "Semantic similarity is a ranking signal, not a probability.",

        "Semantic retrieval may miss relevant frames.",

        "Object detection depends on detector classes and image quality.",

        "Semantic candidate hints are not confirmed visual detections.",

        "Colour estimation is heuristic and does not identify garments.",

        "Colour estimates can be affected by lighting and background.",

        "Accessories are not verified by the current attribute module.",

        "Posture estimation is geometric and may be affected by occlusion.",

        "Activity labels are heuristic temporal estimates.",

        "Spatial proximity does not prove holding, carrying, or ownership.",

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

    # --------------------------------------------------------
    # QUERY PLANNING
    # --------------------------------------------------------

    request = prepare_search_request(query)

    if required_objects is None:

        requested_objects = request.get(
            "required_objects",
            []
        )

    else:

        requested_objects = required_objects

    if isinstance(requested_objects, str):
        requested_objects = [requested_objects]

    requested_objects = list(dict.fromkeys(
        _normalize_text(item)
        for item in requested_objects
        if _normalize_text(item)
    ))

    requested_activities = request.get(
        "activities",
        []
    )

    requested_colors = request.get(
        "requested_colors",
        []
    )

    if require_standing is None:

        require_standing = request.get(
            "require_standing"
        )

    # --------------------------------------------------------
    # SEARCH ALL SUPPLIED FRAMES
    # --------------------------------------------------------

    video_groups = _group_frame_indices_by_video(
        frames
    )

    candidates = _run_semantic_search(
        query=query,
        frames=frames,
        minimum_similarity=minimum_similarity
    )

    if not candidates:
        return []

    verification_limit = min(
        len(candidates),
        max(maximum_results * 10, 50),
        MAX_VERIFICATION_CANDIDATES
    )

    results = []

    # --------------------------------------------------------
    # VERIFY TOP CANDIDATES
    # --------------------------------------------------------

    for candidate in candidates[:verification_limit]:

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
        # VISUAL UNDERSTANDING
        # ----------------------------------------------------

        visual_report = _inspect_candidate_image(
            image
        )

        object_evidence_sources = _normalize_object_evidence(
            visual_report,
            candidate
        )

        visual_objects = object_evidence_sources["visual"]
        semantic_objects = object_evidence_sources["semantic"]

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
        # ATTRIBUTE ANALYSIS
        # ----------------------------------------------------

        attribute_report = _attribute_evidence(
            image,
            visual_objects,
            requested_colors
        )

        # A person-region colour estimate is more relevant
        # to appearance searches than a whole-scene estimate.
        # It still does not establish garment identity.
        if (
            requested_colors
            and not attribute_report.get("person_region_used")
        ):

            attribute_report["available"] = False
            attribute_report["score"] = None

            attribute_report["warning"] = (
                "No detected person region was available. "
                "Whole-scene colour is not used as clothing evidence."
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

        if (
            require_standing is True
            and _is_definitely_not_standing(posture_report)
        ):
            continue

        # ----------------------------------------------------
        # TEMPORAL ANALYSIS
        # ----------------------------------------------------

        temporal_report = (
            _analyze_candidate_temporal_activity(
                candidate,
                frames,
                video_groups
            )
        )

        activity_report = _activity_match_estimate(
            requested_activities,
            temporal_report
        )

        # ----------------------------------------------------
        # EVIDENCE FUSION
        # ----------------------------------------------------

        fusion = _fuse_result(
            semantic_score,
            object_report,
            attribute_report,
            activity_report
        )

        final_score = _safe_float(
            fusion.get("fused_score"),
            (semantic_score + 1.0) / 2.0
        )

        # ----------------------------------------------------
        # RESULT ASSEMBLY
        # ----------------------------------------------------

        result = dict(candidate)

        result.update({

            "index": frame_index,

            "frame_index": frame_index,

            "image": image,

            "video": metadata.get("video"),

            "timestamp": metadata.get("timestamp"),

            # Preserve the original cosine similarity.
            "similarity": semantic_score,

            # Evidence-weighted ranking score.
            "final_score": final_score,

            "fused_score": final_score,

            "score_type": fusion.get(
                "score_type",
                "evidence_weighted_ranking_not_probability"
            ),

            "query": query,

            "query_plan": request,

            "semantic_match": (
                semantic_score >= minimum_similarity
            ),

            # Detector-derived observations only.
            "verified_objects": visual_objects,

            # Keep semantic hints separate from observations.
            "object_evidence": {

                "available": object_report.get("checked", False),

                "score": object_report.get("score"),

                "visual_analysis": visual_objects,

                "semantic_candidate": semantic_objects,

                "requested": requested_objects,

                "matched": object_report.get("matched", []),

                "missing": object_report.get("missing", [])
            },

            "object_verified": object_verified,

            "object_verification": {

                "checked": object_report.get("checked"),

                "detected": visual_objects,

                "requested": requested_objects,

                "matched": object_report.get("matched", []),

                "missing": object_report.get("missing", []),

                "score": object_report.get("score"),

                "classification": object_report.get(
                    "classification"
                ),

                "warning": object_report.get("warning")
            },

            # Attribute estimation is deliberately not
            # presented as verified clothing recognition.
            "attribute_evidence": attribute_report,

            "attribute_verified": False,

            "attribute_analysis": attribute_report,

            "posture_verified": posture_verified,

            "posture": {

                "checked": posture_report.get("checked"),

                "verified": posture_verified,

                "posture": posture_report.get("posture"),

                "confidence": posture_report.get("confidence"),

                "reason": posture_report.get("reason")
            },

            "activity_verified": False,

            "activity_match_estimate": activity_report,

            "activity_evidence": {

                "available": (
                    activity_report.get("score") is not None
                ),

                "score": activity_report.get("score"),

                "matched": activity_report.get("matched", []),

                "warning": activity_report.get("warning")
            },

            "temporal_analysis": temporal_report,

            "relationship_verified": False,

            "relationship_evidence": {

                "available": False,

                "score": None,

                "warning": (
                    "No dedicated physical-interaction verifier "
                    "is connected."
                )
            },

            "evidence_components": fusion.get(
                "evidence_components",
                {}
            ),

            "condition_coverage": fusion.get(
                "condition_coverage"
            ),

            "verification_status": _build_verification_status(
                visual_report,
                object_report,
                attribute_report,
                posture_report,
                temporal_report
            ),

            "retrieval_engine": ENGINE_NAME,

            "retrieval_version": ENGINE_VERSION,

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
            _safe_float(item.get("final_score"), 0.0),
            _safe_float(item.get("similarity"), -1.0)
        ),
        reverse=True
    )

    return results[:maximum_results]


# ============================================================
# ENGINE DIAGNOSTICS
# ============================================================

def search_engine_status():

    try:
        pose_status = pose_engine_status()

    except Exception:

        pose_status = {
            "available": False,
            "error": "Pose diagnostics unavailable."
        }

    return {

        "success": True,

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "integrations": {

            "query_planner": "integrated",

            "visual_understanding": "integrated",

            "attribute_analysis": "integrated",

            "search_fusion": "integrated",

            "semantic_search": "integrated",

            "pose_verification": "integrated"
        },

        "pose_analysis": pose_status,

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

            "natural_language_query_planning",

            "multi_condition_query_parsing",

            "multi_video_semantic_retrieval",

            "visual_object_analysis",

            "object_synonym_matching",

            "heuristic_region_color_estimation",

            "evidence_weighted_candidate_ranking",

            "single_frame_posture_estimation",

            "video_specific_temporal_estimation",

            "source_frame_recovery",

            "video_metadata_preservation",

            "uncertainty_aware_evidence_reporting"
        ],

        "limitations": _classification_limitations()
    }


# ============================================================
# END OF HK AURA UNIFIED VISUAL SEARCH ENGINE V7.3
# ============================================================

