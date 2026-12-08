# ============================================================
# HK HYPERTECH — AURA AI
# UNIFIED VISUAL SEARCH ENGINE
# VERSION 7.4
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
ENGINE_VERSION = "7.4"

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

    return re.sub(
        r"\s+",
        " ",
        value
    ).strip()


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


# ============================================================
# IMAGE VALIDATION — V7.4 FIX
# ============================================================

def _is_valid_image(image):

    if image is None:
        return False

    if isinstance(image, np.ndarray):

        return (
            image.ndim in (2, 3)
            and image.size > 0
            and image.shape[0] > 0
            and image.shape[1] > 0
        )

    # PIL images use a (width, height) tuple for .size.
    try:

        width, height = image.size

        return (
            width > 0
            and height > 0
            and callable(getattr(image, "convert", None))
        )

    except Exception:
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

        if not isinstance(planner_report, dict):
            planner_report = {}

    except Exception:

        LOGGER.exception(
            "Query planner failed."
        )

    try:

        intelligence_report = (
            understand_search_request(query) or {}
        )

        if not isinstance(intelligence_report, dict):
            intelligence_report = {}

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
        {}
    )

    if not isinstance(conditions, dict):
        conditions = {}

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

        "conditions": list(conditions.keys()),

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

        LOGGER.exception(
            "Candidate image recovery failed."
        )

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

        groups[
            _get_video_name(frame)
        ].append(index)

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

        arr = np.asarray(
            image.convert("RGB")
        )

        return np.ascontiguousarray(
            arr[:, :, ::-1].astype(np.uint8)
        )

    except Exception:

        LOGGER.exception(
            "Image conversion failed."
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
        "limitations": [
            "Visual analysis unavailable."
        ]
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

    raw_visual = visual_report.get(
        "objects",
        []
    )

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

    if label in {
        "vehicle",
        "motor vehicle",
        "transport"
    }:

        result.update({
            "car",
            "bus",
            "truck",
            "motorcycle",
            "bicycle"
        })

    if label in {"bag", "luggage"}:

        result.update({
            "handbag",
            "backpack",
            "suitcase",
            "purse"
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

        if any(
            _object_labels_match(
                requested,
                observed
            )
            for observed in detected
        ):

            matched.append(requested)

        else:

            missing.append(requested)

    score = (
        len(matched)
        / max(1, len(required))
    )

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

    person_box = _find_person_box(
        visual_objects
    )

    try:

        report = analyze_attributes(
            image=bgr_image,
            person_box=person_box
        )

        if not isinstance(report, dict):
            report = {}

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

    score = (
        1.0 if matched else 0.0
    )

    return {

        "available": True,

        "score": score,

        "requested": requested_colors,

        "matched": matched,

        "estimated_color": estimated_color,

        "confidence": color_report.get("confidence"),

        "coverage": color_report.get("coverage"),

        "person_region_used": (
            person_box is not None
        ),

        "warning": (
            "Heuristic dominant-colour estimate. "
            "It does not verify clothing identity or "
            "prove that a person is wearing that colour."
        ),

        "limitations": report.get(
            "limitations",
            []
        )
    }


# ============================================================
# TEMPORAL FRAME SELECTION — V7.4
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

            if (
                abs(timestamp - center_timestamp)
                > TEMPORAL_WINDOW_SECONDS
            ):
                continue

        elif abs(index - center_index) > MAX_TEMPORAL_FRAMES:

            continue

        image = _get_frame_image(frame)

        if _is_valid_image(image):

            selected.append({
                "index": index,
                "image": image,
                "timestamp": timestamp
            })

    # Keep chronological ordering when timestamps exist.
    # Never compare seconds directly with frame indices.
    selected.sort(
        key=lambda item: (
            item["timestamp"] is None,
            (
                item["timestamp"]
                if item["timestamp"] is not None
                else item["index"]
            )
        )
    )

    if len(selected) > MAX_TEMPORAL_FRAMES:

        selected.sort(
            key=lambda item: (
                0
                if (
                    center_timestamp is not None
                    and item["timestamp"] is not None
                )
                else 1,
                abs(
                    item["timestamp"] - center_timestamp
                )
                if (
                    center_timestamp is not None
                    and item["timestamp"] is not None
                )
                else abs(
                    item["index"] - center_index
                )
            )
        )

        selected = selected[:MAX_TEMPORAL_FRAMES]

        selected.sort(
            key=lambda item: (
                item["timestamp"] is None,
                (
                    item["timestamp"]
                    if item["timestamp"] is not None
                    else item["index"]
                )
            )
        )

    temporal_frames = [
        item["image"]
        for item in selected
    ]

    timestamps = [
        item["timestamp"]
        for item in selected
    ]

    indices = [
        item["index"]
        for item in selected
    ]

    return (
        temporal_frames,
        timestamps,
        indices
    )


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
                    report.get("success", False)
                )
            ),

            "verified": bool(
                report.get("verified", False)
            ),

            "posture": report.get(
                "posture",
                report.get(
                    "classification",
                    "uncertain"
                )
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
                report.get("success", False)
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

    # search_fusion expects semantic evidence in the
    # {available, score} format.
    semantic_evidence = _make_evidence(
        True,
        max(
            0.0,
            min(
                1.0,
                (semantic_score + 1.0) / 2.0
            )
        ),
        source="CLIP cosine similarity mapped to ranking scale",
        original_similarity=semantic_score
    )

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

    relationship_evidence = _make_evidence(
        False,
        None,
        warning="Relationship verification is not implemented."
    )

    return {

        "semantic": semantic_evidence,

        "similarity": semantic_score,

        "object_evidence": object_evidence,

        "attribute_evidence": attribute_evidence,

        "activity_evidence": activity_evidence,

        "relationship_evidence": relationship_evidence,

        # Estimates are not promoted to confirmed conditions.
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

        report = fuse_candidate(candidate)

        if not isinstance(report, dict):
            raise TypeError(
                "Fusion engine returned an invalid report."
            )

        return report

    except Exception:

        LOGGER.exception(
            "Evidence fusion failed."
        )

        semantic_fallback = max(
            0.0,
            min(
                1.0,
                (semantic_score + 1.0) / 2.0
            )
        )

        return {

            **candidate,

            "fused_score": semantic_fallback,

            "evidence_components": {
                "semantic": semantic_fallback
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
# UNIFIED VISUAL SEARCH — INPUT VALIDATION
# ============================================================

def _validate_search_inputs(
    query,
    frames,
    maximum_results,
    minimum_similarity
):

    query = str(query or "").strip()

    if not query:
        return None

    if not isinstance(frames, (list, tuple)):
        return None

    if not frames:
        return None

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

    return (
        query,
        maximum_results,
        minimum_similarity
        )

# ============================================================
# UNIFIED VISUAL SEARCH ENGINE
# ============================================================

def unified_visual_search(
    query,
    frames,
    maximum_results=10,
    minimum_similarity=DEFAULT_MINIMUM_SIMILARITY,
    required_objects=None,
    require_standing=None
):

    validated = _validate_search_inputs(
        query,
        frames,
        maximum_results,
        minimum_similarity
    )

    if validated is None:
        return []

    (
        query,
        maximum_results,
        minimum_similarity
    ) = validated

    required_objects = required_objects or []

    # --------------------------------------------------------
    # UNDERSTAND QUERY
    # --------------------------------------------------------

    query_plan = prepare_search_request(query)

    if not isinstance(query_plan, dict):
        query_plan = {}

    requested_objects = list(dict.fromkeys(
        _normalize_object_name(item)
        for item in (
            required_objects
            or query_plan.get("objects", [])
        )
        if _normalize_object_name(item)
    ))

    requested_activities = (
        query_plan.get("activities", [])
        or []
    )

    requested_attributes = (
        query_plan.get("attributes", [])
        or []
    )

    # --------------------------------------------------------
    # SEMANTIC RETRIEVAL
    # --------------------------------------------------------

    try:

        retrieval_results = search_video_frames(
            query=query,
            frames=frames,
            top_k=len(frames),
            minimum_similarity=-1.0
        )

    except Exception:

        LOGGER.exception(
            "Semantic retrieval failed."
        )

        return []

    if not retrieval_results:
        return []

    # --------------------------------------------------------
    # NORMALIZE RETRIEVAL CANDIDATES
    # --------------------------------------------------------

    candidates = []

    for item in retrieval_results:

        if not isinstance(item, dict):
            continue

        index = _safe_int(
            item.get("index", item.get("frame_index", -1)),
            -1
        )

        if index < 0 or index >= len(frames):
            continue

        similarity = _safe_float(
            item.get(
                "similarity",
                item.get("score", 0.0)
            ),
            0.0
        )

        if similarity < minimum_similarity:
            continue

        candidate = dict(item)

        candidate["index"] = index
        candidate["frame_index"] = index
        candidate["similarity"] = similarity

        candidates.append(candidate)

    candidates.sort(
        key=lambda item: item["similarity"],
        reverse=True
    )

    if not candidates:
        return []

    # --------------------------------------------------------
    # GROUP VIDEO FRAMES
    # --------------------------------------------------------

    video_groups = _group_frames_by_video(frames)

    # Detailed verification is intentionally bounded.
    verification_limit = min(
        len(candidates),
        max(maximum_results * 10, 50),
        MAX_VERIFICATION_CANDIDATES
    )

    verified_results = []

    # --------------------------------------------------------
    # CANDIDATE ANALYSIS
    # --------------------------------------------------------

    for candidate in candidates[:verification_limit]:

        index = candidate["index"]

        frame_record = frames[index]

        image = get_frame_image(frame_record)

        if not _is_valid_image(image):
            continue

        semantic_score = candidate["similarity"]

        # ----------------------------------------------------
        # VISUAL UNDERSTANDING
        # ----------------------------------------------------

        try:

            visual_report = analyze_visual_content(
                image,
                query=query
            )

            if not isinstance(visual_report, dict):
                visual_report = {}

        except Exception:

            LOGGER.exception(
                "Visual understanding failed for frame %s",
                index
            )

            visual_report = {
                "success": False,
                "objects": [],
                "relationships": [],
                "limitations": []
            }

        # ----------------------------------------------------
        # OBJECT EVIDENCE
        # ----------------------------------------------------

        detections = visual_report.get(
            "objects",
            []
        )

        if not isinstance(detections, list):
            detections = []

        object_report = {

            "checked": False,

            "requested": requested_objects,

            "matched": [],

            "missing": requested_objects,

            "score": None,

            "verified": False,

            "warning": "Object evidence unavailable."
        }

        if requested_objects:

            try:

                object_report = evaluate_object_evidence(
                    requested_objects,
                    detections
                )

                if not isinstance(object_report, dict):
                    object_report = {}

                object_report["checked"] = bool(
                    visual_report.get("success")
                )

                object_report["warning"] = (
                    "Detector output is limited by model classes "
                    "and image quality."
                )

                if not object_report["checked"]:
                    object_report["score"] = None

            except Exception:

                LOGGER.exception(
                    "Object evidence failed for frame %s",
                    index
                )

        # ----------------------------------------------------
        # ATTRIBUTE ESTIMATION
        # ----------------------------------------------------

        attribute_report = {

            "available": False,

            "score": None,

            "estimated_color": None,

            "confidence": None,

            "warning": "Attribute estimation unavailable."
        }

        if requested_attributes:

            try:

                attribute_output = analyze_attributes(
                    image
                )

                if not isinstance(attribute_output, dict):
                    attribute_output = {}

                color_output = attribute_output.get(
                    "color_estimate",
                    {}
                )

                if not isinstance(color_output, dict):
                    color_output = {}

                estimated_color = color_output.get(
                    "color"
                )

                attribute_available = bool(
                    attribute_output.get("success")
                    and estimated_color
                )

                attribute_report = {

                    "available": attribute_available,

                    "score": (
                        _safe_float(
                            color_output.get("confidence"),
                            0.0
                        )
                        if attribute_available
                        else None
                    ),

                    "estimated_color": estimated_color,

                    "confidence": color_output.get(
                        "confidence"
                    ),

                    "warning": (
                        "Heuristic colour estimate; "
                        "not clothing classification."
                    )
                }

            except Exception:

                LOGGER.exception(
                    "Attribute estimation failed for frame %s",
                    index
                )

        # ----------------------------------------------------
        # POSTURE ANALYSIS
        # ----------------------------------------------------

        posture_report = {

            "checked": False,

            "posture": None,

            "standing": None,

            "warning": "Posture analysis unavailable."
        }

        try:

            pose_output = analyze_frame_pose(image)

            if isinstance(pose_output, dict):

                posture_report = {

                    "checked": bool(
                        pose_output.get("success")
                    ),

                    "posture": pose_output.get(
                        "posture",
                        pose_output.get("label")
                    ),

                    "standing": pose_output.get(
                        "standing"
                    ),

                    "warning": (
                        "Posture is a visual estimate, "
                        "not a definitive classification."
                    )
                }

        except Exception:

            LOGGER.exception(
                "Posture analysis failed for frame %s",
                index
            )

        # ----------------------------------------------------
        # TEMPORAL ACTIVITY ANALYSIS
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
        # FUSION
        # ----------------------------------------------------

        fusion_report = _fuse_result(
            semantic_score,
            object_report,
            attribute_report,
            activity_report
        )

        fusion_score = _safe_float(
            fusion_report.get(
                "fused_score",
                max(
                    0.0,
                    min(
                        1.0,
                        (semantic_score + 1.0) / 2.0
                    )
                )
            ),
            0.0
        )

        # ----------------------------------------------------
        # POSTURE FILTER
        # ----------------------------------------------------

        posture_verified = None

        if require_standing is not None:

            posture_verified = bool(
                posture_report.get("checked")
                and posture_report.get("standing") is True
            )

        # ----------------------------------------------------
        # RESULT ASSEMBLY
        # ----------------------------------------------------

        result = {

            "index": index,

            "frame_index": index,

            "image": image,

            "video": get_frame_video(frame_record),

            "timestamp": get_frame_timestamp(frame_record),

            "similarity": semantic_score,

            "final_score": fusion_score,

            "fusion_score": fusion_score,

            "query": query,

            "query_plan": query_plan,

            "semantic_match": True,

            "verified_objects": object_report.get(
                "matched",
                []
            ),

            "object_evidence": object_report,

            "object_verified": bool(
                object_report.get("verified", False)
                and object_report.get("checked", False)
            ),

            "object_verification": object_report,

            "posture_verified": posture_verified,

            "posture": posture_report,

            "activity_verified": False,

            "activity_match_estimate": activity_report,

            "temporal_analysis": temporal_report,

            "attribute_verified": False,

            "attribute_evidence": attribute_report,

            "relationship_verified": False,

            "relationship_evidence": {

                "available": False,

                "relationships": visual_report.get(
                    "relationships",
                    []
                ),

                "warning": (
                    "Spatial relationships do not prove "
                    "physical interaction or ownership."
                )
            },

            "evidence_components": fusion_report.get(
                "evidence_components",
                {}
            ),

            "condition_coverage": fusion_report.get(
                "condition_coverage"
            ),

            "verification_status": _build_verification_status(
                visual_report,
                object_report,
                attribute_report,
                posture_report,
                temporal_report
            ),

            "retrieval_engine": "CLIP",

            "retrieval_version": "5.0",

            "score_type": fusion_report.get(
                "score_type",
                "evidence_fusion_ranking"
            ),

            "classification_limitations": (
                _classification_limitations()
            )
        }

        result["visual_analysis"] = visual_report

        # A requested standing filter excludes frames
        # without a positive standing estimate.
        if (
            require_standing is True
            and posture_verified is not True
        ):
            continue

        verified_results.append(result)

    # --------------------------------------------------------
    # FINAL RANKING
    # --------------------------------------------------------

    verified_results.sort(
        key=lambda item: (
            item.get("final_score", 0.0),
            item.get("similarity", 0.0)
        ),
        reverse=True
    )

    return verified_results[:maximum_results]


# ============================================================
# SEARCH ENGINE DIAGNOSTICS
# ============================================================

def search_engine_status():

    status = {

        "engine": ENGINE_NAME,

        "version": ENGINE_VERSION,

        "available": False,

        "modules": {},

        "limitations": _classification_limitations()
    }

    module_checks = {

        "semantic_search": (
            "search_video_frames" in globals()
        ),

        "visual_understanding": (
            "analyze_visual_content" in globals()
        ),

        "object_evidence": (
            "evaluate_object_evidence" in globals()
        ),

        "attribute_analysis": (
            "analyze_attributes" in globals()
        ),

        "pose_analysis": (
            "analyze_frame_pose" in globals()
        ),

        "temporal_analysis": (
            "analyze_pose_sequence" in globals()
        ),

        "evidence_fusion": (
            "fuse_candidate" in globals()
        )
    }

    status["modules"] = module_checks

    status["available"] = bool(
        module_checks["semantic_search"]
    )

    status["fully_connected"] = all(
        module_checks.values()
    )

    return status


# ============================================================
# MODULE SELF-DIAGNOSTIC
# ============================================================

def validate_search_engine():

    status = search_engine_status()

    errors = []

    if not status["modules"]["semantic_search"]:
        errors.append("Semantic retrieval is unavailable.")

    if not status["modules"]["visual_understanding"]:
        errors.append("Visual understanding is unavailable.")

    if not status["modules"]["evidence_fusion"]:
        errors.append("Evidence fusion is unavailable.")

    return {

        "success": not errors,

        "engine_status": status,

        "errors": errors,

        "message": (
            "Search engine checks passed."
            if not errors
            else "Some search engine modules are unavailable."
        )
    }


# ============================================================
# PUBLIC API ALIASES
# ============================================================

search = unified_visual_search

run_visual_search = unified_visual_search

get_search_engine_status = search_engine_status

