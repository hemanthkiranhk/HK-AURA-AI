
# ============================================================
# HK HYPERTECH — AURA AI
# UNIFIED VISUAL SEARCH ENGINE
# VERSION 7.1
# ============================================================

from __future__ import annotations

import logging
import re
import threading

from collections import defaultdict
from typing import Any, Dict, List, Optional

import numpy as np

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

from pose_verification import (
    PoseVerifier,
    analyze_pose_sequence,
    pose_engine_status
)


# ============================================================
# CONFIGURATION
# ============================================================

ENGINE_NAME = "AURA Unified Visual Search"
ENGINE_VERSION = "7.1"

DEFAULT_MAXIMUM_RESULTS = 10
DEFAULT_MINIMUM_SIMILARITY = 0.20

TEMPORAL_WINDOW_SECONDS = 2.0
MAX_TEMPORAL_FRAMES = 24
MIN_TEMPORAL_FRAMES = 3

LOGGER = logging.getLogger("AURA.SearchEngine")


# ============================================================
# SHARED POSE VERIFIER
# ============================================================

_pose_verifier = None
_pose_verifier_lock = threading.RLock()


def get_pose_verifier():

    global _pose_verifier

    with _pose_verifier_lock:

        if _pose_verifier is None:
            _pose_verifier = PoseVerifier()

        return _pose_verifier


def close_search_engine():

    global _pose_verifier

    with _pose_verifier_lock:

        if _pose_verifier is not None:

            try:
                _pose_verifier.close()

            except Exception:
                LOGGER.exception(
                    "Pose verifier cleanup failed."
                )

            finally:
                _pose_verifier = None


# ============================================================
# SAFE HELPERS
# ============================================================

def _safe_float(value, default=None):

    try:
        number = float(value)

        if not np.isfinite(number):
            return default

        return number

    except (TypeError, ValueError, OverflowError):
        return default


def _safe_int(value, default=None):

    try:
        return int(value)

    except (TypeError, ValueError, OverflowError):
        return default


def _normalize_text(value):

    if value is None:
        return ""

    return re.sub(
        r"\s+",
        " ",
        str(value).strip().lower()
    )


def _get_frame_image(frame):

    if isinstance(frame, dict):

        return frame.get(
            "image",
            frame.get("frame")
        )

    return frame


def _get_frame_timestamp(frame, index):

    if isinstance(frame, dict):

        timestamp = _safe_float(
            frame.get("timestamp")
        )

        if timestamp is not None:
            return timestamp

    return float(index)


def _get_video_name(frame):

    if isinstance(frame, dict):

        return str(
            frame.get(
                "video",
                frame.get(
                    "video_name",
                    "unknown_video"
                )
            )
        )

    return "unknown_video"


def _is_valid_image(image):

    if image is None:
        return False

    if isinstance(image, np.ndarray):

        return (
            image.size > 0
            and image.ndim in (2, 3)
        )

    try:
        return image.size > 0

    except Exception:
        return False


# ============================================================
# ACTIVITY ALIASES
# ============================================================

ACTIVITY_ALIASES = {

    "walking": [
        "walking",
        "walk",
        "person walking",
        "walking_like"
    ],

    "running": [
        "running",
        "run",
        "person running",
        "running_like"
    ],

    "waving": [
        "waving",
        "wave",
        "hand waving",
        "arm waving",
        "left_arm_waving_like",
        "right_arm_waving_like"
    ],

    "standing": [
        "standing",
        "person standing",
        "standing_like"
    ],

    "sitting": [
        "sitting",
        "seated",
        "sitting_like"
    ],

    "lying": [
        "lying",
        "lying down",
        "lying_like"
    ],

    "squatting": [
        "squatting",
        "squatting_like"
    ],

    "jumping": [
        "jumping",
        "jumping_like"
    ],

    "falling": [
        "falling",
        "falling_like"
    ]
}


def _extract_activity_phrases(query):

    normalized = _normalize_text(query)

    matches = []

    for activity, phrases in ACTIVITY_ALIASES.items():

        for phrase in phrases:

            pattern = (
                r"(?<!\w)"
                + re.escape(phrase)
                + r"(?!\w)"
            )

            if re.search(pattern, normalized):

                matches.append(activity)
                break

    return list(dict.fromkeys(matches))


# ============================================================
# END OF PART 1
# ============================================================


# ============================================================
# QUERY UNDERSTANDING
# ============================================================

def prepare_search_request(query):

    normalized = _normalize_text(query)

    request = {
        "original_query": str(query or ""),
        "normalized_query": normalized,
        "activities": _extract_activity_phrases(normalized),
        "required_objects": [],
        "require_standing": None,
        "parsed": {}
    }

    if not normalized:
        return request

    try:

        parsed = understand_search_request(normalized)

        if isinstance(parsed, dict):

            request["parsed"] = parsed

            activities = parsed.get(
                "requested_activities",
                parsed.get("activities", [])
            )

            if isinstance(activities, str):
                activities = [activities]

            if isinstance(activities, (list, tuple)):

                request["activities"].extend(
                    _normalize_text(item)
                    for item in activities
                    if _normalize_text(item)
                )

            objects = parsed.get(
                "requested_objects",
                parsed.get(
                    "required_objects",
                    parsed.get("objects", [])
                )
            )

            if isinstance(objects, str):
                objects = [objects]

            if isinstance(objects, (list, tuple)):

                request["required_objects"] = [
                    _normalize_text(item)
                    for item in objects
                    if _normalize_text(item)
                ]

            request["require_standing"] = parsed.get(
                "require_standing"
            )

    except Exception:

        LOGGER.exception(
            "Query understanding failed."
        )

    request["activities"] = list(
        dict.fromkeys(request["activities"])
    )

    return request


# ============================================================
# SEMANTIC RETRIEVAL
# ============================================================

def _run_semantic_search(
    query,
    frames,
    maximum_results,
    minimum_similarity
):

    try:

        results = search_video_frames(
            query=query,
            frames=frames,
            top_k=maximum_results,
            minimum_similarity=minimum_similarity
        )

        if not isinstance(results, (list, tuple)):
            return []

        normalized = []

        for candidate in results:

            if not isinstance(candidate, dict):
                continue

            item = dict(candidate)

            item["similarity"] = _safe_float(
                item.get("similarity"),
                0.0
            )

            normalized.append(item)

        normalized.sort(
            key=lambda item: item["similarity"],
            reverse=True
        )

        return normalized[:maximum_results]

    except Exception:

        LOGGER.exception(
            "Semantic retrieval failed."
        )

        return []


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

        index = _safe_int(candidate.get(key))

        if (
            index is not None
            and 0 <= index < frame_count
        ):
            return index

    return None


def _recover_candidate_image(candidate, frames):

    image = candidate.get("image")

    if _is_valid_image(image):
        return image

    index = _resolve_frame_index(
        candidate,
        len(frames)
    )

    if index is None:
        return None

    source = frames[index]

    image = _get_frame_image(source)

    if _is_valid_image(image):
        return image

    try:

        recovered = get_frame_image(source)

        if _is_valid_image(recovered):
            return recovered

    except Exception:

        LOGGER.debug(
            "Frame recovery failed.",
            exc_info=True
        )

    return None


# ============================================================
# CANDIDATE METADATA
# ============================================================

def _get_candidate_metadata(candidate, frames):

    index = _resolve_frame_index(
        candidate,
        len(frames)
    )

    if index is None:

        return {
            "frame_index": None,
            "video": candidate.get("video"),
            "timestamp": candidate.get("timestamp")
        }

    frame = frames[index]

    return {
        "frame_index": index,
        "video": _get_video_name(frame),
        "timestamp": _get_frame_timestamp(
            frame,
            index
        )
    }


# ============================================================
# VIDEO-SPECIFIC FRAME GROUPS
# ============================================================

def _group_frame_indices_by_video(frames):

    groups = defaultdict(list)

    for index, frame in enumerate(frames):

        groups[_get_video_name(frame)].append(index)

    return dict(groups)


# ============================================================
# TEMPORAL WINDOW
# ============================================================

def _select_temporal_window(
    center_index,
    frames,
    video_indices
):

    if center_index not in video_indices:
        return [], []

    center_timestamp = _get_frame_timestamp(
        frames[center_index],
        center_index
    )

    selected = []

    for index in video_indices:

        frame = frames[index]

        timestamp = _get_frame_timestamp(
            frame,
            index
        )

        if abs(
            timestamp - center_timestamp
        ) > TEMPORAL_WINDOW_SECONDS:
            continue

        image = _get_frame_image(frame)

        if _is_valid_image(image):

            selected.append({
                "image": image,
                "timestamp": timestamp,
                "frame_index": index,
                "video": _get_video_name(frame)
            })

    selected.sort(
        key=lambda item: item["timestamp"]
    )

    if len(selected) > MAX_TEMPORAL_FRAMES:

        selected.sort(
            key=lambda item: abs(
                item["timestamp"] - center_timestamp
            )
        )

        selected = selected[:MAX_TEMPORAL_FRAMES]

        selected.sort(
            key=lambda item: item["timestamp"]
        )

    return (
        selected,
        [item["frame_index"] for item in selected]
    )


# ============================================================
# END OF PART 2
# ============================================================


# ============================================================
# VISUAL CONTENT ANALYSIS
# ============================================================

def _inspect_candidate_image(image):

    if not _is_valid_image(image):

        return {
            "success": False,
            "checked": False,
            "objects": [],
            "reason": "Image unavailable."
        }

    try:

        report = analyze_visual_content(image)

        if not isinstance(report, dict):
            return {
                "success": False,
                "checked": False,
                "objects": [],
                "reason": "Unexpected analysis response."
            }

        return report

    except Exception:

        LOGGER.exception(
            "Visual analysis failed."
        )

        return {
            "success": False,
            "checked": False,
            "objects": [],
            "reason": "Visual analysis failed."
        }


# ============================================================
# OBJECT LABEL EXTRACTION
# ============================================================

def _extract_object_label(item):

    if isinstance(item, str):
        return _normalize_text(item)

    if not isinstance(item, dict):
        return ""

    for key in (
        "object",
        "label",
        "name",
        "class"
    ):

        label = _normalize_text(
            item.get(key)
        )

        if label:
            return label

    return ""


# ============================================================
# SEPARATE OBJECT EVIDENCE SOURCES
# ============================================================

def _normalize_object_evidence(
    visual_report,
    candidate
):

    visual_objects = []
    semantic_objects = []

    raw_objects = []

    if isinstance(visual_report, dict):

        raw_objects = visual_report.get(
            "objects",
            visual_report.get(
                "detected_objects",
                visual_report.get("detections", [])
            )
        )

    if isinstance(raw_objects, list):

        for item in raw_objects:

            label = _extract_object_label(item)

            if not label:
                continue

            entry = (
                dict(item)
                if isinstance(item, dict)
                else {}
            )

            entry["name"] = label
            entry["source"] = "visual_analysis"

            visual_objects.append(entry)

    raw_semantic = candidate.get(
        "verified_objects",
        []
    )

    if isinstance(raw_semantic, list):

        for item in raw_semantic:

            label = _extract_object_label(item)

            if label:

                semantic_objects.append({
                    "name": label,
                    "source": "semantic_candidate"
                })

    return {
        "visual": visual_objects,
        "semantic": semantic_objects
    }


# ============================================================
# OBJECT EVIDENCE COMPARISON
# ============================================================

def _object_match_report(
    required_objects,
    detected_objects
):

    if not required_objects:

        return {
            "checked": False,
            "requested": [],
            "matched": [],
            "missing": []
        }

    labels = {
        _extract_object_label(item)
        for item in detected_objects
    }

    matched = []
    missing = []

    for required in required_objects:

        requested = _normalize_text(required)

        if requested in labels:
            matched.append(required)
        else:
            missing.append(required)

    return {
        "checked": True,
        "requested": list(required_objects),
        "matched": matched,
        "missing": missing,
        "classification": "object_evidence_comparison"
    }


# ============================================================
# POSTURE ANALYSIS
# ============================================================

def _verify_candidate_posture(image):

    if not _is_valid_image(image):

        return {
            "checked": False,
            "verified": False,
            "posture": "uncertain",
            "reason": "Image unavailable."
        }

    try:

        result = get_pose_verifier().analyze_pose(
            image
        )

        if not isinstance(result, dict):
            result = {}

        posture = result.get(
            "posture",
            "uncertain"
        )

        return {
            "checked": bool(result.get("success")),
            "verified": bool(
                result.get("success")
                and posture == "standing_like"
            ),
            "posture": posture,
            "confidence": result.get("confidence"),
            "reason": result.get("reason")
        }

    except Exception:

        LOGGER.exception(
            "Posture analysis failed."
        )

        return {
            "checked": False,
            "verified": False,
            "posture": "uncertain",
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

    report = {
        "success": False,
        "checked": False,
        "classification": "not_analyzed",
        "primary_activity": "undetermined",
        "activities": [],
        "evidence": [],
        "limitations": []
    }

    if not requested_activities:
        return report

    center_index = _resolve_frame_index(
        candidate,
        len(frames)
    )

    if center_index is None:

        report["limitations"].append(
            "Original frame index unavailable."
        )

        return report

    video_name = _get_video_name(
        frames[center_index]
    )

    window, original_indices = (
        _select_temporal_window(
            center_index,
            frames,
            video_groups.get(video_name, [])
        )
    )

    if len(window) < MIN_TEMPORAL_FRAMES:

        report["limitations"].append(
            "Insufficient valid frames."
        )

        return report

    try:

        temporal = analyze_pose_sequence(
            frames=window,
            timestamps=[
                item["timestamp"]
                for item in window
            ],
            verifier=get_pose_verifier()
        )

        if not isinstance(temporal, dict):
            return report

        report["success"] = bool(
            temporal.get("success")
        )

        report["checked"] = bool(
            temporal.get("checked")
        )

        report["classification"] = (
            "heuristic_temporal_estimate"
        )

        report["primary_activity"] = temporal.get(
            "primary_activity",
            "undetermined"
        )

        report["activities"] = temporal.get(
            "activities",
            []
        )

        report["temporal_analysis"] = temporal

        report["limitations"] = temporal.get(
            "limitations",
            []
        )

        report["evidence"] = [
            {
                "frame_index": index,
                "timestamp": item["timestamp"],
                "video": video_name
            }
            for index, item in zip(
                original_indices,
                window
            )
        ]

    except Exception:

        LOGGER.exception(
            "Temporal analysis failed."
        )

        report["limitations"].append(
            "Temporal analysis encountered an error."
        )

    return report


# ============================================================
# ACTIVITY LABEL NORMALIZATION
# ============================================================

def _canonical_activity(value):

    label = _normalize_text(value)

    for canonical, aliases in ACTIVITY_ALIASES.items():

        if label == canonical:
            return canonical

        if label in {
            _normalize_text(alias)
            for alias in aliases
        }:
            return canonical

    # Support directional waving labels.
    if "waving_like" in label:
        return "waving"

    return label


# ============================================================
# ACTIVITY MATCH ESTIMATION
# ============================================================

def _activity_match_estimate(
    requested_activities,
    temporal_report
):

    if not requested_activities:

        return {
            "requested": [],
            "matched": [],
            "unmatched": [],
            "score": None,
            "classification": "not_requested"
        }

    if not temporal_report.get("checked"):

        return {
            "requested": list(requested_activities),
            "matched": [],
            "unmatched": [],
            "score": None,
            "classification": "not_checked",
            "warning": "Insufficient or unavailable temporal evidence."
        }

    detected_names = set()

    for item in temporal_report.get(
        "activities",
        []
    ):

        if isinstance(item, dict):

            name = _canonical_activity(
                item.get("name")
            )

            if name:
                detected_names.add(name)

        elif isinstance(item, str):

            name = _canonical_activity(item)

            if name:
                detected_names.add(name)

    primary = _canonical_activity(
        temporal_report.get("primary_activity", "")
    )

    if primary:
        detected_names.add(primary)

    matched = []
    unmatched = []

    for requested in requested_activities:

        canonical = _canonical_activity(requested)

        if canonical in detected_names:
            matched.append(requested)
        else:
            unmatched.append(requested)

    score = (
        len(matched)
        / max(1, len(requested_activities))
    )

    return {
        "requested": list(requested_activities),
        "matched": matched,
        "unmatched": unmatched,
        "score": round(score, 3),
        "classification": "heuristic_estimate",
        "warning": (
            "Not definitive action recognition."
        )
    }


# ============================================================
# END OF PART 3
# ============================================================



# ============================================================
# RESULT SCORING
# ============================================================

def _calculate_result_score(
    semantic_score,
    object_report,
    activity_report
):

    score = max(
        0.0,
        min(1.0, semantic_score)
    )

    if object_report.get("checked"):

        requested = object_report.get("requested", [])
        matched = object_report.get("matched", [])

        object_score = (
            len(matched) / max(1, len(requested))
        )

        score = (
            0.80 * score
            + 0.20 * object_score
        )

    activity_score = activity_report.get("score")

    # Only use activity evidence when temporal analysis ran.
    if activity_score is not None:

        score = (
            0.90 * score
            + 0.10 * activity_score
        )

    return round(
        max(0.0, min(1.0, score)),
        4
    )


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

    requested_activities = request.get(
        "activities",
        []
    )

    if require_standing is None:

        require_standing = request.get(
            "require_standing"
        )

    video_groups = _group_frame_indices_by_video(
        frames
    )

    candidates = _run_semantic_search(
        query=query,
        frames=frames,
        maximum_results=maximum_results * 3,
        minimum_similarity=minimum_similarity
    )

    results = []

    for candidate in candidates:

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
            0.0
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

        # Only reject when a standing requirement was explicitly
        # requested. Uncertain pose analysis is not proof of absence.
        if (
            require_standing is True
            and posture_report.get("checked")
            and not posture_verified
        ):
            continue

        # ----------------------------------------------------
        # TEMPORAL ACTIVITY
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
        # RANKING
        # ----------------------------------------------------

        final_score = _calculate_result_score(
            semantic_score,
            object_report,
            activity_report
        )

        # ----------------------------------------------------
        # COMPATIBLE RESULT
        # ----------------------------------------------------

        result = dict(candidate)

        result.update({

            "index": frame_index,
            "frame_index": frame_index,

            "image": image,

            "video": metadata.get("video"),
            "timestamp": metadata.get("timestamp"),

            "similarity": semantic_score,
            "final_score": final_score,

            "query": query,

            "semantic_match": (
                semantic_score >= minimum_similarity
            ),

            "verified_objects": visual_objects,

            "object_evidence": {
                "visual_analysis": visual_objects,
                "semantic_candidate": semantic_objects
            },

            "object_verified": object_verified,

            "object_verification": {
                "checked": object_report.get("checked"),
                "detected": visual_objects,
                "requested": requested_objects,
                "matched": object_report.get("matched", []),
                "missing": object_report.get("missing", [])
            },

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

            "temporal_analysis": temporal_report,

            "attribute_verified": False,
            "relationship_verified": False,

            "verification_status": (
                "evidence_checked"
                if visual_report.get("success")
                else "partially_checked"
            ),

            "retrieval_engine": ENGINE_NAME,
            "retrieval_version": ENGINE_VERSION,

            "score_type": "combined_ranking_score",

            "classification_limitations": [
                "Semantic similarity is not a probability.",
                "Object detection depends on detector quality.",
                "Posture is a geometric estimate.",
                "Activity is a heuristic temporal estimate.",
                "No real-person identity recognition is performed."
            ]
        })

        results.append(result)

    results.sort(
        key=lambda item: (
            item.get("final_score", 0.0),
            item.get("similarity", 0.0)
        ),
        reverse=True
    )

    return results[:maximum_results]


# ============================================================
# SEARCH ENGINE DIAGNOSTICS
# ============================================================

def search_engine_status():

    return {
        "success": True,
        "engine": ENGINE_NAME,
        "version": ENGINE_VERSION,

        "semantic_search": "integrated",
        "visual_analysis": "integrated",

        "pose_analysis": pose_engine_status(),

        "temporal_analysis": "heuristic_estimation",

        "object_evidence": "separate_source_reporting",

        "identity_recognition": False,

        "supported_features": [
            "natural_language_visual_search",
            "semantic_frame_retrieval",
            "multi_video_search",
            "source_frame_recovery",
            "video_metadata_preservation",
            "object_evidence_comparison",
            "single_frame_posture_estimation",
            "video_specific_temporal_analysis",
            "candidate_ranking",
            "evidence_reporting"
        ],

        "limitations": [
            "No dedicated trained action-recognition model.",
            "Temporal analysis depends on sampled frames.",
            "Semantic retrieval may miss relevant frames.",
            "Object evidence depends on detector output.",
            "Posture estimates can be affected by occlusion.",
            "No cross-camera identity tracking."
        ]
    }


# ============================================================
# END OF AURA SEARCH ENGINE V7.1
# ============================================================
