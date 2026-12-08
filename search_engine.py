# ============================================================
# HK HYPERTECH — AURA AI
# UNIFIED VISUAL SEARCH ENGINE
# VERSION 6.0
# TEMPORAL ACTIVITY INTELLIGENCE
# ONE VISION. ONE INTELLIGENCE.
# ============================================================

from __future__ import annotations

import logging
import re
from collections import defaultdict
from typing import Any, Dict, List, Optional, Sequence, Tuple

import numpy as np

from PIL import Image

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


ENGINE_NAME = "AURA UNIFIED TEMPORAL VISUAL SEARCH"
ENGINE_VERSION = "6.0"

LOGGER = logging.getLogger("AURA.UnifiedVisualSearch")

_pose_verifier = None

# Maximum number of frames analyzed around one candidate.
TEMPORAL_WINDOW_SIZE = 17

# Keep temporal windows bounded to avoid excessive inference.
MAX_TEMPORAL_FRAMES = 25

# Minimum frames required by the temporal pose engine.
MIN_TEMPORAL_FRAMES = 3


# ============================================================
# SHARED UTILITIES
# ============================================================

def get_pose_verifier():

    global _pose_verifier

    if _pose_verifier is None:
        _pose_verifier = PoseVerifier()

    return _pose_verifier


def normalize_image(image):

    if image is None:
        return None

    if isinstance(image, Image.Image):
        return image.convert("RGB")

    if isinstance(image, np.ndarray):

        if image.size == 0:
            return None

        return image

    return None


def get_frame_at(frames, index):

    try:

        index = int(index)

        if 0 <= index < len(frames):
            return get_frame_image(frames[index])

    except (TypeError, ValueError, IndexError):
        pass

    return None


def get_frame_metadata(frame, index=None):

    metadata = {}

    if isinstance(frame, dict):

        metadata["video"] = frame.get(
            "video",
            frame.get("video_name", "default_video")
        )

        metadata["timestamp"] = frame.get("timestamp")

        metadata["frame_index"] = frame.get(
            "frame_index",
            frame.get("index", index)
        )

    else:

        metadata["video"] = "default_video"
        metadata["timestamp"] = None
        metadata["frame_index"] = index

    try:
        metadata["frame_index"] = int(
            metadata["frame_index"]
        )
    except (TypeError, ValueError):
        metadata["frame_index"] = index

    try:

        timestamp = metadata["timestamp"]

        if timestamp is not None:
            timestamp = float(timestamp)

            if np.isfinite(timestamp):
                metadata["timestamp"] = timestamp
            else:
                metadata["timestamp"] = None

    except (TypeError, ValueError):
        metadata["timestamp"] = None

    return metadata


def normalize_labels(detections):

    labels = set()

    if not isinstance(detections, list):
        return labels

    for item in detections:

        if not isinstance(item, dict):
            continue

        label = item.get(
            "object",
            item.get("label", "")
        )

        if label:

            labels.add(
                str(label).lower().strip()
            )

    return labels


def safe_similarity(candidate):

    try:

        value = float(
            candidate.get("similarity", 0)
        )

        if np.isfinite(value):
            return value

    except (TypeError, ValueError, AttributeError):
        pass

    return 0.0


def normalize_activity_name(value):

    value = str(value or "").lower().strip()

    value = re.sub(r"[^a-z0-9_\s-]", "", value)

    return re.sub(r"[\s-]+", "_", value)


# ============================================================
# QUERY UNDERSTANDING
# ============================================================

def prepare_search_request(query):

    try:

        request = understand_search_request(query)

        if not isinstance(request, dict):
            request = {}

    except Exception:

        LOGGER.exception("Query understanding failed.")
        request = {}

    objects = request.get(
        "requested_objects", []
    )

    activities = request.get(
        "requested_activities", []
    )

    attributes = request.get(
        "requested_attributes", []
    )

    relationships = request.get(
        "requested_relations", []
    )

    if not isinstance(objects, list):
        objects = []

    if not isinstance(activities, list):
        activities = []

    if not isinstance(attributes, list):
        attributes = []

    if not isinstance(relationships, list):
        relationships = []

    standing_requested = any(
        normalize_activity_name(item) in (
            "standing",
            "stand",
            "standing_up"
        )
        for item in activities
    )

    return {

        "objects": list(dict.fromkeys(objects)),

        "activities": list(dict.fromkeys(activities)),

        "attributes": list(dict.fromkeys(attributes)),

        "relationships": list(dict.fromkeys(relationships)),

        "standing": standing_requested,

        "query_type": request.get(
            "query_type",
            "general_visual_search"
        ),

        "raw_request": request

    }


# ============================================================
# OBJECT ALIASES
# ============================================================

OBJECT_ALIASES = {

    "people": {"person"},
    "human": {"person"},
    "man": {"person"},
    "woman": {"person"},
    "girl": {"person"},
    "boy": {"person"},
    "pedestrian": {"person"},

    "bag": {
        "handbag",
        "backpack",
        "suitcase"
    },

    "vehicle": {
        "car",
        "bus",
        "truck",
        "motorcycle",
        "bicycle"
    },

    "phone": {"cell phone"},
    "mobile": {"cell phone"},
    "computer": {"laptop"}

}


# ============================================================
# ACTIVITY ALIASES
# ============================================================

ACTIVITY_ALIASES = {

    "walk": {
        "walking",
        "walking_like_movement"
    },

    "walking": {
        "walking",
        "walking_like_movement"
    },

    "run": {
        "running",
        "running_like_movement"
    },

    "running": {
        "running",
        "running_like_movement"
    },

    "jogging": {
        "running_like_movement",
        "walking_like_movement"
    },

    "sit": {
        "sitting",
        "sitting_like"
    },

    "sitting": {
        "sitting",
        "sitting_like"
    },

    "stand": {
        "standing",
        "standing_like"
    },

    "standing": {
        "standing",
        "standing_like"
    },

    "lying": {
        "lying",
        "lying_like"
    },

    "bending": {
        "bending",
        "bending_like"
    },

    "squatting": {
        "squatting",
        "squatting_like"
    },

    "kneeling": {
        "kneeling",
        "kneeling_like"
    },

    "waving": {
        "waving",
        "repeated_or_dynamic_arm_movement"
    },

    "raising_hand": {
        "hand_raised",
        "repeated_or_dynamic_arm_movement"
    }

}


# ============================================================
# OBJECT VERIFICATION
# ============================================================

def verify_objects_from_detections(
    detections,
    requested_objects
):

    detected = normalize_labels(detections)

    missing = []

    for requested in requested_objects:

        requested = str(
            requested
        ).lower().strip()

        accepted = OBJECT_ALIASES.get(
            requested,
            {requested}
        )

        accepted = set(accepted)
        accepted.add(requested)

        if not detected.intersection(accepted):
            missing.append(requested)

    return {

        "verified": not missing,

        "detected": sorted(detected),

        "missing": missing,

        "reason": (
            "Requested object classes detected"
            if not missing
            else "Some requested object classes were not detected"
        )

    }


# ============================================================
# SINGLE-FRAME POSTURE VERIFICATION
# ============================================================

def verify_posture(
    image,
    standing_requested
):

    if not standing_requested:

        return {

            "verified": False,

            "checked": False,

            "reason": "Standing posture not requested"

        }

    try:

        image = normalize_image(image)

        if image is None:
            raise ValueError("Invalid image")

        if isinstance(image, Image.Image):

            image = np.array(
                image.convert("RGB")
            )[:, :, ::-1].copy()

        verifier = get_pose_verifier()

        result = verifier.verify_standing(image)

        if not isinstance(result, dict):
            raise TypeError(
                "Invalid pose verification response"
            )

        return {

            "verified": bool(
                result.get("verified", False)
            ),

            "checked": True,

            "reason": result.get(
                "reason",
                "Standing posture heuristic completed"
            ),

            "verification_type": "single_frame_pose_heuristic"

        }

    except Exception as error:

        LOGGER.exception("Posture verification failed.")

        return {

            "verified": False,

            "checked": True,

            "reason": (
                "Posture verification unavailable: "
                + str(error)
            ),

            "verification_type": "unavailable"

        }


# ============================================================
# END OF PART 1
# Continue with PART 2 in the same file.
# ============================================================
# ============================================================
# UNIFIED IMAGE INSPECTION
# ============================================================

def inspect_candidate_image(
    image,
    query=None
):

    try:

        analysis = analyze_visual_content(
            image,
            query=query
        )

        if not isinstance(analysis, dict):
            raise TypeError(
                "Invalid visual analysis response"
            )

        if not analysis.get("success", False):

            return {
                "success": False,
                "objects": [],
                "relationships": [],
                "summary": {},
                "error": analysis.get(
                    "error",
                    "Visual analysis failed"
                )
            }

        detections = analysis.get("objects", [])
        relationships = analysis.get("relationships", [])

        return {

            "success": True,

            "objects": (
                detections
                if isinstance(detections, list)
                else []
            ),

            "relationships": (
                relationships
                if isinstance(relationships, list)
                else []
            ),

            "summary": analysis.get(
                "summary", {}
            ),

            "diagnostics": analysis.get(
                "diagnostics", {}
            )

        }

    except Exception as error:

        LOGGER.exception("Visual inspection failed.")

        return {
            "success": False,
            "objects": [],
            "relationships": [],
            "summary": {},
            "error": str(error)
        }


# ============================================================
# SEMANTIC CANDIDATE SEARCH
# ============================================================

def retrieve_semantic_candidates(
    query,
    frames,
    minimum_similarity
):

    try:

        candidates = search_video_frames(

            query=query,

            frames=frames,

            top_k=len(frames),

            minimum_similarity=minimum_similarity

        )

        return (
            candidates
            if isinstance(candidates, list)
            else []
        )

    except Exception:

        LOGGER.exception("Semantic candidate retrieval failed.")
        return []


# ============================================================
# CANDIDATE IMAGE RECOVERY
# ============================================================

def recover_candidate_image(
    candidate,
    frames
):

    if not isinstance(candidate, dict):
        return None

    image = candidate.get("image")

    if image is not None:
        return normalize_image(image)

    index = candidate.get(
        "index",
        candidate.get("frame_index", -1)
    )

    image = get_frame_at(
        frames,
        index
    )

    return normalize_image(image)


# ============================================================
# VIDEO FRAME GROUPING
# Keep different videos separate.
# ============================================================

def group_frames_by_video(frames):

    groups = defaultdict(list)

    for index, frame in enumerate(frames):

        metadata = get_frame_metadata(
            frame,
            index
        )

        video_key = str(
            metadata.get("video") or "default_video"
        )

        image = get_frame_image(frame)

        if image is None:
            continue

        groups[video_key].append({

            "original_index": index,

            "frame_index": metadata.get(
                "frame_index",
                index
            ),

            "timestamp": metadata.get("timestamp"),

            "image": image

        })

    # Sort only when all frames have usable timestamps.
    for video_key in list(groups.keys()):

        entries = groups[video_key]

        if all(
            item["timestamp"] is not None
            for item in entries
        ):

            entries.sort(
                key=lambda item: item["timestamp"]
            )

        else:

            entries.sort(
                key=lambda item: item["original_index"]
            )

    return dict(groups)


# ============================================================
# TEMPORAL WINDOW SELECTION
# ============================================================

def select_temporal_window(
    video_frames,
    candidate_original_index,
    maximum_frames=TEMPORAL_WINDOW_SIZE
):

    if not video_frames:
        return []

    maximum_frames = max(
        MIN_TEMPORAL_FRAMES,
        min(
            int(maximum_frames),
            MAX_TEMPORAL_FRAMES
        )
    )

    positions = [
        index
        for index, item in enumerate(video_frames)
        if item["original_index"] == candidate_original_index
    ]

    if not positions:
        return []

    center = positions[0]

    half_window = maximum_frames // 2

    start = max(
        0,
        center - half_window
    )

    end = min(
        len(video_frames),
        start + maximum_frames
    )

    # Shift the start backwards near the end of a video
    # to use as much surrounding footage as possible.
    start = max(
        0,
        end - maximum_frames
    )

    selected = video_frames[start:end]

    return selected


# ============================================================
# TEMPORAL POSE ANALYSIS
# ============================================================

def analyze_candidate_temporal_window(
    video_frames,
    candidate_original_index
):

    selected = select_temporal_window(
        video_frames,
        candidate_original_index
    )

    if len(selected) < MIN_TEMPORAL_FRAMES:

        return {
            "success": False,
            "reason": "Not enough consecutive sampled frames.",
            "activity": "undetermined",
            "activities": [],
            "transitions": [],
            "frame_results": [],
            "verification_type": "unavailable"
        }

    sequence_frames = [
        {
            "image": item["image"],
            "timestamp": item["timestamp"]
        }
        for item in selected
    ]

    timestamps = [
        item["timestamp"]
        for item in selected
    ]

    # If source timestamps are incomplete, use frame order.
    # These values are relative sequence positions, not seconds.
    if any(value is None for value in timestamps):

        timestamps = [
            float(index)
            for index in range(len(selected))
        ]

        timestamp_type = "relative_frame_order"

    else:

        timestamp_type = "source_video_seconds"

    try:

        temporal_result = analyze_pose_sequence(
    frames=sequence_frames,
    timestamps=timestamps,
    verifier=get_pose_verifier()
        )

        if not isinstance(temporal_result, dict):
            raise TypeError(
                "Invalid temporal pose response"
            )

        temporal_result["timestamp_type"] = timestamp_type

        temporal_result["window"] = {

            "start_frame": selected[0]["original_index"],

            "end_frame": selected[-1]["original_index"],

            "candidate_frame": candidate_original_index,

            "frame_count": len(selected)

        }

        temporal_result["verification_type"] = (
            "heuristic_temporal_pose_analysis"
        )

        return temporal_result

    except Exception as error:

        LOGGER.exception("Temporal pose analysis failed.")

        return {
            "success": False,
            "reason": str(error),
            "activity": "undetermined",
            "activities": [],
            "transitions": [],
            "frame_results": [],
            "verification_type": "unavailable"
        }


# ============================================================
# ACTIVITY MATCHING
# ============================================================

def get_activity_evidence(temporal_result):

    if not isinstance(temporal_result, dict):
        return []

    evidence = []

    temporal = temporal_result.get(
        "temporal_analysis",
        {}
    )

    if not isinstance(temporal, dict):
        temporal = {}

    activities = temporal.get(
        "activities",
        temporal_result.get("activities", [])
    )

    if not isinstance(activities, list):
        return []

    for item in activities:

        if not isinstance(item, dict):
            continue

        name = normalize_activity_name(
            item.get("name")
        )

        if not name:
            continue

        evidence.append({

            "name": name,

            "type": item.get(
                "type",
                "unknown"
            ),

            "confidence": item.get(
                "confidence"
            )

        })

    # Also include posture transitions as evidence.
    transitions = temporal.get(
        "transitions",
        temporal_result.get("transitions", [])
    )

    if isinstance(transitions, list):

        for item in transitions:

            if not isinstance(item, dict):
                continue

            transition = normalize_activity_name(
                item.get("transition")
            )

            if transition:

                evidence.append({

                    "name": transition,

                    "type": "posture_transition",

                    "confidence": None

                })

    return evidence


def match_requested_activities(
    requested_activities,
    temporal_result
):

    requested = [
        normalize_activity_name(item)
        for item in requested_activities
    ]

    requested = [
        item for item in requested if item
    ]

    if not requested:

        return {

            "requested": [],

            "verified": False,

            "checked": False,

            "matched": [],

            "missing": [],

            "reason": "No activity requested."

        }

    evidence = get_activity_evidence(
        temporal_result
    )

    observed_names = {
        item["name"]
        for item in evidence
    }

    matched = []
    missing = []

    for activity in requested:

        accepted = ACTIVITY_ALIASES.get(
            activity,
            {activity}
        )

        accepted = {
            normalize_activity_name(value)
            for value in accepted
        }

        # Transition requests can match a transition name
        # such as standing_like_to_sitting_like.
        transition_matches = {
            value for value in observed_names
            if value.startswith(activity + "_to_")
            or value.endswith("_to_" + activity)
        }

        if observed_names.intersection(accepted) or transition_matches:

            matched.append(activity)

        else:

            missing.append(activity)

    success = bool(
        temporal_result.get("success")
    )

    return {

        "requested": requested,

        "verified": bool(
            success and matched and not missing
        ),

        "checked": success,

        "matched": matched,

        "missing": missing,

        "evidence": evidence,

        "reason": (
            "Requested activity has matching heuristic temporal evidence."
            if matched and not missing and success
            else (
                "Some requested activities were not found in the temporal evidence."
                if success
                else temporal_result.get(
                    "reason",
                    "Temporal analysis unavailable."
                )
            )
        ),

        "verification_type": (
            "heuristic_temporal_pose_analysis"
        )

    }


# ============================================================
# END OF PART 2
# Continue with PART 3 in the same file.
# ============================================================
# ============================================================
# VERIFICATION REPORT
# ============================================================

def build_verification_report(
    request,
    object_result,
    posture_result,
    activity_result,
    image_analysis
):

    attributes = request["attributes"]

    relationships = request["relationships"]

    attribute_result = {

        "requested": attributes,

        "verified": False,

        "checked": False,

        "reason": (
            "Requires a dedicated visual attribute verification model."
            if attributes
            else "No visual attributes requested."
        )

    }

    relationship_result = {

        "requested": relationships,

        "verified": False,

        "checked": bool(
            image_analysis.get("relationships")
        ),

        "reason": (
            "Spatial observations are available, but requested relationships are not independently verified."
            if relationships
            else "No relationship requested."
        )

    }

    return {

        "objects": object_result,

        "posture": posture_result,

        "activities": activity_result,

        "attributes": attribute_result,

        "relationships": relationship_result

    }


# ============================================================
# CANDIDATE SOURCE INDEX
# ============================================================

def get_candidate_original_index(
    candidate,
    frames
):

    if not isinstance(candidate, dict):
        return None

    for key in ("original_index", "frame_index", "index"):

        value = candidate.get(key)

        try:

            index = int(value)

            if 0 <= index < len(frames):
                return index

        except (TypeError, ValueError):
            continue

    # Recover by matching source video and timestamp.
    candidate_timestamp = candidate.get("timestamp")

    candidate_video = candidate.get(
        "video",
        candidate.get("video_name")
    )

    if candidate_timestamp is not None:

        try:
            candidate_timestamp = float(candidate_timestamp)
        except (TypeError, ValueError):
            candidate_timestamp = None

    if candidate_timestamp is not None:

        for index, frame in enumerate(frames):

            metadata = get_frame_metadata(
                frame,
                index
            )

            if (
                candidate_video is not None
                and str(metadata["video"]) != str(candidate_video)
            ):
                continue

            timestamp = metadata.get("timestamp")

            if timestamp is None:
                continue

            if abs(timestamp - candidate_timestamp) < 0.001:
                return index

    return None


# ============================================================
# CANDIDATE VIDEO GROUP LOOKUP
# ============================================================

def find_candidate_video_group(
    candidate,
    original_index,
    video_groups
):

    if original_index is None:
        return None

    for video_key, entries in video_groups.items():

        for item in entries:

            if item["original_index"] == original_index:
                return video_key, entries

    return None


# ============================================================
# TEMPORAL RESULT CACHE
# Avoid repeating analysis for the same candidate window.
# ============================================================

def create_temporal_cache_key(
    video_key,
    original_index
):

    return (
        str(video_key),
        int(original_index)
    )


# ============================================================
# TEMPORAL CANDIDATE INSPECTION
# ============================================================

def inspect_candidate_activity(
    candidate,
    frames,
    video_groups,
    request,
    temporal_cache
):

    requested_activities = request["activities"]

    if not requested_activities:

        return {

            "requested": [],

            "verified": False,

            "checked": False,

            "matched": [],

            "missing": [],

            "reason": "No activity requested."

        }, None

    original_index = get_candidate_original_index(
        candidate,
        frames
    )

    if original_index is None:

        unavailable = {
            "success": False,
            "reason": "Candidate frame index could not be mapped to its source video.",
            "activity": "undetermined",
            "activities": [],
            "transitions": [],
            "frame_results": []
        }

        return (
            match_requested_activities(
                requested_activities,
                unavailable
            ),
            unavailable
        )

    group_match = find_candidate_video_group(
        candidate,
        original_index,
        video_groups
    )

    if group_match is None:

        unavailable = {
            "success": False,
            "reason": "Candidate video sequence could not be located.",
            "activity": "undetermined",
            "activities": [],
            "transitions": [],
            "frame_results": []
        }

        return (
            match_requested_activities(
                requested_activities,
                unavailable
            ),
            unavailable
        )

    video_key, video_frames = group_match

    cache_key = create_temporal_cache_key(
        video_key,
        original_index
    )

    if cache_key not in temporal_cache:

        temporal_cache[cache_key] = (
            analyze_candidate_temporal_window(
                video_frames,
                original_index
            )
        )

    temporal_result = temporal_cache[cache_key]

    activity_result = match_requested_activities(
        requested_activities,
        temporal_result
    )

    return activity_result, temporal_result


# ============================================================
# POSTURE MATCHING
# ============================================================

def posture_matches_requested(
    requested_activities,
    posture_result
):

    if not requested_activities:
        return True

    requested_postures = {
        normalize_activity_name(item)
        for item in requested_activities
    }

    posture_aliases = {

        "standing": "standing_like",
        "stand": "standing_like",

        "sitting": "sitting_like",
        "sit": "sitting_like",

        "lying": "lying_like",

        "bending": "bending_like",

        "squatting": "squatting_like",

        "kneeling": "kneeling_like"

    }

    observed = normalize_activity_name(
        posture_result.get("posture", "")
    )

    for requested in requested_postures:

        expected = posture_aliases.get(
            requested,
            requested
        )

        if expected == observed:
            return True

    return False


# ============================================================
# RESULT STATUS
# ============================================================

def build_verification_status(
    objects_requested,
    object_result,
    standing_requested,
    posture_result,
    activities_requested,
    activity_result,
    attributes_requested,
    relationships_requested
):

    messages = []

    if objects_requested:

        if object_result.get("verified"):
            messages.append("Requested object classes detected.")
        else:
            messages.append("Object verification did not pass.")

    if standing_requested:

        if posture_result.get("verified"):
            messages.append("Standing posture heuristic passed.")
        else:
            messages.append("Standing posture heuristic did not pass.")

    if activities_requested:

        if activity_result.get("verified"):
            messages.append(
                "Requested activity has matching heuristic temporal evidence."
            )
        else:
            messages.append(
                "Requested activity was not confirmed by temporal analysis."
            )

    if attributes_requested:
        messages.append(
            "Visual attributes require additional verification."
        )

    if relationships_requested:
        messages.append(
            "Requested relationships require additional evidence."
        )

    if not messages:
        messages.append(
            "Semantic candidate; no independent verification requested."
        )

    return " ".join(messages)


# ============================================================
# END OF PART 3
# Continue with PART 4 in the same file.
# ============================================================
# ============================================================
# UNIFIED TEMPORAL VISUAL SEARCH
# ============================================================

def unified_visual_search(
    query: str,
    frames: List[Any],
    maximum_results: int = 10,
    minimum_similarity: float = 0.20,
    required_objects=None,
    require_standing=None
) -> List[Dict[str, Any]]:

    query = str(query or "").strip()

    if not query:
        return []

    if not isinstance(frames, (list, tuple)) or not frames:
        return []

    try:

        maximum_results = max(
            1,
            min(int(maximum_results), 100)
        )

        minimum_similarity = float(
            minimum_similarity
        )

        if not np.isfinite(minimum_similarity):
            return []

        if not -1.0 <= minimum_similarity <= 1.0:
            return []

    except (TypeError, ValueError):

        return []

    # --------------------------------------------------------
    # QUERY UNDERSTANDING
    # --------------------------------------------------------

    request = prepare_search_request(query)

    objects = list(
        request["objects"]
    )

    if isinstance(
        required_objects,
        (list, tuple, set)
    ):

        for item in required_objects:

            item = str(item).lower().strip()

            if item and item not in objects:
                objects.append(item)

    standing_requested = request["standing"]

    if require_standing is not None:
        standing_requested = bool(require_standing)

    # --------------------------------------------------------
    # VIDEO GROUPING
    # --------------------------------------------------------

    video_groups = group_frames_by_video(frames)

    if not video_groups:
        return []

    # --------------------------------------------------------
    # SEMANTIC CANDIDATE RETRIEVAL
    # --------------------------------------------------------

    candidates = retrieve_semantic_candidates(
        query,
        frames,
        minimum_similarity
    )

    if not candidates:
        return []

    final_results = []

    temporal_cache = {}

    # --------------------------------------------------------
    # CANDIDATE INSPECTION
    # --------------------------------------------------------

    for candidate in candidates:

        if not isinstance(candidate, dict):
            continue

        try:

            image = recover_candidate_image(
                candidate,
                frames
            )

            if image is None:
                continue

            similarity = safe_similarity(candidate)

            if similarity < minimum_similarity:
                continue

            # ------------------------------------------------
            # VISUAL INSPECTION
            # ------------------------------------------------

            image_analysis = inspect_candidate_image(
                image,
                query=query
            )

            detections = image_analysis["objects"]

            # ------------------------------------------------
            # OBJECT VERIFICATION
            # ------------------------------------------------

            if objects:

                if not image_analysis["success"]:
                    continue

                object_result = verify_objects_from_detections(
                    detections,
                    objects
                )

                if not object_result["verified"]:
                    continue

            else:

                object_result = {

                    "verified": False,

                    "detected": sorted(
                        normalize_labels(detections)
                    ),

                    "missing": [],

                    "reason": "No requested object classes supplied."

                }

            # ------------------------------------------------
            # SINGLE-FRAME POSTURE
            # ------------------------------------------------

            posture_result = {

                "verified": False,

                "checked": False,

                "reason": "No posture check requested."

            }

            if standing_requested:

                posture_result = verify_posture(
                    image,
                    True
                )

                if not posture_result["verified"]:
                    continue

            # ------------------------------------------------
            # TEMPORAL ACTIVITY ANALYSIS
            # ------------------------------------------------

            activity_result, temporal_result = (
                inspect_candidate_activity(
                    candidate=candidate,
                    frames=frames,
                    video_groups=video_groups,
                    request=request,
                    temporal_cache=temporal_cache
                )
            )

            if request["activities"]:

                if not activity_result["verified"]:
                    continue

            # ------------------------------------------------
            # VERIFICATION REPORT
            # ------------------------------------------------

            verification = build_verification_report(
                request,
                object_result,
                posture_result,
                activity_result,
                image_analysis
            )

            # ------------------------------------------------
            # RESULT CONSTRUCTION
            # ------------------------------------------------

            result = dict(candidate)

            result["image"] = image

            result["similarity"] = similarity

            result["object_verification"] = object_result

            result["object_verified"] = bool(
                objects and object_result["verified"]
            )

            result["verified_objects"] = (
                object_result["detected"]
            )

            result["posture"] = posture_result

            result["posture_verified"] = bool(
                standing_requested
                and posture_result["verified"]
            )

            result["activity_verification"] = activity_result

            result["activity_verified"] = bool(
                request["activities"]
                and activity_result["verified"]
            )

            result["temporal_analysis"] = temporal_result

            result["temporal_verified"] = bool(
                temporal_result
                and temporal_result.get("success")
            )

            result["attribute_verification"] = (
                verification["attributes"]
            )

            result["relationship_verification"] = (
                verification["relationships"]
            )

            result["verification"] = verification

            result["relationships"] = (
                image_analysis["relationships"]
            )

            result["visual_summary"] = (
                image_analysis["summary"]
            )

            result["query_conditions"] = {

                "objects": objects,

                "activities": request["activities"],

                "attributes": request["attributes"],

                "relationships": request["relationships"],

                "standing": standing_requested

            }

            result["verification_status"] = (
                build_verification_status(
                    objects_requested=objects,
                    object_result=object_result,
                    standing_requested=standing_requested,
                    posture_result=posture_result,
                    activities_requested=request["activities"],
                    activity_result=activity_result,
                    attributes_requested=request["attributes"],
                    relationships_requested=request["relationships"]
                )
            )

            result["engine"] = ENGINE_NAME

            result["engine_version"] = ENGINE_VERSION

            final_results.append(result)

        except Exception:

            LOGGER.exception(
                "Candidate inspection failed; continuing search."
            )

            continue

    # --------------------------------------------------------
    # RESULT RANKING
    # --------------------------------------------------------

    final_results.sort(
        key=lambda item: safe_similarity(item),
        reverse=True
    )

    return final_results[:maximum_results]


# ============================================================
# ENGINE DIAGNOSTICS
# ============================================================

def search_engine_status():

    try:

        pose_status = pose_engine_status()

        return {

            "success": True,

            "engine": ENGINE_NAME,

            "version": ENGINE_VERSION,

            "semantic_search": "available",

            "visual_understanding": "available",

            "temporal_pose_analysis": (
                "available"
                if pose_status.get("success")
                else "unavailable"
            ),

            "temporal_window_size": TEMPORAL_WINDOW_SIZE,

            "maximum_temporal_frames": MAX_TEMPORAL_FRAMES,

            "capabilities": [

                "natural_language_visual_search",

                "semantic_frame_retrieval",

                "object_detection_verification",

                "single_frame_posture_estimation",

                "temporal_pose_analysis",

                "posture_transition_estimation",

                "walking_like_motion_estimation",

                "running_like_motion_estimation",

                "multi_video_frame_grouping",

                "timestamp_preservation"

            ],

            "pose_engine": pose_status,

            "limitations": [

                "Walking and running are heuristic estimates, not trained action-recognition predictions.",

                "Sparse frame sampling can miss short activities.",

                "Camera movement can affect apparent body movement.",

                "Clothing and color attributes require suitable visual detection models.",

                "Street crossing requires scene and trajectory analysis.",

                "Spatial proximity does not prove physical interaction.",

                "No identity recognition or cross-camera identity tracking is performed."

            ]

        }

    except Exception as error:

        LOGGER.exception("Search engine diagnostics failed.")

        return {

            "success": False,

            "engine": ENGINE_NAME,

            "version": ENGINE_VERSION,

            "error": str(error)

        }


# ============================================================
# CLEANUP
# ============================================================

def close_search_engine():

    global _pose_verifier

    if _pose_verifier is not None:

        try:
            _pose_verifier.close()

        except Exception:
            LOGGER.exception("Pose verifier cleanup failed.")

        finally:
            _pose_verifier = None


# ============================================================
# END OF AURA UNIFIED VISUAL SEARCH ENGINE V6.0
# ============================================================
