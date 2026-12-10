
# ============================================================
# HK HYPERTECH — AURA AI
# PROFESSIONAL STREAMLIT APPLICATION
# VERSION 10.0
# PART 1 OF 5 — FOUNDATION & CONFIGURATION
# ============================================================

from __future__ import annotations

import os
import re
import cv2
import html
import math
import logging
import tempfile
import traceback

import numpy as np
import pandas as pd
import streamlit as st

from io import BytesIO
from datetime import datetime

# PDF REPORTS
from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import (
    getSampleStyleSheet,
    ParagraphStyle
)
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

# ============================================================
# 1. APPLICATION CONFIGURATION
# ============================================================

APP_NAME = "HK AURA AI"
APP_VERSION = "10.0"

TAGLINE = "One Vision. One Intelligence."

DESCRIPTION = (
    "Advanced AI-powered visual intelligence "
    "and video information retrieval platform."
)

SUPPORTED_VIDEO_TYPES = [
    "mp4",
    "mov",
    "avi"
]

MAX_VIDEO_SIZE_MB = 200
MAX_FRAME_WIDTH = 640
MAX_GALLERY_IMAGES = 24
MAX_SEARCH_RESULTS = 100
MAX_DETAILED_VERIFICATION_FRAMES = 200

DEFAULT_CONFIDENCE = 0.25
DEFAULT_SAMPLE_RATE = 1
DEFAULT_MAX_FRAMES = 120

# ============================================================
# 2. LOGGING
# ============================================================

logging.basicConfig(
    level=logging.INFO,
    format=(
        "%(asctime)s | "
        "%(levelname)s | "
        "%(name)s | "
        "%(message)s"
    )
)

logger = logging.getLogger("HK_AURA_AI")

# ============================================================
# 3. STREAMLIT PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HK AURA AI | Visual Intelligence",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

# ============================================================
# 4. CONNECT EXISTING AURA MODULES
# ============================================================

MODULE_STATUS = {}

def connect_module(
    module_name,
    required_functions
):
    """
    Safely connect an existing AURA module.
    """

    try:

        module = __import__(module_name)

        functions = {}

        for function_name in required_functions:

            function = getattr(
                module,
                function_name
            )

            if not callable(function):
                raise TypeError(
                    f"{function_name} is not callable."
                )

            functions[function_name] = function

        MODULE_STATUS[module_name] = {
            "available": True,
            "error": None
        }

        logger.info(
            "Connected module: %s",
            module_name
        )

        return functions

    except Exception as error:

        MODULE_STATUS[module_name] = {
            "available": False,
            "error": str(error)
        }

        logger.exception(
            "Module connection failed: %s",
            module_name
        )

        return {}

# OBJECT DETECTION

object_module = connect_module(
    "object_detection",
    ["detect_objects"]
)

detect_objects = object_module.get(
    "detect_objects"
)

AI_AVAILABLE = detect_objects is not None

# SEMANTIC SEARCH

semantic_module = connect_module(
    "semantic_search",
    [
        "search_video_frames",
        "get_required_object_groups"
    ]
)

search_video_frames = semantic_module.get(
    "search_video_frames"
)

get_required_object_groups = semantic_module.get(
    "get_required_object_groups"
)

SEMANTIC_MODULE_AVAILABLE = (
    search_video_frames is not None
)

# UNIFIED SEARCH ENGINE

search_module = connect_module(
    "search_engine",
    ["unified_visual_search"]
)

unified_visual_search = search_module.get(
    "unified_visual_search"
)

SEARCH_ENGINE_AVAILABLE = (
    unified_visual_search is not None
)

SEMANTIC_AVAILABLE = (
    SEMANTIC_MODULE_AVAILABLE
    and SEARCH_ENGINE_AVAILABLE
)

# AURA ASSISTANT

assistant_module = connect_module(
    "aura_brain",
    ["ask_aura"]
)

ask_aura = assistant_module.get(
    "ask_aura"
)

AURA_BRAIN_AVAILABLE = ask_aura is not None

# OPTIONAL INTELLIGENCE MODULES

OPTIONAL_MODULES = {}

def connect_optional_module(
    module_name,
    function_name
):

    try:

        module = __import__(module_name)

        function = getattr(
            module,
            function_name
        )

        if not callable(function):
            raise TypeError(
                f"{function_name} is not callable."
            )

        OPTIONAL_MODULES[module_name] = {
            "available": True,
            "function": function,
            "error": None
        }

    except Exception as error:

        OPTIONAL_MODULES[module_name] = {
            "available": False,
            "function": None,
            "error": str(error)
        }

        logger.warning(
            "Optional module unavailable: %s",
            module_name
        )

connect_optional_module(
    "query_planner",
    "plan_query"
)

connect_optional_module(
    "aura_intelligence",
    "understand_search_request"
)

connect_optional_module(
    "attribute_analysis",
    "analyze_attributes"
)

connect_optional_module(
    "visual_understanding",
    "analyze_visual_content"
)

connect_optional_module(
    "search_fusion",
    "fuse_candidate"
)

connect_optional_module(
    "pose_verification",
    "analyze_pose_sequence"
)

connect_optional_module(
    "relationship_analysis",
    "analyze_relationships"
)

# ============================================================
# 5. SAFE DATA HELPERS
# ============================================================

def safe_float(value, default=0.0):

    try:

        number = float(value)

        if math.isfinite(number):
            return number

        return default

    except (
        TypeError,
        ValueError,
        OverflowError
    ):

        return default


def safe_text(value, default=""):

    if value is None:
        return default

    try:
        return str(value)

    except Exception:
        return default


def safe_list(value):

    return (
        value
        if isinstance(value, list)
        else []
    )


def safe_dict(value):

    return (
        value
        if isinstance(value, dict)
        else {}
    )


def safe_timestamp(value):

    if value is None:
        return "Unknown"

    try:

        number = float(value)

        if math.isfinite(number):
            return f"{number:.2f} seconds"

    except (
        TypeError,
        ValueError
    ):
        pass

    return safe_text(value, "Unknown")


def safe_image(image):

    if image is None:
        return False

    if not isinstance(image, np.ndarray):
        return False

    if image.size == 0:
        return False

    if image.ndim not in (2, 3):
        return False

    return True


# ============================================================
# 6. FRAME PROCESSING HELPERS
# ============================================================

def resize_frame(
    frame,
    max_width=MAX_FRAME_WIDTH
):

    if not safe_image(frame):
        return None

    height, width = frame.shape[:2]

    if width <= max_width:
        return frame.copy()

    new_height = max(
        1,
        int(height * max_width / width)
    )

    return cv2.resize(
        frame,
        (max_width, new_height),
        interpolation=cv2.INTER_AREA
    )


def annotate_frame(
    frame,
    detections
):

    if not safe_image(frame):
        return None

    annotated = frame.copy()

    for item in safe_list(detections):

        if not isinstance(item, dict):
            continue

        try:

            label = safe_text(
                item.get("object")
                or item.get("label")
                or item.get("class_name"),
                "object"
            )

            confidence = safe_float(
                item.get("confidence")
            )

            box = item.get("box")

            if not isinstance(
                box,
                (list, tuple)
            ):
                continue

            if len(box) != 4:
                continue

            x1, y1, x2, y2 = map(
                int,
                box
            )

            height, width = annotated.shape[:2]

            x1 = max(0, min(x1, width - 1))
            x2 = max(0, min(x2, width - 1))

            y1 = max(0, min(y1, height - 1))
            y2 = max(0, min(y2, height - 1))

            if x2 <= x1 or y2 <= y1:
                continue

            cv2.rectangle(
                annotated,
                (x1, y1),
                (x2, y2),
                (255, 180, 50),
                2
            )

            cv2.putText(
                annotated,
                f"{label} {confidence:.2f}",
                (x1, max(20, y1 - 8)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.55,
                (255, 180, 50),
                2
            )

        except Exception:

            logger.debug(
                "Invalid detection annotation.",
                exc_info=True
            )

    return annotated


def unique_object_detections(
    detections
):

    unique = {}

    for item in safe_list(detections):

        if not isinstance(item, dict):
            continue

        label = (
            item.get("object")
            or item.get("label")
            or item.get("class_name")
        )

        if not label:
            continue

        label = safe_text(label).strip()

        confidence = safe_float(
            item.get("confidence")
        )

        if (
            label not in unique
            or confidence > unique[label]
        ):

            unique[label] = confidence

    return unique


# ============================================================
# 7. SESSION STATE
# ============================================================

DEFAULT_STATE = {

    "aura_rows": [],

    "aura_frames": [],

    "semantic_frames": [],

    "semantic_results": [],

    "semantic_search_results": [],

    "semantic_search_error": None,

    "semantic_last_query": "",

    "analysis_meta": {},

    "last_query_plan": {},

    "module_diagnostics": {},

    "assistant_result": None,

    "assistant_question": "",

    "processing_complete": False
}


for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:

        st.session_state[key] = (
            value.copy()
            if isinstance(value, (list, dict))
            else value
        )


# ============================================================
# 8. PROFESSIONAL AURA VISUAL THEME
# ============================================================

def apply_aura_theme():

    st.markdown(
        """
        <style>

        .stApp {
            background:
                linear-gradient(
                    135deg,
                    #07111F 0%,
                    #0B1628 55%,
                    #101B30 100%
                );
            color: #E8EEF8;
        }

        [data-testid="stSidebar"] {
            background: #091321;
            border-right:
                1px solid rgba(100,150,220,0.18);
        }

        h1, h2, h3 {
            color: #F2F6FC !important;
            font-weight: 700 !important;
            letter-spacing: 0.2px;
        }

        p, label, span {
            color: #C5D1E0;
        }

        div[data-testid="stMetric"] {
            background: rgba(20,37,61,0.75);
            border: 1px solid
                rgba(90,140,210,0.22);
            padding: 15px;
            border-radius: 12px;
        }

        div[data-testid="stMetricValue"] {
            color: #EAF3FF;
        }

        div.stButton > button {
            border-radius: 9px;
            border: 1px solid #28558B;
            background: #15365C;
            color: white;
            font-weight: 650;
            min-height: 42px;
        }

        div.stButton > button:hover {
            background: #204D7D;
            border-color: #4C8CCB;
            color: white;
        }

        div[data-testid="stFileUploader"] {
            background: rgba(15,29,48,0.7);
            border: 1px dashed #45678E;
            border-radius: 12px;
            padding: 12px;
        }

        div[data-testid="stExpander"] {
            border: 1px solid
                rgba(100,150,210,0.20);
            border-radius: 10px;
        }

        hr {
            border-color:
                rgba(110,150,200,0.20);
        }

        .aura-eyebrow {
            color: #75B9FF;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 2px;
        }

        .aura-subtitle {
            color: #91A8C4;
            font-size: 13px;
        }

        </style>
        """,
        unsafe_allow_html=True
    )


apply_aura_theme()


# ============================================================
# 9. BRAND HEADER
# ============================================================

def render_brand_header():

    st.markdown(
        """
        <div class="aura-eyebrow">
            HK HYPERTECH
        </div>

        <h1 style="
            font-size: 34px;
            margin: 4px 0;
            color: #F1F6FF;
        ">
            HK AURA AI
        </h1>

        <div style="
            color: #82B8F0;
            font-size: 14px;
            font-weight: 600;
        ">
            One Vision. One Intelligence.
        </div>

        <p class="aura-subtitle">
            Advanced Visual Intelligence Platform
        </p>
        """,
        unsafe_allow_html=True
    )
render_brand_header()


# ============================================================
# END OF PART 1 OF 5
# NEXT: VIDEO UPLOAD & PROCESSING ENGINE
# ============================================================


# ============================================================
# HK HYPERTECH — AURA AI
# PART 2 OF 5 — VIDEO INTELLIGENCE ENGINE
# ============================================================

# ============================================================
# 10. SIDEBAR SYSTEM MONITOR
# ============================================================

with st.sidebar:

    # Your existing navigation controls

    # Your existing video uploader

    # Your existing settings

    st.divider()

    # HK AURA AI branding at the bottom
    st.markdown(
        """
        <div style="
            font-size:22px;
            font-weight:800;
            letter-spacing:2px;
            color:#EAF2FF;
        ">
            HK HYPERTECH
        </div>

        <div style="
            font-size:18px;
            font-weight:700;
            color:#8CB8FF;
            margin-top:5px;
        ">
            AURA AI
        </div>

        <div style="
            font-size:12px;
            color:#A8B8D0;
            margin-top:8px;
        ">
            One Vision. One Intelligence.
        </div>

        <div style="
            font-size:10px;
            color:#71839F;
            margin-top:14px;
        ">
            PROFESSIONAL VISUAL ANALYSIS PLATFORM
            | VERSION 10.0
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    # Keep your existing sidebar controls below this line.
with st.sidebar:
    
    st.markdown(
    """
    <div style="
        font-size:22px;
        font-weight:800;
        letter-spacing:2px;
        color:#EAF2FF;
    ">
        HK AURA AI 
    </div>

    <div style="
        font-size:18px;
        font-weight:700;
        color:#8CB8FF;
        margin-top:5px;
    ">
        AURA AI
    </div>

    <div style="
        font-size:12px;
        color:#A8B8D0;
        margin-top:8px;
    ">
        One Vision. One Intelligence.
    </div>

    <div style="
        font-size:10px;
        color:#71839F;
        margin-top:14px;
    ">
        PROFESSIONAL VISUAL ANALYSIS PLATFORM
        | VERSION 10.0
    </div>
    """,
    unsafe_allow_html=True
)



# ============================================================
# SECTION 10 — AURA SIDEBAR SYSTEM MONITOR
# ============================================================

with st.sidebar:

    # --------------------------------------------------------
    # SIDEBAR HEADER
    # --------------------------------------------------------

    st.markdown(
    """
    <div style="font-size:22px;font-weight:800;
                letter-spacing:2px;color:#EAF2FF;">
        HK AURA AI
    </div>
    <div style="font-size:18px;font-weight:700;
                color:#8CB8FF;margin-top:5px;">
        AURA AI
    </div>
    <div style="font-size:12px;color:#A8B8D0;
                margin-top:8px;">
        One Vision. One Intelligence.
    </div>
    <div style="font-size:10px;color:#71839F;
                margin-top:14px;">
        PROFESSIONAL VISUAL ANALYSIS PLATFORM | VERSION 10.0
    </div>
    """,
    unsafe_allow_html=True,
    )
    

    # --------------------------------------------------------
    # SYSTEM MONITOR
    # --------------------------------------------------------

    st.subheader("System Monitor")

    status_items = [
        ("Object Detection", AI_AVAILABLE),
        ("Semantic Search", SEMANTIC_AVAILABLE),
        ("AURA Assistant", AURA_BRAIN_AVAILABLE),
    ]

    for label, available in status_items:

        if available:
            st.success(f"{label} · Connected")
        else:
            st.warning(f"{label} · Unavailable")

    st.divider()

    # --------------------------------------------------------
    # SESSION INFORMATION
    # --------------------------------------------------------

    st.subheader("Session Information")

    st.metric(
        "Object Observations",
        len(st.session_state.get("aura_rows", [])),
    )

    st.metric(
        "Searchable Frames",
        len(st.session_state.get("semantic_frames", [])),
    )

    st.metric(
        "Search Results",
        len(st.session_state.get("semantic_search_results", [])),
    )

    st.divider()

    # --------------------------------------------------------
    # PRIVACY NOTICE
    # --------------------------------------------------------

    st.caption(
        "AURA analyses observable visual information "
        "from footage you are authorized to process."
    )

    st.divider()

    # --------------------------------------------------------
    # BRAND FOOTER
    # --------------------------------------------------------

    st.markdown(
        """
        <div style="
            font-size:22px;
            font-weight:800;
            letter-spacing:2px;
            color:#EAF2FF;
        ">
            HK HYPERTECH
        </div>

        <div style="
            font-size:18px;
            font-weight:700;
            color:#8CB8FF;
            margin-top:5px;
        ">
            AURA AI
        </div>

        <div style="
            font-size:12px;
            color:#A8B8D0;
            margin-top:8px;
        ">
            One Vision. One Intelligence.
        </div>

        <div style="
            font-size:10px;
            color:#71839F;
            margin-top:14px;
        ">
            PROFESSIONAL VISUAL ANALYSIS PLATFORM
            | VERSION 10.0
        </div>
        """,
        unsafe_allow_html=True,
    )

# ============================================================
# END SECTION 10
# ============================================================

# ============================================================
# 11. MAIN VIDEO UPLOAD
# ============================================================

st.divider()

st.header("Video Intelligence Center")

st.caption(
    "Upload videos to extract frames, detect visible objects "
    "and build a searchable visual library."
)

uploaded_videos = st.file_uploader(
    "Upload video files",
    type=SUPPORTED_VIDEO_TYPES,
    accept_multiple_files=True,
    key="aura_video_uploader",
    help="Supported formats: MP4, MOV and AVI."
)
if uploaded_videos:

    st.success(
        f"{len(uploaded_videos)} video(s) uploaded successfully."
    )

    st.subheader("Uploaded Videos")

    for video in uploaded_videos:

        st.write(f"📹 {video.name}")

        st.video(video)
        
if uploaded_videos:

    valid_videos = []

    for video in uploaded_videos:

        if video.size <= 0:

            st.warning(
                f"{video.name}: Empty file skipped."
            )
            continue

        if video.size > MAX_VIDEO_SIZE_MB * 1024 * 1024:

            st.warning(
                f"{video.name}: Exceeds the "
                f"{MAX_VIDEO_SIZE_MB} MB limit."
            )
            continue

        valid_videos.append(video)

    uploaded_videos = valid_videos

    st.success(
        f"{len(uploaded_videos)} valid video(s) selected."
    )

    if uploaded_videos:

        upload_data = []

        for video in uploaded_videos:

            upload_data.append({
                "Video": video.name,
                "Size (MB)": round(
                    video.size / (1024 * 1024),
                    2
                )
            })

        st.dataframe(
            pd.DataFrame(upload_data),
            use_container_width=True,
            hide_index=True
        )


# ============================================================
# 12. VIDEO PROCESSING SETTINGS
# ============================================================

st.subheader("Analysis Configuration")

config1, config2, config3 = st.columns(3)

with config1:

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=DEFAULT_CONFIDENCE,
        step=0.05,
        key="aura_detection_confidence"
    )

with config2:

    sample_rate = st.selectbox(
        "Frames Per Second",
        options=[1, 2, 3],
        index=0,
        key="aura_sample_rate"
    )

with config3:

    max_frames_per_video = st.selectbox(
        "Maximum Frames Per Video",
        options=[60, 120, 180, 240, 300],
        index=1,
        key="aura_max_frames"
    )


# ============================================================
# 13. VIDEO PROCESSING HELPERS
# ============================================================

def extract_video_metadata(capture):

    fps = safe_float(
        capture.get(cv2.CAP_PROP_FPS),
        0.0
    )

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    width = int(
        capture.get(cv2.CAP_PROP_FRAME_WIDTH)
    )

    height = int(
        capture.get(cv2.CAP_PROP_FRAME_HEIGHT)
    )

    if fps <= 0:
        fps = 1.0

    duration = (
        total_frames / fps
        if total_frames > 0
        else 0.0
    )

    return {
        "fps": fps,
        "total_frames": max(0, total_frames),
        "width": width,
        "height": height,
        "duration": duration
    }


def detect_frame_objects(
    frame,
    confidence
):

    if not AI_AVAILABLE:
        return [], False, "Detector unavailable"

    try:

        result = detect_objects(
            frame,
            confidence
        )

        if not isinstance(result, list):

            return (
                [],
                False,
                "Unexpected detector response"
            )

        return result, True, None

    except Exception as error:

        logger.exception(
            "Frame detection failed."
        )

        return (
            [],
            False,
            safe_text(error)
        )


def store_semantic_frame(
    collection,
    video_name,
    timestamp,
    frame_index,
    image
):

    if not safe_image(image):
        return False

    collection.append({

        "video": video_name,

        "timestamp": float(timestamp),

        "frame_index": int(frame_index),

        "image": image.copy()

    })

    return True



# ============================================================
# 14. VIDEO ANALYSIS ENGINE — AURA V2
# ============================================================

import os
import cv2
import tempfile
import logging
from datetime import datetime

logger = logging.getLogger(__name__)

SUPPORTED_AURA_VIDEO_TYPES = [
    "mp4", "mov", "avi"
]

MAX_AURA_VIDEO_SIZE_MB = 200

# Keep compatibility with existing settings.

try:
    sample_rate = max(
        0.1,
        float(sample_rate)
    )
except (NameError, TypeError, ValueError):
    sample_rate = 1.0

try:
    max_frames_per_video = max(
        1,
        int(max_frames_per_video)
    )
except (NameError, TypeError, ValueError):
    max_frames_per_video = 300

try:
    confidence = float(confidence)
except (NameError, TypeError, ValueError):
    confidence = 0.35


# ------------------------------------------------------------
# HELPER FUNCTIONS
# ------------------------------------------------------------

def aura_safe_text(value):
    try:
        return str(value)
    except Exception:
        return "Unknown"


def aura_safe_float(value, default=0.0):
    try:
        return float(value)
    except (TypeError, ValueError):
        return default


def aura_safe_image(frame):
    return (
        frame is not None
        and hasattr(frame, "shape")
        and len(frame.shape) >= 2
        and frame.size > 0
    )


def aura_extract_metadata(capture):
    fps = aura_safe_float(
        capture.get(cv2.CAP_PROP_FPS),
        0
    )

    total_frames = int(
        capture.get(cv2.CAP_PROP_FRAME_COUNT)
    )

    if fps <= 0:
        fps = 25.0

    duration = (
        total_frames / fps
        if total_frames > 0
        else 0
    )

    return {
        "fps": fps,
        "total_frames": total_frames,
        "duration": duration
    }


def aura_resize_frame(frame):
    try:
        if "resize_frame" in globals():
            resized = resize_frame(frame)

            if aura_safe_image(resized):
                return resized

        height, width = frame.shape[:2]

        maximum_dimension = 1280

        scale = min(
            1.0,
            maximum_dimension / max(
                height,
                width
            )
        )

        if scale < 1.0:
            frame = cv2.resize(
                frame,
                (
                    int(width * scale),
                    int(height * scale)
                ),
                interpolation=cv2.INTER_AREA
            )

        return frame

    except Exception:
        logger.exception("Frame resize failed")
        return None


def aura_store_semantic_frame(
    destination,
    video_name,
    timestamp,
    frame_number,
    frame
):

    if not aura_safe_image(frame):
        return

    destination.append({

        "video": video_name,

        "video_name": video_name,

        "timestamp": float(timestamp),

        "frame_index": int(frame_number),

        "frame_number": int(frame_number),

        "frame": frame.copy(),

        "image": frame.copy()

    })


def aura_annotate_frame(frame, detections):

    try:
        if "annotate_frame" in globals():
            result = annotate_frame(
                frame.copy(),
                detections
            )

            if aura_safe_image(result):
                return result

    except Exception:
        logger.exception("Annotation failed")

    return frame.copy()


def aura_detect_objects(frame, confidence_value):

    try:
        if globals().get("AI_AVAILABLE", False):

            detector = globals().get(
                "detect_frame_objects"
            )

            if callable(detector):

                result = detector(
                    frame,
                    confidence_value
                )

                if (
                    isinstance(result, tuple)
                    and len(result) == 3
                ):

                    detections, success, error = result

                    if not isinstance(detections, list):
                        detections = []

                    return (
                        detections,
                        bool(success),
                        error
                    )

    except Exception as error:
        logger.exception("Object detection failed")

        return [], False, aura_safe_text(error)

    return [], False, "Object detection unavailable"


# ------------------------------------------------------------
# VALIDATE UPLOADED VIDEOS
# ------------------------------------------------------------

uploaded_videos = (
    uploaded_videos
    if isinstance(uploaded_videos, list)
    else []
)

valid_videos = []

for video in uploaded_videos:

    if video is None:
        continue

    filename = aura_safe_text(
        getattr(video, "name", "")
    )

    extension = os.path.splitext(
        filename
    )[1].lower()

    if extension not in [
        ".mp4", ".mov", ".avi"
    ]:
        st.warning(
            f"Unsupported video: {filename}"
        )
        continue

    file_size = getattr(
        video,
        "size",
        0
    )

    if file_size <= 0:
        st.warning(
            f"Empty video: {filename}"
        )
        continue

    if file_size > MAX_AURA_VIDEO_SIZE_MB * 1024 * 1024:
        st.warning(
            f"Video exceeds the "
            f"{MAX_AURA_VIDEO_SIZE_MB} MB limit: "
            f"{filename}"
        )
        continue

    valid_videos.append(video)


uploaded_videos = valid_videos


# ------------------------------------------------------------
# ANALYSE BUTTON
# ------------------------------------------------------------

analyse_button = st.button(

    "Analyse Uploaded Videos",

    type="primary",

    use_container_width=True,

    disabled=not bool(uploaded_videos),

    key="aura_start_processing"

)


# ============================================================
# 15. VIDEO PROCESSING
# ============================================================

if analyse_button:

    all_rows = []

    all_detection_frames = []

    all_semantic_frames = []

    video_reports = []

    successful_videos = 0

    failed_videos = 0

    total_processed_frames = 0

    total_detection_errors = 0

    total_videos = len(uploaded_videos)

    progress_bar = st.progress(0)

    status_box = st.empty()

    total_work = (
        total_videos * max_frames_per_video
    )

    progress_counter = 0

    for video_index, uploaded_video in enumerate(
        uploaded_videos
    ):

        video_name = aura_safe_text(
            uploaded_video.name
        )

        temporary_path = None

        capture = None

        readable_frames = 0

        detection_count = 0

        detection_errors = 0

        metadata = {}

        try:

            status_box.info(
                f"Processing {video_name} "
                f"({video_index + 1}/{total_videos})"
            )

            extension = (
                os.path.splitext(video_name)[1]
                or ".mp4"
            )

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=extension
            ) as temp_file:

                temp_file.write(
                    uploaded_video.getvalue()
                )

                temporary_path = temp_file.name

            capture = cv2.VideoCapture(
                temporary_path
            )

            if not capture.isOpened():

                raise RuntimeError(
                    "OpenCV could not open this video."
                )

            metadata = aura_extract_metadata(
                capture
            )

            fps = metadata["fps"]

            source_frames = metadata["total_frames"]

            interval = max(
                1,
                int(round(fps / sample_rate))
            )

            if source_frames > 0:

                frame_positions = list(
                    range(
                        0,
                        source_frames,
                        interval
                    )
                )[:max_frames_per_video]

            else:

                frame_positions = None

            # ------------------------------------------------
            # PROCESS ONE FRAME
            # ------------------------------------------------

            def process_one_frame(
                frame,
                frame_number
            ):

                nonlocal readable_frames
                nonlocal detection_count
                nonlocal detection_errors
                nonlocal total_processed_frames

                if not aura_safe_image(frame):
                    return

                processed_frame = aura_resize_frame(
                    frame
                )

                if processed_frame is None:
                    return

                timestamp = (
                    frame_number / fps
                )

                aura_store_semantic_frame(
                    all_semantic_frames,
                    video_name,
                    timestamp,
                    frame_number,
                    processed_frame
                )

                readable_frames += 1

                total_processed_frames += 1

                detections, detection_success, detection_error = (
                    aura_detect_objects(
                        processed_frame,
                        confidence
                    )
                )

                if (
                    globals().get("AI_AVAILABLE", False)
                    and not detection_success
                ):
                    detection_errors += 1

                annotated = aura_annotate_frame(
                    processed_frame,
                    detections
                )

                for item in detections:

                    if not isinstance(item, dict):
                        continue

                    label = (
                        item.get("object")
                        or item.get("label")
                        or item.get("class_name")
                    )

                    if not label:
                        continue

                    score = aura_safe_float(
                        item.get("confidence")
                    )

                    all_rows.append({

                        "Video": video_name,

                        "Timestamp": round(
                            timestamp,
                            3
                        ),

                        "Frame": frame_number,

                        "Object": aura_safe_text(label),

                        "Confidence": score

                    })

                    detection_count += 1

                if detections:

                    all_detection_frames.append({

                        "video": video_name,

                        "timestamp": timestamp,

                        "frame_index": frame_number,

                        "frame": annotated.copy(),

                        "image": annotated.copy(),

                        "objects": detections,

                        "detection_success": detection_success

                    })

            # ------------------------------------------------
            # READ VIDEO FRAMES
            # ------------------------------------------------

            if frame_positions is not None:

                for sample_index, frame_number in enumerate(
                    frame_positions
                ):

                    capture.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        frame_number
                    )

                    success, frame = capture.read()

                    if success and frame is not None:

                        process_one_frame(
                            frame,
                            frame_number
                        )

                    else:

                        logger.warning(
                            "Frame read failed: %s at %s",
                            video_name,
                            frame_number
                        )

                    progress_counter += 1

                    progress_bar.progress(
                        min(
                            1.0,
                            progress_counter
                            / max(1, total_work)
                        )
                    )

                    status_box.write(
                        f"{video_name}: "
                        f"{sample_index + 1}/"
                        f"{len(frame_positions)} frames"
                    )

            else:

                capture.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    0
                )

                frame_number = 0

                sample_index = 0

                while sample_index < max_frames_per_video:

                    success, frame = capture.read()

                    if not success:
                        break

                    if frame_number % interval == 0:

                        process_one_frame(
                            frame,
                            frame_number
                        )

                        sample_index += 1

                        progress_counter += 1

                        progress_bar.progress(
                            min(
                                1.0,
                                progress_counter
                                / max(1, total_work)
                            )
                        )

                    frame_number += 1

            # ------------------------------------------------
            # VIDEO REPORT
            # ------------------------------------------------

            if readable_frames > 0:

                successful_videos += 1

            else:

                failed_videos += 1

            total_detection_errors += detection_errors

            video_reports.append({

                "Video": video_name,

                "Duration (seconds)": round(
                    metadata.get("duration", 0),
                    2
                ),

                "Source Frames": source_frames,

                "Sampled Frames": readable_frames,

                "Detected Objects": detection_count,

                "Detection Errors": detection_errors,

                "Status": (
                    "Processed"
                    if readable_frames > 0
                    else "No readable frames"
                )

            })

        except Exception as error:

            failed_videos += 1

            logger.exception(
                "Video analysis failed: %s",
                video_name
            )

            video_reports.append({

                "Video": video_name,

                "Duration (seconds)": metadata.get(
                    "duration",
                    0
                ),

                "Source Frames": metadata.get(
                    "total_frames",
                    0
                ),

                "Sampled Frames": readable_frames,

                "Detected Objects": detection_count,

                "Detection Errors": detection_errors,

                "Status": "Failed: " + aura_safe_text(error)

            })

        finally:

            if capture is not None:
                capture.release()

            if (
                temporary_path
                and os.path.exists(temporary_path)
            ):

                try:
                    os.remove(temporary_path)

                except OSError:

                    logger.warning(
                        "Temporary file cleanup failed."
                    )


    # ========================================================
    # 16. SAVE RESULTS TO SESSION
    # ========================================================

    st.session_state["aura_rows"] = all_rows

    st.session_state["aura_frames"] = (
        all_detection_frames
    )

    st.session_state["semantic_frames"] = (
        all_semantic_frames
    )

    st.session_state["semantic_results"] = []

    st.session_state["semantic_search_results"] = []

    st.session_state["semantic_search_error"] = None

    st.session_state["semantic_last_query"] = ""

    st.session_state["processing_complete"] = True

    st.session_state["analysis_meta"] = {

        "completed_at": datetime.now().isoformat(),

        "total_videos": total_videos,

        "successful_videos": successful_videos,

        "failed_videos": failed_videos,

        "total_frames": total_processed_frames,

        "total_detections": len(all_rows),

        "semantic_frames": len(all_semantic_frames),

        "detection_frames": len(all_detection_frames),

        "detection_errors": total_detection_errors,

        "video_reports": video_reports

    }

    # --------------------------------------------------------
    # COMPLETION
    # --------------------------------------------------------

    progress_bar.progress(1.0)

    status_box.empty()

    if successful_videos > 0:

        st.success(
            f"Analysis completed. "
            f"{successful_videos}/{total_videos} "
            "video(s) processed."
        )

    else:

        st.error(
            "No videos were processed successfully."
        )

    if not globals().get("AI_AVAILABLE", False):

        st.info(
            "Frames were extracted. "
            "Object detection is unavailable."
        )

    st.info(
        f"Extracted {len(all_semantic_frames)} "
        f"searchable frames and recorded "
        f"{len(all_rows)} object observations."
    )

    if total_detection_errors:

        st.warning(
            f"{total_detection_errors} detection errors occurred."
        )

    st.rerun()


# ============================================================
# 17. ANALYSIS SUMMARY
# ============================================================

analysis_meta = st.session_state.get(
    "analysis_meta",
    {}
)

if not isinstance(analysis_meta, dict):
    analysis_meta = {}

if analysis_meta:

    st.divider()

    st.header("Video Analysis Summary")

    summary1, summary2, summary3, summary4 = (
        st.columns(4)
    )

    with summary1:

        st.metric(
            "Videos Processed",
            analysis_meta.get(
                "successful_videos",
                0
            )
        )

    with summary2:

        st.metric(
            "Frames Extracted",
            analysis_meta.get(
                "total_frames",
                0
            )
        )

    with summary3:

        st.metric(
            "Object Observations",
            analysis_meta.get(
                "total_detections",
                0
            )
        )

    with summary4:

        st.metric(
            "Searchable Frames",
            analysis_meta.get(
                "semantic_frames",
                0
            )
        )

    video_reports = analysis_meta.get(
        "video_reports",
        []
    )

    if isinstance(video_reports, list) and video_reports:

        st.subheader(
            "Video Processing Report"
        )

        st.dataframe(
            pd.DataFrame(video_reports),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "A frame can be searchable even when the "
        "object detector finds no objects."
                        )
    





# ============================================================
# END OF PART 2 OF 5
# NEXT: DASHBOARD, FRAME LIBRARY & REPORTING
# ============================================================



# ============================================================
# HK HYPERTECH — AURA AI
# PART 3 OF 5 — DASHBOARD & REPORTING
# ============================================================


# ============================================================
# 18. REPORT GENERATION HELPERS
# ============================================================

def create_detection_dataframe():

    rows = safe_list(
        st.session_state.get("aura_rows")
    )

    if not rows:
        return pd.DataFrame(
            columns=[
                "Video",
                "Timestamp",
                "Frame",
                "Object",
                "Confidence"
            ]
        )

    df = pd.DataFrame(rows)

    expected_columns = [
        "Video",
        "Timestamp",
        "Frame",
        "Object",
        "Confidence"
    ]

    for column in expected_columns:

        if column not in df.columns:
            df[column] = None

    return df[expected_columns]


def create_detection_csv():

    df = create_detection_dataframe()

    return df.to_csv(
        index=False
    ).encode("utf-8")


def create_pdf_report():

    buffer = BytesIO()

    from reportlab.lib.pagesizes import A4, landscape
    from reportlab.platypus import (
        SimpleDocTemplate,
        Paragraph,
        Spacer,
        Table,
        TableStyle
    )
    from reportlab.lib.styles import (
        getSampleStyleSheet,
        ParagraphStyle
    )
    from reportlab.lib import colors
    from reportlab.lib.units import mm

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=12 * mm,
        leftMargin=12 * mm,
        topMargin=12 * mm,
        bottomMargin=12 * mm
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "AURATitle",
        parent=styles["Title"],
        fontSize=20,
        leading=24,
        textColor=colors.HexColor("#172554"),
        spaceAfter=8
    )

    normal_style = ParagraphStyle(
        "AURANormal",
        parent=styles["Normal"],
        fontSize=8,
        leading=11
    )

    story = []

    story.append(
        Paragraph(
            "HK HYPERTECH — AURA AI",
            title_style
        )
    )

    story.append(
        Paragraph(
            "Visual Analysis Report",
            styles["Heading2"]
        )
    )

    story.append(
        Paragraph(
            "Generated: "
            + datetime.now().strftime(
                "%d %B %Y, %I:%M %p"
            ),
            normal_style
        )
    )

    story.append(Spacer(1, 10))

    meta = safe_dict(
        st.session_state.get("analysis_meta")
    )

    summary_data = [

        ["Metric", "Value"],

        [
            "Videos processed",
            str(meta.get("successful_videos", 0))
        ],

        [
            "Frames extracted",
            str(meta.get("total_frames", 0))
        ],

        [
            "Object observations",
            str(meta.get("total_detections", 0))
        ],

        [
            "Searchable frames",
            str(meta.get("semantic_frames", 0))
        ]

    ]

    summary_table = Table(
        summary_data,
        colWidths=[65 * mm, 45 * mm]
    )

    summary_table.setStyle(
        TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#172554")
            ),

            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.grey
            ),

            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                8
            ),

            (
                "PADDING",
                (0, 0),
                (-1, -1),
                6
            )

        ])
    )

    story.append(summary_table)

    story.append(Spacer(1, 14))

    story.append(
        Paragraph(
            "Object Detection Records",
            styles["Heading2"]
        )
    )

    df = create_detection_dataframe()

    report_data = [[
        "Video",
        "Timestamp",
        "Frame",
        "Object",
        "Confidence"
    ]]

    for _, row in df.head(500).iterrows():

        report_data.append([

            Paragraph(
                html.escape(
                    safe_text(row["Video"])
                ),
                normal_style
            ),

            safe_text(row["Timestamp"]),

            safe_text(row["Frame"]),

            Paragraph(
                html.escape(
                    safe_text(row["Object"])
                ),
                normal_style
            ),

            safe_text(
                round(
                    safe_float(row["Confidence"]),
                    3
                )
            )

        ])

    if len(report_data) == 1:

        report_data.append([
            "No detection records",
            "",
            "",
            "",
            ""
        ])

    records_table = Table(
        report_data,
        repeatRows=1,
        colWidths=[
            70 * mm,
            30 * mm,
            20 * mm,
            45 * mm,
            30 * mm
        ]
    )

    records_table.setStyle(
        TableStyle([

            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#1E3A8A")
            ),

            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),

            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.3,
                colors.grey
            ),

            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "TOP"
            ),

            (
                "FONTSIZE",
                (0, 0),
                (-1, -1),
                7
            ),

            (
                "PADDING",
                (0, 0),
                (-1, -1),
                4
            )

        ])
    )

    story.append(records_table)

    story.append(Spacer(1, 10))

    story.append(
        Paragraph(
            "Note: Detection observations are automated "
            "model outputs and should be independently "
            "reviewed before drawing conclusions.",
            normal_style
        )
    )

    document.build(story)

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# 19. DASHBOARD NAVIGATION
# ============================================================

st.divider()

st.header("AURA Visual Analytics Dashboard")

dashboard_tabs = st.tabs([
    "Overview",
    "Object Analytics",
    "Detection Records",
    "Frame Gallery",
    "Frame Library",
    "Reports"
])


# ============================================================
# 20. PREPARE DASHBOARD DATA
# ============================================================

detection_df = create_detection_dataframe()

semantic_frames = safe_list(
    st.session_state.get("semantic_frames")
)

detection_frames = safe_list(
    st.session_state.get("aura_frames")
)

analysis_meta = safe_dict(
    st.session_state.get("analysis_meta")
)


# ============================================================
# TAB 1 — OVERVIEW
# ============================================================

with dashboard_tabs[0]:

    st.subheader("Platform Overview")

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:

        st.metric(
            "Videos",
            analysis_meta.get(
                "successful_videos",
                0
            )
        )

    with metric2:

        st.metric(
            "Extracted Frames",
            len(semantic_frames)
        )

    with metric3:

        st.metric(
            "Detection Records",
            len(detection_df)
        )

    with metric4:

        st.metric(
            "Detection Frames",
            len(detection_frames)
        )

    st.divider()

    if not semantic_frames and detection_df.empty:

        st.info(
            "Upload and analyse a video to populate "
            "the AURA analytics dashboard."
        )

    else:

        left, right = st.columns(2)

        with left:

            st.markdown("#### Processing Status")

            if analysis_meta:

                st.success(
                    "Video analysis session available."
                )

                st.write(
                    "Successful videos:",
                    analysis_meta.get(
                        "successful_videos",
                        0
                    )
                )

                st.write(
                    "Failed videos:",
                    analysis_meta.get(
                        "failed_videos",
                        0
                    )
                )

                st.write(
                    "Detection errors:",
                    analysis_meta.get(
                        "detection_errors",
                        0
                    )
                )

            else:

                st.info(
                    "No processing metadata available."
                )

        with right:

            st.markdown("#### Visual Search Library")

            st.write(
                "Searchable frames:",
                len(semantic_frames)
            )

            st.write(
                "Annotated detection frames:",
                len(detection_frames)
            )

            st.write(
                "Object observations:",
                len(detection_df)
            )


# ============================================================
# TAB 2 — OBJECT ANALYTICS
# ============================================================

with dashboard_tabs[1]:

    st.subheader("Object Detection Analytics")

    if detection_df.empty:

        st.info(
            "No object observations are available yet."
        )

    else:

        # --------------------------------------------
        # OBJECT FREQUENCY
        # --------------------------------------------

        object_counts = (
            detection_df["Object"]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
        )

        object_counts.columns = [
            "Object",
            "Observations"
        ]

        st.markdown("#### Most Frequently Detected Objects")

        st.bar_chart(
            object_counts.set_index("Object"),
            height=320
        )

        # --------------------------------------------
        # VIDEO DISTRIBUTION
        # --------------------------------------------

        video_counts = (
            detection_df["Video"]
            .fillna("Unknown")
            .value_counts()
            .reset_index()
        )

        video_counts.columns = [
            "Video",
            "Observations"
        ]

        st.markdown("#### Observations by Video")

        st.bar_chart(
            video_counts.set_index("Video"),
            height=280
        )

        # --------------------------------------------
        # CONFIDENCE SUMMARY
        # --------------------------------------------

        confidence_values = pd.to_numeric(
            detection_df["Confidence"],
            errors="coerce"
        ).dropna()

        if not confidence_values.empty:

            st.markdown("#### Model Confidence Summary")

            c1, c2, c3 = st.columns(3)

            with c1:

                st.metric(
                    "Average",
                    f"{confidence_values.mean():.3f}"
                )

            with c2:

                st.metric(
                    "Highest",
                    f"{confidence_values.max():.3f}"
                )

            with c3:

                st.metric(
                    "Lowest",
                    f"{confidence_values.min():.3f}"
                )

        st.caption(
            "Confidence values are model scores, not "
            "guarantees of correctness."
        )


# ============================================================
# TAB 3 — DETECTION RECORDS
# ============================================================

with dashboard_tabs[2]:

    st.subheader("Detection Record Explorer")

    if detection_df.empty:

        st.info(
            "No detection records to display."
        )

    else:

        filter1, filter2 = st.columns(2)

        available_videos = sorted(
            detection_df["Video"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        available_objects = sorted(
            detection_df["Object"]
            .dropna()
            .astype(str)
            .unique()
            .tolist()
        )

        with filter1:

            selected_video = st.selectbox(
                "Filter by video",
                ["All Videos"] + available_videos,
                key="dashboard_video_filter"
            )

        with filter2:

            selected_object = st.selectbox(
                "Filter by object",
                ["All Objects"] + available_objects,
                key="dashboard_object_filter"
            )

        filtered_df = detection_df.copy()

        if selected_video != "All Videos":

            filtered_df = filtered_df[
                filtered_df["Video"]
                == selected_video
            ]

        if selected_object != "All Objects":

            filtered_df = filtered_df[
                filtered_df["Object"]
                == selected_object
            ]

        st.metric(
            "Matching Observations",
            len(filtered_df)
        )

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

        st.download_button(
            "Download Filtered CSV",
            data=filtered_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="aura_filtered_detections.csv",
            mime="text/csv",
            key="dashboard_filtered_csv"
        )



# ============================================================
# TAB 4 — ANNOTATED FRAME GALLERY
# ============================================================

with dashboard_tabs[3]:

    st.subheader("Annotated Detection Gallery")

    if not detection_frames:

        st.info(
            "No annotated detection frames are available. "
            "Frames without detected objects remain in "
            "the searchable Frame Library."
        )

    else:

        gallery_video_names = sorted(
            set(
                safe_text(item.get("video"))
                for item in detection_frames
                if item.get("video")
            )
        )

        selected_gallery_video = st.selectbox(
            "Select video",
            ["All Videos"] + gallery_video_names,
            key="aura_gallery_video_filter"
        )

        filtered_gallery = [
            item for item in detection_frames
            if (
                selected_gallery_video == "All Videos"
                or safe_text(item.get("video"))
                == selected_gallery_video
            )
        ]

        st.write(
            f"{len(filtered_gallery)} annotated frame(s)"
        )

        gallery_columns = st.columns(3)

        for index, item in enumerate(
            filtered_gallery[:MAX_GALLERY_IMAGES]
        ):

            frame_image = item.get("image")

            if frame_image is None:
                frame_image = item.get("frame")

            if not safe_image(frame_image):
                continue

            with gallery_columns[index % 3]:

                st.image(
                    cv2.cvtColor(
                        frame_image,
                        cv2.COLOR_BGR2RGB
                    ),
                    use_container_width=True
                )

                st.caption(
                    safe_text(item.get("video"))
                    + " | "
                    + safe_timestamp(
                        item.get("timestamp")
                    )
                )

                detected_names = [
                    safe_text(
                        obj.get("object")
                        or obj.get("label")
                        or obj.get("class_name")
                    )
                    for obj in safe_list(
                        item.get("objects")
                    )
                    if isinstance(obj, dict)
                ]

                if detected_names:
                    st.caption(
                        "Objects: "
                        + ", ".join(
                            dict.fromkeys(detected_names)
                        )
                    )

        if len(filtered_gallery) > MAX_GALLERY_IMAGES:

            st.caption(
                f"Showing the first {MAX_GALLERY_IMAGES} "
                "frames. Use the video filter to narrow "
                "the gallery."
            )
# ============================================================
# TAB 5 — COMPLETE FRAME LIBRARY
# ============================================================

with dashboard_tabs[4]:

    st.subheader("Searchable Frame Library")

    st.caption(
        "All successfully extracted frames are stored here, "
        "including frames where no objects were detected."
    )

    if not semantic_frames:

        st.info(
            "The searchable frame library is empty."
        )

    else:

        library_videos = sorted(
            set(
                safe_text(item.get("video"))
                for item in semantic_frames
                if item.get("video")
            )
        )

        selected_library_video = st.selectbox(
            "Filter frame library",
            ["All Videos"] + library_videos,
            key="aura_frame_library_filter"
        )

        filtered_library = [

            item for item in semantic_frames

            if (
                selected_library_video == "All Videos"
                or safe_text(item.get("video"))
                == selected_library_video
            )

        ]

        st.metric(
            "Available Frames",
            len(filtered_library)
        )

        library_columns = st.columns(3)

        for index, item in enumerate(
            filtered_library[:MAX_GALLERY_IMAGES]
        ):

            frame_image = item.get("image")

            if not safe_image(frame_image):
                continue

            with library_columns[
                index % 3
            ]:

                st.image(
                    cv2.cvtColor(
                        frame_image,
                        cv2.COLOR_BGR2RGB
                    ),
                    use_container_width=True
                )

                st.caption(
                    safe_text(item.get("video"))
                    + " | "
                    + safe_timestamp(
                        item.get("timestamp")
                    )
                )

        if len(filtered_library) > MAX_GALLERY_IMAGES:

            st.caption(
                f"Showing {MAX_GALLERY_IMAGES} of "
                f"{len(filtered_library)} frames."
            )


# ============================================================
# TAB 6 — REPORTS
# ============================================================

with dashboard_tabs[5]:

    st.subheader("Export Analysis Reports")

    st.write(
        "Generate downloadable records for the current "
        "analysis session."
    )

    if detection_df.empty and not analysis_meta:

        st.info(
            "Process a video before generating reports."
        )

    else:

        report_col1, report_col2 = st.columns(2)

        with report_col1:

            st.markdown("#### CSV Report")

            st.caption(
                "Structured object detection observations."
            )

            st.download_button(
                "Download CSV Report",
                data=create_detection_csv(),
                file_name="HK_AURA_AI_Detection_Report.csv",
                mime="text/csv",
                use_container_width=True,
                key="aura_full_csv_report"
            )

        with report_col2:

            st.markdown("#### PDF Report")

            st.caption(
                "Formatted analysis summary and records."
            )

            try:

                pdf_data = create_pdf_report()

                st.download_button(
                    "Download PDF Report",
                    data=pdf_data,
                    file_name="HK_AURA_AI_Analysis_Report.pdf",
                    mime="application/pdf",
                    use_container_width=True,
                    key="aura_pdf_report"
                )

            except Exception:

                logger.exception(
                    "PDF report generation failed."
                )

                st.error(
                    "PDF generation failed. "
                    "Check the ReportLab installation."
                )

        st.divider()

        st.markdown("#### Report Contents")

        st.write(
            "- Video processing summary"
        )

        st.write(
            "- Extracted frame counts"
        )

        st.write(
            "- Object detection observations"
        )

        st.write(
            "- Model confidence values"
        )


# ============================================================
# END OF PART 3 OF 5
# NEXT: ADVANCED NATURAL-LANGUAGE VISUAL SEARCH
# ============================================================


# ============================================================
# HK HYPERTECH — AURA AI
# PART 4 OF 5 — NATURAL LANGUAGE VISUAL SEARCH
# ============================================================


# ============================================================
# 21. SEARCH RESULT HELPERS
# ============================================================

def get_search_image(result):

    if not isinstance(result, dict):
        return None

    for key in (
        "image",
        "frame",
        "annotated_image",
        "original_frame"
    ):

        image_value = result.get(key)

        if safe_image(image_value):
            return image_value

    nested = result.get("metadata")

    if isinstance(nested, dict):

        for key in (
            "image",
            "frame",
            "annotated_image"
        ):

            image_value = nested.get(key)

            if safe_image(image_value):
                return image_value

    return None


def get_search_results(response):

    if isinstance(response, list):
        return response

    if not isinstance(response, dict):
        return []

    for key in (
        "results",
        "matches",
        "candidates",
        "search_results",
        "ranked_results"
    ):

        value = response.get(key)

        if isinstance(value, list):
            return value

    return []


def get_result_similarity(result):

    return safe_float(
        result.get(
            "semantic_similarity",
            result.get(
                "similarity",
                result.get("score", 0)
            )
        )
    )


def get_result_final_score(result):

    return safe_float(
        result.get(
            "final_score",
            result.get(
                "combined_score",
                get_result_similarity(result)
            )
        )
    )


def get_result_text(result, *keys):

    for key in keys:

        value = result.get(key)

        if value is not None and value != "":

            if isinstance(value, (dict, list)):
                continue

            return safe_text(value)

    return "Not available"


def flatten_search_evidence(result):

    evidence = []

    object_evidence = result.get(
        "object_evidence"
    )

    if isinstance(object_evidence, dict):

        for key, value in object_evidence.items():

            evidence.append(
                f"{safe_text(key)}: {safe_text(value)}"
            )

    elif isinstance(object_evidence, list):

        for item in object_evidence:

            if isinstance(item, dict):

                label = (
                    item.get("object")
                    or item.get("label")
                    or item.get("name")
                )

                if label:

                    evidence.append(
                        safe_text(label)
                    )

            else:

                evidence.append(
                    safe_text(item)
                )

    elif isinstance(object_evidence, str):

        evidence.append(object_evidence)

    return evidence


def build_search_export_rows(results):

    export_rows = []

    for rank, result in enumerate(
        results,
        start=1
    ):

        if not isinstance(result, dict):
            continue

        export_rows.append({

            "Rank": rank,

            "Video": get_result_text(
                result,
                "video",
                "video_name",
                "filename"
            ),

            "Timestamp": get_result_text(
                result,
                "timestamp",
                "time"
            ),

            "Frame": get_result_text(
                result,
                "frame_index",
                "frame_number",
                "frame"
            ),

            "Semantic Similarity": (
                get_result_similarity(result)
            ),

            "Final Score": (
                get_result_final_score(result)
            ),

            "Object Evidence": "; ".join(
                flatten_search_evidence(result)
            ),

            "Posture": get_result_text(
                result,
                "posture",
                "posture_label"
            ),

            "Activity": get_result_text(
                result,
                "activity",
                "activity_label"
            )

        })

    return export_rows


# ============================================================
# 22. SEARCH ENGINE CONNECTION CHECK
# ============================================================

SEARCH_ENGINE_READY = callable(
    globals().get("unified_visual_search")
)

SEMANTIC_FRAMES_AVAILABLE = (
    len(
        safe_list(
            st.session_state.get("semantic_frames")
        )
    ) > 0
)


# ============================================================
# 23. SEARCH INTERFACE
# ============================================================

st.divider()

st.header("AURA Intelligence Search")

st.caption(
    "Describe what you want to find. AURA searches "
    "the frames extracted from your uploaded videos "
    "and ranks possible visual matches."
)

st.markdown(
    """
    **Example searches**

    - A person wearing a red shirt
    - A person carrying a backpack
    - A car near a parked motorcycle
    - Two people standing together
    - A person sitting near a vehicle
    - A person walking across a room
    """
)

if not SEARCH_ENGINE_READY:

    st.error(
        "The unified visual search engine is not connected. "
        "Check the search_engine.py module."
    )

elif not SEMANTIC_FRAMES_AVAILABLE:

    st.info(
        "Upload and process videos first. "
        "AURA needs extracted frames before it can search."
    )

else:

    search_query = st.text_input(
        "Describe the visual content",
        placeholder=(
            "Example: person wearing a dark shirt "
            "carrying a backpack"
        ),
        key="aura_natural_language_query"
    )

    search_col1, search_col2 = st.columns(2)

    with search_col1:

        maximum_results = st.selectbox(
            "Maximum results",
            [5, 10, 20, 30, 50, 100],
            index=2,
            key="aura_search_max_results"
        )

    with search_col2:

        minimum_similarity = st.slider(
            "Minimum similarity",
            min_value=0.0,
            max_value=1.0,
            value=0.10,
            step=0.05,
            key="aura_search_minimum_similarity",
            help=(
                "This filters candidates using the "
                "search engine's similarity score. "
                "It is not a probability."
            )
        )

    run_search = st.button(
        "Search Uploaded Videos",
        type="primary",
        use_container_width=True,
        key="aura_execute_visual_search"
    )

    if run_search:

        if not search_query.strip():

            st.warning(
                "Enter a visual description first."
            )

        else:

            current_frames = safe_list(
                st.session_state.get(
                    "semantic_frames"
                )
            )

            if not current_frames:

                st.warning(
                    "No searchable frames are available."
                )

            else:

                with st.spinner(
                    "AURA is analysing candidate frames..."
                ):

                    try:

                        search_response = (
                            unified_visual_search(
                                search_query.strip(),
                                frames=current_frames,
                                maximum_results=int(
                                    maximum_results
                                ),
                                minimum_similarity=float(
                                    minimum_similarity
                                )
                            )
                        )

                        search_results = (
                            get_search_results(
                                search_response
                            )
                        )

                        st.session_state[
                            "semantic_search_results"
                        ] = search_results

                        st.session_state[
                            "semantic_results"
                        ] = search_results

                        st.session_state[
                            "semantic_search_error"
                        ] = None

                        st.session_state[
                            "semantic_last_query"
                        ] = search_query.strip()

                        st.session_state[
                            "last_query_plan"
                        ] = (
                            search_response.get(
                                "query_plan",
                                {}
                            )
                            if isinstance(
                                search_response,
                                dict
                            )
                            else {}
                        )

                    except Exception as error:

                        logger.exception(
                            "Visual search failed."
                        )

                        st.session_state[
                            "semantic_search_results"
                        ] = []

                        st.session_state[
                            "semantic_search_error"
                        ] = safe_text(error)

                st.rerun()


# ============================================================
# 24. DISPLAY SEARCH RESULTS
# ============================================================

saved_search_results = safe_list(
    st.session_state.get(
        "semantic_search_results"
    )
)

saved_search_query = safe_text(
    st.session_state.get(
        "semantic_last_query"
    )
)

saved_search_error = st.session_state.get(
    "semantic_search_error"
)

if saved_search_error:

    st.error(
        "Visual search could not be completed. "
        "Check the search engine connection and logs."
    )

elif saved_search_query:

    st.divider()

    st.subheader("Ranked Search Results")

    st.write(
        "Query:",
        saved_search_query
    )

    if not saved_search_results:

        st.warning(
            "No matching candidates were returned. "
            "Try a simpler or more descriptive query."
        )

    else:

        st.success(
            f"{len(saved_search_results)} "
            "candidate frame(s) returned."
        )

        # --------------------------------------------
        # RESULT SUMMARY
        # --------------------------------------------

        result_scores = [

            get_result_final_score(result)

            for result in saved_search_results

            if isinstance(result, dict)

        ]

        summary_a, summary_b = st.columns(2)

        with summary_a:

            st.metric(
                "Candidates",
                len(saved_search_results)
            )

        with summary_b:

            if result_scores:

                st.metric(
                    "Highest Final Score",
                    f"{max(result_scores):.4f}"
                )

        # --------------------------------------------
        # INDIVIDUAL RESULT CARDS
        # --------------------------------------------

        for rank, result in enumerate(
            saved_search_results,
            start=1
        ):

            if not isinstance(result, dict):
                continue

            video_name = get_result_text(
                result,
                "video",
                "video_name",
                "filename"
            )

            timestamp = get_result_text(
                result,
                "timestamp",
                "time"
            )

            frame_number = get_result_text(
                result,
                "frame_index",
                "frame_number"
            )

            semantic_score = (
                get_result_similarity(result)
            )

            final_score = (
                get_result_final_score(result)
            )

            result_image = get_search_image(
                result
            )

            with st.container(border=True):

                st.markdown(
                    f"**Result #{rank}**"
                )

                image_col, details_col = st.columns(
                    [1, 1.5]
                )

                with image_col:

                    if safe_image(result_image):

                        st.image(
                            cv2.cvtColor(
                                result_image,
                                cv2.COLOR_BGR2RGB
                            ),
                            use_container_width=True
                        )

                    else:

                        st.info(
                            "Preview image unavailable."
                        )

                with details_col:

                    st.write(
                        "**Video:**",
                        video_name
                    )

                    st.write(
                        "**Timestamp:**",
                        timestamp
                    )

                    st.write(
                        "**Frame:**",
                        frame_number
                    )

                    st.write(
                        "**Semantic similarity:**",
                        f"{semantic_score:.4f}"
                    )

                    st.write(
                        "**Final score:**",
                        f"{final_score:.4f}"
                    )

                    st.caption(
                        "Scores are ranking signals, "
                        "not probabilities."
                    )

                # ------------------------------------
                # EVIDENCE DETAILS
                # ------------------------------------

                with st.expander(
                    "View visual evidence and analysis"
                ):

                    object_evidence = (
                        flatten_search_evidence(
                            result
                        )
                    )

                    if object_evidence:

                        st.markdown(
                            "**Object evidence returned**"
                        )

                        for evidence in object_evidence:

                            st.write(
                                "- " + evidence
                            )

                    else:

                        st.write(
                            "No separate object evidence "
                            "was returned for this candidate."
                        )

                    posture = result.get(
                        "posture"
                    )

                    activity = result.get(
                        "activity"
                    )

                    relationships = result.get(
                        "relationships"
                    )

                    temporal = result.get(
                        "temporal_analysis"
                    )

                    if posture is not None:

                        st.markdown(
                            "**Posture analysis**"
                        )

                        if isinstance(posture, dict):

                            st.json(
                                safe_dict(posture)
                            )

                        else:

                            st.write(
                                safe_text(posture)
                            )

                    if activity is not None:

                        st.markdown(
                            "**Activity analysis**"
                        )

                        if isinstance(activity, dict):

                            st.json(
                                safe_dict(activity)
                            )

                        else:

                            st.write(
                                safe_text(activity)
                            )

                    if relationships is not None:

                        st.markdown(
                            "**Spatial relationship analysis**"
                        )

                        if isinstance(
                            relationships,
                            (dict, list)
                        ):

                            st.json(
                                relationships
                            )

                        else:

                            st.write(
                                safe_text(relationships)
                            )

                    if temporal is not None:

                        st.markdown(
                            "**Temporal information**"
                        )

                        st.json(
                            safe_dict(temporal)
                        )

                    st.caption(
                        "Visual similarity and geometric "
                        "estimates do not independently prove "
                        "identity, physical interaction, "
                        "ownership or real-world events."
                    )


# ============================================================
# 25. SEARCH RESULT CSV EXPORT
# ============================================================

if saved_search_results:

    st.divider()

    st.subheader("Export Search Results")

    export_rows = build_search_export_rows(
        saved_search_results
    )

    if export_rows:

        export_df = pd.DataFrame(
            export_rows
        )

        st.download_button(
            "Download Search Results CSV",
            data=export_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="HK_AURA_AI_Search_Results.csv",
            mime="text/csv",
            use_container_width=True,
            key="aura_search_results_csv"
        )

        with st.expander(
            "Preview exported search records"
        ):

            st.dataframe(
                export_df,
                use_container_width=True,
                hide_index=True
            )


# ============================================================
# 26. SEARCH ENGINE CAPABILITY NOTES
# ============================================================

with st.expander(
    "How AURA visual search works"
):

    st.markdown(
        """
        **1. Frame extraction**

        Uploaded videos are sampled into individual frames.

        **2. Semantic retrieval**

        The semantic search engine compares your text
        description with visual frame representations.

        **3. Candidate ranking**

        The unified search engine can combine available
        visual and analysis signals to rank candidate frames.

        **4. Evidence review**

        Returned object, posture and spatial information
        can help review a candidate.

        **Important limitations**

        - Results are limited to videos uploaded into this session.
        - Similarity scores are not probabilities.
        - Colour estimates may be affected by lighting.
        - Posture and activity estimates may be uncertain.
        - Spatial proximity does not prove physical interaction.
        - AURA does not identify a person's real-world identity.
        - Results should be reviewed against the original footage.
        """
    )


# ============================================================
# END OF PART 4 OF 5
# NEXT: AURA ASSISTANT, DIAGNOSTICS & FINAL UI
# ============================================================




# ============================================================
# HK HYPERTECH — AURA AI
# PART 5 OF 5 — ASSISTANT, DIAGNOSTICS & FINAL UI
# ============================================================


# ============================================================
# 27. AURA ASSISTANT HELPERS
# ============================================================

def prepare_assistant_frames(maximum=100):

    frames = safe_list(
        st.session_state.get("semantic_frames")
    )

    if not frames:

        frames = safe_list(
            st.session_state.get("aura_frames")
        )

    return frames[:maximum]



def call_aura_assistant(question, frames):

    assistant_function = globals().get("ask_aura")

    if not callable(assistant_function):
        raise RuntimeError(
            "AURA Assistant function is unavailable."
        )

    import inspect

    try:
        signature = inspect.signature(assistant_function)

    except (ValueError, TypeError) as error:
        logger.warning(
            "Assistant signature unavailable: %s",
            error
        )
        return assistant_function(question)

    parameters = signature.parameters

    accepts_kwargs = any(
        parameter.kind == inspect.Parameter.VAR_KEYWORD
        for parameter in parameters.values()
    )

    frame_parameter = next(
        (
            candidate
            for candidate in (
                "frames",
                "video_frames",
                "images",
                "context_frames"
            )
            if candidate in parameters
        ),
        None
    )

    kwargs = {}

    if frame_parameter:
        kwargs[frame_parameter] = frames

    elif accepts_kwargs:
        kwargs["frames"] = frames

    return assistant_function(question, **kwargs)
    


# ============================================================
# 28. AURA AI ASSISTANT INTERFACE
# ============================================================

st.divider()

st.header("AURA AI Assistant")

st.caption(
    "Ask questions about the visual analysis and "
    "the footage processed in this session."
)

if not AURA_BRAIN_AVAILABLE:

    st.warning(
        "AURA Assistant module is unavailable. "
        "Check aura_brain.py and its dependencies."
    )

else:

    assistant_question = st.text_area(
        "Ask AURA",
        placeholder=(
            "Example: Summarise the visual observations "
            "from my uploaded videos."
        ),
        height=110,
        key="aura_assistant_question_input"
    )

    assistant_frames = prepare_assistant_frames(
        maximum=100
    )

    st.caption(
        f"Available visual context: "
        f"{len(assistant_frames)} extracted frames."
    )

    ask_button = st.button(
        "Ask AURA Assistant",
        type="primary",
        use_container_width=True,
        key="aura_assistant_submit"
    )

    if ask_button:

        if not assistant_question.strip():

            st.warning(
                "Enter a question first."
            )

        else:

            with st.spinner(
                "AURA Assistant is preparing a response..."
            ):

                try:

                    assistant_response = (
                        call_aura_assistant(
                            assistant_question.strip(),
                            assistant_frames
                        )
                    )

                    st.session_state[
                        "assistant_result"
                    ] = assistant_response

                    st.session_state[
                        "assistant_question"
                    ] = assistant_question.strip()

                except Exception as error:

                    logger.exception(
                        "AURA Assistant request failed."
                    )

                    st.session_state[
                        "assistant_result"
                    ] = None

                    st.error(
                        "AURA Assistant could not complete "
                        "the request. Check its module "
                        "configuration and logs."
                    )

    saved_assistant_result = st.session_state.get(
        "assistant_result"
    )

    if saved_assistant_result is not None:

        st.divider()

        st.subheader("AURA Response")

        previous_question = safe_text(
            st.session_state.get(
                "assistant_question"
            )
        )

        if previous_question:

            st.markdown(
                "**Question:** "
                + previous_question
            )

        with st.container(border=True):

            render_assistant_response(
                saved_assistant_result
            )

    with st.expander(
        "Assistant capabilities and limitations"
    ):

        st.markdown(
            """
            AURA Assistant can use the connected assistant
            module to respond to questions and, where
            supported, use extracted video-frame context.

            Its answers depend on the underlying model,
            the available frame context and the quality
            of the uploaded footage.

            Assistant responses are not independent proof
            of an event, identity or relationship.
            """ 
        )


# ============================================================
# 29. MODULE DIAGNOSTICS
# ============================================================

st.divider()

st.header("Platform Diagnostics")

st.caption(
    "Review connected modules and session health."
)

with st.expander(
    "View module connection status"
):

    module_checks = [

        (
            "Object Detection",
            globals().get(
                "AI_AVAILABLE",
                False
            )
        ),

        (
            "Semantic Search",
            globals().get(
                "SEMANTIC_AVAILABLE",
                False
            )
        ),

        (
            "Unified Visual Search",
            callable(
                globals().get(
                    "unified_visual_search"
                )
            )
        ),

        (
            "AURA Assistant",
            globals().get(
                "AURA_BRAIN_AVAILABLE",
                False
            )
        )

    ]

    for module_name, available in module_checks:

        if available:

            st.success(
                f"{module_name}: Connected"
            )

        else:

            st.warning(
                f"{module_name}: Not connected"
            )

    st.caption(
        "Connection status indicates module availability. "
        "It does not guarantee successful inference "
        "for every input."
    )


# ============================================================
# 30. OPTIONAL ENGINE STATUS
# ============================================================

with st.expander(
    "Advanced engine status"
):

    try:

        import importlib

        search_module = importlib.import_module(
            "search_engine"
        )

        status_function = getattr(
            search_module,
            "search_engine_status",
            None
        )

        if callable(status_function):

            engine_status = status_function()

            if isinstance(engine_status, dict):

                st.json(
                    safe_dict(engine_status)
                )

            else:

                st.write(engine_status)

        else:

            st.info(
                "No search_engine_status() function "
                "is exposed by the current module."
            )

    except Exception:

        logger.exception(
            "Engine diagnostics unavailable."
        )

        st.warning(
            "Advanced engine status could not be loaded."
        )


# ============================================================
# 31. SESSION HEALTH
# ============================================================

with st.expander(
    "Session statistics"
):

    session_statistics = {

        "Object observations": len(
            safe_list(
                st.session_state.get(
                    "aura_rows"
                )
            )
        ),

        "Annotated frames": len(
            safe_list(
                st.session_state.get(
                    "aura_frames"
                )
            )
        ),

        "Searchable frames": len(
            safe_list(
                st.session_state.get(
                    "semantic_frames"
                )
            )
        ),

        "Search results": len(
            safe_list(
                st.session_state.get(
                    "semantic_search_results"
                )
            )
        ),

        "Processing completed": bool(
            st.session_state.get(
                "processing_complete",
                False
            )
        )

    }

    for label, value in session_statistics.items():

        st.write(
            f"**{label}:** {value}"
        )


# ============================================================
# 32. SESSION MANAGEMENT
# ============================================================

st.divider()

st.header("Session Management")

st.caption(
    "Clear the current analysis session when you want "
    "to begin a fresh analysis."
)

reset_col1, reset_col2 = st.columns(2)

with reset_col1:

    clear_results = st.button(
        "Clear Analysis Results",
        use_container_width=True,
        key="aura_clear_results"
    )

with reset_col2:

    reset_session = st.button(
        "Reset Entire Session",
        use_container_width=True,
        key="aura_reset_session"
    )


if clear_results:

    clear_keys = [

        "aura_rows",
        "aura_frames",
        "semantic_frames",
        "semantic_results",
        "semantic_search_results",
        "semantic_search_error",
        "semantic_last_query",
        "analysis_meta",
        "last_query_plan",
        "assistant_result",
        "assistant_question",
        "processing_complete"

    ]
elif key == "aura_diagnostic_results":
    st.session_state[key] = []

    for key in clear_keys:

        if key in st.session_state:

            if key == "aura_rows":
                st.session_state[key] = []

            elif key == "aura_frames":
                st.session_state[key] = []

            elif key == "semantic_frames":
                st.session_state[key] = []

            elif key == "semantic_results":
                st.session_state[key] = []

            elif key == "semantic_search_results":
                st.session_state[key] = []

            elif key == "semantic_search_error":
                st.session_state[key] = None

            elif key == "semantic_last_query":
                st.session_state[key] = ""

            elif key == "analysis_meta":
                st.session_state[key] = {}

            elif key == "last_query_plan":
                st.session_state[key] = {}

            elif key == "assistant_result":
                st.session_state[key] = None

            elif key == "assistant_question":
                st.session_state[key] = ""

            elif key == "processing_complete":
                st.session_state[key] = False

    st.success(
        "Analysis results cleared."
    )

    st.rerun()


if reset_session:

    st.session_state.clear()

    st.rerun()


# ============================================================
# 33. PROFESSIONAL FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        padding:24px 10px;
        border-radius:14px;
        background:linear-gradient(
            135deg,
            rgba(20,35,70,0.85),
            rgba(8,15,32,0.95)
        );
        border:1px solid rgba(100,140,210,0.18);
    ">

        <div style="
            font-size:22px;
            font-weight:800;
            letter-spacing:2px;
            color:#EAF2FF;
        ">
            HK HYPERTECH
        </div>

        <div style="
            font-size:18px;
            font-weight:700;
            color:#8CB8FF;
            margin-top:5px;
        ">
            AURA AI
        </div>

        <div style="
            font-size:12px;
            color:#A8B8D0;
            margin-top:8px;
        ">
            One Vision. One Intelligence.
        </div>

        <div style="
            font-size:10px;
            color:#71839F;
            margin-top:14px;
        ">
            PROFESSIONAL VISUAL ANALYSIS PLATFORM
            | VERSION 10.0
        </div>

    </div>
    """,
    unsafe_allow_html=True
)

st.caption(
    "Use only footage you have permission to analyse. "
    "Automated results may be incomplete or inaccurate "
    "and should be reviewed by a person."
)


# ============================================================
# END OF PART 5 OF 5
# END OF HK AURA AI STREAMLIT APPLICATION
# ============================================================
# ============================================================
# 29. HK AURA AI — FEATURE HEALTH CHECK
# ============================================================

st.divider()

st.header("AURA System Diagnostics")

st.caption(
    "Run actual checks on the available AURA features."
)

if st.button(
    "Run Complete Feature Health Check",
    type="primary",
    use_container_width=True,
    key="aura_run_diagnostics"
):

    checks = []

    def add_check(name, status, details):
        checks.append({
            "Feature": name,
            "Status": status,
            "Details": str(details)
        })

    # --------------------------------------------
    # 1. VIDEO UPLOAD
    # --------------------------------------------

    videos = safe_list(uploaded_videos)

    add_check(
        "Video Upload",
        "PASS" if videos else "WARN",
        f"{len(videos)} uploaded video(s)"
    )

    # --------------------------------------------
    # 2. VIDEO PROCESSING
    # --------------------------------------------

    meta = safe_dict(
        st.session_state.get("analysis_meta")
    )

    if meta:
        successful = meta.get(
            "successful_videos", 0
        )

        failed = meta.get(
            "failed_videos", 0
        )

        add_check(
            "Video Processing",
            "PASS" if successful > 0 else "FAIL",
            f"{successful} successful, {failed} failed"
        )
    else:
        add_check(
            "Video Processing",
            "WARN",
            "No completed analysis session found."
        )

    # --------------------------------------------
    # 3. OBJECT DETECTION
    # --------------------------------------------

    detector = globals().get(
        "detect_frame_objects"
    )

    frames = safe_list(
        st.session_state.get("semantic_frames")
    )

    if not AI_AVAILABLE:
        add_check(
            "Object Detection",
            "WARN",
            "Detection engine is unavailable."
        )

    elif not callable(detector):
        add_check(
            "Object Detection",
            "FAIL",
            "Detection function is missing."
        )

    elif not frames:
        add_check(
            "Object Detection",
            "WARN",
            "No frame available for testing."
        )

    else:
        try:
            sample = frames[0]

            sample_image = (
                sample.get("image")
                if isinstance(sample, dict)
                else None
            )

            if sample_image is None and isinstance(sample, dict):
                sample_image = sample.get("frame")

            if not safe_image(sample_image):
                raise ValueError(
                    "No valid test frame found."
                )

            detection_output = detector(
                sample_image,
                confidence
            )

            if (
                isinstance(detection_output, tuple)
                and len(detection_output) == 3
            ):
                _, detection_success, detection_error = (
                    detection_output
                )

                add_check(
                    "Object Detection",
                    "PASS" if detection_success else "FAIL",
                    (
                        "Test inference completed."
                        if detection_success
                        else safe_text(detection_error)
                    )
                )
            else:
                add_check(
                    "Object Detection",
                    "WARN",
                    "Unexpected detection response format."
                )

        except Exception as error:
            add_check(
                "Object Detection",
                "FAIL",
                safe_text(error)
            )

    # --------------------------------------------
    # 4. SEMANTIC SEARCH
    # --------------------------------------------

    search_function = globals().get(
        "unified_visual_search"
    )

    if not callable(search_function):
        add_check(
            "Semantic Search",
            "FAIL",
            "Search function unavailable."
        )

    elif not frames:
        add_check(
            "Semantic Search",
            "WARN",
            "No searchable frames available."
        )

    else:
        try:
            response = search_function(
                "person",
                frames=frames[:10],
                maximum_results=3,
                minimum_similarity=0.0
            )

            if response is None:
                raise RuntimeError(
                    "Search returned no response."
                )

            results = get_search_results(response)

            add_check(
                "Semantic Search",
                "PASS",
                f"Search executed; {len(results)} result(s)."
            )

        except Exception as error:
            add_check(
                "Semantic Search",
                "FAIL",
                safe_text(error)
            )

    # --------------------------------------------
    # 5. FRAME GALLERY
    # --------------------------------------------

    gallery_frames = safe_list(
        st.session_state.get("aura_frames")
    )

    valid_gallery = sum(
        1
        for item in gallery_frames
        if isinstance(item, dict)
        and safe_image(
            item.get("image")
            if item.get("image") is not None
            else item.get("frame")
        )
    )

    add_check(
        "Frame Gallery",
        "PASS" if valid_gallery else "WARN",
        f"{valid_gallery} valid annotated frame(s)."
    )

    # --------------------------------------------
    # 6. FRAME LIBRARY
    # --------------------------------------------

    valid_library = sum(
        1
        for item in frames
        if isinstance(item, dict)
        and safe_image(
            item.get("image")
            if item.get("image") is not None
            else item.get("frame")
        )
    )

    add_check(
        "Frame Library",
        "PASS" if valid_library else "WARN",
        f"{valid_library} valid searchable frame(s)."
    )

    # --------------------------------------------
    # 7. CSV EXPORT
    # --------------------------------------------

    try:
        csv_output = create_detection_csv()

        add_check(
            "CSV Export",
            "PASS" if isinstance(csv_output, bytes) else "FAIL",
            f"{len(csv_output)} bytes generated."
        )

    except Exception as error:
        add_check(
            "CSV Export",
            "FAIL",
            safe_text(error)
        )

    # --------------------------------------------
    # 8. PDF EXPORT
    # --------------------------------------------

    try:
        pdf_output = create_pdf_report()

        pdf_valid = (
            isinstance(pdf_output, bytes)
            and pdf_output.startswith(b"%PDF")
        )

        add_check(
            "PDF Export",
            "PASS" if pdf_valid else "FAIL",
            (
                f"{len(pdf_output)} bytes generated."
                if pdf_valid
                else "Invalid PDF output."
            )
        )

    except Exception as error:
        add_check(
            "PDF Export",
            "FAIL",
            safe_text(error)
        )

    # --------------------------------------------
    # 9. SEARCH RESULT EXPORT
    # --------------------------------------------

    try:
        saved_results = safe_list(
            st.session_state.get(
                "semantic_search_results"
            )
        )

        export_rows = build_search_export_rows(
            saved_results
        )

        add_check(
            "Search CSV Export",
            "PASS",
            f"{len(export_rows)} export record(s) prepared."
        )

    except Exception as error:
        add_check(
            "Search CSV Export",
            "FAIL",
            safe_text(error)
        )

    # --------------------------------------------
    # 10. AURA ASSISTANT
    # --------------------------------------------

    assistant_function = globals().get("ask_aura")

    if not AURA_BRAIN_AVAILABLE:
        add_check(
            "AURA Assistant",
            "WARN",
            "Assistant module unavailable."
        )

    elif not callable(assistant_function):
        add_check(
            "AURA Assistant",
            "FAIL",
            "Assistant function missing."
        )

    else:
        try:
            assistant_test = call_aura_assistant(
                "Reply with a short system test confirmation.",
                prepare_assistant_frames(maximum=3)
            )

            add_check(
                "AURA Assistant",
                "PASS" if assistant_test is not None else "FAIL",
                "Assistant returned a response."
                if assistant_test is not None
                else "Assistant returned an empty response."
            )

        except Exception as error:
            add_check(
                "AURA Assistant",
                "FAIL",
                safe_text(error)
            )

    # --------------------------------------------
    # 11. MULTI-VIDEO PROCESSING
    # --------------------------------------------

    if meta.get("total_videos", 0) >= 2:
        multi_success = (
            meta.get("successful_videos", 0) >= 2
        )

        add_check(
            "Multi-video Processing",
            "PASS" if multi_success else "WARN",
            "Multiple videos processed."
            if multi_success
            else "Multiple videos were not all processed successfully."
        )
    else:
        add_check(
            "Multi-video Processing",
            "WARN",
            "Upload and process at least two videos to verify this feature."
        )

    # --------------------------------------------
    # SAVE DIAGNOSTIC RESULTS
    # --------------------------------------------

    st.session_state[
        "aura_diagnostic_results"
    ] = checks


# ============================================================
# 30. DISPLAY DIAGNOSTIC RESULTS
# ============================================================

diagnostic_results = safe_list(
    st.session_state.get(
        "aura_diagnostic_results"
    )
)

if diagnostic_results:

    diagnostic_df = pd.DataFrame(
        diagnostic_results
    )

    passed = sum(
        item["Status"] == "PASS"
        for item in diagnostic_results
    )

    failed = sum(
        item["Status"] == "FAIL"
        for item in diagnostic_results
    )

    warnings = sum(
        item["Status"] == "WARN"
        for item in diagnostic_results
    )

    st.subheader("Diagnostic Results")

    col1, col2, col3 = st.columns(3)

    col1.metric("Passed", passed)
    col2.metric("Failed", failed)
    col3.metric("Warnings", warnings)

    st.dataframe(
        diagnostic_df,
        use_container_width=True,
        hide_index=True
    )

    if failed == 0 and warnings == 0:
        st.success(
            "All executed feature checks passed."
        )
    elif failed > 0:
        st.error(
            "Some features failed. Review the diagnostic details."
        )
    else:
        st.warning(
            "Some features need additional testing."
        )


