# ============================================================
# HK HYPERTECH — AURA AI
# CENTRAL STREAMLIT APPLICATION
# VERSION 8.0
# ============================================================

from __future__ import annotations

import os
import re
import cv2
import html
import math
import tempfile
import logging

import numpy as np
import pandas as pd
import streamlit as st

from io import BytesIO
from datetime import datetime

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
# LOGGING
# ============================================================

logger = logging.getLogger("HK_AURA_STREAMLIT")


# ============================================================
# PAGE CONFIGURATION
# ============================================================

st.set_page_config(
    page_title="HK AURA AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)


# ============================================================
# VISUAL THEME
# ============================================================

try:
    from visual_theme import (
        apply_theme,
        render_brand_header
    )

    apply_theme()
    THEME_AVAILABLE = True
    THEME_ERROR = None

except Exception as error:

    THEME_AVAILABLE = False
    THEME_ERROR = str(error)


try:
    from aura_fx import (
        apply_aura_fx,
        render_aura_scanner
    )

    apply_aura_fx()
    FX_AVAILABLE = True
    FX_ERROR = None

except Exception as error:

    FX_AVAILABLE = False
    FX_ERROR = str(error)


try:
    from ui_components import (
        render_section_header,
        render_status,
        render_info_card,
        render_metric_cards,
        render_empty_state,
        render_image_caption
    )

    UI_COMPONENTS_AVAILABLE = True
    UI_COMPONENTS_ERROR = None

except Exception as error:

    UI_COMPONENTS_AVAILABLE = False
    UI_COMPONENTS_ERROR = str(error)


# ============================================================
# AURA ASSISTANT CONNECTION
# ============================================================

try:

    from aura_brain import (
        ask_aura,
        inspect_with_aura
    )

    AURA_BRAIN_AVAILABLE = True
    AURA_BRAIN_ERROR = None

except Exception as error:

    ask_aura = None
    inspect_with_aura = None

    AURA_BRAIN_AVAILABLE = False
    AURA_BRAIN_ERROR = str(error)


# ============================================================
# OBJECT DETECTION CONNECTION
# ============================================================

try:

    from object_detection import detect_objects

    AI_AVAILABLE = True
    AI_ERROR = None

except Exception as error:

    detect_objects = None

    AI_AVAILABLE = False
    AI_ERROR = str(error)


# ============================================================
# SEMANTIC SEARCH CONNECTION
# ============================================================

try:

    from semantic_search import (
        search_video_frames,
        get_required_object_groups
    )

    SEMANTIC_MODULE_AVAILABLE = True
    SEMANTIC_MODULE_ERROR = None

except Exception as error:

    search_video_frames = None
    get_required_object_groups = None

    SEMANTIC_MODULE_AVAILABLE = False
    SEMANTIC_MODULE_ERROR = str(error)


# ============================================================
# UNIFIED SEARCH ENGINE CONNECTION
# ============================================================

try:

    from search_engine import (
        unified_visual_search
    )

    SEARCH_ENGINE_AVAILABLE = True
    SEARCH_ENGINE_ERROR = None

except Exception as error:

    unified_visual_search = None

    SEARCH_ENGINE_AVAILABLE = False
    SEARCH_ENGINE_ERROR = str(error)


SEMANTIC_AVAILABLE = (
    SEMANTIC_MODULE_AVAILABLE
    and SEARCH_ENGINE_AVAILABLE
)


SEMANTIC_ERROR = (
    SEMANTIC_MODULE_ERROR
    or SEARCH_ENGINE_ERROR
)


# ============================================================
# SUPPORTING INTELLIGENCE MODULES
# ============================================================

OPTIONAL_MODULES = {}


def connect_optional_module(module_name, function_name):

    try:

        module = __import__(
            module_name,
            fromlist=[function_name]
        )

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


# ============================================================
# APPLICATION CONSTANTS
# ============================================================

APP_NAME = "HK AURA AI"

APP_VERSION = "8.0"

TAGLINE = "One Vision. One Intelligence."

DESCRIPTION = (
    "AI-powered visual analysis and "
    "video information retrieval."
)

SUPPORTED_VIDEO_TYPES = [
    "mp4",
    "mov",
    "avi"
]

MAX_GALLERY_IMAGES = 12

MAX_DETAILED_VERIFICATION_FRAMES = 200


# ============================================================
# SAFE DATA HELPERS
# ============================================================

def safe_float(value, default=0.0):

    try:

        number = float(value)

        if math.isfinite(number):
            return number

        return default

    except (TypeError, ValueError, OverflowError):

        return default


def safe_text(value, default=""):

    if value is None:
        return default

    try:
        return str(value)

    except Exception:
        return default


def safe_list(value):

    return value if isinstance(value, list) else []


def safe_dict(value):

    return value if isinstance(value, dict) else {}


def safe_timestamp(value):

    if value is None:
        return "Unknown"

    try:

        number = float(value)

        if math.isfinite(number):
            return f"{number:.2f} s"

    except (TypeError, ValueError):
        pass

    return safe_text(value, "Unknown")


# ============================================================
# FRAME ANNOTATION
# ============================================================

def annotate_frame(frame, detections):

    if frame is None:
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

            score = safe_float(
                item.get("confidence")
            )

            box = item.get("box")

            if not isinstance(box, (list, tuple)):
                continue

            if len(box) != 4:
                continue

            x1, y1, x2, y2 = map(int, box)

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
                (0, 255, 0),
                2
            )

            cv2.putText(
                annotated,
                f"{label} {score:.2f}",
                (x1, max(20, y1 - 10)),
                cv2.FONT_HERSHEY_SIMPLEX,
                0.6,
                (0, 255, 0),
                2
            )

        except Exception:

            logger.debug(
                "Skipping invalid detection annotation.",
                exc_info=True
            )

    return annotated


# ============================================================
# FRAME RESIZING
# ============================================================

def resize_frame(frame, max_width=640):

    if frame is None:
        return None

    if not isinstance(frame, np.ndarray):
        return None

    if frame.size == 0:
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


# ============================================================
# OBJECT DETECTION NORMALIZATION
# ============================================================

def unique_object_detections(detections):

    unique_objects = {}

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

        score = safe_float(
            item.get("confidence")
        )

        if (
            label not in unique_objects
            or score > unique_objects[label]
        ):

            unique_objects[label] = score

    return unique_objects


# ============================================================
# PDF REPORT GENERATOR
# ============================================================

def create_pdf(data, summary):

    data = (
        data.copy()
        if isinstance(data, pd.DataFrame)
        else pd.DataFrame()
    )

    summary = (
        summary.copy()
        if isinstance(summary, pd.DataFrame)
        else pd.DataFrame()
    )

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="HK AURA AI Analysis Report",
        author="HK HYPERTECH"
    )

    styles = getSampleStyleSheet()

    title_style = ParagraphStyle(
        "AuraTitle",
        parent=styles["Title"],
        fontSize=23,
        leading=28,
        textColor=colors.HexColor("#17365D"),
        alignment=TA_CENTER,
        spaceAfter=5
    )

    tagline_style = ParagraphStyle(
        "AuraTagline",
        parent=styles["Normal"],
        fontSize=10,
        leading=14,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#555555"),
        spaceAfter=5
    )

    section_style = ParagraphStyle(
        "AuraSection",
        parent=styles["Heading2"],
        fontSize=13,
        leading=17,
        textColor=colors.HexColor("#17365D"),
        spaceBefore=8,
        spaceAfter=9
    )

    cell_style = ParagraphStyle(
        "AuraCell",
        parent=styles["Normal"],
        fontSize=7.5,
        leading=9
    )

    header_style = ParagraphStyle(
        "AuraHeader",
        parent=styles["Normal"],
        fontSize=8,
        leading=10,
        textColor=colors.white,
        alignment=TA_CENTER
    )

    elements = [
        Paragraph(APP_NAME, title_style),
        Paragraph(TAGLINE, tagline_style),
        Paragraph(
            "AI-Powered Visual Analysis Report",
            tagline_style
        ),
        Paragraph(
            "Generated: "
            + datetime.now().strftime(
                "%d %B %Y, %I:%M %p"
            ),
            tagline_style
        )
    ]

    total_records = len(data)

    total_videos = (
        data["Video"].nunique()
        if "Video" in data.columns and not data.empty
        else 0
    )

    total_categories = (
        data["Object"].nunique()
        if "Object" in data.columns and not data.empty
        else 0
    )

    overview = [
        [
            "Total Observations",
            "Videos Analysed",
            "Object Categories"
        ],
        [
            str(total_records),
            str(total_videos),
            str(total_categories)
        ]
    ]

    overview_table = Table(
        overview,
        colWidths=[240, 240, 240]
    )

    overview_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#17365D")
            ),
            (
                "TEXTCOLOR",
                (0, 0),
                (-1, 0),
                colors.white
            ),
            (
                "BACKGROUND",
                (0, 1),
                (-1, 1),
                colors.HexColor("#EAF0F7")
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.grey
            ),
            (
                "ALIGN",
                (0, 0),
                (-1, -1),
                "CENTER"
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                9
            )
        ])
    )

    elements.extend([
        overview_table,
        Spacer(1, 18),
        Paragraph(
            "1. Object Frequency Summary",
            section_style
        )
    ])

    summary_data = [[
        Paragraph("Object Category", header_style),
        Paragraph("Observations", header_style)
    ]]

    if (
        not summary.empty
        and {"Object", "Observations"}.issubset(summary.columns)
    ):

        for _, row in summary.iterrows():

            summary_data.append([
                Paragraph(
                    html.escape(
                        safe_text(row["Object"])
                    ),
                    cell_style
                ),
                safe_text(row["Observations"])
            ])

    summary_table = Table(
        summary_data,
        colWidths=[350, 150],
        repeatRows=1
    )

    summary_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#17365D")
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.5,
                colors.HexColor("#B7C5D6")
            ),
            (
                "ALIGN",
                (1, 1),
                (1, -1),
                "CENTER"
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),
            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [
                    colors.white,
                    colors.HexColor("#EAF0F7")
                ]
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                7
            )
        ])
    )

    elements.extend([
        summary_table,
        Spacer(1, 20),
        Paragraph(
            "2. Detection Records",
            section_style
        )
    ])

    records = [[
        Paragraph("Video", header_style),
        Paragraph("Timestamp (s)", header_style),
        Paragraph("Frame", header_style),
        Paragraph("Object", header_style),
        Paragraph("Confidence", header_style)
    ]]

    required_columns = {
        "Video",
        "Timestamp",
        "Frame",
        "Object",
        "Confidence"
    }

    if required_columns.issubset(data.columns):

        for _, row in data.iterrows():

            records.append([
                Paragraph(
                    html.escape(safe_text(row["Video"])),
                    cell_style
                ),
                safe_text(row["Timestamp"]),
                safe_text(row["Frame"]),
                Paragraph(
                    html.escape(safe_text(row["Object"])),
                    cell_style
                ),
                f'{safe_float(row["Confidence"]):.3f}'
            ])

    records_table = Table(
        records,
        colWidths=[245, 95, 70, 145, 90],
        repeatRows=1
    )

    records_table.setStyle(
        TableStyle([
            (
                "BACKGROUND",
                (0, 0),
                (-1, 0),
                colors.HexColor("#17365D")
            ),
            (
                "GRID",
                (0, 0),
                (-1, -1),
                0.4,
                colors.HexColor("#B7C5D6")
            ),
            (
                "ALIGN",
                (1, 1),
                (-1, -1),
                "CENTER"
            ),
            (
                "VALIGN",
                (0, 0),
                (-1, -1),
                "MIDDLE"
            ),
            (
                "ROWBACKGROUNDS",
                (0, 1),
                (-1, -1),
                [
                    colors.white,
                    colors.HexColor("#EAF0F7")
                ]
            ),
            (
                "PADDING",
                (0, 0),
                (-1, -1),
                6
            )
        ])
    )

    elements.append(records_table)

    def add_footer(canvas, doc):

        canvas.saveState()

        page_width, _ = landscape(A4)

        canvas.setStrokeColor(
            colors.HexColor("#B7C5D6")
        )

        canvas.line(
            15 * mm,
            12 * mm,
            page_width - 15 * mm,
            12 * mm
        )

        canvas.setFont("Helvetica", 8)

        canvas.setFillColor(
            colors.HexColor("#555555")
        )

        canvas.drawString(
            15 * mm,
            7 * mm,
            "HK AURA AI | One Vision. One Intelligence."
        )

        canvas.drawRightString(
            page_width - 15 * mm,
            7 * mm,
            f"Page {doc.page}"
        )

        canvas.restoreState()

    document.build(
        elements,
        onFirstPage=add_footer,
        onLaterPages=add_footer
    )

    buffer.seek(0)

    return buffer.getvalue()


# ============================================================
# SESSION STATE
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
    "module_diagnostics": {}
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:

        st.session_state[key] = (
            value.copy()
            if isinstance(value, (list, dict))
            else value
)


# ============================================================
# APPLICATION HEADER
# ============================================================

if FX_AVAILABLE:

    try:
        render_aura_scanner()
    except Exception:
        logger.warning(
            "AURA scanner could not be rendered.",
            exc_info=True
        )

if UI_COMPONENTS_AVAILABLE:

    try:
        render_section_header(
            "HK AURA AI",
            "Advanced Visual Intelligence Platform"
        )
    except Exception:
        st.title("🔍 HK AURA AI")

else:

    st.title("🔍 HK AURA AI")

st.caption(TAGLINE)

st.markdown(
    """
    Analyse multiple videos, explore visual evidence,
    search footage using natural language and generate reports.
    """
)

st.divider()


# ============================================================
# SIDEBAR — SYSTEM OVERVIEW
# ============================================================

with st.sidebar:

    st.markdown(
        """
        <div style="padding: 8px 0 14px 0;">
            <div style="
                color: #E8EEF8;
                font-size: 23px;
                font-weight: 750;
                letter-spacing: 1.5px;
            ">AURA CONTROL</div>
            <div style="
                color: #8293AA;
                font-size: 11px;
                letter-spacing: 1.3px;
                margin-top: 5px;
            ">HK HYPERTECH | VERSION 8.0</div>
        </div>
        """,
        unsafe_allow_html=True
    )

    st.divider()

    st.markdown(
        """
        <div style="
            color: #AAB8CC;
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 1.5px;
            margin: 10px 0 14px 0;
        ">SYSTEM MONITOR</div>
        """,
        unsafe_allow_html=True
    )

    system_status = [
        ("Object Detection", AI_AVAILABLE),
        ("Semantic Search", SEMANTIC_AVAILABLE),
        ("AURA Assistant", AURA_BRAIN_AVAILABLE),
        ("Visual Theme", THEME_AVAILABLE),
        ("UI Components", UI_COMPONENTS_AVAILABLE),
    ]

    for component, is_available in system_status:

        status_text = "ONLINE" if is_available else "OFFLINE"
        status_color = "#477BCB" if is_available else "#D65B91"

        st.markdown(
            f"""
            <div style="
                display: flex;
                justify-content: space-between;
                align-items: center;
                padding: 12px 10px;
                margin-bottom: 5px;
                border-bottom: 1px solid rgba(130,150,180,0.16);
            ">
                <span style="
                    color: #D8E1ED;
                    font-size: 12px;
                    font-weight: 500;
                ">{component}</span>

                <span style="
                    color: {status_color};
                    font-size: 10px;
                    font-weight: 800;
                    letter-spacing: 1.2px;
                ">{status_text}</span>
            </div>
            """,
            unsafe_allow_html=True
        )

    st.divider()
    


    st.subheader("Analysis Information")

    st.metric(
        "Stored Observations",
        len(st.session_state["aura_rows"])
    )

    st.metric(
        "Stored Search Frames",
        len(st.session_state["semantic_frames"])
    )

    st.metric(
        "Search Results",
        len(st.session_state["semantic_search_results"])
    )

    st.divider()

    st.caption(
        "AURA analyses visible visual information. "
        "Automated estimates are not guaranteed facts."
    )


# ============================================================
# SYSTEM NOTIFICATIONS
# ============================================================

if not AI_AVAILABLE and not SEMANTIC_AVAILABLE:

    st.warning(
        "Neither object detection nor semantic search "
        "is currently available. Check the module diagnostics."
    )

elif not AI_AVAILABLE:

    st.info(
        "Object detection is unavailable. "
        "Video frame extraction and semantic search can still work."
    )

elif not SEMANTIC_AVAILABLE:

    st.info(
        "Semantic search is unavailable. "
        "Object detection and dashboard analysis remain available."
    )



# ============================================================
# VIDEO UPLOAD
# ============================================================

st.header("Video Analysis")

st.caption(
    "Upload one or more supported videos for visual analysis."
)

uploaded_videos = st.file_uploader(
    "Choose video files",
    type=SUPPORTED_VIDEO_TYPES,
    accept_multiple_files=True,
    key="aura_video_uploader",
    help="Select one or more supported video files."
)

if uploaded_videos:
    st.success(
        f"{len(uploaded_videos)} video file(s) selected."
    )
    


# ============================================================
# VIDEO UPLOAD SUMMARY
# ============================================================

if uploaded_videos:

    st.success(
        f"{len(uploaded_videos)} video file(s) selected."
    )

    upload_summary = []

    for video in uploaded_videos:

        upload_summary.append({
            "Video": video.name,
            "Size (MB)": round(
                video.size / (1024 * 1024),
                2
            )
        })

    st.dataframe(
        pd.DataFrame(upload_summary),
        use_container_width=True,
        hide_index=True
    )


# ============================================================
# ANALYSIS SETTINGS
# ============================================================

st.subheader(" Analysis Settings")

settings_col1, settings_col2, settings_col3 = st.columns(3)

with settings_col1:

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help=(
            "Minimum YOLO detection confidence. "
            "This setting affects object detection only."
        )
    )

with settings_col2:

    sample_rate = st.selectbox(
        "Frames Per Second",
        options=[1, 2, 3],
        index=0,
        help=(
            "Number of frames sampled per second "
            "from each uploaded video."
        )
    )

with settings_col3:

    max_frames_per_video = st.selectbox(
        "Maximum Frames Per Video",
        options=[60, 120, 180, 240, 300],
        index=1
    )


# ============================================================
# ANALYSIS CAPABILITY
# ============================================================

ANALYSIS_AVAILABLE = (
    AI_AVAILABLE or SEMANTIC_AVAILABLE
)

st.markdown(
    """
    <style>
    div[data-testid="stFileUploader"] {
        position: relative !important;
        z-index: 10 !important;
        pointer-events: auto !important;
    }

    div[data-testid="stFileUploader"] * {
        pointer-events: auto !important;
    }

    div[data-testid="stFileUploaderDropzone"] {
        position: relative !important;
        z-index: 11 !important;
        pointer-events: auto !important;
    }
    </style>
    """,
    unsafe_allow_html=True
)
# ============================================================
# VIDEO PROCESSING BUTTON
# ============================================================

analyse_button = st.button(
    "Analyse Uploaded Videos",
    type="primary",
    use_container_width=True,
    disabled=(
        not uploaded_videos
        or not ANALYSIS_AVAILABLE
    ),
    key="aura_analyse_videos"
)


# ============================================================
# VIDEO ANALYSIS ENGINE
# ============================================================

if analyse_button:

    all_rows = []

    all_detection_frames = []

    all_semantic_frames = []

    video_reports = []

    total_processed_frames = 0

    total_detection_errors = 0

    total_video_errors = 0

    successful_videos = 0

    progress_bar = st.progress(0)

    status_text = st.empty()

    total_videos = len(uploaded_videos)

    progress_counter = 0

    for video_index, uploaded_video in enumerate(
        uploaded_videos
    ):

        video_name = uploaded_video.name

        status_text.info(
            f"Preparing video {video_index + 1}/{total_videos}: "
            f"{video_name}"
        )

        temporary_path = None

        capture = None

        video_frame_count = 0

        video_detection_count = 0

        video_readable_frames = 0

        video_detection_failures = 0

        try:

            # ------------------------------------------------
            # CREATE TEMPORARY VIDEO FILE
            # ------------------------------------------------

            file_extension = (
                os.path.splitext(video_name)[1]
                or ".mp4"
            )

            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=file_extension
            ) as temporary_file:

                temporary_file.write(
                    uploaded_video.getbuffer()
                )

                temporary_path = temporary_file.name

            # ------------------------------------------------
            # OPEN VIDEO
            # ------------------------------------------------

            capture = cv2.VideoCapture(
                temporary_path
            )

            if not capture.isOpened():

                raise RuntimeError(
                    "OpenCV could not open this video."
                )

            fps = safe_float(
                capture.get(cv2.CAP_PROP_FPS),
                0.0
            )

            total_source_frames = int(
                capture.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            if fps <= 0:
                fps = 1.0

            duration = (
                total_source_frames / fps
                if total_source_frames > 0
                else 0.0
            )

            # ------------------------------------------------
            # FRAME SAMPLING
            # ------------------------------------------------

            interval = max(
                1,
                int(round(fps / sample_rate))
            )

            frame_numbers = range(
                0,
                max(0, total_source_frames),
                interval
            )

            selected_frame_numbers = list(
                frame_numbers
            )[:max_frames_per_video]

            if not selected_frame_numbers:

                raise RuntimeError(
                    "No readable frame positions were found."
                )

            video_frame_limit = len(
                selected_frame_numbers
            )

            # ------------------------------------------------
            # PROCESS SELECTED FRAMES
            # ------------------------------------------------

            for sample_index, frame_number in enumerate(
                selected_frame_numbers
            ):

                capture.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    frame_number
                )

                success, frame = capture.read()

                if not success or frame is None:

                    video_detection_failures += 1

                    progress_counter += 1

                    continue

                video_readable_frames += 1

                total_processed_frames += 1

                video_frame_count += 1

                timestamp = (
                    frame_number / fps
                )

                # --------------------------------------------
                # RESIZE FRAME
                # --------------------------------------------

                processed_frame = resize_frame(
                    frame,
                    max_width=640
                )

                if processed_frame is None:

                    continue

                # --------------------------------------------
                # STORE SEMANTIC SEARCH FRAME
                # --------------------------------------------

                frame_record = {
                    "video": video_name,
                    "timestamp": timestamp,
                    "frame_index": frame_number,
                    "image": processed_frame.copy()
                }

                all_semantic_frames.append(
                    frame_record
                )

                detections = []

                detection_success = False

                # --------------------------------------------
                # OBJECT DETECTION
                # --------------------------------------------

                if AI_AVAILABLE:

                    try:

                        detection_result = detect_objects(
                            processed_frame,
                            confidence
                        )

                        if isinstance(
                            detection_result,
                            list
                        ):

                            detections = detection_result

                            detection_success = True

                        else:

                            video_detection_failures += 1

                    except Exception:

                        video_detection_failures += 1

                        logger.exception(
                            "Object detection failed for %s",
                            video_name
                        )

                # --------------------------------------------
                # ANNOTATED FRAME
                # --------------------------------------------

                annotated_frame = annotate_frame(
                    processed_frame,
                    detections
                )

                # --------------------------------------------
                # STORE DETECTION OBSERVATIONS
                # --------------------------------------------

                for detection in detections:

                    if not isinstance(detection, dict):
                        continue

                    object_name = (
                        detection.get("object")
                        or detection.get("label")
                        or detection.get("class_name")
                    )

                    if not object_name:
                        continue

                    object_confidence = safe_float(
                        detection.get("confidence")
                    )

                    all_rows.append({
                        "Video": video_name,
                        "Timestamp": round(timestamp, 3),
                        "Frame": frame_number,
                        "Object": safe_text(object_name),
                        "Confidence": object_confidence
                    })

                    video_detection_count += 1

                # --------------------------------------------
                # STORE DETECTION FRAME
                # --------------------------------------------

                if detections:

                    all_detection_frames.append({
                        "video": video_name,
                        "timestamp": timestamp,
                        "frame_index": frame_number,
                        "frame": annotated_frame.copy(),
                        "image": annotated_frame.copy(),
                        "objects": detections,
                        "detection_success": detection_success
                    })

                # --------------------------------------------
                # PROGRESS
                # --------------------------------------------

                progress_counter += 1

                estimated_total = max(
                    1,
                    total_videos * max_frames_per_video
                )

                progress_value = min(
                    1.0,
                    progress_counter / estimated_total
                )

                progress_bar.progress(
                    progress_value
                )

                status_text.write(
                    f"Processing {video_name} — "
                    f"{sample_index + 1}/{video_frame_limit} "
                    f"sampled frames"
                )

            # ------------------------------------------------
            # VIDEO SUMMARY
            # ------------------------------------------------

            if video_readable_frames > 0:

                successful_videos += 1

            video_reports.append({
                "Video": video_name,
                "Duration (seconds)": round(duration, 2),
                "Source Frames": total_source_frames,
                "Sampled Frames": video_frame_count,
                "Detected Objects": video_detection_count,
                "Frame Errors": video_detection_failures,
                "Status": (
                    "Processed"
                    if video_readable_frames > 0
                    else "No readable frames"
                )
            })

            total_detection_errors += (
                video_detection_failures
            )

        except Exception as error:

            total_video_errors += 1

            logger.exception(
                "Video processing failed: %s",
                video_name
            )

            video_reports.append({
                "Video": video_name,
                "Duration (seconds)": 0,
                "Source Frames": 0,
                "Sampled Frames": video_frame_count,
                "Detected Objects": video_detection_count,
                "Frame Errors": video_detection_failures,
                "Status": f"Failed: {safe_text(error)}"
            })

        finally:

            if capture is not None:

                try:
                    capture.release()
                except Exception:
                    pass

            if temporary_path and os.path.exists(
                temporary_path
            ):

                try:
                    os.remove(temporary_path)
                except Exception:

                    logger.warning(
                        "Could not remove temporary video file."
                    )

    # ========================================================
    # SAVE ANALYSIS RESULTS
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

    st.session_state["analysis_meta"] = {
        "completed_at": datetime.now().isoformat(),
        "total_videos": total_videos,
        "successful_videos": successful_videos,
        "failed_videos": total_video_errors,
        "total_frames": total_processed_frames,
        "total_detections": len(all_rows),
        "semantic_frames": len(all_semantic_frames),
        "detection_frames": len(all_detection_frames),
        "detection_errors": total_detection_errors,
        "video_reports": video_reports
    }

    # ========================================================
    # COMPLETION STATUS
    # ========================================================

    progress_bar.progress(1.0)

    status_text.empty()

    if successful_videos > 0:

        st.success(
            "Video processing completed. "
            f"{successful_videos}/{total_videos} "
            "video(s) processed successfully."
        )

    else:

        st.error(
            "No videos were processed successfully. "
            "Check the uploaded files and diagnostics."
        )

    if total_detection_errors:

        st.warning(
            f"{total_detection_errors} frame-level "
            "processing or detection error(s) occurred."
        )

    if total_video_errors:

        st.warning(
            f"{total_video_errors} video(s) could not be processed."
        )

    if not AI_AVAILABLE:

        st.info(
            "Frames were extracted for semantic search. "
            "Object detection was skipped because its module "
            "is unavailable."
        )

    st.rerun()


# ============================================================
# ANALYSIS SUMMARY
# ============================================================

analysis_meta = safe_dict(
    st.session_state.get("analysis_meta")
)

if analysis_meta:

    st.divider()

    st.header("Analysis Summary")

    metric1, metric2, metric3, metric4 = st.columns(4)

    with metric1:

        st.metric(
            "Videos Processed",
            analysis_meta.get("successful_videos", 0)
        )

    with metric2:

        st.metric(
            "Frames Extracted",
            analysis_meta.get("total_frames", 0)
        )

    with metric3:

        st.metric(
            "Object Observations",
            analysis_meta.get("total_detections", 0)
        )

    with metric4:

        st.metric(
            "Searchable Frames",
            analysis_meta.get("semantic_frames", 0)
        )

    if analysis_meta.get("video_reports"):

        st.subheader("Video Processing Report")

        st.dataframe(
            pd.DataFrame(
                analysis_meta["video_reports"]
            ),
            use_container_width=True,
            hide_index=True
        )

    st.caption(
        "Frame extraction and object detection are separate "
        "operations. A frame may be searchable even when "
        "no objects were detected."
                             )


    # ============================================================
# OBJECT INTELLIGENCE DASHBOARD
# ============================================================

st.divider()

st.header(" Object Intelligence Dashboard")

aura_rows = safe_list(
    st.session_state.get("aura_rows")
)

aura_frames = safe_list(
    st.session_state.get("aura_frames")
)

semantic_frames = safe_list(
    st.session_state.get("semantic_frames")
)

if aura_rows:

    detection_df = pd.DataFrame(aura_rows)

    required_columns = {
        "Video",
        "Timestamp",
        "Frame",
        "Object",
        "Confidence"
    }

    if required_columns.issubset(
        detection_df.columns
    ):

        # ----------------------------------------------------
        # NORMALIZE DASHBOARD DATA
        # ----------------------------------------------------

        detection_df["Confidence"] = pd.to_numeric(
            detection_df["Confidence"],
            errors="coerce"
        ).fillna(0.0)

        detection_df["Timestamp"] = pd.to_numeric(
            detection_df["Timestamp"],
            errors="coerce"
        ).fillna(0.0)

        detection_df["Frame"] = pd.to_numeric(
            detection_df["Frame"],
            errors="coerce"
        ).fillna(0).astype(int)

        detection_df["Object"] = (
            detection_df["Object"]
            .fillna("unknown")
            .astype(str)
        )

        # ----------------------------------------------------
        # FILTER CONTROLS
        # ----------------------------------------------------

        st.subheader("Filter Detection Records")

        filter_col1, filter_col2 = st.columns(2)

        with filter_col1:

            available_objects = sorted(
                detection_df["Object"].unique().tolist()
            )

            selected_objects = st.multiselect(
                "Object Categories",
                options=available_objects,
                default=available_objects,
                key="aura_object_filter"
            )

        with filter_col2:

            available_videos = sorted(
                detection_df["Video"].unique().tolist()
            )

            selected_videos = st.multiselect(
                "Videos",
                options=available_videos,
                default=available_videos,
                key="aura_video_filter"
            )

        minimum_confidence = st.slider(
            "Minimum Detection Confidence",
            min_value=0.0,
            max_value=1.0,
            value=0.0,
            step=0.05,
            key="aura_dashboard_confidence"
        )

        filtered_df = detection_df[
            detection_df["Object"].isin(
                selected_objects
            )
            & detection_df["Video"].isin(
                selected_videos
            )
            & (
                detection_df["Confidence"]
                >= minimum_confidence
            )
        ].copy()

        # ----------------------------------------------------
        # DASHBOARD METRICS
        # ----------------------------------------------------

        st.divider()

        metric1, metric2, metric3, metric4 = st.columns(4)

        with metric1:

            st.metric(
                "Filtered Observations",
                len(filtered_df)
            )

        with metric2:

            st.metric(
                "Unique Objects",
                filtered_df["Object"].nunique()
            )

        with metric3:

            st.metric(
                "Videos",
                filtered_df["Video"].nunique()
            )

        with metric4:

            average_confidence = (
                filtered_df["Confidence"].mean()
                if not filtered_df.empty
                else 0.0
            )

            st.metric(
                "Average Confidence",
                f"{average_confidence:.1%}"
            )

        # ----------------------------------------------------
        # OBJECT FREQUENCY
        # ----------------------------------------------------

        st.subheader("Object Frequency Analysis")

        if not filtered_df.empty:

            frequency_df = (
                filtered_df["Object"]
                .value_counts()
                .rename_axis("Object")
                .reset_index(name="Observations")
            )

            chart_col1, chart_col2 = st.columns(2)

            with chart_col1:

                st.write("Object Frequency")

                st.bar_chart(
                    frequency_df.set_index("Object")[
                        "Observations"
                    ],
                    use_container_width=True
                )

            with chart_col2:

                st.write("Object Distribution")

                st.dataframe(
                    frequency_df,
                    use_container_width=True,
                    hide_index=True
                )

        else:

            st.info(
                "No observations match the selected filters."
            )

        # ----------------------------------------------------
        # VIDEO-WISE ANALYSIS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Video-wise Object Analysis")

        if not filtered_df.empty:

            video_summary = (
                filtered_df.groupby("Video")
                .agg(
                    Observations=("Object", "count"),
                    Unique_Objects=("Object", "nunique"),
                    Average_Confidence=("Confidence", "mean")
                )
                .reset_index()
            )

            video_summary["Average_Confidence"] = (
                video_summary["Average_Confidence"]
                .round(3)
            )

            st.dataframe(
                video_summary,
                use_container_width=True,
                hide_index=True
            )

        else:

            st.info(
                "Video summary is unavailable for the current filters."
            )

        # ----------------------------------------------------
        # DETECTION RECORDS
        # ----------------------------------------------------

        st.divider()

        st.subheader("Detection Records")

        st.dataframe(
            filtered_df.sort_values(
                by=["Video", "Timestamp"],
                ascending=[True, True]
            ),
            use_container_width=True,
            hide_index=True
        )

        
        # ----------------------------------------------------
        # DETECTION FRAME GALLERY
        # ----------------------------------------------------

        st.divider()
        st.subheader("Analysed Frame Gallery")

        gallery_records = []

        for record in st.session_state.get("gallery_records", []):
            if isinstance(record, dict):
                gallery_records.append(record)

        gallery_frames = []

        for frame_record in gallery_records:

            frame_objects = safe_list(
                frame_record.get("objects")
            )

            frame_video = safe_text(
                frame_record.get("video")
            )

            object_names = {
                safe_text(
                    item.get("object")
                    or item.get("label")
                    or item.get("class_name")
                )
                for item in frame_objects
                if isinstance(item, dict)
            }

            if selected_videos and frame_video not in selected_videos:
                continue

            if selected_objects and not object_names.intersection(
                selected_objects
            ):
                continue

            image = frame_record.get("image")

            if image is None:
                image = frame_record.get("frame")

            if image is None:
                continue

            gallery_frames.append((frame_record, image))

        if gallery_frames:

            for index, (record, image) in enumerate(gallery_frames):

                with st.container(border=True):

                    st.image(
                        image,
                        caption=f"Frame {index + 1}",
                        use_container_width=True
                    )

                    st.caption(
                        f"Video: {safe_text(record.get('video'))}"
                    )

        else:

            st.info(
                "No frames match the selected gallery filters."
            )
            
        

        # ----------------------------------------------------
        # CSV EXPORT
        # ----------------------------------------------------

        st.divider()
        st.subheader(" Export Analysis")

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        export_col1, export_col2 = st.columns(2)

        with export_col1:

            st.download_button(
                label="Download Detection CSV",
                data=csv_data,
                file_name="hk_aura_detection_report.csv",
                mime="text/csv",
                use_container_width=True,
                key="aura_detection_csv"
            )

        with export_col2:

            report_summary = (
                filtered_df["Object"]
                .value_counts()
                .rename_axis("Object")
                .reset_index(name="Observations")
            )

            pdf_data = create_pdf(
                filtered_df,
                report_summary
            )

            st.download_button(
                label="⬇️ Download PDF Report",
                data=pdf_data,
                file_name="hk_aura_analysis_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="aura_detection_pdf"
            )
            
    # ----------------------------------------------------
    # CSV EXPORT
    # ----------------------------------------------------

    
        # ----------------------------------------------------
        # DETECTION RECORDS
        # ----------------------------------------------------

        st.divider()
        st.subheader("Detection Records")

        st.dataframe(
            filtered_df.sort_values(
                by=["Video", "Timestamp"],
                ascending=[True, True]
            ),
            use_container_width=True,
            hide_index=True
        )

        # ----------------------------------------------------
        # DETECTION FRAME GALLERY
        # ----------------------------------------------------

        st.divider()
        st.subheader(" Analysed Frame Gallery")

        gallery_frames = []

        for frame_record in gallery_records:

            if not isinstance(frame_record, dict):
                continue

            image = frame_record.get("image")

            if image is None:
                image = frame_record.get("frame")

            if image is None:
                continue

            gallery_frames.append((frame_record, image))

        if gallery_frames:

            for index, (record, image) in enumerate(gallery_frames):

                with st.container(border=True):

                    st.image(
                        image,
                        caption=f"Frame {index + 1}",
                        use_container_width=True
                    )

        else:

            st.info("No frames are available in the gallery.")

        # ----------------------------------------------------
        # CSV EXPORT
        # ----------------------------------------------------

        st.divider()
        st.subheader(" Export Analysis")

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        export_col1, export_col2 = st.columns(2)

        with export_col1:

            st.download_button(
                label="Download Detection CSV",
                data=csv_data,
                file_name="hk_aura_detection_report.csv",
                mime="text/csv",
                use_container_width=True,
                key="aura_detection_csv"
            )

        with export_col2:

            report_summary = (
                filtered_df["Object"]
                .value_counts()
                .rename_axis("Object")
                .reset_index(name="Observations")
            )

            pdf_data = create_pdf(
                filtered_df,
                report_summary
            )

            st.download_button(
                label=" Download PDF Report",
                data=pdf_data,
                file_name="hk_aura_analysis_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="aura_detection_pdf"
            )
            

        with export_col1:

            st.download_button(
                label=" Download Detection CSV",
                data=csv_data,
                file_name="hk_aura_detection_report.csv",
                mime="text/csv",
                use_container_width=True,
                key="aura_detection_csv"
            )

        with export_col2:

            report_summary = (
                filtered_df["Object"]
                .value_counts()
                .rename_axis("Object")
                .reset_index(name="Observations")
            )

            pdf_data = create_pdf(
                filtered_df,
                report_summary
            )

            st.download_button(
                label="Download PDF Report",
                data=pdf_data,
                file_name="hk_aura_analysis_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="aura_detection_pdf"
            )

    else:

        st.warning(
            "Detection records have an unexpected data structure. "
            "Check the object detection module output."
        )

else:

    st.info(
        "No object observations are available yet. "
        "Upload and analyse a video to populate this dashboard."
    )
    

# ============================================================
# SEMANTIC FRAME LIBRARY
# ============================================================

st.divider()

st.header("AURA Frame Library")

st.caption(
    "All successfully extracted frames are stored separately "
    "from object detection results."
)

if semantic_frames:

    library_col1, library_col2 = st.columns(2)

    with library_col1:

        st.metric(
            "Searchable Frames",
            len(semantic_frames)
        )

    with library_col2:

        library_videos = {
            safe_text(item.get("video"))
            for item in semantic_frames
            if isinstance(item, dict)
        }

        st.metric(
            "Videos in Library",
            len(library_videos)
        )

    with st.expander(
        "Browse extracted frames",
        expanded=False
    ):

        preview_limit = min(
            12,
            len(semantic_frames)
        )

        preview_columns = st.columns(3)

        for index, record in enumerate(
            semantic_frames[:preview_limit]
        ):

            if not isinstance(record, dict):
                continue

            image = record.get("image")

            if image is None:
                continue

            with preview_columns[index % 3]:

                st.image(
                    image,
                    channels="BGR",
                    use_container_width=True
                )

                st.caption(
                    safe_text(record.get("video"))
                )

                st.caption(
                    safe_timestamp(
                        record.get("timestamp")
                    )
                )

else:

    st.info(
        "The frame library is empty. "
        "Process a video to extract searchable frames."
    )


    # ============================================================
# AURA ADVANCED VISUAL SEARCH
# ============================================================

st.divider()

st.header(" AURA Advanced Visual Search")

st.caption(
    "Search analysed footage using natural-language descriptions."
)

st.markdown(
    """
    Examples:
    - Find a person wearing a red shirt.
    - Find frames containing a car and a person.
    - Find a person standing near a vehicle.
    - Find a person sitting.
    """
)

if not SEMANTIC_AVAILABLE:

    st.warning(
        "The unified search engine is unavailable."
    )

    st.code(
        SEMANTIC_ERROR or "Unknown search engine error."
    )

elif not semantic_frames:

    st.info(
        "No searchable frames are available. "
        "Upload and analyse videos first."
    )

else:

    # --------------------------------------------------------
    # SEARCH QUERY
    # --------------------------------------------------------

    search_query = st.text_area(
        "Describe what AURA should find",
        placeholder=(
            "Example: Find a person wearing a red shirt "
            "standing near a car."
        ),
        height=90,
        key="aura_visual_search_query"
    )

    # --------------------------------------------------------
    # SEARCH SETTINGS
    # --------------------------------------------------------

    search_col1, search_col2 = st.columns(2)

    with search_col1:

        result_limit_option = st.selectbox(
            "Maximum Results",
            options=[
                "10",
                "25",
                "50",
                "100",
                "All"
            ],
            index=0,
            key="aura_result_limit"
        )

    with search_col2:

        minimum_similarity = st.slider(
            "Minimum Semantic Similarity",
            min_value=0.0,
            max_value=0.60,
            value=0.0,
            step=0.05,
            help=(
                "Filters candidates by semantic similarity. "
                "This score is not a probability."
            ),
            key="aura_min_similarity"
        )

    st.caption(
        f"Available searchable frames: {len(semantic_frames)}"
    )

    # --------------------------------------------------------
    # SEARCH BUTTON
    # --------------------------------------------------------

    search_button = st.button(
        " Search with AURA",
        type="primary",
        use_container_width=True,
        key="aura_execute_visual_search"
    )

    # --------------------------------------------------------
    # EXECUTE SEARCH
    # --------------------------------------------------------

    if search_button:

        if not search_query.strip():

            st.warning(
                "Enter a search description first."
            )

        else:

            # All means display all candidates returned
            # by the search engine, not unlimited verification.

            if result_limit_option == "All":

                maximum_results = max(
                    1,
                    len(semantic_frames)
                )

            else:

                maximum_results = int(
                    result_limit_option
                )

            try:

                with st.spinner(
                    "AURA is searching visual evidence..."
                ):

                    search_results = unified_visual_search(
                        query=search_query.strip(),
                        frames=semantic_frames,
                        maximum_results=maximum_results,
                        minimum_similarity=minimum_similarity
                    )

                if not isinstance(search_results, list):

                    raise TypeError(
                        "Search engine returned an unexpected result."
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
                ] = {}

                st.success(
                    f"AURA returned {len(search_results)} "
                    "candidate result(s)."
                )

            except Exception as error:

                logger.exception(
                    "AURA visual search failed."
                )

                st.session_state[
                    "semantic_search_results"
                ] = []

                st.session_state[
                    "semantic_results"
                ] = []

                st.session_state[
                    "semantic_search_error"
                ] = str(error)

                st.error(
                    "AURA could not complete the search."
                )

                st.code(
                    safe_text(error)
                )

    # --------------------------------------------------------
    # DISPLAY SEARCH ERROR
    # --------------------------------------------------------

    previous_search_error = st.session_state.get(
        "semantic_search_error"
    )

    if previous_search_error:

        st.warning(
            "The previous search encountered an error."
        )

    # --------------------------------------------------------
    # SEARCH RESULTS
    # --------------------------------------------------------

    search_results = safe_list(
        st.session_state.get(
            "semantic_search_results"
        )
    )

    last_query = safe_text(
        st.session_state.get(
            "semantic_last_query"
        )
    )

    if search_results:

        st.divider()

        st.subheader("AURA Search Results")

        st.write(
            "**Search query:**",
            last_query
        )

        # ----------------------------------------------------
        # RESULT METRICS
        # ----------------------------------------------------

        total_results = len(search_results)

        object_supported = sum(
            1
            for item in search_results
            if isinstance(item, dict)
            and item.get("object_verified") is True
        )

        posture_estimates = sum(
            1
            for item in search_results
            if isinstance(item, dict)
            and item.get("posture_verified") is True
        )

        result_metric1, result_metric2, result_metric3 = (
            st.columns(3)
        )

        with result_metric1:

            st.metric(
                "Returned Candidates",
                total_results
            )

        with result_metric2:

            st.metric(
                "Object Evidence Matches",
                object_supported
            )

        with result_metric3:

            st.metric(
                "Posture Estimates",
                posture_estimates
            )

        st.caption(
            "Object evidence and posture estimates are separate "
            "from semantic similarity. A candidate is not automatically "
            "a fully verified match."
        )

        # ----------------------------------------------------
        # RESULT DISPLAY
        # ----------------------------------------------------

        for result_index, result in enumerate(
            search_results
        ):

            if not isinstance(result, dict):
                continue

            image = result.get("image")

            video_name = safe_text(
                result.get("video"),
                "Unknown video"
            )

            timestamp = safe_timestamp(
                result.get("timestamp")
            )

            similarity = safe_float(
                result.get("similarity")
            )

            final_score = safe_float(
                result.get("final_score")
            )

            verification_status = safe_text(
                result.get("verification_status"),
                "candidate"
            )

            object_verified = (
                result.get("object_verified") is True
            )

            posture_verified = (
                result.get("posture_verified") is True
            )

            # -----------------------------------------------
            # RESULT HEADING
            # -----------------------------------------------

            with st.container(border=True):

                st.markdown(
                    f"### Result {result_index + 1}"
                )

                # -------------------------------------------
                # IMAGE AND DETAILS
                # -------------------------------------------

                result_col1, result_col2 = st.columns(
                    [1, 1]
                )

                with result_col1:

                    if image is not None:

                        st.image(
                            image,
                            channels="BGR",
                            use_container_width=True
                        )

                    else:

                        st.warning(
                            "No preview image is available."
                        )

                with result_col2:

                    st.write(
                        "**Video:**",
                        video_name
                    )

                    st.write(
                        "**Timestamp:**",
                        timestamp
                    )

                    st.write(
                        "**Semantic similarity:**",
                        f"{similarity:.4f}"
                    )

                    st.write(
                        "**Fusion score:**",
                        f"{final_score:.4f}"
                    )

                    st.write(
                        "**Verification status:**",
                        verification_status.replace(
                            "_",
                            " "
                        ).title()
                    )

                    if object_verified:

                        st.success(
                            "Requested object evidence matched."
                        )

                    else:

                        st.info(
                            "Requested object evidence was not "
                            "confirmed as a complete match."
                        )

                    if posture_verified:

                        st.info(
                            "Posture estimate is available."
                        )

                    # ---------------------------------------
                    # OBJECT EVIDENCE
                    # ---------------------------------------

                    object_verification = safe_dict(
                        result.get("object_verification")
                    )

                    if object_verification:

                        matched_objects = safe_list(
                            object_verification.get("matched")
                        )

                        missing_objects = safe_list(
                            object_verification.get("missing")
                        )

                        st.write(
                            "**Matched requested objects:**",
                            ", ".join(
                                map(str, matched_objects)
                            ) or "None"
                        )

                        st.write(
                            "**Missing requested objects:**",
                            ", ".join(
                                map(str, missing_objects)
                            ) or "None"
                        )

                    # ---------------------------------------
                    # POSTURE ESTIMATE
                    # ---------------------------------------

                    posture = safe_dict(
                        result.get("posture")
                    )

                    if posture:

                        posture_label = (
                            posture.get("label")
                            or posture.get("posture")
                            or posture.get("activity")
                        )

                        if posture_label:

                            st.write(
                                "**Posture estimate:**",
                                safe_text(posture_label)
                            )

                    # ---------------------------------------
                    # ACTIVITY ESTIMATE
                    # ---------------------------------------

                    activity = safe_dict(
                        result.get("activity_match_estimate")
                    )

                    if activity:

                        activity_label = (
                            activity.get("label")
                            or activity.get("activity")
                            or activity.get("estimate")
                        )

                        if activity_label:

                            st.write(
                                "**Activity estimate:**",
                                safe_text(activity_label)
                            )

                # -------------------------------------------
                # EVIDENCE DETAILS
                # -------------------------------------------

                with st.expander(
                    "View detailed evidence"
                ):

                    st.write("**Verified object names**")

                    st.json(
                        safe_list(
                            result.get("verified_objects")
                        )
                    )

                    st.write("**Object verification**")

                    st.json(
                        object_verification
                    )

                    st.write("**Evidence components**")

                    st.json(
                        safe_dict(
                            result.get("evidence_components")
                        )
                    )

                    st.write("**Condition coverage**")

                    st.json(
                        safe_dict(
                            result.get("condition_coverage")
                        )
                    )

                    st.write("**Classification limitations**")

                    st.json(
                        safe_list(
                            result.get(
                                "classification_limitations"
                            )
                        )
                    )

                # -------------------------------------------
                # SPATIAL RELATIONSHIPS
                # -------------------------------------------

                with st.expander(
                    "View spatial relationships"
                ):

                    st.json(
                        safe_list(
                            result.get(
                                "relationship_evidence"
                            )
                        )
                    )

                    st.caption(
                        "Spatial proximity is geometric evidence. "
                        "It does not establish physical contact, "
                        "ownership or an actual interaction."
                    )

                # -------------------------------------------
                # TEMPORAL INFORMATION
                # -------------------------------------------

                with st.expander(
                    "View temporal information"
                ):

                    st.json(
                        safe_dict(
                            result.get(
                                "temporal_analysis"
                            )
                        )
                    )

        # ----------------------------------------------------
        # SEARCH RESULTS CSV EXPORT
        # ----------------------------------------------------

        st.divider()

        st.subheader("Export Search Results")

        export_rows = []

        for result in search_results:

            if not isinstance(result, dict):
                continue

            object_verification = safe_dict(
                result.get("object_verification")
            )

            export_rows.append({

                "Video": safe_text(
                    result.get("video")
                ),

                "Timestamp": safe_text(
                    result.get("timestamp")
                ),

                "Semantic Similarity": safe_float(
                    result.get("similarity")
                ),

                "Fusion Score": safe_float(
                    result.get("final_score")
                ),

                "Verification Status": safe_text(
                    result.get("verification_status")
                ),

                "Object Verified": (
                    result.get("object_verified") is True
                ),

                "Matched Objects": ", ".join(
                    map(
                        str,
                        safe_list(
                            object_verification.get("matched")
                        )
                    )
                ),

                "Missing Objects": ", ".join(
                    map(
                        str,
                        safe_list(
                            object_verification.get("missing")
                        )
                    )
                ),

                "Posture Estimate Available": (
                    result.get("posture_verified") is True
                )
            })

        search_export_df = pd.DataFrame(
            export_rows
        )

        st.download_button(
            label="⬇️ Download Search Results CSV",
            data=search_export_df.to_csv(
                index=False
            ).encode("utf-8"),
            file_name="hk_aura_visual_search_results.csv",
            mime="text/csv",
            use_container_width=True,
            key="aura_search_results_csv"
        )

    elif last_query:

        st.info(
            "No candidates were returned for the previous query. "
            "Try a broader description or a lower similarity threshold."
        )


# ============================================================
# SEARCH CAPABILITY NOTES
# ============================================================

with st.expander(
    "How AURA interprets search results"
):

    st.markdown(
        """
        - **Semantic similarity:** Measures how closely a frame
          matches the text description. It is not a probability.
        - **Object evidence:** Uses the available object detector.
        - **Posture estimate:** Uses pose-analysis heuristics.
        - **Activity estimate:** May be heuristic and is not
          guaranteed action recognition.
        - **Color estimate:** May use image-region color analysis,
          not a dedicated clothing classifier.
        - **Spatial relationship:** Describes geometric proximity,
          not proof of physical interaction.
        - **All results:** Requests all candidates returned by the
          semantic retrieval engine. Detailed verification may
          still be limited by the search engine's processing cap.
        """
    )


    # ============================================================
# AURA INTELLIGENCE ASSISTANT
# ============================================================

st.divider()

st.header(" AURA Intelligence Assistant")

st.caption(
    "Ask questions about a frame from your analysed footage."
)

if not AURA_BRAIN_AVAILABLE:

    st.warning(
        "AURA BRAIN is unavailable."
    )

    st.code(
        AURA_BRAIN_ERROR or "Unknown import error."
    )

else:

    assistant_question = st.text_input(
        "Ask AURA",
        placeholder="What objects are visible in this frame?",
        key="aura_assistant_question"
    )

    assistant_frames = (
        st.session_state.get("aura_frames", [])
        or st.session_state.get("semantic_frames", [])
    )

    if assistant_frames:

        selected_assistant_index = st.selectbox(
            "Choose an analysed frame",
            options=list(
                range(len(assistant_frames))
            ),
            format_func=lambda index: (
                f"{index + 1}. "
                + safe_text(
                    assistant_frames[index].get("video")
                    if isinstance(
                        assistant_frames[index],
                        dict
                    )
                    else "Analysed frame"
                )
                + " — "
                + safe_timestamp(
                    assistant_frames[index].get("timestamp")
                    if isinstance(
                        assistant_frames[index],
                        dict
                    )
                    else None
                )
            ),
            index=len(assistant_frames) - 1,
            key="aura_assistant_frame"
        )

        selected_record = assistant_frames[
            selected_assistant_index
        ]

        if isinstance(selected_record, dict):

            selected_image = selected_record.get("image")

            if selected_image is None:

                selected_image = selected_record.get("frame")

        else:

            selected_image = selected_record

        if selected_image is not None:

            st.image(
                selected_image,
                channels="BGR",
                caption="Selected AURA analysis frame",
                use_container_width=True
            )

        if st.button(
            " Analyse with AURA",
            type="primary",
            use_container_width=True,
            key="aura_brain_button"
        ):

            if not assistant_question.strip():

                st.warning(
                    "Enter a question first."
                )

            elif selected_image is None:

                st.error(
                    "No valid image was found in this frame."
                )

            else:

                try:

                    with st.spinner(
                        "AURA is analysing visual evidence..."
                    ):

                        assistant_result = ask_aura(
                            selected_image,
                            assistant_question.strip()
                        )

                    if not isinstance(
                        assistant_result,
                        dict
                    ):

                        raise TypeError(
                            "AURA BRAIN returned an unexpected result."
                        )

                    if assistant_result.get("success"):

                        st.success(
                            "Analysis completed."
                        )

                        st.write(
                            assistant_result.get(
                                "answer",
                                "No answer was returned."
                            )
                        )

                        with st.expander(
                            "View visual evidence"
                        ):

                            st.json(
                                assistant_result.get(
                                    "evidence",
                                    []
                                )
                            )

                        with st.expander(
                            "View spatial relationships"
                        ):

                            st.json(
                                assistant_result.get(
                                    "relationships",
                                    []
                                )
                            )

                    else:

                        st.error(
                            assistant_result.get(
                                "answer",
                                assistant_result.get(
                                    "error",
                                    "Analysis failed."
                                )
                            )
                        )

                except Exception as error:

                    logger.exception(
                        "AURA assistant request failed."
                    )

                    st.error(
                        "AURA could not complete this request."
                    )

                    st.code(
                        safe_text(error)
                    )

    else:

        st.info(
            "Process a video before asking AURA questions."
        )


# ============================================================
# SYSTEM DIAGNOSTICS
# ============================================================

st.divider()

st.header("AURA System Diagnostics")

st.caption(
    "Inspect connected modules and application state."
)

diagnostic_modules = {

    "Object Detection": {
        "available": AI_AVAILABLE,
        "error": AI_ERROR
    },

    "Semantic Search": {
        "available": SEMANTIC_MODULE_AVAILABLE,
        "error": SEMANTIC_MODULE_ERROR
    },

    "Unified Search Engine": {
        "available": SEARCH_ENGINE_AVAILABLE,
        "error": SEARCH_ENGINE_ERROR
    },

    "AURA Assistant": {
        "available": AURA_BRAIN_AVAILABLE,
        "error": AURA_BRAIN_ERROR
    },

    "Visual Theme": {
        "available": THEME_AVAILABLE,
        "error": THEME_ERROR
    },

    "AURA Effects": {
        "available": FX_AVAILABLE,
        "error": FX_ERROR
    },

    "UI Components": {
        "available": UI_COMPONENTS_AVAILABLE,
        "error": UI_COMPONENTS_ERROR
    }
}

for module_name, module_info in OPTIONAL_MODULES.items():

    diagnostic_modules[module_name] = {
        "available": module_info["available"],
        "error": module_info["error"]
    }

diagnostic_rows = []

for module_name, module_info in diagnostic_modules.items():

    diagnostic_rows.append({

        "Module": module_name,

        "Status": (
            "Available"
            if module_info["available"]
            else "Unavailable"
        ),

        "Error": (
            safe_text(module_info["error"])
            if module_info["error"]
            else ""
        )
    })

diagnostic_df = pd.DataFrame(
    diagnostic_rows
)

with st.expander(
    "Module Connection Status",
    expanded=True
):

    st.dataframe(
        diagnostic_df,
        use_container_width=True,
        hide_index=True
    )

with st.expander(
    "Application Storage Diagnostics"
):

    st.json({

        "stored_observations": len(
            st.session_state.get(
                "aura_rows",
                []
            )
        ),

        "stored_detection_frames": len(
            st.session_state.get(
                "aura_frames",
                []
            )
        ),

        "stored_semantic_frames": len(
            st.session_state.get(
                "semantic_frames",
                []
            )
        ),

        "stored_search_results": len(
            st.session_state.get(
                "semantic_search_results",
                []
            )
        ),

        "analysis_metadata": safe_dict(
            st.session_state.get(
                "analysis_meta"
            )
        )
    })

with st.expander(
    "Module Error Details"
):

    for module_name, module_info in diagnostic_modules.items():

        if not module_info["available"]:

            st.error(
                f"{module_name} is unavailable."
            )

            if module_info["error"]:

                st.code(
                    safe_text(module_info["error"])
                )


# ============================================================
# SEARCH ENGINE STATUS
# ============================================================

with st.expander(
    "Advanced Engine Status"
):

    try:

        from search_engine import search_engine_status

        engine_status = search_engine_status()

        if isinstance(engine_status, dict):

            st.json(engine_status)

        else:

            st.write(engine_status)

    except Exception as error:

        st.warning(
            "Advanced engine status could not be retrieved."
        )

        st.code(
            safe_text(error)
        )


# ============================================================
# AURA RESET CONTROL
# ============================================================

st.divider()

st.header(" Session Management")

st.caption(
    "Clear the current analysis and search results from this session."
)

if st.button(
    "Reset AURA Session",
    type="secondary",
    use_container_width=True,
    key="aura_reset_session"
):

    for key, value in DEFAULT_STATE.items():

        st.session_state[key] = (
            value.copy()
            if isinstance(value, (list, dict))
            else value
        )

    st.rerun()


# ============================================================
# APPLICATION FOOTER
# ============================================================

st.divider()

st.markdown(
    """
    <div style="
        text-align:center;
        padding:20px 5px;
        border-radius:12px;
    ">
        <h2>HK HYPERTECH</h2>
        <h3>HK AURA AI</h3>
        <p>One Vision. One Intelligence.</p>
        <p>AI-Powered Visual Intelligence Platform</p>
        <p>Presented by Hemanth Kiran</p>
        <small>Version 8.0</small>
    </div>
    """,
    unsafe_allow_html=True
)


    
        
