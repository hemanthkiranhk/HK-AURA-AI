
import streamlit as st
import cv2
import numpy as np

# ============================================================
# HK AURA AI — CENTRAL INTELLIGENCE CONNECTION
# ============================================================

try:
    from aura_brain import ask_aura, inspect_with_aura

    AURA_BRAIN_AVAILABLE = True
    AURA_BRAIN_ERROR = None

except Exception as error:
    AURA_BRAIN_AVAILABLE = False
    AURA_BRAIN_ERROR = str(error)
    
import tempfile
import os
import html
import math
import pandas as pd

from io import BytesIO
from datetime import datetime

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.lib.styles import getSampleStyleSheet, ParagraphStyle
from reportlab.lib.enums import TA_CENTER
from reportlab.lib.units import mm
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)

from visual_theme import (
    apply_theme,
    render_brand_header
)

from aura_fx import (
    apply_aura_fx,
    render_aura_scanner
)

from ui_components import (
    render_section_header,
    render_status,
    render_info_card,
    render_metric_cards,
    render_empty_state,
    render_image_caption
)

from aura_fx import (
    apply_aura_fx,
    render_aura_scanner
)


# ==================================================
# 1. PAGE CONFIGURATION
# ==================================================

st.set_page_config(
    page_title="HK AURA AI",
    page_icon="🔍",
    layout="wide",
    initial_sidebar_state="expanded"
)

apply_theme()
apply_aura_fx()


# ==================================================
# 2. AI MODULES
# ==================================================

try:
    from object_detection import detect_objects

    AI_AVAILABLE = True
    AI_ERROR = None

except Exception as error:

    AI_AVAILABLE = False
    AI_ERROR = str(error)


try:
    from search_engine import unified_visual_search
    from semantic_search import (
        search_video_frames,
        get_required_object_groups
    )

    SEMANTIC_AVAILABLE = True
    SEMANTIC_ERROR = None

except Exception as error:
    SEMANTIC_AVAILABLE = False
    SEMANTIC_ERROR = repr(error)




    





# ==================================================
# 3. APPLICATION CONSTANTS
# ==================================================

APP_NAME = "HK AURA AI"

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


# ==================================================
# 4. FRAME ANNOTATION
# ==================================================

def annotate_frame(frame, detections):

    annotated = frame.copy()

    for item in detections:

        try:

            label = str(item["object"])
            score = float(item["confidence"])

            x1, y1, x2, y2 = map(
                int,
                item["box"]
            )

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

        except (
            KeyError,
            TypeError,
            ValueError,
            IndexError
        ):

            continue

    return annotated


# ==================================================
# 5. FRAME RESIZING
# ==================================================

def resize_frame(frame, max_width=640):

    if frame is None:
        return None

    height, width = frame.shape[:2]

    if width <= max_width:
        return frame.copy()

    new_height = int(
        height * max_width / width
    )

    return cv2.resize(
        frame,
        (max_width, new_height),
        interpolation=cv2.INTER_AREA
    )


# ==================================================
# 6. SAFE DATA HELPERS
# ==================================================

def safe_float(value, default=0.0):

    try:

        number = float(value)

        if math.isfinite(number):
            return number

        return default

    except (
        TypeError,
        ValueError
    ):

        return default


def safe_text(value, default=""):

    if value is None:
        return default

    return str(value)


def unique_object_detections(detections):

    unique_objects = {}

    for item in detections:

        try:

            label = str(item["object"])
            score = safe_float(item["confidence"])

            if (
                label not in unique_objects
                or score > unique_objects[label]
            ):

                unique_objects[label] = score

        except (
            KeyError,
            TypeError,
            ValueError
        ):

            continue

    return unique_objects


# ==================================================
# 7. PDF REPORT GENERATOR
# ==================================================

def create_pdf(data, summary):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4),
        rightMargin=15 * mm,
        leftMargin=15 * mm,
        topMargin=18 * mm,
        bottomMargin=18 * mm,
        title="HK AURA AI Analysis Report",
        author="HK AURA AI"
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

    elements = []

    elements.append(
        Paragraph(APP_NAME, title_style)
    )

    elements.append(
        Paragraph(TAGLINE, tagline_style)
    )

    elements.append(
        Paragraph(
            "AI-Powered Visual Analysis Report",
            tagline_style
        )
    )

    elements.append(
        Paragraph(
            "Generated: "
            + datetime.now().strftime(
                "%d %B %Y, %I:%M %p"
            ),
            tagline_style
        )
    )

    total_records = len(data)

    total_videos = (
        data["Video"].nunique()
        if not data.empty else 0
    )

    total_categories = (
        data["Object"].nunique()
        if not data.empty else 0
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

    elements.append(overview_table)
    elements.append(Spacer(1, 18))

    elements.append(
        Paragraph(
            "1. Object Frequency Summary",
            section_style
        )
    )

    summary_data = [[
        Paragraph("Object Category", header_style),
        Paragraph("Observations", header_style)
    ]]

    for _, row in summary.iterrows():

        summary_data.append([
            Paragraph(
                html.escape(str(row["Object"])),
                cell_style
            ),
            str(row["Observations"])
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

    elements.append(summary_table)
    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "2. Detection Records",
            section_style
        )
    )

    records = [[
        Paragraph("Video", header_style),
        Paragraph("Timestamp (s)", header_style),
        Paragraph("Frame", header_style),
        Paragraph("Object", header_style),
        Paragraph("Confidence", header_style)
    ]]

    for _, row in data.iterrows():

        records.append([
            Paragraph(
                html.escape(str(row["Video"])),
                cell_style
            ),
            str(row["Timestamp"]),
            str(row["Frame"]),
            Paragraph(
                html.escape(str(row["Object"])),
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
    
# ==================================================
# 8. SESSION STATE
# ==================================================

DEFAULT_STATE = {
    "aura_rows": [],
    "aura_frames": [],
    "semantic_frames": [],
    "semantic_results": [],
    "semantic_search_results": [],
    "semantic_search_error": None,
    "semantic_last_query": "",
    "analysis_meta": {}
}

for key, value in DEFAULT_STATE.items():

    if key not in st.session_state:

        st.session_state[key] = (
            value.copy()
            if isinstance(value, (list, dict))
            else value
        )


# ==================================================
# 9. BRAND HEADER
# ==================================================

render_aura_scanner()

st.divider()

st.title("HK AURA AI")
st.subheader("One Vision. One Intelligence.")

st.write(
    "AI-Powered Visual Analysis and Video Information Retrieval"
)

st.caption("Student Innovation Prototype")

st.divider()


# ==================================================
# 10. SIDEBAR
# ==================================================

with st.sidebar:

    st.title(APP_NAME)

    st.caption(TAGLINE)

    st.divider()

    st.subheader("Platform")

    st.write("Visual Analysis Dashboard")
    st.write("Multi-video Processing")
    st.write("AI Object Detection")
    st.write("Semantic Visual Retrieval")
    st.write("Search Results and Reporting")

    st.divider()

    st.subheader("System Information")

    st.caption("Prototype Version")

    st.caption(
        "Use only video footage you have permission to analyse."
    )

    st.divider()

    st.caption(
        "HK AURA AI | One Vision. One Intelligence."
    )


# ==================================================
# 11. SYSTEM STATUS
# ==================================================

render_section_header(
    "System Status",
    "Monitor the availability of the AI modules."
)

status_col1, status_col2 = st.columns(2)

with status_col1:

    if AI_AVAILABLE:

        render_status(
            "Object Detection",
            "Online",
            "#35d9ff"
        )

    else:

        render_status(
            "Object Detection",
            "Unavailable",
            "#ff5555"
        )

with status_col2:

    if SEMANTIC_AVAILABLE:

        render_status(
            "Semantic Search",
            "Online",
            "#35d9ff"
        )

    else:

        render_status(
            "Semantic Search",
            "Unavailable",
            "#ffb347"
        )

if not AI_AVAILABLE:

    st.error(
        "The object detection module could not be loaded."
    )

    st.code(
        AI_ERROR or "Unknown import error"
    )

    st.stop()

if not SEMANTIC_AVAILABLE:

    st.warning(
        "Semantic search is unavailable. "
        "Object detection can still be used."
    )

    st.caption(
        SEMANTIC_ERROR or "Unknown semantic search error"
    )

st.divider()


# ==================================================
# 12. VIDEO UPLOAD
# ==================================================

render_section_header(
    "Video Upload",
    "Upload recorded footage for visual analysis."
)

uploaded_files = st.file_uploader(
    "Upload one or multiple videos",
    type=SUPPORTED_VIDEO_TYPES,
    accept_multiple_files=True,
    help=(
        "Supported formats: MP4, MOV and AVI. "
        "Use footage you have permission to analyse."
    )
)

if uploaded_files:

    st.info(
        f"{len(uploaded_files)} video(s) selected."
    )

else:

    st.caption(
        "No videos selected yet."
    )

st.divider()


# ==================================================
# 13. ANALYSIS SETTINGS
# ==================================================

render_section_header(
    "Analysis Configuration",
    "Configure the video sampling and detection settings."
)

setting_col1, setting_col2, setting_col3 = st.columns(3)

with setting_col1:

    confidence = st.slider(
        "Detection Confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05,
        help=(
            "Higher values require stronger model confidence."
        )
    )

with setting_col2:

    sample_rate = st.slider(
        "Sampling Rate (frames per second)",
        min_value=1,
        max_value=3,
        value=1,
        help=(
            "Controls how frequently frames are sampled."
        )
    )

with setting_col3:

    max_frames = st.number_input(
        "Maximum Frames per Video",
        min_value=10,
        max_value=300,
        value=120,
        step=10
    )

st.caption(
    "Higher sampling rates and frame limits can increase "
    "processing time and memory usage."
)

st.divider()


# ==================================================
# 14. VIDEO ANALYSIS ENGINE
# ==================================================

if uploaded_files:

    if st.button(
        "Start Visual Analysis",
        type="primary",
        use_container_width=True,
        key="aura_start_analysis"
    ):

        all_rows = []
        matching_frames = []
        semantic_frames = []

        progress = st.progress(0.0)
        status = st.empty()

        completed_videos = 0
        failed_videos = 0

        for video_index, uploaded in enumerate(uploaded_files):

            temp_path = None
            video = None

            status.info(
                f"Processing video {video_index + 1} "
                f"of {len(uploaded_files)}: {uploaded.name}"
            )

            try:

                extension = os.path.splitext(
                    uploaded.name
                )[1].lower()

                if extension not in [
                    ".mp4",
                    ".mov",
                    ".avi"
                ]:

                    extension = ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=extension
                ) as temp_file:

                    temp_file.write(
                        uploaded.getbuffer()
                    )

                    temp_path = temp_file.name

                video = cv2.VideoCapture(temp_path)

                if not video.isOpened():

                    st.warning(
                        f"Could not open {uploaded.name}."
                    )

                    failed_videos += 1
                    continue

                total_frames = int(
                    video.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                fps = video.get(
                    cv2.CAP_PROP_FPS
                )

                if (
                    fps <= 0
                    or total_frames <= 0
                ):

                    st.warning(
                        f"Invalid video information: {uploaded.name}"
                    )

                    failed_videos += 1
                    continue

                duration = total_frames / fps

                interval = max(
                    1,
                    int(round(fps / sample_rate))
                )

                frame_numbers = list(
                    range(
                        0,
                        total_frames,
                        interval
                    )
                )[:int(max_frames)]

                total_sampled = len(frame_numbers)

                st.write(
                    f"**{uploaded.name}** — "
                    f"{duration:.2f} seconds, "
                    f"{total_sampled} sampled frames"
                )

                if total_sampled == 0:

                    failed_videos += 1
                    continue

                video_success = False

                for frame_index, frame_number in enumerate(
                    frame_numbers
                ):

                    video.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        frame_number
                    )

                    success, frame = video.read()

                    if not success:
                        continue

                    timestamp = round(
                        frame_number / fps,
                        2
                    )

                    small_frame = resize_frame(frame)

                    if small_frame is None:
                        continue

                    semantic_frames.append({
                        "video": uploaded.name,
                        "timestamp": timestamp,
                        "image": small_frame.copy()
                    })

                    detections = detect_objects(
                        frame,
                        confidence
                    )

                    annotated = annotate_frame(
                        frame,
                        detections
                    )

                    annotated = resize_frame(
                        annotated
                    )

                    frame_rgb = cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    )

                    unique_objects = unique_object_detections(
                        detections
                    )

                    frame_objects = []

                    for label, score in unique_objects.items():

                        all_rows.append({
                            "Video": uploaded.name,
                            "Timestamp": timestamp,
                            "Frame": frame_number,
                            "Object": label,
                            "Confidence": round(
                                score,
                                3
                            )
                        })

                        frame_objects.append(label)

                    if frame_objects:

                        matching_frames.append({
                            "video": uploaded.name,
                            "timestamp": timestamp,
                            "frame": frame_number,
                            "objects": frame_objects,
                            "image": frame_rgb
                        })

                    video_success = True

                    overall_progress = (
                        video_index
                        + (frame_index + 1) / total_sampled
                    ) / len(uploaded_files)

                    progress.progress(
                        min(overall_progress, 1.0)
                    )

                if video_success:

                    completed_videos += 1

                    st.success(
                        f"Completed: {uploaded.name}"
                    )

                else:

                    failed_videos += 1

                    st.warning(
                        f"No readable frames found in {uploaded.name}."
                    )

            except Exception as error:

                failed_videos += 1

                st.error(
                    f"Error processing {uploaded.name}: {error}"
                )

            finally:

                if video is not None:
                    video.release()

                if (
                    temp_path
                    and os.path.exists(temp_path)
                ):

                    os.remove(temp_path)

        # ------------------------------------------
        # SAVE ANALYSIS RESULTS
        # ------------------------------------------

        st.session_state["aura_rows"] = all_rows

        st.session_state["aura_frames"] = matching_frames

        st.session_state["semantic_frames"] = semantic_frames

        st.session_state["semantic_results"] = []

        st.session_state["semantic_last_query"] = ""

        st.session_state["semantic_search_results"] = []

        st.session_state["semantic_search_error"] = None

        st.session_state["analysis_meta"] = {
            "completed_videos": completed_videos,
            "failed_videos": failed_videos,
            "selected_videos": len(uploaded_files),
            "sampled_frames": len(semantic_frames),
            "object_observations": len(all_rows),
            "completed_at": datetime.now().isoformat()
        }

        progress.progress(1.0)

        status.success(
            "Video analysis process completed."
        )

        st.success(
            f"Successfully sampled {len(semantic_frames)} frames."
        )

        if all_rows:

            st.success(
                f"Recorded {len(all_rows)} object observations."
            )

        else:

            st.warning(
                "No objects were detected. "
                "You can still try semantic search on sampled frames."
            )

        if failed_videos:

            st.warning(
                f"{failed_videos} video(s) could not be fully processed."
            )

        st.rerun()


# ==================================================
# 15. ANALYSIS COMPLETION SUMMARY
# ==================================================

analysis_meta = st.session_state.get(
    "analysis_meta",
    {}
)

if analysis_meta:

    st.divider()

    render_section_header(
        "Analysis Summary",
        "Overview of the most recent processing session."
    )

    metric1, metric2, metric3, metric4 = st.columns(4)

    metric1.metric(
        "Videos Completed",
        analysis_meta.get("completed_videos", 0)
    )

    metric2.metric(
        "Videos Failed",
        analysis_meta.get("failed_videos", 0)
    )

    metric3.metric(
        "Frames Sampled",
        analysis_meta.get("sampled_frames", 0)
    )

    metric4.metric(
        "Object Observations",
        analysis_meta.get("object_observations", 0)
    )

    st.caption(
        "Last completed analysis: "
        + str(
            analysis_meta.get(
                "completed_at",
                "Unknown"
            )
            )
    )

st.divider()


# ==================================================
# 16. OBJECT DETECTION DASHBOARD
# ==================================================

render_section_header(
    "Object Detection Dashboard",
    "Explore detected objects across analysed videos."
)

if st.session_state["aura_rows"]:

    df = pd.DataFrame(
        st.session_state["aura_rows"]
    )

    # ----------------------------------------------
    # OBJECT SEARCH AND FILTERS
    # ----------------------------------------------

    st.subheader("Search and Filter")

    filter_col1, filter_col2 = st.columns(2)

    with filter_col1:

        object_options = sorted(
            df["Object"].dropna().unique().tolist()
        )

        selected_objects = st.multiselect(
            "Filter by detected object",
            options=object_options,
            default=object_options,
            key="aura_object_filter"
        )

    with filter_col2:

        video_options = sorted(
            df["Video"].dropna().unique().tolist()
        )

        selected_videos = st.multiselect(
            "Filter by video",
            options=video_options,
            default=video_options,
            key="aura_video_filter"
        )

    minimum_confidence = st.slider(
        "Minimum detection confidence",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05,
        key="aura_dashboard_confidence"
    )

    filtered_df = df[
        df["Object"].isin(selected_objects)
        & df["Video"].isin(selected_videos)
        & (
            df["Confidence"]
            >= minimum_confidence
        )
    ].copy()

    # ----------------------------------------------
    # OVERVIEW METRICS
    # ----------------------------------------------

    st.divider()

    metric1, metric2, metric3 = st.columns(3)

    metric1.metric(
        "Total Observations",
        len(filtered_df)
    )

    metric2.metric(
        "Unique Objects",
        filtered_df["Object"].nunique()
    )

    metric3.metric(
        "Videos",
        filtered_df["Video"].nunique()
    )

    # ----------------------------------------------
    # OBJECT FREQUENCY
    # ----------------------------------------------

    st.divider()

    st.subheader("Object Frequency Analysis")

    if not filtered_df.empty:

        frequency = (
            filtered_df["Object"]
            .value_counts()
            .reset_index()
        )

        frequency.columns = [
            "Object",
            "Observations"
        ]

        st.bar_chart(
            frequency.set_index("Object")
        )

        st.dataframe(
            frequency,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No records match the selected filters."
        )

    # ----------------------------------------------
    # CONFIDENCE ANALYSIS
    # ----------------------------------------------

    st.divider()

    st.subheader("Detection Confidence Analysis")

    if not filtered_df.empty:

        average_confidence = (
            filtered_df["Confidence"].mean()
        )

        highest_confidence = (
            filtered_df["Confidence"].max()
        )

        lowest_confidence = (
            filtered_df["Confidence"].min()
        )

        confidence_col1, confidence_col2, confidence_col3 = (
            st.columns(3)
        )

        confidence_col1.metric(
            "Average Confidence",
            f"{average_confidence:.3f}"
        )

        confidence_col2.metric(
            "Highest Confidence",
            f"{highest_confidence:.3f}"
        )

        confidence_col3.metric(
            "Lowest Confidence",
            f"{lowest_confidence:.3f}"
        )

    # ----------------------------------------------
    # VIDEO SUMMARY
    # ----------------------------------------------

    st.divider()

    st.subheader("Video-wise Analysis")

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
            video_summary["Average_Confidence"].round(3)
        )

        st.dataframe(
            video_summary,
            use_container_width=True,
            hide_index=True
        )

    # ----------------------------------------------
    # DETECTION RECORDS
    # ----------------------------------------------

    st.divider()

    st.subheader("Detection Records")

    if not filtered_df.empty:

        st.dataframe(
            filtered_df,
            use_container_width=True,
            hide_index=True
        )

    else:

        st.info(
            "No detection records to display."
        )

    # ----------------------------------------------
    # DETECTED FRAME GALLERY
    # ----------------------------------------------

    st.divider()

    st.subheader("Detected Frame Gallery")

    gallery_frames = []

    for frame_data in st.session_state["aura_frames"]:

        if (
            frame_data["video"] in selected_videos
            and any(
                obj in selected_objects
                for obj in frame_data["objects"]
            )
        ):

            gallery_frames.append(frame_data)

    if gallery_frames:

        gallery_frames = gallery_frames[
            :MAX_GALLERY_IMAGES
        ]

        gallery_columns = st.columns(3)

        for index, frame_data in enumerate(gallery_frames):

            with gallery_columns[index % 3]:

                st.image(
                    frame_data["image"],
                    use_container_width=True
                )

                st.caption(
                    f"Video: {frame_data['video']}"
                )

                st.caption(
                    f"Timestamp: {frame_data['timestamp']} s"
                )

                st.caption(
                    "Objects: "
                    + ", ".join(frame_data["objects"])
                )

    else:

        st.info(
            "No gallery images match the selected filters."
        )

    # ----------------------------------------------
    # CSV EXPORT
    # ----------------------------------------------

    st.divider()

    st.subheader("Export Detection Data")

    if not filtered_df.empty:

        csv_data = filtered_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            label="Download Detection CSV",
            data=csv_data,
            file_name="hk_aura_detection_report.csv",
            mime="text/csv",
            use_container_width=True,
            key="aura_detection_csv"
        )

        # ------------------------------------------
        # PDF EXPORT
        # ------------------------------------------

        pdf_summary = (
            filtered_df["Object"]
            .value_counts()
            .reset_index()
        )

        pdf_summary.columns = [
            "Object",
            "Observations"
        ]

        try:

            pdf_data = create_pdf(
                filtered_df,
                pdf_summary
            )

            st.download_button(
                label="Download Detection PDF Report",
                data=pdf_data,
                file_name="hk_aura_analysis_report.pdf",
                mime="application/pdf",
                use_container_width=True,
                key="aura_detection_pdf"
            )

        except Exception as error:

            st.error(
                "PDF report could not be generated."
            )

            st.caption(str(error))

    else:

        st.info(
            "No filtered records available for export."
        )

else:

    render_empty_state(
        "No Analysis Data",
        "Upload and analyse videos to populate the dashboard."
    )

st.divider()


# ==================================================
# 17. HK AURA AI — ADVANCED VISUAL SEARCH
# PART 1: SEARCH AND STRICT FILTERING
# ==================================================

st.divider()

render_section_header(
    "HK AURA AI — Advanced Visual Search",
    "Search and rank relevant frames across analysed videos."
)

st.write(
    "Describe the visual content you want to find. "
    "Results are ranked using CLIP and checked using "
    "object detection where supported."
)

st.session_state.setdefault(
    "semantic_search_error",
    None
)

st.session_state.setdefault(
    "semantic_search_results",
    []
)

st.session_state.setdefault(
    "semantic_last_query",
    ""
)


# ==================================================
# 18. SEARCH AVAILABILITY
# ==================================================

if not SEMANTIC_AVAILABLE:

    st.error(
        "Semantic search module is unavailable."
    )

    st.caption(
        str(SEMANTIC_ERROR)
    )

elif not st.session_state.get("semantic_frames"):

    st.info(
        "Upload and analyse videos first to enable visual search."
    )

else:

    # ----------------------------------------------
    # SEARCH INPUT
    # ----------------------------------------------

    semantic_query = st.text_input(
        "What do you want to find?",
        key="aura_semantic_query_v2",
        placeholder="Example: person near a car"
    )

    search_col1, search_col2 = st.columns(2)

    with search_col1:

        max_results = st.slider(
            "Maximum results",
            min_value=1,
            max_value=30,
            value=10,
            key="aura_semantic_max_v2"
        )

    with search_col2:

        minimum_similarity = st.slider(
            "Minimum similarity",
            min_value=0.0,
            max_value=0.60,
            value=0.0,
            step=0.01,
            key="aura_semantic_threshold_v2"
        )

    st.caption(
        "Similarity is a ranking signal, not proof of a match. "
        "Object verification applies only to supported object classes."
    )

    
    
    # ----------------------------------------------
    # SEARCH EXECUTION — HK AURA AI V3
    # ----------------------------------------------

    if st.button(
        "Search Video Library",
        type="primary",
        use_container_width=True,
        key="aura_semantic_run_v2"
    ):

        query_text = semantic_query.strip()

        if not query_text:

            st.warning("Enter a search description first.")

        elif not st.session_state.get("semantic_frames"):

            st.warning("Please analyse and upload videos first.")

        else:

            st.session_state["semantic_search_results"] = []
            st.session_state["semantic_results"] = []
            st.session_state["semantic_search_error"] = None

            try:

                with st.spinner(
                    "HK AURA AI is searching and verifying video frames..."
                ):

                    filtered_results = unified_visual_search(
                        query=query_text,
                        frames=st.session_state["semantic_frames"],
                        maximum_results=max_results,
                        minimum_similarity=minimum_similarity
                    )

                    st.session_state["semantic_search_results"] = (
                        filtered_results
                    )

                    st.session_state["semantic_results"] = (
                        filtered_results
                    )

                    st.session_state["semantic_last_query"] = query_text

                    if filtered_results:

                        st.success(
                            f"Found {len(filtered_results)} matching candidate frames."
                        )

                    else:

                        st.info(
                            "No frames passed the current search and verification checks."
                        )

            except Exception as error:

                st.session_state["semantic_search_error"] = str(error)

                st.error(
                    f"HK AURA AI search error: {error}"
                )
                



# ==================================================
# 19. SEARCH RESULTS DISPLAY
# ==================================================

if st.session_state.get("semantic_search_error"):

    st.error(
        "Visual search could not be completed."
    )

    st.caption(
        st.session_state["semantic_search_error"]
    )

elif st.session_state.get("semantic_search_results"):

    results = st.session_state[
        "semantic_search_results"
    ]

    verified_count = sum(
        1
        for result in results
        if result.get("object_verified", False)
    )

    st.success(
        f"{len(results)} visual candidate(s) found."
    )

    metric1, metric2 = st.columns(2)

    metric1.metric(
        "Results",
        len(results)
    )

    metric2.metric(
        "Object-Verified Candidates",
        verified_count
    )

    st.caption(
        "Search query: "
        + str(
            st.session_state.get(
                "semantic_last_query",
                ""
            )
        )
    )

    # ----------------------------------------------
    # INDIVIDUAL SEARCH RESULTS
    # ----------------------------------------------

    for index, result in enumerate(
        results,
        start=1
    ):

        st.divider()

        
        object_verified = result.get(
            "object_verified",
            False
        )

        posture_verified = result.get(
            "posture_verified",
            False
        )

        if object_verified and posture_verified:

            st.markdown(
                f"### Object and Posture Verified Candidate {index}"
            )

            st.success(
                "Object and standing-like posture checks passed."
            )

        elif object_verified:

            st.markdown(
                f"### Object-Verified Candidate {index}"
            )

            st.success(
                "Requested object classes detected."
            )

        elif posture_verified:

            st.markdown(
                f"### Posture-Verified Candidate {index}"
            )

            st.success(
                "Standing-like posture check passed."
            )

        else:

            st.markdown(
                f"### Semantic Candidate {index}"
            )

            st.info(
                "Semantic similarity match; "
                "independent object verification was not requested."
            )

        image = result.get("image")

        if image is not None:

            st.image(
                image,
                use_container_width=True
            )

        st.write(
            "**Video:**",
            safe_text(
                result.get("video"),
                "Unknown video"
            )
        )

        st.write(
            "**Timestamp:**",
            safe_text(
                result.get("timestamp"),
                "Unknown"
            )
        )

        similarity = safe_float(
            result.get("similarity", 0.0)
        )

        st.write(
            "**CLIP similarity:**",
            f"{similarity:.4f}"
        )

        object_data = result.get(
            "object_verification",
            {}
        )

        detected_objects = object_data.get(
            "detected",
            []
        )

        st.write(
            "**Detected objects:**",
            ", ".join(map(str, detected_objects))
            if detected_objects
            else "No objects confirmed"
        )

        posture_data = result.get("posture", {})

        if posture_data.get("checked"):

            st.write(
                "**Posture verification:**",
                posture_data.get(
                    "reason",
                    "Not available"
                )
            )
            
    # ----------------------------------------------
    # SEARCH RESULT CSV EXPORT
    # ----------------------------------------------

    export_rows = []

    for result in results:

        export_rows.append({

            "Video": result.get(
                "video",
                ""
            ),

            "Timestamp": result.get(
                "timestamp",
                ""
            ),

            "Similarity": safe_float(
                result.get("similarity", 0.0)
            ),

            "Verification": result.get(
                "verification_status",
                ""
            ),

            "Verified Objects": ", ".join(
                map(
                    str,
                    result.get(
                        "verified_objects",
                        []
                    )
                )
            )

        })

    export_df = pd.DataFrame(
        export_rows
    )

    csv_data = export_df.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        label="Download Search Results CSV",
        data=csv_data,
        file_name="hk_aura_visual_search_results.csv",
        mime="text/csv",
        use_container_width=True,
        key="aura_semantic_csv_v2"
    )

else:

    if st.session_state.get("semantic_last_query"):

        st.info(
            "No candidates passed the current filters. "
            "Try another description or adjust the similarity threshold."
        )

    else:

        st.info(
            "Enter a description above and run a visual search."
        )

st.divider()


# ==================================================
# 20. SYSTEM DIAGNOSTICS
# ==================================================

render_section_header(
    "System Diagnostics",
    "Review the current application and analysis state."
)

diagnostic_col1, diagnostic_col2 = st.columns(2)

with diagnostic_col1:

    st.subheader("AI Modules")

    st.write(
        "Object Detection:",
        "Online" if AI_AVAILABLE else "Unavailable"
    )

    st.write(
        "Semantic Search:",
        "Online" if SEMANTIC_AVAILABLE else "Unavailable"
    )

with diagnostic_col2:

    st.subheader("Analysis State")

    st.write(
        "Stored frames:",
        len(st.session_state.get("semantic_frames", []))
    )

    st.write(
        "Object observations:",
        len(st.session_state.get("aura_rows", []))
    )

    st.write(
        "Search results:",
        len(st.session_state.get("semantic_search_results", []))
    )


# ==================================================
# 21. ERROR INFORMATION
# ==================================================

if not AI_AVAILABLE:

    with st.expander("Object Detection Error Details"):

        st.code(
            AI_ERROR or "No additional error information."
        )

if not SEMANTIC_AVAILABLE:

    with st.expander("Semantic Search Error Details"):

        st.code(
            SEMANTIC_ERROR or "No additional error information."
        )

if st.session_state.get("semantic_search_error"):

    with st.expander("Last Search Error Details"):

        st.code(
            st.session_state["semantic_search_error"]
        )


# ==================================================
# 22. RESET ANALYSIS DATA
# ==================================================

st.divider()

render_section_header(
    "Session Controls",
    "Manage the currently stored analysis data."
)

st.warning(
    "Resetting analysis data clears the current session's "
    "stored results. Uploaded videos must be analysed again."
)

if st.button(
    "Reset Analysis Data",
    type="secondary",
    use_container_width=True,
    key="aura_reset_analysis"
):

    for key, value in DEFAULT_STATE.items():

        st.session_state[key] = (
            value.copy()
            if isinstance(value, (list, dict))
            else value
        )

    st.rerun()


# ==================================================
# 23. APPLICATION FOOTER
# ==================================================

st.divider()

render_aura_scanner()

st.divider()

st.title("HK AURA AI")
st.subheader("One Vision. One Intelligence.")

st.write("AI-Powered Visual Analysis and Video Information Retrieval")

st.caption("Student Innovation Prototype")
st.caption("Presented by Hemanth Kiran")

st.divider()


# ============================================================
# HK AURA AI — INTELLIGENCE ASSISTANT
# ============================================================

st.divider()
st.header("🧠 AURA Intelligence Assistant")
st.caption("Ask questions about an image from your analysed footage.")

if not AURA_BRAIN_AVAILABLE:

    st.error("AURA BRAIN is unavailable.")
    st.code(AURA_BRAIN_ERROR or "Unknown import error")

else:

    aura_question = st.text_input(
        "Ask AURA",
        placeholder="Example: What objects are visible?"
    )

    if st.button("Analyse with AURA", key="aura_brain_button"):

        if not aura_question.strip():
            st.warning("Enter a question first.")

        elif not st.session_state.get("aura_frames"):

            st.warning(
                "Please process a video before asking AURA."
            )

        else:

            frames = st.session_state.get("aura_frames", [])

            selected_frame = frames[-1]

            if isinstance(selected_frame, dict):
                selected_image = selected_frame.get("image")

                if selected_image is None:
                    selected_image = selected_frame.get("frame")

                if selected_image is None:
                    selected_image = selected_frame.get("img")
            else:
                selected_image = selected_frame

            if selected_image is None:
                st.error("No valid image found in the selected frame.")

            else:
                with st.spinner("AURA is analysing visual evidence..."):

                    result = ask_aura(
                        selected_image,
                        aura_question
                    )

                if result.get("success"):

                    st.success("Analysis completed.")

                    st.write(result.get("answer", ""))

                    with st.expander("View visual evidence"):
                        st.json(result.get("evidence", []))

                    with st.expander("View spatial relationships"):
                        st.json(result.get("relationships", []))

                else:
                    st.error(
                        result.get(
                            "answer",
                            result.get("error", "Analysis failed.")
                        )
                    )
                    
