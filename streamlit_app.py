
import streamlit as st
import cv2
import tempfile
import os
import pandas as pd
import html

from io import BytesIO

from semantic_search import search_video_frames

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
    TableStyle,
    PageBreak,
    KeepTogether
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


# ==================================================
# 2. AI MODULE
# ==================================================

try:
    from object_detection import detect_objects

    AI_AVAILABLE = True
    AI_ERROR = None

except Exception as error:

    AI_AVAILABLE = False
    AI_ERROR = str(error)


# ==================================================
# 3. CONSTANTS
# ==================================================

APP_NAME = "HK AURA AI"

TAGLINE = "One Vision. One Intelligence."

DESCRIPTION = (
    "AI-powered visual analysis and "
    "video information retrieval."
)

REQUIRED_COLUMNS = [
    "Video",
    "Timestamp",
    "Frame",
    "Object",
    "Confidence"
]


# ==================================================
# 4. PDF REPORT GENERATOR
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

    subtitle_style = ParagraphStyle(
        "AuraSubtitle",
        parent=styles["Normal"],
        fontSize=9,
        leading=12,
        alignment=TA_CENTER,
        textColor=colors.HexColor("#666666"),
        spaceAfter=18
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

    # --------------------------------------------------
    # REPORT HEADER
    # --------------------------------------------------

    elements.append(
        Paragraph(
            APP_NAME,
            title_style
        )
    )

    elements.append(
        Paragraph(
            TAGLINE,
            tagline_style
        )
    )

    elements.append(
        Paragraph(
            "AI-Powered Visual Analysis Report",
            subtitle_style
        )
    )

    # --------------------------------------------------
    # REPORT OVERVIEW
    # --------------------------------------------------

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

    overview_table.setStyle(TableStyle([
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
            "FONTSIZE",
            (0, 0),
            (-1, -1),
            10
        ),
        (
            "PADDING",
            (0, 0),
            (-1, -1),
            9
        ),
    ]))

    elements.append(overview_table)

    elements.append(Spacer(1, 18))

    # --------------------------------------------------
    # OBJECT FREQUENCY SUMMARY
    # --------------------------------------------------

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
        repeatRows=1,
        hAlign="LEFT"
    )

    summary_table.setStyle(TableStyle([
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
        ),
    ]))

    elements.append(summary_table)

    elements.append(Spacer(1, 20))

    # --------------------------------------------------
    # DETECTION RECORDS
    # --------------------------------------------------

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
            f'{float(row["Confidence"]):.3f}'
        ])

    records_table = Table(
        records,
        colWidths=[
            245,
            95,
            70,
            145,
            90
        ],
        repeatRows=1,
        hAlign="LEFT"
    )

    records_table.setStyle(TableStyle([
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
        ),
    ]))

    elements.append(records_table)

    # --------------------------------------------------
    # FOOTER AND PAGE NUMBERS
    # --------------------------------------------------

    def add_footer(canvas, doc):

        canvas.saveState()

        page_width, page_height = landscape(A4)

        canvas.setStrokeColor(
            colors.HexColor("#B7C5D6")
        )

        canvas.line(
            15 * mm,
            12 * mm,
            page_width - 15 * mm,
            12 * mm
        )

        canvas.setFont(
            "Helvetica",
            8
        )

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
# 5. MAIN HEADER
# ==================================================

st.title("🔍 HK AURA AI")

st.subheader(TAGLINE)

st.write(DESCRIPTION)

st.divider()


# ==================================================
# 6. SIDEBAR
# ==================================================

with st.sidebar:

    st.title("HK AURA AI")

    st.caption(TAGLINE)

    st.divider()

    st.subheader("Analysis Information")

    st.write(
        "AI-powered object detection "
        "and video information retrieval."
    )

    st.divider()

    st.caption(
        "Prototype Version"
    )

    st.caption(
        "Visual Analysis Dashboard"
    )


# ==================================================
# 7. AI AVAILABILITY
# ==================================================

st.header("Visual Search Dashboard")

if not AI_AVAILABLE:

    st.error(
        "AI detection module could not be loaded."
    )

    st.code(AI_ERROR)

    st.stop()

st.success(
    "AI detection module loaded successfully."
)


# ==================================================
# 8. VIDEO UPLOAD
# ==================================================

st.subheader("Video Upload")

uploaded_files = st.file_uploader(
    "Upload one or multiple videos",
    type=["mp4", "mov", "avi"],
    accept_multiple_files=True,
    help="Supported formats: MP4, MOV and AVI."
)

if uploaded_files:

    st.info(
        f"{len(uploaded_files)} video(s) selected."
    )


# ==================================================
# 9. ANALYSIS SETTINGS
# ==================================================

st.subheader("Analysis Settings")

col1, col2, col3 = st.columns(3)

with col1:

    confidence = st.slider(
        "Detection confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

with col2:

    sample_rate = st.slider(
        "Frames analysed per second",
        min_value=1,
        max_value=3,
        value=1
    )

with col3:

    max_frames = st.number_input(
        "Maximum frames per video",
        min_value=10,
        max_value=300,
        value=120,
        step=10
    )


# ==================================================
# 10. VIDEO ANALYSIS
# ==================================================

if uploaded_files:

    if st.button(
        "Start Visual Analysis",
        type="primary",
        use_container_width=True
    ):

        all_rows = []
        matching_frames = []

        progress = st.progress(0)

        status = st.empty()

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

                    continue

                total_frames = int(
                    video.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                fps = video.get(
                    cv2.CAP_PROP_FPS
                )

                if fps <= 0 or total_frames <= 0:

                    st.warning(
                        f"Invalid video information: {uploaded.name}"
                    )

                    continue

                duration = total_frames / fps

                st.write(
                    f"**{uploaded.name}** — "
                    f"{duration:.2f} seconds"
                )

                interval = max(
                    1,
                    int(round(fps / sample_rate))
                )

                frame_numbers = list(
                    range(0, total_frames, interval)
                )[:int(max_frames)]

                total_sampled = len(frame_numbers)

                if total_sampled == 0:

                    st.warning(
                        "No frames available for analysis."
                    )

                    continue

                for frame_index, frame_number in enumerate(frame_numbers):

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

                    annotated, detections = detect_objects(
                        frame,
                        confidence
                    )

                    if annotated is None:
                        continue

                    frame_rgb = cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    )

                    # Remove duplicate object categories
                    # within the same frame.

                    unique_objects = {}

                    for item in detections:

                        label = str(item["object"])

                        score = float(item["confidence"])

                        if (
                            label not in unique_objects
                            or score > unique_objects[label]
                        ):

                            unique_objects[label] = score

                    frame_objects = []

                    for label, score in unique_objects.items():

                        all_rows.append({
                            "Video": uploaded.name,
                            "Timestamp": timestamp,
                            "Frame": frame_number,
                            "Object": label,
                            "Confidence": round(score, 3)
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

                    overall_progress = (
                        video_index
                        + (frame_index + 1) / total_sampled
                    ) / len(uploaded_files)

                    progress.progress(
                        min(overall_progress, 1.0)
                    )

                st.success(
                    f"Completed: {uploaded.name}"
                )

            except Exception as error:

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

        # SAVE RESULTS

        st.session_state["aura_rows"] = all_rows

        st.session_state["aura_frames"] = matching_frames

        progress.progress(1.0)

        status.success(
            "Video analysis process completed."
        )

        if all_rows:

            st.success(
                f"Successfully recorded {len(all_rows)} "
                "object observations."
            )

        else:

            st.warning(
                "No supported objects were detected."
            )


# ==================================================
# 11. DASHBOARD RESULTS
# ==================================================

if "aura_rows" in st.session_state:

    rows = st.session_state["aura_rows"]

    frames = st.session_state["aura_frames"]

    st.divider()

    st.header("AI Search Results")

    if rows:

        results_df = pd.DataFrame(rows)

        results_df["Timestamp"] = pd.to_numeric(
            results_df["Timestamp"],
            errors="coerce"
        )

        results_df["Frame"] = pd.to_numeric(
            results_df["Frame"],
            errors="coerce"
        )

        results_df["Confidence"] = pd.to_numeric(
            results_df["Confidence"],
            errors="coerce"
        )

        # --------------------------------------------------
        # METRICS
        # --------------------------------------------------

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total Observations",
            len(results_df)
        )

        col2.metric(
            "Videos Analysed",
            results_df["Video"].nunique()
        )

        col3.metric(
            "Object Categories",
            results_df["Object"].nunique()
        )

        # --------------------------------------------------
        # OBJECT SEARCH AND FILTERS
        # --------------------------------------------------

        st.divider()

        st.subheader("Object Search")

        search = st.text_input(
            "Search detected objects",
            placeholder="Example: car, chair,
