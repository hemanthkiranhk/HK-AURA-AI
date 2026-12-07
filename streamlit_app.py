import streamlit as st
import cv2
import tempfile
import os
import html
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

from ui_components import (
    render_section_header,
    render_status,
    render_info_card,
    render_metric_cards,
    render_empty_state,
    render_image_caption
)

from aura_fx import apply_aura_fx, render_aura_scanner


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
    from semantic_search import search_video_frames
    SEMANTIC_AVAILABLE = True
    SEMANTIC_ERROR = None
except Exception as error:
    SEMANTIC_AVAILABLE = False
    SEMANTIC_ERROR = str(error)


# ==================================================
# 3. CONSTANTS
# ==================================================

APP_NAME = "HK AURA AI"
TAGLINE = "One Vision. One Intelligence."

DESCRIPTION = (
    "AI-powered visual analysis and "
    "video information retrieval."
)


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

        except (KeyError, TypeError, ValueError):
            continue

    return annotated


def resize_frame(frame, max_width=640):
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
# 5. PDF REPORT GENERATOR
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

    elements.append(Paragraph(APP_NAME, title_style))
    elements.append(Paragraph(TAGLINE, tagline_style))

    elements.append(
        Paragraph(
            "AI-Powered Visual Analysis Report",
            subtitle_style
        )
    )

    elements.append(
        Paragraph(
            "Generated: " + datetime.now().strftime(
                "%d %B %Y, %I:%M %p"
            ),
            subtitle_style
        )
    )

    total_records = len(data)
    total_videos = data["Video"].nunique() if not data.empty else 0
    total_categories = data["Object"].nunique() if not data.empty else 0

    overview = [
        ["Total Observations", "Videos Analysed", "Object Categories"],
        [str(total_records), str(total_videos), str(total_categories)]
    ]

    overview_table = Table(
        overview,
        colWidths=[240, 240, 240]
    )

    overview_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("BACKGROUND", (0, 1), (-1, 1), colors.HexColor("#EAF0F7")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("ALIGN", (0, 0), (-1, -1), "CENTER"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("PADDING", (0, 0), (-1, -1), 9),
    ]))

    elements.append(overview_table)
    elements.append(Spacer(1, 18))

    elements.append(
        Paragraph("1. Object Frequency Summary", section_style)
    )

    summary_data = [[
        Paragraph("Object Category", header_style),
        Paragraph("Observations", header_style)
    ]]

    for _, row in summary.iterrows():
        summary_data.append([
            Paragraph(html.escape(str(row["Object"])), cell_style),
            str(row["Observations"])
        ])

    summary_table = Table(
        summary_data,
        colWidths=[350, 150],
        repeatRows=1
    )

    summary_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.HexColor("#B7C5D6")),
        ("ALIGN", (1, 1), (1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EAF0F7")]),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))

    elements.append(summary_table)
    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph("2. Detection Records", section_style)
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
            Paragraph(html.escape(str(row["Video"])), cell_style),
            str(row["Timestamp"]),
            str(row["Frame"]),
            Paragraph(html.escape(str(row["Object"])), cell_style),
            f'{float(row["Confidence"]):.3f}'
        ])

    records_table = Table(
        records,
        colWidths=[245, 95, 70, 145, 90],
        repeatRows=1
    )

    records_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.HexColor("#17365D")),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#B7C5D6")),
        ("ALIGN", (1, 1), (-1, -1), "CENTER"),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1),
         [colors.white, colors.HexColor("#EAF0F7")]),
        ("PADDING", (0, 0), (-1, -1), 6),
    ]))

    elements.append(records_table)

    def add_footer(canvas, doc):
        canvas.saveState()
        page_width, _ = landscape(A4)

        canvas.setStrokeColor(colors.HexColor("#B7C5D6"))
        canvas.line(
            15 * mm, 12 * mm,
            page_width - 15 * mm, 12 * mm
        )

        canvas.setFont("Helvetica", 8)
        canvas.setFillColor(colors.HexColor("#555555"))

        canvas.drawString(
            15 * mm, 7 * mm,
            "HK AURA AI | One Vision. One Intelligence."
        )

        canvas.drawRightString(
            page_width - 15 * mm, 7 * mm,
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
# 6. SESSION STATE
# ==================================================

DEFAULT_STATE = {
    "aura_rows": [],
    "aura_frames": [],
    "semantic_frames": [],
    "semantic_results": [],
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
# 7. HEADER
# ==================================================

render_brand_header()
render_aura_scanner()

render_section_header(
    "Visual Search Dashboard",
    "AI-powered object detection and semantic video retrieval."
)

st.caption(DESCRIPTION)
st.divider()


# ==================================================
# 8. SIDEBAR
# ==================================================

with st.sidebar:
    st.title(APP_NAME)
    st.caption(TAGLINE)
    st.divider()

    st.subheader("Platform")
    st.write("Visual Analysis Dashboard")
    st.write("Multi-video processing")
    st.write("AI object detection")
    st.write("Semantic visual retrieval")

    st.divider()

    st.caption("Prototype Version")
    st.caption("Use footage you have permission to analyse.")


# ==================================================
# 9. AI STATUS
# ==================================================

render_section_header(
    "System Status",
    "Monitor the availability of the AI modules."
)

if not AI_AVAILABLE:
    render_status("Object Detection", "Unavailable", "#ff5555")
    st.error("AI detection module could not be loaded.")
    st.code(AI_ERROR or "Unknown import error")
    st.stop()

render_status("Object Detection", "Online", "#35d9ff")

if SEMANTIC_AVAILABLE:
    render_status("Semantic Search", "Online", "#35d9ff")
else:
    render_status("Semantic Search", "Unavailable", "#ffb347")
    st.warning("Semantic search is currently unavailable.")
    st.caption(str(SEMANTIC_ERROR))


# ==================================================
# 10. VIDEO UPLOAD
# ==================================================

st.subheader("Video Upload")

uploaded_files = st.file_uploader(
    "Upload one or multiple videos",
    type=["mp4", "mov", "avi"],
    accept_multiple_files=True,
    help="Supported formats: MP4, MOV and AVI."
)

if uploaded_files:
    st.info(f"{len(uploaded_files)} video(s) selected.")


# ==================================================
# 11. ANALYSIS SETTINGS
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
# 12. VIDEO ANALYSIS
# ==================================================

if uploaded_files:
    if st.button(
        "Start Visual Analysis",
        type="primary",
        use_container_width=True
    ):
        all_rows = []
        matching_frames = []
        semantic_frames = []

        progress = st.progress(0.0)
        status = st.empty()
        completed_videos = 0

        for video_index, uploaded in enumerate(uploaded_files):
            temp_path = None
            video = None

            status.info(
                f"Processing video {video_index + 1} "
                f"of {len(uploaded_files)}: {uploaded.name}"
            )

            try:
                extension = os.path.splitext(uploaded.name)[1].lower()

                if extension not in [".mp4", ".mov", ".avi"]:
                    extension = ".mp4"

                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=extension
                ) as temp_file:
                    temp_file.write(uploaded.getbuffer())
                    temp_path = temp_file.name

                video = cv2.VideoCapture(temp_path)

                if not video.isOpened():
                    st.warning(f"Could not open {uploaded.name}.")
                    continue

                total_frames = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
                fps = video.get(cv2.CAP_PROP_FPS)

                if fps <= 0 or total_frames <= 0:
                    st.warning(f"Invalid video information: {uploaded.name}")
                    continue

                duration = total_frames / fps

                interval = max(1, int(round(fps / sample_rate)))

                frame_numbers = list(
                    range(0, total_frames, interval)
                )[:int(max_frames)]

                total_sampled = len(frame_numbers)

                st.write(
                    f"**{uploaded.name}** — "
                    f"{duration:.2f} seconds, "
                    f"{total_sampled} sampled frames"
                )

                if total_sampled == 0:
                    continue

                for frame_index, frame_number in enumerate(frame_numbers):
                    video.set(cv2.CAP_PROP_POS_FRAMES, frame_number)
                    success, frame = video.read()

                    if not success:
                        continue

                    timestamp = round(frame_number / fps, 2)
                    small_frame = resize_frame(frame)

                    semantic_frames.append({
                        "video": uploaded.name,
                        "timestamp": timestamp,
                        "image": small_frame.copy()
                    })

                    detections = detect_objects(frame, confidence)

                    annotated = annotate_frame(frame, detections)
                    annotated = resize_frame(annotated)

                    frame_rgb = cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    )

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

                    progress.progress(min(overall_progress, 1.0))

                completed_videos += 1
                st.success(f"Completed: {uploaded.name}")

            except Exception as error:
                st.error(f"Error processing {uploaded.name}: {error}")

            finally:
                if video is not None:
                    video.release()

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

        st.session_state["aura_rows"] = all_rows
        st.session_state["aura_frames"] = matching_frames
        st.session_state["semantic_frames"] = semantic_frames
        st.session_state["semantic_results"] = []
        st.session_state["semantic_last_query"] = ""

        st.session_state["analysis_meta"] = {
            "completed_videos": completed_videos,
            "selected_videos": len(uploaded_files),
            "sampled_frames": len(semantic_frames),
            "completed_at": datetime.now().isoformat()
        }

        progress.progress(1.0)
        status.success("Video analysis process completed.")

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


# ==================================================
# 13. OBJECT SEARCH AND DASHBOARD
# ==================================================

if st.session_state["aura_rows"]:
    results_df = pd.DataFrame(
        st.session_state["aura_rows"]
    )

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

    st.divider()

    render_section_header(
        "AI Search Results",
        "Explore and filter detected objects across uploaded videos."
    )

    render_metric_cards([
        ("Total Observations", len(results_df), "Detected object records"),
        ("Videos Analysed", results_df["Video"].nunique(), "Uploaded video files"),
        ("Object Categories", results_df["Object"].nunique(), "Unique detected classes")
    ])

    st.divider()
    st.subheader("Object Search")

    search = st.text_input(
        "Search detected objects",
        placeholder="Example: car, chair, bottle"
    )

    video_options = (
        ["All Videos"]
        + sorted(results_df["Video"].unique().tolist())
    )

    selected_video = st.selectbox(
        "Filter by video",
        video_options
    )

    minimum_confidence = st.slider(
        "Minimum confidence",
        min_value=0.0,
        max_value=1.0,
        value=0.0,
        step=0.05
    )

    filtered = results_df.copy()

    if search.strip():
        filtered = filtered[
            filtered["Object"].str.contains(
                search.strip(),
                case=False,
                na=False
            )
        ]

    if selected_video != "All Videos":
        filtered = filtered[
            filtered["Video"] == selected_video
        ]

    filtered = filtered[
        filtered["Confidence"] >= minimum_confidence
    ]

    st.write(
        f"Showing {len(filtered)} matching observations."
    )

    st.dataframe(
        filtered,
        use_container_width=True,
        hide_index=True
    )

    # OBJECT FREQUENCY

    st.divider()
    st.subheader("Object Frequency Analysis")

    if not filtered.empty:
        frequency = (
            filtered.groupby("Object")
            .size()
            .reset_index(name="Observations")
            .sort_values("Observations", ascending=False)
        )

        st.bar_chart(
            frequency.set_index("Object")
        )
    else:
        st.info(
            "No observations match the selected filters."
        )

    # CONFIDENCE ANALYSIS

    st.divider()
    st.subheader("Detection Confidence Analysis")

    if not filtered.empty:
        confidence_summary = (
            filtered.groupby("Object")["Confidence"]
            .mean()
            .reset_index()
            .sort_values("Confidence", ascending=False)
        )

        st.bar_chart(
            confidence_summary.set_index("Object")
        )
    else:
        st.info(
            "No confidence data available for the selected filters."
        )

    # VIDEO SUMMARY

    st.divider()
    st.subheader("Video-wise Analysis")

    if not filtered.empty:
        video_summary = (
            filtered.groupby("Video")
            .agg(
                Observations=("Object", "count"),
                Unique_Objects=("Object", "nunique"),
                Average_Confidence=("Confidence", "mean")
            )
            .reset_index()
        )

        st.dataframe(
            video_summary,
            use_container_width=True,
            hide_index=True
        )
    else:
        st.info("No video summary available.")

    # DETECTION FRAME GALLERY

    st.divider()
    st.subheader("Detection Frame Gallery")

    gallery = st.session_state["aura_frames"]

    if gallery:
        gallery_count = min(len(gallery), 12)

        st.caption(
            f"Showing up to {gallery_count} detection frames."
        )

        for start in range(0, gallery_count, 3):
            cols = st.columns(3)

            for col, item in zip(
                cols,
                gallery[start:start + 3]
            ):
                with col:
                    st.image(
                        item["image"],
                        use_container_width=True
                    )

                    st.caption(
                        f'{item["video"]} | '
                        f'{item["timestamp"]} s'
                    )

                    st.write(
                        "Objects: "
                        + ", ".join(item["objects"])
                    )
    else:
        render_empty_state(
            "No detection frames available."
        )

    # DOWNLOAD REPORTS

    st.divider()

    render_section_header(
        "Download Analysis Reports",
        "Export the filtered analysis data."
    )

    csv_data = filtered.to_csv(
        index=False
    ).encode("utf-8")

    st.download_button(
        "Download CSV Report",
        data=csv_data,
        file_name="HK_AURA_AI_Report.csv",
        mime="text/csv",
        use_container_width=True
    )

    if not filtered.empty:
        report_summary = (
            filtered.groupby("Object")
            .size()
            .reset_index(name="Observations")
            .sort_values("Observations", ascending=False)
        )

        try:
            pdf_data = create_pdf(
                filtered,
                report_summary
            )

            st.download_button(
                "Download PDF Report",
                data=pdf_data,
                file_name="HK_AURA_AI_Report.pdf",
                mime="application/pdf",
                use_container_width=True
            )

        except Exception as error:
            st.error(
                f"PDF generation failed: {error}"
            )


# ==================================================
# 14. SEMANTIC VISUAL SEARCH - STRICT MATCH MODE
# ==================================================

st.divider()

render_section_header(
    "Semantic Visual Search",
    "Find relevant frames using natural-language descriptions."
)

st.write(
    "Search sampled video frames using natural-language descriptions."
)

if not SEMANTIC_AVAILABLE:
    st.warning(
        "Semantic search module is unavailable."
    )

    st.caption(str(SEMANTIC_ERROR))

elif not st.session_state["semantic_frames"]:
    st.info(
        "Upload and analyse videos first to enable semantic search."
    )

else:
    semantic_query = st.text_input(
        "Describe what you want to find",
        placeholder="Example: a person standing near a car",
        key="semantic_query"
    )

    col1, col2 = st.columns(2)

    with col1:
        top_k = st.slider(
            "Maximum candidate results",
            min_value=1,
            max_value=10,
            value=10,
            key="semantic_top_k"
        )

    with col2:
        similarity_threshold = st.slider(
            "Minimum similarity threshold",
            min_value=0.10,
            max_value=0.35,
            value=0.15,
            step=0.01,
            key="semantic_threshold"
        )

    st.caption(
        "Strict Match Mode filters candidates below your selected "
        "similarity threshold. Similarity is a ranking signal, "
        "not a probability or proof that a frame matches."
    )

    if st.button(
        "Search Video Frames",
        type="primary",
        use_container_width=True
    ):
        if not semantic_query.strip():
            st.warning(
                "Enter a search description first."
            )
        else:
            try:
                with st.spinner(
                    "Searching and ranking video frames..."
                ):
                    semantic_results = search_video_frames(
                        semantic_query.strip(),
                        st.session_state["semantic_frames"],
                        top_k=top_k
                    )

                st.session_state["semantic_results"] = (
                    semantic_results
                )

                st.session_state["semantic_last_query"] = (
                    semantic_query.strip()
                )

            except Exception as error:
                st.session_state["semantic_results"] = []

                st.session_state["semantic_last_query"] = (
                    semantic_query.strip()
                )

                st.error(
                    f"Semantic search failed: {error}"
                )

    results = st.session_state.get(
        "semantic_results",
        []
    )

    if results:
        ranked_results = sorted(
            results,
            key=lambda item: float(
                item.get("similarity", 0)
            ),
            reverse=True
        )

        strong_matches = [
            item for item in ranked_results
            if float(item.get("similarity", 0))
            >= similarity_threshold
        ]

        st.divider()
        st.subheader("Visual Search Results Gallery")

        if st.session_state.get("semantic_last_query"):
            st.caption(
                "Search: "
                + st.session_state["semantic_last_query"]
            )

        st.metric(
            "Candidates passing threshold",
            len(strong_matches)
        )

        st.caption(
            f"Minimum similarity: {similarity_threshold:.2f}"
        )

        if strong_matches:
            st.success(
                f"Showing {len(strong_matches)} candidate frame(s)."
            )

            for index, result in enumerate(strong_matches):
                rank = index + 1

                similarity = float(
                    result.get("similarity", 0)
                )

                video_name = result.get(
                    "video",
                    "Unknown video"
                )

                timestamp = result.get(
                    "timestamp",
                    "Unknown"
                )

                frame_image = result.get("image")

                with st.container(border=True):
                    if rank == 1:
                        st.subheader("BEST RANKED MATCH")
                    else:
                        st.subheader(f"Match #{rank}")

                    image_col, details_col = st.columns(
                        [1.4, 1]
                    )

                    with image_col:
                        if frame_image is not None:
                            st.image(
                                frame_image,
                                caption=f"Rank #{rank} — Matching frame",
                                use_container_width=True
                            )
                        else:
                            st.warning(
                                "Preview image is unavailable."
                            )

                    with details_col:
                        st.metric(
                            "Similarity Score",
                            f"{similarity:.4f}"
                        )

                        st.metric(
                            "Score on 0–100 scale",
                            f"{similarity * 100:.2f}"
                        )

                        st.write("**Video**")

# ==========================================================
# 14. HK AURA AI — ADVANCED SEMANTIC VISUAL SEARCH
# ==========================================================

st.divider()

render_section_header(
    "Semantic Visual Search",
    "Advanced natural-language video retrieval and visual intelligence."
)

st.caption(
    "Search analysed video frames using natural-language descriptions, "
    "rank visual candidates and review object-verification information."
)

# ----------------------------------------------------------
# 14.1 SYSTEM AVAILABILITY
# ----------------------------------------------------------

if not SEMANTIC_AVAILABLE:

    st.error("Semantic search module is unavailable.")

    st.code(
        SEMANTIC_ERROR or "Unknown semantic search error."
    )

elif not st.session_state.get("semantic_frames"):

    st.info(
        "Upload and analyse videos first to activate Semantic Visual Search."
    )

else:

    # ------------------------------------------------------
    # 14.2 SEARCH CONTROLS
    # ------------------------------------------------------

    st.subheader("Search Configuration")

    semantic_query = st.text_input(
        "Describe the visual content",
        placeholder="Example: a person standing near a vehicle",
        key="semantic_query_v2"
    )

    col1, col2 = st.columns(2)

    with col1:

        top_k = st.slider(
            "Maximum candidate results",
            min_value=1,
            max_value=10,
            value=10,
            step=1,
            key="semantic_top_k_v2"
        )

    with col2:

        similarity_threshold = st.slider(
            "Minimum similarity threshold",
            min_value=0.10,
            max_value=0.40,
            value=0.20,
            step=0.01,
            key="semantic_threshold_v2"
        )

    st.caption(
        "Similarity scores indicate relative visual similarity. "
        "They are not probabilities or guaranteed accuracy percentages."
    )

    # ------------------------------------------------------
    # 14.3 SEARCH EXECUTION
    # ------------------------------------------------------

    search_clicked = st.button(
        "Run Semantic Visual Search",
        type="primary",
        use_container_width=True
    )

    if search_clicked:

        if not semantic_query.strip():

            st.warning(
                "Please enter a search description."
            )

        else:

            try:

                with st.spinner(
                    "Initialising visual intelligence and ranking frames..."
                ):

                    semantic_results = search_video_frames(
                        semantic_query.strip(),
                        st.session_state["semantic_frames"],
                        top_k=top_k
                    )

                st.session_state["semantic_results"] = (
                    semantic_results
                )

                st.session_state["semantic_last_query"] = (
                    semantic_query.strip()
                )

                st.session_state["semantic_search_error"] = ""

            except Exception as error:

                st.session_state["semantic_results"] = []

                st.session_state["semantic_last_query"] = (
                    semantic_query.strip()
                )

                st.session_state["semantic_search_error"] = str(error)

                st.error(
                    f"Semantic search failed: {error}"
                )

    # ------------------------------------------------------
    # 14.4 RESULTS PROCESSING
    # ------------------------------------------------------

    results = st.session_state.get(
        "semantic_results",
        []
    )

    last_query = st.session_state.get(
        "semantic_last_query",
        ""
    )

    search_error = st.session_state.get(
        "semantic_search_error",
        ""
    )

    if search_error:

        st.error(search_error)

    elif results:

        valid_results = []

        for item in results:

            if not isinstance(item, dict):
                continue

            try:

                score = float(
                    item.get("similarity", 0)
                )

                if not np.isfinite(score):
                    continue

                valid_results.append(item)

            except (TypeError, ValueError):
                continue

        ranked_results = sorted(
            valid_results,
            key=lambda item: float(
                item.get("similarity", 0)
            ),
            reverse=True
        )

        strong_matches = [
            item for item in ranked_results
            if float(item.get("similarity", 0))
            >= similarity_threshold
        ]

        rejected_matches = [
            item for item in ranked_results
            if float(item.get("similarity", 0))
            < similarity_threshold
        ]

        # --------------------------------------------------
        # 14.5 SEARCH OVERVIEW
        # --------------------------------------------------

        st.divider()

        render_section_header(
            "Search Intelligence Overview",
            "Summary of the current semantic search."
        )

        st.caption(
            "Search description: " + last_query
        )

        best_score = (
            float(ranked_results[0]["similarity"])
            if ranked_results
            else 0.0
        )

        average_score = (
            sum(
                float(item["similarity"])
                for item in ranked_results
            ) / len(ranked_results)
            if ranked_results
            else 0.0
        )

        video_count = len({
            item.get("video", "Unknown")
            for item in ranked_results
        })

        render_metric_cards([
            (
                "Retrieved Candidates",
                len(ranked_results),
                "Ranked visual frames"
            ),
            (
                "Threshold Matches",
                len(strong_matches),
                "Candidates passing threshold"
            ),
            (
                "Best Similarity",
                f"{best_score:.4f}",
                "Highest ranking score"
            ),
            (
                "Videos Represented",
                video_count,
                "Source video files"
            )
        ])

        st.caption(
            f"Average candidate similarity: {average_score:.4f}"
        )

        # --------------------------------------------------
        # 14.6 MATCH RESULTS
        # --------------------------------------------------

        st.divider()

        render_section_header(
            "Visual Search Results",
            "Frames ranked by their similarity to your description."
        )

        st.caption(
            f"Minimum threshold: {similarity_threshold:.2f}"
        )

        if strong_matches:

            st.success(
                f"{len(strong_matches)} candidate frame(s) passed "
                "the selected threshold."
            )

            for index, result in enumerate(strong_matches):

                rank = index + 1

                similarity = float(
                    result.get("similarity", 0)
                )

                video_name = result.get(
                    "video",
                    "Unknown video"
                )

                timestamp = result.get(
                    "timestamp",
                    "Unknown"
                )

                frame_image = result.get("image")

                with st.container(border=True):

                    if rank == 1:

                        st.subheader(
                            "BEST RANKED CANDIDATE"
                        )

                    else:

                        st.subheader(
                            f"Candidate #{rank}"
                        )

                    image_col, details_col = st.columns(
                        [1.4, 1]
                    )

                    with image_col:

                        if frame_image is not None:

                            st.image(
                                frame_image,
                                caption=f"Search Rank #{rank}",
                                use_container_width=True
                            )

                        else:

                            st.warning(
                                "Frame preview unavailable."
                            )

                    with details_col:

                        st.metric(
                            "Similarity Score",
                            f"{similarity:.4f}"
                        )

                        st.metric(
                            "Relative Score",
                            f"{similarity * 100:.2f} / 100"
                        )

                        st.write("**Source Video**")
                        st.write(video_name)

                        st.write("**Timestamp**")
                        st.write(f"{timestamp} seconds")

                        st.write("**Ranking**")
                        st.write(
                            f"{rank} of {len(strong_matches)}"
                        )

                        if result.get("verification_status"):

                            st.write(
                                "**Object Verification**"
                            )

                            st.write(
                                result["verification_status"]
                            )

                        if result.get("verified_objects"):

                            st.write(
                                "**Verified Object Classes**"
                            )

                            st.write(
                                ", ".join(
                                    result["verified_objects"]
                                )
                            )

        else:

            st.warning(
                "No candidates passed the current similarity threshold."
            )

            st.info(
                "Try a broader description or adjust the threshold. "
                "A lower threshold may include less relevant frames."
            )

        # --------------------------------------------------
        # 14.7 FILTERED CANDIDATES
        # --------------------------------------------------

        if rejected_matches:

            with st.expander(
                f"Review {len(rejected_matches)} below-threshold candidates"
            ):

                st.caption(
                    "These candidates were retrieved but did not pass "
                    "your selected threshold."
                )

                for index, result in enumerate(rejected_matches):

                    st.write(
                        f"Candidate {index + 1}: "
                        f"{result.get('video', 'Unknown video')} "
                        f"| {result.get('timestamp', 'Unknown')} seconds "
                        f"| Similarity: "
                        f"{float(result.get('similarity', 0)):.4f}"
                    )

                    if result.get("image") is not None:

                        st.image(
                            result["image"],
                            use_container_width=True
                        )

        # --------------------------------------------------
        # 14.8 EXPORT SEARCH RESULTS
        # --------------------------------------------------

        st.divider()

        render_section_header(
            "Export Semantic Search Results",
            "Download the current ranked candidate information."
        )

        if ranked_results:

            export_rows = []

            for index, result in enumerate(ranked_results):

                export_rows.append({
                    "Rank": index + 1,
                    "Video": result.get(
                        "video",
                        "Unknown"
                    ),

# ==========================================================
# 14. HK AURA AI — SEMANTIC VISUAL SEARCH
# ==========================================================

st.divider()

render_section_header(
    "Semantic Visual Search",
    "Natural-language video retrieval and visual candidate analysis."
)

st.write(
    "Search analysed video frames, rank visual candidates, "
    "review available object-verification information and export results."
)

# ----------------------------------------------------------
# 14.1 SYSTEM AVAILABILITY
# ----------------------------------------------------------

if not SEMANTIC_AVAILABLE:

    st.error("Semantic search module is unavailable.")
    st.caption(str(SEMANTIC_ERROR))

elif not st.session_state.get("semantic_frames"):

    st.info(
        "Upload and analyse videos first to activate Semantic Visual Search."
    )

else:

    # ------------------------------------------------------
    # 14.2 SEARCH CONFIGURATION
    # ------------------------------------------------------

    st.subheader("Search Configuration")

    semantic_query = st.text_input(
        "Describe the visual content",
        placeholder="Example: a person standing near a vehicle",
        key="semantic_query_v3"
    )

    col1, col2 = st.columns(2)

    with col1:
        top_k = st.slider(
            "Maximum candidate results",
            min_value=1,
            max_value=10,
            value=10,
            step=1,
            key="semantic_top_k_v3"
        )

    with col2:
        similarity_threshold = st.slider(
            "Minimum similarity threshold",
            min_value=0.10,
            max_value=0.40,
            value=0.15,
            step=0.01,
            key="semantic_threshold_v3"
        )

    st.caption(
        "Similarity is a ranking signal, not a probability or proof "
        "that a frame contains the requested content."
    )

    # ------------------------------------------------------
    # 14.3 SEARCH EXECUTION
    # ------------------------------------------------------

    if st.button(
        "Run Semantic Visual Search",
        type="primary",
        use_container_width=True
    ):

        if not semantic_query.strip():

            st.warning("Enter a search description first.")

        else:

            try:
                with st.spinner(
                    "Searching and ranking video frames..."
                ):

                    new_results = search_video_frames(
                        semantic_query.strip(),
                        st.session_state["semantic_frames"],
                        top_k=top_k
                    )

                st.session_state["semantic_results"] = (
                    new_results if isinstance(new_results, list) else []
                )

                st.session_state["semantic_last_query"] = (
                    semantic_query.strip()
                )

                st.session_state["semantic_search_error"] = ""

            except Exception as error:

                st.session_state["semantic_results"] = []
                st.session_state["semantic_last_query"] = (
                    semantic_query.strip()
                )
                st.session_state["semantic_search_error"] = str(error)

    # ------------------------------------------------------
    # 14.4 RESULT VALIDATION
    # ------------------------------------------------------

    search_error = st.session_state.get(
        "semantic_search_error", ""
    )

    results = st.session_state.get(
        "semantic_results", []
    )

    last_query = st.session_state.get(
        "semantic_last_query", ""
    )

    if search_error:

        st.error("Semantic search failed.")
        st.code(str(search_error))

    elif results:

        valid_results = []

        for item in results:

            if not isinstance(item, dict):
                continue

            try:
                score = float(item.get("similarity", 0))

                if not np.isfinite(score):
                    continue

                valid_results.append(item)

            except (TypeError, ValueError):
                continue

        ranked_results = sorted(
            valid_results,
            key=lambda item: float(item.get("similarity", 0)),
            reverse=True
        )

        strong_matches = [
            item for item in ranked_results
            if float(item.get("similarity", 0))
            >= similarity_threshold
        ]

        rejected_matches = [
            item for item in ranked_results
            if float(item.get("similarity", 0))
            < similarity_threshold
        ]

        # --------------------------------------------------
        # 14.5 SEARCH OVERVIEW
        # --------------------------------------------------

        st.divider()

        render_section_header(
            "Search Intelligence Overview",
            "Summary of retrieved visual candidates."
        )

        st.caption("Search description: " + last_query)

        best_score = (
            float(ranked_results[0]["similarity"])
            if ranked_results else 0.0
        )

        average_score = (
            sum(float(item["similarity"]) for item in ranked_results)
            / len(ranked_results)
            if ranked_results else 0.0
        )

        video_count = len({
            str(item.get("video", "Unknown"))
            for item in ranked_results
        })

        metric_col1, metric_col2 = st.columns(2)
        metric_col3, metric_col4 = st.columns(2)

        metric_col1.metric(
            "Retrieved Candidates",
            len(ranked_results)
        )

        metric_col2.metric(
            "Threshold Matches",
            len(strong_matches)
        )

        metric_col3.metric(
            "Best Similarity",
            f"{best_score:.4f}"
        )

        metric_col4.metric(
            "Videos Represented",
            video_count
        )

        st.caption(
            f"Average candidate similarity: {average_score:.4f}"
        )

        # --------------------------------------------------
        # 14.6 RANKED VISUAL RESULTS
        # --------------------------------------------------

        st.divider()

        render_section_header(
            "Visual Search Results",
            "Review frames ranked by semantic similarity."
        )

        st.caption(
            f"Selected minimum similarity: {similarity_threshold:.2f}"
        )

        if strong_matches:

            st.success(
                f"{len(strong_matches)} candidate(s) passed "
                "the selected threshold."
            )

            for index, result in enumerate(strong_matches):

                rank = index + 1

                similarity = float(result.get("similarity", 0))
                video_name = result.get("video", "Unknown video")
                timestamp = result.get("timestamp", "Unknown")
                frame_image = result.get("image")

                with st.container(border=True):

                    st.subheader(
                        "BEST RANKED CANDIDATE"
                        if rank == 1
                        else f"Candidate #{rank}"
                    )

                    image_col, details_col = st.columns([1.4, 1])

                    with image_col:

                        if frame_image is not None:
                            st.image(
                                frame_image,
                                caption=f"Search Rank #{rank}",
                                use_container_width=True
                            )
                        else:
                            st.warning("Frame preview unavailable.")

                    with details_col:

                        st.metric(
                            "Similarity Score",
                            f"{similarity:.4f}"
                        )

                        st.metric(
                            "Relative Score",
                            f"{similarity * 100:.2f} / 100"
                        )

                        st.write("**Source Video**")
                        st.write(str(video_name))

                        st.write("**Timestamp**")
                        st.write(f"{timestamp} seconds")

                        st.write("**Search Rank**")
                        st.write(f"{rank} of {len(strong_matches)}")

                        verification = result.get(
                            "verification_status"
                        )

                        if verification:
                            st.write("**Object Verification**")
                            st.write(str(verification))

                        verified_objects = result.get(
                            "verified_objects", []
                        )

                        if isinstance(
                            verified_objects, (list, tuple, set)
                        ) and verified_objects:

                            st.write("**Verified Object Classes**")
                            st.write(
                                ", ".join(
                                    str(obj) for obj in verified_objects
                                )
                            )

        else:

            st.warning(
                "No candidates passed the selected threshold."
            )

            st.info(
                "Try a broader description or adjust the threshold. "
                "A lower threshold may include less relevant candidates."
            )

        # --------------------------------------------------
        # 14.7 BELOW-THRESHOLD CANDIDATES
        # --------------------------------------------------

        if rejected_matches:

            with st.expander(
                f"Review {len(rejected_matches)} below-threshold candidates"
            ):

                st.caption(
                    "These frames were retrieved but did not pass "
                    "your selected threshold."
                )

                for index, result in enumerate(rejected_matches):

                    st.write(
                        f"Candidate {index + 1} | "
                        f"{result.get('video', 'Unknown video')} | "
                        f"{result.get('timestamp', 'Unknown')} seconds | "
                        f"Similarity: "
                        f"{float(result.get('similarity', 0)):.4f}"
                    )

                    if result.get("image") is not None:
                        st.image(
                            result["image"],
                            use_container_width=True
                        )

        # --------------------------------------------------
        # 14.8 EXPORT SEARCH RESULTS
        # --------------------------------------------------

        st.divider()

        render_section_header(
            "Export Search Results",
            "Download ranked candidate information."
        )

        if ranked_results:

            export_rows = []

            for index, result in enumerate(ranked_results):

                verified_objects = result.get(
                    "verified_objects", []
                )

                if not isinstance(
                    verified_objects, (list, tuple, set)
                ):
                    verified_objects = []

                export_rows.append({
                    "Rank": index + 1,
                    "Video": result.get("video", "Unknown"),
                    "Timestamp": result.get("timestamp", 0),
                    "Similarity": result.get("similarity", 0),
                    "Verification": result.get(
                        "verification_status", "Not available"
                    ),
                    "Verified Objects": ", ".join(
                        str(obj) for obj in verified_objects
                    ),
                    "Passed Threshold": (
                        float(result.get("similarity", 0))
                        >= similarity_threshold
                    )
                })

            export_df = pd.DataFrame(export_rows)

            csv_export = export_df.to_csv(
                index=False
            ).encode("utf-8")

            st.download_button(
                "Download Semantic Search CSV",
                data=csv_export,
                file_name="HK_AURA_AI_Semantic_Search.csv",
                mime="text/csv",
                use_container_width=True
            )

    elif last_query:

        st.warning(
            "The search completed but returned no valid candidates."
        )

    else:

        st.info(
            "Enter a description and run Semantic Visual Search "
            "to display ranked video frames."
    )
                        


# ==================================================
# 15. ANALYSIS INFORMATION
# ==================================================

if st.session_state["analysis_meta"]:
    st.divider()

    render_section_header(
        "Analysis Session Information",
        "Summary of the most recent analysis session."
    )

    meta = st.session_state["analysis_meta"]

    render_metric_cards([
        (
            "Completed Videos",
            meta.get("completed_videos", 0),
            "Successfully processed"
        ),
        (
            "Selected Videos",
            meta.get("selected_videos", 0),
            "Uploaded files"
        ),
        (
            "Sampled Frames",
            meta.get("sampled_frames", 0),
            "Frames available for search"
        )
    ])

    if meta.get("completed_at"):
        try:
            completed_time = datetime.fromisoformat(
                meta["completed_at"]
            )

            st.caption(
                "Analysis completed: "
                + completed_time.strftime(
                    "%d %b %Y, %I:%M %p"
                )
            )

        except (TypeError, ValueError):
            pass


# ==================================================
# 16. CLEAR RESULTS
# ==================================================

st.divider()

with st.expander("Reset Analysis"):
    st.warning(
        "This clears the current analysis results from the app session."
    )

    if st.button(
        "Clear All Analysis Results",
        type="secondary"
    ):
        for key, value in DEFAULT_STATE.items():
            st.session_state[key] = (
                value.copy()
                if isinstance(value, (list, dict))
                else value
            )

        st.rerun()


# ==================================================
# 17. FOOTER
# ==================================================

st.divider()

st.caption(
    "HK AURA AI | One Vision. One Intelligence."
)

st.caption(
    "This prototype analyses uploaded video frames for visual information. "
    "Use only footage you have permission to analyse. "
    "It does not identify people or provide identity recognition."
)

st.caption(
    "Session time: "
    + datetime.now().strftime("%d %b %Y, %I:%M %p")
    )
            
