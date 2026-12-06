
import streamlit as st
import cv2
import tempfile
import os
import pandas as pd
from io import BytesIO

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4, landscape
from reportlab.platypus import (
    SimpleDocTemplate,
    Paragraph,
    Spacer,
    Table,
    TableStyle
)
from reportlab.lib.styles import getSampleStyleSheet


# --------------------------------------------------
# PAGE CONFIGURATION
# --------------------------------------------------

st.set_page_config(
    page_title="HK AURA AI",
    page_icon="🔍",
    layout="wide"
)


# --------------------------------------------------
# AI MODULE
# --------------------------------------------------

try:
    from object_detection import detect_objects
    AI_AVAILABLE = True
    AI_ERROR = None

except Exception as error:
    AI_AVAILABLE = False
    AI_ERROR = str(error)


# --------------------------------------------------
# PDF REPORT GENERATOR
# --------------------------------------------------

def create_pdf(data, summary):

    buffer = BytesIO()

    document = SimpleDocTemplate(
        buffer,
        pagesize=landscape(A4)
    )

    styles = getSampleStyleSheet()
    elements = []

    elements.append(
        Paragraph(
            "HK AURA AI - Analysis Report",
            styles["Title"]
        )
    )

    elements.append(
        Paragraph(
            "One Vision. One Intelligence.",
            styles["Normal"]
        )
    )

    elements.append(Spacer(1, 18))

    elements.append(
        Paragraph(
            "Object Frequency Summary",
            styles["Heading2"]
        )
    )

    summary_table = [
        ["Object", "Observations"]
    ]

    for _, row in summary.iterrows():

        summary_table.append([
            str(row["Object"]),
            str(row["Observations"])
        ])

    table = Table(
        summary_table,
        repeatRows=1
    )

    table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.5, colors.grey),
        ("PADDING", (0, 0), (-1, -1), 7),
    ]))

    elements.append(table)
    elements.append(Spacer(1, 20))

    elements.append(
        Paragraph(
            "Detection Records",
            styles["Heading2"]
        )
    )

    records = [[
        "Video",
        "Timestamp",
        "Frame",
        "Object",
        "Confidence"
    ]]

    for _, row in data.iterrows():

        records.append([
            str(row["Video"])[:35],
            str(row["Timestamp"]),
            str(row["Frame"]),
            str(row["Object"]),
            str(row["Confidence"])
        ])

    records_table = Table(
        records,
        repeatRows=1
    )

    records_table.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), colors.darkblue),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.grey),
        ("FONTSIZE", (0, 0), (-1, -1), 8),
        ("PADDING", (0, 0), (-1, -1), 5),
    ]))

    elements.append(records_table)

    document.build(elements)

    buffer.seek(0)

    return buffer.getvalue()


# --------------------------------------------------
# MAIN HEADER
# --------------------------------------------------

st.title("HK AURA AI")

st.subheader(
    "One Vision. One Intelligence."
)

st.write(
    "AI-powered visual analysis and video information retrieval."
)

st.divider()

st.header("Visual Search Dashboard")


# --------------------------------------------------
# CHECK AI AVAILABILITY
# --------------------------------------------------

if not AI_AVAILABLE:

    st.error("AI detection is unavailable.")

    st.code(AI_ERROR)

    st.stop()

st.success("AI detection module loaded.")


# --------------------------------------------------
# VIDEO UPLOAD
# --------------------------------------------------

uploaded_files = st.file_uploader(
    "Upload multiple videos",
    type=["mp4", "mov", "avi"],
    accept_multiple_files=True
)


# --------------------------------------------------
# ANALYSIS SETTINGS
# --------------------------------------------------

confidence = st.slider(
    "Detection confidence",
    0.10,
    0.90,
    0.25,
    0.05
)

sample_rate = st.slider(
    "Frames analysed per second",
    1,
    3,
    1
)

max_frames = st.number_input(
    "Maximum frames per video",
    min_value=10,
    max_value=300,
    value=120,
    step=10
)


# --------------------------------------------------
# VIDEO ANALYSIS
# --------------------------------------------------

if uploaded_files:

    st.info(
        f"{len(uploaded_files)} video(s) selected."
    )

    if st.button(
        "Start Visual Analysis",
        type="primary"
    ):

        all_rows = []
        matching_frames = []

        progress = st.progress(0)
        status = st.empty()

        for video_index, uploaded in enumerate(uploaded_files):

            temp_path = None
            video = None

            st.subheader(
                f"Processing: {uploaded.name}"
            )

            try:

                extension = os.path.splitext(
                    uploaded.name
                )[1]

                if extension.lower() not in [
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
                        f"Could not read {uploaded.name}."
                    )

                else:

                    total_frames = int(
                        video.get(cv2.CAP_PROP_FRAME_COUNT)
                    )

                    fps = video.get(
                        cv2.CAP_PROP_FPS
                    )

                    if fps <= 0 or total_frames <= 0:

                        st.warning(
                            "Invalid video information."
                        )

                    else:

                        duration = total_frames / fps

                        st.write(
                            "Duration:",
                            round(duration, 2),
                            "seconds"
                        )

                        interval = max(
                            1,
                            int(fps / sample_rate)
                        )

                        frame_numbers = list(
                            range(0, total_frames, interval)
                        )[:int(max_frames)]

                        for frame_number in frame_numbers:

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

                            frame_rgb = cv2.cvtColor(
                                annotated,
                                cv2.COLOR_BGR2RGB
                            )

                            # Keep highest confidence
                            # per category in each frame.

                            unique_objects = {}

                            for item in detections:

                                label = item["object"]
                                score = item["confidence"]

                                if (
                                    label not in unique_objects
                                    or score > unique_objects[label]
                                ):

                                    unique_objects[label] = score

                            frame_objects = []

                            for label, score in unique_objects.items():

                                row = {
                                    "Video": uploaded.name,
                                    "Timestamp": timestamp,
                                    "Frame": frame_number,
                                    "Object": label,
                                    "Confidence": round(score, 3)
                                }

                                all_rows.append(row)

                                frame_objects.append(label)

                            if frame_objects:

                                matching_frames.append({
                                    "video": uploaded.name,
                                    "timestamp": timestamp,
                                    "objects": frame_objects,
                                    "image": frame_rgb
                                })

                        st.success(
                            f"Completed {uploaded.name}"
                        )

            except Exception as error:

                st.error(
                    f"Processing error: {error}"
                )

            finally:

                if video is not None:
                    video.release()

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

            progress.progress(
                (video_index + 1) / len(uploaded_files)
            )

            status.write(
                f"Completed {video_index + 1} "
                f"of {len(uploaded_files)} videos."
            )

        st.session_state["aura_rows"] = all_rows

        st.session_state["aura_frames"] = matching_frames

        st.success(
            "Visual analysis completed!"
        )


# --------------------------------------------------
# DASHBOARD RESULTS
# --------------------------------------------------

if "aura_rows" in st.session_state:

    rows = st.session_state["aura_rows"]

    frames = st.session_state["aura_frames"]

    st.divider()

    st.header("AI Search Results")

    if rows:

        results_df = pd.DataFrame(rows)

        # METRICS

        col1, col2, col3 = st.columns(3)

        col1.metric(
            "Total detections",
            len(results_df)
        )

        col2.metric(
            "Videos analysed",
            results_df["Video"].nunique()
        )

        col3.metric(
            "Object categories",
            results_df["Object"].nunique()
        )

        # OBJECT SEARCH

        st.divider()

        st.subheader("Object Search")

        search = st.text_input(
            "Search an object",
            placeholder="Example: car, chair, bottle..."
        )

        if search.strip():

            filtered = results_df[
                results_df["Object"].str.contains(
                    search.strip(),
                    case=False,
                    na=False
                )
            ]

        else:

            filtered = results_df

        st.write(
            f"Matching observations: {len(filtered)}"
        )

        st.dataframe(
            filtered,
            use_container_width=True
        )

        # VIDEO-WISE TIMELINE

        st.divider()

        st.subheader("Video-wise Timeline")

        if not filtered.empty:

            timeline = (
                filtered.groupby(
                    ["Video", "Timestamp"]
                )
                .size()
                .reset_index(name="Detections")
                .sort_values(
                    ["Video", "Timestamp"]
                )
            )

            st.bar_chart(
                timeline,
                x="Timestamp",
                y="Detections",
                color="Video"
            )

        else:

            st.info(
                "No matching objects found."
            )

        # MATCHING FRAME GALLERY

        st.divider()

        st.subheader("Matching Frame Gallery")

        if not filtered.empty:

            for _, match in filtered.iterrows():

                frame_data = next(
                    (
                        item for item in frames
                        if (
                            item["video"] == match["Video"]
                            and item["timestamp"] == match["Timestamp"]
                        )
                    ),
                    None
                )

                if frame_data:

                    with st.expander(
                        f"{match['Video']} | "
                        f"{match['Timestamp']} seconds | "
                        f"{match['Object']}"
                    ):

                        st.image(
                            frame_data["image"],
                            use_container_width=True
                        )

                        st.write(
                            "Detected categories:",
                            ", ".join(frame_data["objects"])
                        )

                        st.write(
                            "Confidence:",
                            f"{match['Confidence']:.1%}"
                        )

        # DETECTION CONFIDENCE

        st.divider()

        st.subheader("Detection Confidence")

        if not filtered.empty:

            confidence_chart = filtered[
                ["Timestamp", "Confidence"]
            ].copy()

            confidence_chart["Timestamp"] = pd.to_numeric(
                confidence_chart["Timestamp"],
                errors="coerce"
            )

            confidence_chart["Confidence"] = pd.to_numeric(
                confidence_chart["Confidence"],
                errors="coerce"
            )

            confidence_chart = confidence_chart.dropna()

            confidence_chart = (
                confidence_chart.groupby("Timestamp")["Confidence"]
                .mean()
                .sort_index()
            )

            st.line_chart(confidence_chart)

            st.caption(
                "Confidence values range from 0 to 1."
            )

        else:

            st.info(
                "No confidence data available."
            )

        # OBJECT FREQUENCY

        st.divider()

        st.subheader("Object Frequency")

        summary = (
            results_df.groupby("Object")
            .size()
            .reset_index(name="Observations")
            .sort_values(
                "Observations",
                ascending=False
            )
        )

        st.bar_chart(
            summary,
            x="Object",
            y="Observations",
            horizontal=True
        )

        st.dataframe(
            summary,
            use_container_width=True
        )

        # REPORT DOWNLOADS

        st.divider()

        st.subheader("Download Reports")

        csv_data = results_df.to_csv(
            index=False
        ).encode("utf-8")

        st.download_button(
            "Download CSV Report",
            data=csv_data,
            file_name="hk_aura_visual_search.csv",
            mime="text/csv"
        )

        try:

            pdf_data = create_pdf(
                results_df,
                summary
            )

            st.download_button(
                "Download PDF Report",
                data=pdf_data,
                file_name="hk_aura_analysis_report.pdf",
                mime="application/pdf"
            )

        except Exception as error:

            st.warning(
                f"PDF report unavailable: {error}"
            )

    else:

        st.warning(
            "No supported objects were detected."
        )

else:

    st.info(
        "Upload videos and start analysis to open the dashboard."
    )


# --------------------------------------------------
# FOOTER
# --------------------------------------------------

st.divider()

st.caption(
    "HK AURA AI | Visual Search Dashboard | "
    "One Vision. One Intelligence."
)
