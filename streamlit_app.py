
import streamlit as st
import cv2
import tempfile
import os
import pandas as pd
from collections import Counter

st.set_page_config(
    page_title="HK AURA AI",
    page_icon="🔍",
    layout="wide"
)

# Optional AI module
try:
    from object_detection import detect_objects
    AI_AVAILABLE = True
    AI_ERROR = None
except Exception as error:
    AI_AVAILABLE = False
    AI_ERROR = str(error)


st.title("HK AURA AI")
st.subheader("One Vision. One Intelligence.")
st.write(
    "AI-powered visual analysis and video information retrieval."
)

st.divider()
st.header("Video Analysis")

if AI_AVAILABLE:
    st.success("AI detection module loaded.")
else:
    st.warning("AI detection is temporarily unavailable.")
    st.caption(AI_ERROR)

uploaded_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "mov", "avi"]
)

if uploaded_file is not None:

    st.success("Video uploaded successfully!")
    st.video(uploaded_file)

    confidence = st.slider(
        "AI detection confidence",
        min_value=0.10,
        max_value=0.90,
        value=0.25,
        step=0.05
    )

    sample_rate = st.slider(
        "Frames to analyse per second",
        min_value=1,
        max_value=3,
        value=1
    )

    max_frames = st.number_input(
        "Maximum frames to analyse",
        min_value=10,
        max_value=300,
        value=120,
        step=10
    )

    if st.button("Start Video Analysis", type="primary"):

        temp_path = None
        video = None
        all_detections = []
        report_rows = []

        try:
            with tempfile.NamedTemporaryFile(
                delete=False,
                suffix=".mp4"
            ) as temp_file:

                temp_file.write(uploaded_file.getbuffer())
                temp_path = temp_file.name

            video = cv2.VideoCapture(temp_path)

            if not video.isOpened():
                st.error("Could not read this video.")
                st.stop()

            total_frames = int(
                video.get(cv2.CAP_PROP_FRAME_COUNT)
            )

            fps = video.get(cv2.CAP_PROP_FPS)

            if fps <= 0:
                st.error("Invalid video frame rate.")
                st.stop()

            duration = total_frames / fps

            st.subheader("Video Information")

            col1, col2, col3 = st.columns(3)

            col1.metric("Total frames", total_frames)
            col2.metric("Frame rate", f"{fps:.2f} FPS")
            col3.metric("Duration", f"{duration:.1f} sec")

            interval = max(
                1,
                int(fps / sample_rate)
            )

            frame_numbers = list(
                range(0, total_frames, interval)
            )

            frame_numbers = frame_numbers[:int(max_frames)]

            st.subheader("Analysis Progress")

            progress = st.progress(0)
            status = st.empty()

            st.subheader("Analysed Frames")

            frame_container = st.container()

            for index, frame_number in enumerate(frame_numbers):

                video.set(
                    cv2.CAP_PROP_POS_FRAMES,
                    frame_number
                )

                success, frame = video.read()

                if not success:
                    continue

                timestamp = frame_number / fps

                if AI_AVAILABLE:

                    annotated_frame, detections = (
                        detect_objects(
                            frame,
                            confidence
                        )
                    )

                    frame_rgb = cv2.cvtColor(
                        annotated_frame,
                        cv2.COLOR_BGR2RGB
                    )

                    with frame_container:
                        with st.expander(
                            f"Frame {index + 1} | {timestamp:.2f} seconds",
                            expanded=(index < 2)
                        ):
                            st.image(
                                frame_rgb,
                                use_container_width=True
                            )

                            if detections:
                                st.write("Detected objects:")

                                for item in detections:
                                    st.write(
                                        f"• {item['object']} "
                                        f"({item['confidence']:.0%})"
                                    )

                                    all_detections.append(
                                        item["object"]
                                    )

                                    report_rows.append({
                                        "Frame": frame_number,
                                        "Timestamp (seconds)": round(
                                            timestamp, 2
                                        ),
                                        "Object": item["object"],
                                        "Confidence": item["confidence"]
                                    })
                            else:
                                st.info(
                                    "No supported objects detected "
                                    "in this frame."
                                )

                else:
                    frame_rgb = cv2.cvtColor(
                        frame,
                        cv2.COLOR_BGR2RGB
                    )

                    with frame_container:
                        with st.expander(
                            f"Frame {index + 1}"
                        ):
                            st.image(
                                frame_rgb,
                                use_container_width=True
                            )

                progress.progress(
                    (index + 1) / len(frame_numbers)
                )

                status.write(
                    f"Analysing frame {index + 1} "
                    f"of {len(frame_numbers)}"
                )

            st.success("Video frame processing completed!")

            if AI_AVAILABLE:

                st.divider()
                st.header("AI Analysis Results")

                if all_detections:

                    counts = Counter(all_detections)

                    col1, col2 = st.columns(2)

                    col1.metric(
                        "Total detections",
                        len(all_detections)
                    )

                    col2.metric(
                        "Unique object categories",
                        len(counts)
                    )

                    st.subheader("Object Frequency")

                    summary_df = pd.DataFrame(
                        counts.items(),
                        columns=["Object", "Count"]
                    ).sort_values(
                        "Count",
                        ascending=False
                    )

                    st.bar_chart(
                        summary_df.set_index("Object")
                    )

                    st.dataframe(
                        summary_df,
                        use_container_width=True
                    )

                    st.subheader("Search Detected Objects")

                    search = st.text_input(
                        "Search an object category"
                    )

                    filtered = summary_df[
                        summary_df["Object"].str.contains(
                            search,
                            case=False
                        )
                    ]

                    st.dataframe(
                        filtered,
                        use_container_width=True
                    )

                    report_df = pd.DataFrame(report_rows)

                    st.download_button(
                        "Download CSV Analysis Report",
                        data=report_df.to_csv(
                            index=False
                        ).encode("utf-8"),
                        file_name="hk_aura_analysis.csv",
                        mime="text/csv"
                    )

                else:
                    st.info(
                        "No supported objects were detected "
                        "in the analysed frames."
                    )

            else:
                st.warning(
                    "Frames were processed, but AI detection "
                    "was unavailable."
                )

        except Exception as error:
            st.error(f"Processing error: {error}")

        finally:
            if video is not None:
                video.release()

            if temp_path and os.path.exists(temp_path):
                os.remove(temp_path)

else:
    st.info("Upload a video to begin analysis.")

st.divider()

st.caption(
    "HK AURA AI | Video Analysis Prototype | "
    "One Vision. One Intelligence."
                        )
