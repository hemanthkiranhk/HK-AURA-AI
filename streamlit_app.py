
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

try:
    from object_detection import detect_objects
    AI_AVAILABLE = True
    AI_ERROR = None
except Exception as error:
    AI_AVAILABLE = False
    AI_ERROR = str(error)

st.title("HK AURA AI")
st.subheader("One Vision. One Intelligence.")
st.write("AI-powered visual analysis and video information retrieval.")

st.divider()
st.header("Multi-Video Analysis")

if not AI_AVAILABLE:
    st.error("AI detection unavailable.")
    st.code(AI_ERROR)
    st.stop()

st.success("AI detection module loaded.")

uploaded_files = st.file_uploader(
    "Upload one or more videos",
    type=["mp4", "mov", "avi"],
    accept_multiple_files=True
)

confidence = st.slider(
    "Detection confidence",
    0.10, 0.90, 0.25, 0.05
)

sample_rate = st.slider(
    "Frames analysed per second",
    1, 3, 1
)

max_frames = st.number_input(
    "Maximum frames per video",
    min_value=10,
    max_value=300,
    value=120,
    step=10
)

if uploaded_files:

    st.write(f"Videos selected: {len(uploaded_files)}")

    for uploaded in uploaded_files:
        st.write("•", uploaded.name)

    if st.button("Analyse All Videos", type="primary"):

        all_rows = []
        all_frames = []
        all_objects = []

        progress = st.progress(0)
        status = st.empty()

        for video_index, uploaded in enumerate(uploaded_files):

            temp_path = None
            video = None

            st.header(f"Video {video_index + 1}: {uploaded.name}")

            try:
                with tempfile.NamedTemporaryFile(
                    delete=False,
                    suffix=".mp4"
                ) as temp_file:
                    temp_file.write(uploaded.getbuffer())
                    temp_path = temp_file.name

                video = cv2.VideoCapture(temp_path)

                if not video.isOpened():
                    st.warning("Could not read this video.")
                    continue

                total_frames = int(
                    video.get(cv2.CAP_PROP_FRAME_COUNT)
                )
                fps = video.get(cv2.CAP_PROP_FPS)

                if fps <= 0:
                    st.warning("Invalid video frame rate.")
                    continue

                st.write("Total frames:", total_frames)
                st.write("FPS:", round(fps, 2))
                st.write("Duration:", round(total_frames / fps, 2), "seconds")

                interval = max(1, int(fps / sample_rate))

                frame_numbers = list(
                    range(0, total_frames, interval)
                )[:int(max_frames)]

                video_rows = []

                for frame_index, frame_number in enumerate(frame_numbers):

                    video.set(
                        cv2.CAP_PROP_POS_FRAMES,
                        frame_number
                    )

                    success, frame = video.read()

                    if not success:
                        continue

                    timestamp = round(frame_number / fps, 2)

                    annotated, detections = detect_objects(
                        frame,
                        confidence
                    )

                    frame_rgb = cv2.cvtColor(
                        annotated,
                        cv2.COLOR_BGR2RGB
                    )

                    # Keep one record per object category per frame
                    unique_objects = {}

                    for item in detections:
                        label = item["object"]

                        if (
                            label not in unique_objects
                            or item["confidence"] >
                            unique_objects[label]
                        ):
                            unique_objects[label] = item["confidence"]

                    for label, score in unique_objects.items():

                        row = {
                            "Video": uploaded.name,
                            "Timestamp": timestamp,
                            "Frame": frame_number,
                            "Object": label,
                            "Confidence": round(score, 3)
                        }

                        video_rows.append(row)
                        all_rows.append(row)
                        all_objects.append(label)

                    all_frames.append({
                        "video": uploaded.name,
                        "timestamp": timestamp,
                        "objects": list(unique_objects.keys()),
                        "image": frame_rgb
                    })

                    if frame_index < 3:
                        with st.expander(
                            f"Frame at {timestamp}s"
                        ):
                            st.image(
                                frame_rgb,
                                use_container_width=True
                            )
                            st.write(
                                "Objects:",
                                list(unique_objects.keys())
                            )

                st.success(
                    f"Completed {uploaded.name}: "
                    f"{len(frame_numbers)} sampled frames."
                )

            except Exception as error:
                st.error(f"Video processing error: {error}")

            finally:
                if video is not None:
                    video.release()

                if temp_path and os.path.exists(temp_path):
                    os.remove(temp_path)

            progress.progress(
                (video_index + 1) / len(uploaded_files)
            )

            status.write(
                f"Processed {video_index + 1} "
                f"of {len(uploaded_files)} videos."
            )

        st.divider()
        st.header("Combined AI Results")

        if all_rows:

            results_df = pd.DataFrame(all_rows)

            st.metric(
                "Total object detections",
                len(results_df)
            )

            st.metric(
                "Videos analysed",
                len(uploaded_files)
            )

            st.subheader("Search Objects Across Videos")

            available_objects = sorted(
                results_df["Object"].unique().tolist()
            )

            selected_object = st.selectbox(
                "Choose an object",
                available_objects
            )

            matches = results_df[
                results_df["Object"] == selected_object
            ]

            st.write(
                f"Found {len(matches)} matching "
                f"frame observations."
            )

            st.dataframe(
                matches,
                use_container_width=True
            )

            st.subheader("Matching Frames")

            for _, match in matches.iterrows():

                matching_frame = next(
                    (
                        item for item in all_frames
                        if item["video"] == match["Video"]
                        and item["timestamp"] == match["Timestamp"]
                    ),
                    None
                )

                if matching_frame:
                    with st.expander(
                        f"{match['Video']} — "
                        f"{match['Timestamp']} seconds"
                    ):
                        st.image(
                            matching_frame["image"],
                            use_container_width=True
                        )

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
                summary.set_index("Object")
            )

            st.dataframe(
                summary,
                use_container_width=True
            )

            st.download_button(
                "Download Combined CSV Report",
                data=results_df.to_csv(
                    index=False
                ).encode("utf-8"),
                file_name="hk_aura_multi_video_report.csv",
                mime="text/csv"
            )

        else:
            st.warning(
                "No supported objects were detected."
            )

else:
    st.info("Upload videos to begin analysis.")

st.divider()
st.caption(
    "HK AURA AI | Multi-Video Visual Information Retrieval"
                    )
