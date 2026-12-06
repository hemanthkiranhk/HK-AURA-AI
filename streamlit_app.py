
import streamlit as st
import cv2
import tempfile
import os

# Try loading the AI module without preventing the app from starting
try:
    from object_detection import detect_objects
    AI_AVAILABLE = True
    AI_ERROR = None
except Exception as error:
    AI_AVAILABLE = False
    AI_ERROR = str(error)


st.set_page_config(
    page_title="HK AURA AI",
    page_icon="🔍",
    layout="wide"
)

st.title("HK AURA AI")
st.subheader("One Vision. One Intelligence.")
st.write("AI-powered visual analysis and video information retrieval.")

st.divider()
st.header("Video Analysis")

if not AI_AVAILABLE:
    st.warning("AI detection is temporarily unavailable.")
    st.caption("Video upload and frame extraction can still work.")

uploaded_file = st.file_uploader(
    "Upload a video",
    type=["mp4", "mov", "avi"]
)

if uploaded_file is not None:
    st.success("Video uploaded successfully!")
    st.video(uploaded_file)

    if st.button("Extract Video Frames"):
        temp_path = None
        video = None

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

            else:
                total_frames = int(
                    video.get(cv2.CAP_PROP_FRAME_COUNT)
                )

                fps = video.get(cv2.CAP_PROP_FPS)

                st.write("Total frames:", total_frames)
                st.write("Frames per second:", round(fps, 2))

                if total_frames > 0:
                    interval = max(1, total_frames // 5)
                    extracted = 0

                    st.subheader("Extracted Frames")

                    for frame_number in range(
                        0, total_frames, interval
                    ):
                        video.set(
                            cv2.CAP_PROP_POS_FRAMES,
                            frame_number
                        )

                        success, frame = video.read()

                        if not success:
                            continue

                        if AI_AVAILABLE:
                            try:
                                annotated_frame, detected_objects = (
                                    detect_objects(frame)
                                )

                                annotated_rgb = cv2.cvtColor(
                                    annotated_frame,
                                    cv2.COLOR_BGR2RGB
                                )

                                st.subheader("AI Object Detection")
                                st.image(
                                    annotated_rgb,
                                    caption=f"Analysed frame {frame_number}",
                                    use_container_width=True
                                )

                                st.write(
                                    "Detected objects:",
                                    detected_objects
                                )

                            except Exception as ai_error:
                                st.warning(
                                    f"AI analysis failed: {ai_error}"
                                )

                                frame_rgb = cv2.cvtColor(
                                    frame,
                                    cv2.COLOR_BGR2RGB
                                )

                                st.image(
                                    frame_rgb,
                                    caption=f"Frame {frame_number}",
                                    use_container_width=True
                                )
                        else:
                            frame_rgb = cv2.cvtColor(
                                frame,
                                cv2.COLOR_BGR2RGB
                            )

                            st.image(
                                frame_rgb,
                                caption=f"Frame {frame_number}",
                                use_container_width=True
                            )

                        extracted += 1

                        if extracted >= 5:
                            break

                    st.success(
                        f"Successfully extracted {extracted} frames."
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
    "HK AURA AI | Initial video processing prototype"
                )

