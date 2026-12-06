
import streamlit as st
import cv2
import tempfile
import os

st.set_page_config(
    page_title="HK AURA AI",
    page_icon="🔍",
    layout="wide"
)

st.title("HK AURA AI")
st.subheader("One Vision. One Intelligence.")

st.write(
    "AI-powered visual analysis and "
    "video information retrieval prototype."
)

st.info("Prototype Version 0.1 — Initial Development")

uploaded_file = st.file_uploader(
    "Upload a sample video",
    type=["mp4", "avi", "mov"]
)

if uploaded_file is not None:
    st.video(uploaded_file)

    temp_path = None

    try:
        with tempfile.NamedTemporaryFile(
            delete=False,
            suffix=".mp4"
        ) as temp:
            temp.write(uploaded_file.getvalue())
            temp_path = temp.name

        video = cv2.VideoCapture(temp_path)

        if video.isOpened():
            fps = video.get(cv2.CAP_PROP_FPS)
            frames = video.get(cv2.CAP_PROP_FRAME_COUNT)

            duration = frames / fps if fps > 0 else 0

            st.success("Video loaded successfully!")

            col1, col2, col3 = st.columns(3)

            col1.metric("Frame Count", int(frames))
            col2.metric("Frame Rate", f"{fps:.2f} FPS")
            col3.metric("Duration", f"{duration:.2f} sec")

            video.release()
        else:
            st.error("Unable to read this video.")

    finally:
        if temp_path and os.path.exists(temp_path):
            os.remove(temp_path)

else:
    st.warning("Upload a sample video to begin.")
  
