
import streamlit as st

st.set_page_config(
    page_title="HK AURA AI",
    page_icon="🔍",
    layout="wide"
)

st.title("HK AURA AI")
st.subheader("One Vision. One Intelligence.")

st.markdown("""
### Hyper Tech Kira AI
AI-powered visual analysis and information retrieval.

Upload a video to begin your analysis.
""")

st.divider()

st.header("Video Analysis")

video = st.file_uploader(
    "Upload a video",
    type=["mp4", "mov", "avi"]
)

if video is not None:
    st.success("Video uploaded successfully!")

    st.video(video)

    st.info(
        "Video received. Analysis module is under development."
    )

st.divider()

st.caption("HK AURA AI | Prototype Version 1.0")
st.caption("Created by Team HK AURA AI")
