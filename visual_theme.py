
import streamlit as st


# ============================================================
# HK HYPERTECH — AURA AI
# VISUAL THEME VERSION 10.0
# ============================================================


def apply_visual_theme():

    st.markdown(
        """
        <style>

        /* MAIN APPLICATION */

        .stApp {
            background:
                radial-gradient(
                    circle at 15% 5%,
                    rgba(35, 75, 145, 0.16),
                    transparent 35%
                ),
                linear-gradient(
                    135deg,
                    #07101f,
                    #0b1427,
                    #101b31
                );

            color: #eaf2ff;
        }


        /* MAIN CONTENT */

        .block-container {
            max-width: 1450px;
            padding-top: 2rem;
            padding-bottom: 3rem;
        }


        /* HEADINGS */

        h1, h2, h3 {
            color: #eaf2ff !important;
            font-weight: 750 !important;
        }

        p, label, .stMarkdown {
            color: #c5d3e8;
        }


        /* SIDEBAR */

        section[data-testid="stSidebar"] {
            background: linear-gradient(
                180deg,
                #0a1427,
                #101e37
            );

            border-right: 1px solid
                rgba(110, 160, 230, 0.18);
        }

        section[data-testid="stSidebar"] h1,
        section[data-testid="stSidebar"] h2,
        section[data-testid="stSidebar"] h3 {
            color: #eaf2ff !important;
        }


        /* BUTTONS */

        .stButton > button,
        .stDownloadButton > button {
            background: linear-gradient(
                135deg,
                #2458a8,
                #347de0
            );

            color: white;
            border: 1px solid
                rgba(150, 195, 255, 0.25);

            border-radius: 10px;
            font-weight: 700;

            min-height: 42px;

            transition: 0.2s ease;
        }

        .stButton > button:hover,
        .stDownloadButton > button:hover {
            background: linear-gradient(
                135deg,
                #347de0,
                #5598ff
            );

            border-color: #8dbbff;
            color: white;
            transform: translateY(-1px);
        }


        /* INPUT FIELDS */

        .stTextInput input,
        .stTextArea textarea,
        .stNumberInput input {
            background: #111f36 !important;
            color: #eaf2ff !important;

            border: 1px solid
                rgba(120, 165, 225, 0.3) !important;

            border-radius: 9px !important;
        }


        /* SELECT BOXES */

        div[data-baseweb="select"] > div {
            background: #111f36;
            border-color:
                rgba(120, 165, 225, 0.3);
        }


        /* CARDS */

        div[data-testid="stMetric"] {
            background: rgba(20, 38, 67, 0.72);

            border: 1px solid
                rgba(105, 155, 220, 0.2);

            border-radius: 13px;
            padding: 15px;
        }


        /* EXPANDERS */

        details {
            background: rgba(16, 31, 55, 0.75);
            border: 1px solid
                rgba(105, 155, 220, 0.2);

            border-radius: 11px;
        }


        /* TABS */

        button[data-baseweb="tab"] {
            color: #a9bddb;
            font-weight: 650;
        }

        button[data-baseweb="tab"][aria-selected="true"] {
            color: #75adff;
        }


        /* DATAFRAMES */

        div[data-testid="stDataFrame"] {
            border: 1px solid
                rgba(105, 155, 220, 0.2);

            border-radius: 10px;
            overflow: hidden;
        }


        /* FILE UPLOADER */

        section[data-testid="stFileUploader"] {
            background: rgba(18, 34, 60, 0.65);

            border: 1px dashed
                rgba(110, 165, 240, 0.45);

            border-radius: 12px;
            padding: 10px;
        }


        /* DIVIDERS */

        hr {
            border-color:
                rgba(115, 160, 220, 0.18);
        }


        /* STATUS TEXT */

        .stCaption {
            color: #8fa7c8 !important;
        }


        /* MOBILE RESPONSIVE */

        @media (max-width: 768px) {

            .block-container {
                padding-left: 1rem;
                padding-right: 1rem;
            }

            h1 {
                font-size: 1.7rem !important;
            }

            h2 {
                font-size: 1.35rem !important;
            }

        }

        </style>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# BRAND HEADER
# ============================================================

def render_brand_header(
    title="HK HYPERTECH",
    subtitle="AURA AI",
    tagline="One Vision. One Intelligence.",
    version="VERSION 10.0",
    **kwargs
):

    st.markdown(
        f"""
        <div style="
            padding: 25px 20px;
            margin-bottom: 22px;

            background: linear-gradient(
                135deg,
                rgba(17, 37, 72, 0.96),
                rgba(8, 17, 34, 0.98)
            );

            border: 1px solid
                rgba(105, 160, 235, 0.28);

            border-radius: 17px;

            text-align: center;

            box-shadow:
                0 8px 30px
                rgba(0, 0, 0, 0.2);
        ">

            <div style="
                color: #eaf2ff;
                font-size: 25px;
                font-weight: 850;
                letter-spacing: 3px;
            ">
                {title}
            </div>

            <div style="
                color: #78adff;
                font-size: 29px;
                font-weight: 800;
                margin-top: 5px;
                letter-spacing: 2px;
            ">
                {subtitle}
            </div>

            <div style="
                color: #b5c8e5;
                font-size: 13px;
                margin-top: 9px;
            ">
                {tagline}
            </div>

            <div style="
                color: #7089ad;
                font-size: 10px;
                margin-top: 12px;
                letter-spacing: 2px;
            ">
                {version}
            </div>

        </div>
        """,
        unsafe_allow_html=True
    )
    
