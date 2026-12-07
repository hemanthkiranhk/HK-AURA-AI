
import streamlit as st
import streamlit.components.v1 as components


def apply_aura_fx():

    st.markdown("""
    <style>

    /* Main background */
    .stApp {
        background:
            radial-gradient(
                circle at 15% 15%,
                rgba(0, 180, 255, 0.13),
                transparent 35%
            ),
            radial-gradient(
                circle at 85% 80%,
                rgba(130, 50, 255, 0.12),
                transparent 35%
            ),
            linear-gradient(
                135deg,
                #030712,
                #071426,
                #020617
            );

        color: #e6f7ff;
    }

    /* Animated grid */
    .stApp::before {
        content: "";
        position: fixed;
        inset: 0;

        background-image:
            linear-gradient(
                rgba(0, 210, 255, 0.045) 1px,
                transparent 1px
            ),
            linear-gradient(
                90deg,
                rgba(0, 210, 255, 0.045) 1px,
                transparent 1px
            );

        background-size: 45px 45px;

        animation: auraGrid 25s linear infinite;

        pointer-events: none;
        z-index: 0;
    }

    @keyframes auraGrid {
        from {
            transform: perspective(500px)
                       translateY(0);
        }

        to {
            transform: perspective(500px)
                       translateY(45px);
        }
    }

    /* Glowing headings */
    h1, h2, h3 {
        color: #e8faff !important;

        text-shadow:
            0 0 8px rgba(0, 210, 255, 0.55),
            0 0 22px rgba(0, 140, 255, 0.25);
    }

    /* Glass panels */
    div[data-testid="stMetric"] {
        background: rgba(7, 25, 48, 0.72);

        border: 1px solid
            rgba(0, 210, 255, 0.35);

        border-radius: 15px;

        padding: 18px;

        box-shadow:
            0 0 15px rgba(0, 190, 255, 0.12),
            inset 0 0 15px rgba(0, 190, 255, 0.04);

        backdrop-filter: blur(12px);
    }

    /* Buttons */
    .stButton > button {
        background:
            linear-gradient(
                110deg,
                #075985,
                #0369a1,
                #4338ca
            );

        color: white;

        border: 1px solid #38bdf8;

        border-radius: 10px;

        box-shadow:
            0 0 12px rgba(0, 190, 255, 0.3);

        transition: 0.25s ease;
    }

    .stButton > button:hover {
        transform: translateY(-2px);

        box-shadow:
            0 0 22px rgba(0, 210, 255, 0.65);

        border-color: #a5f3fc;
    }

    /* Inputs */
    input, textarea {
        background-color: #071426 !important;
        color: #e0f7ff !important;
        border-color: #164e63 !important;
    }

    /* Sidebar */
    section[data-testid="stSidebar"] {
        background:
            linear-gradient(
                180deg,
                #061426,
                #030712
            );

        border-right:
            1px solid rgba(0, 200, 255, 0.2);
    }

    /* Dataframes */
    div[data-testid="stDataFrame"] {
        border: 1px solid
            rgba(0, 200, 255, 0.25);

        border-radius: 12px;

        overflow: hidden;
    }

    /* Subtle divider */
    hr {
        border-color:
            rgba(0, 200, 255, 0.25);
    }

    </style>
    """, unsafe_allow_html=True)


def render_aura_scanner():

    components.html("""
    <div class="scanner">
        <div class="scanner-ring"></div>
        <div class="scanner-ring second"></div>
        <div class="scanner-core">AURA</div>
    </div>

    <style>

    .scanner {
        width: 170px;
        height: 170px;
        margin: 20px auto;
        position: relative;

        display: flex;
        align-items: center;
        justify-content: center;
    }

    .scanner-ring {
        position: absolute;

        width: 150px;
        height: 150px;

        border-radius: 50%;

        border: 2px solid transparent;

        border-top-color: #22d3ee;
        border-right-color: #2563eb;

        box-shadow:
            0 0 18px #0891b2;

        animation: spin 4s linear infinite;
    }

    .scanner-ring.second {
        width: 115px;
        height: 115px;

        border-top-color: #a78bfa;
        border-right-color: #22d3ee;

        animation-direction: reverse;
        animation-duration: 3s;
    }

    .scanner-core {
        color: #67e8f9;

        font-size: 23px;
        font-weight: 800;
        letter-spacing: 5px;

        text-shadow:
            0 0 12px #06b6d4,
            0 0 25px #2563eb;
    }

    @keyframes spin {
        to {
            transform: rotate(360deg);
        }
    }

    </style>
    """, height=200)


