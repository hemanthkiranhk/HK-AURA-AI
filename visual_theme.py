
import streamlit as st


def apply_theme():
    """Apply the HK AURA AI premium visual theme."""

    st.markdown(
        """
        <style>
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        :root {
            --aura-bg: #080d18;
            --aura-panel: #111a2b;
            --aura-panel-light: #17243a;
            --aura-cyan: #35d9ff;
            --aura-purple: #9b7bff;
            --aura-text: #edf4ff;
            --aura-muted: #9aabc2;
            --aura-border: rgba(130, 165, 210, 0.20);
        }

        html, body, [class*="css"] {
            font-family: 'Inter', sans-serif;
        }

        .stApp {
            background:
                radial-gradient(ellipse at 10% 0%,
                rgba(42, 111, 190, 0.16), transparent 38%),
                radial-gradient(ellipse at 95% 15%,
                rgba(121, 77, 210, 0.13), transparent 34%),
                var(--aura-bg);
            color: var(--aura-text);
        }

        [data-testid="stHeader"] {
            background: rgba(8, 13, 24, 0.85);
        }

        [data-testid="stSidebar"] {
            background: linear-gradient(
                180deg, #101a2d 0%, #0a1120 100%
            );
            border-right: 1px solid var(--aura-border);
        }

        [data-testid="stSidebar"] * {
            color: var(--aura-text);
        }

        h1, h2, h3, h4 {
            color: var(--aura-text) !important;
            letter-spacing: -0.5px;
        }

        p, label, li {
            color: var(--aura-muted);
        }

        [data-testid="stMetric"] {
            background: linear-gradient(
                145deg,
                rgba(25, 42, 67, 0.95),
                rgba(15, 25, 43, 0.95)
            );
            border: 1px solid var(--aura-border);
            border-radius: 16px;
            padding: 17px;
            box-shadow: 0 8px 28px rgba(0, 0, 0, 0.18);
        }

        [data-testid="stMetricLabel"] {
            color: var(--aura-muted) !important;
        }

        [data-testid="stMetricValue"] {
            color: var(--aura-cyan) !important;
            font-weight: 800;
        }

        div.stButton > button {
            background: linear-gradient(
                100deg, #147cbb, #6551c9
            );
            color: white;
            border: 1px solid rgba(100, 190, 255, 0.35);
            border-radius: 11px;
            font-weight: 700;
            min-height: 44px;
            transition: all 0.2s ease;
        }

        div.stButton > button:hover {
            border-color: var(--aura-cyan);
            box-shadow: 0 0 18px rgba(53, 217, 255, 0.22);
            transform: translateY(-1px);
        }

        input, textarea, [data-baseweb="select"] {
            border-radius: 10px !important;
        }

        [data-testid="stFileUploader"] {
            background: rgba(19, 32, 52, 0.65);
            border: 1px dashed rgba(53, 217, 255, 0.45);
            border-radius: 15px;
            padding: 12px;
        }

        [data-testid="stDataFrame"],
        [data-testid="stTable"] {
            border: 1px solid var(--aura-border);
            border-radius: 12px;
            overflow: hidden;
        }

        [data-testid="stExpander"] {
            border: 1px solid var(--aura-border);
            border-radius: 12px;
            background: rgba(17, 26, 43, 0.65);
        }

        [data-testid="stProgressBar"] > div > div {
            background: linear-gradient(
                90deg, var(--aura-cyan), var(--aura-purple)
            );
        }

        .aura-brand {
            padding: 25px 24px;
            margin-bottom: 22px;
            border: 1px solid var(--aura-border);
            border-radius: 20px;
            background: linear-gradient(
                115deg,
                rgba(19, 49, 77, 0.94),
                rgba(40, 30, 78, 0.90)
            );
            box-shadow: 0 12px 35px rgba(0, 0, 0, 0.22);
        }

        .aura-brand-name {
            font-size: clamp(27px, 5vw, 42px);
            font-weight: 800;
            letter-spacing: 1px;
            color: white;
            margin: 0;
        }

        .aura-brand-name span {
            color: var(--aura-cyan);
        }

        .aura-tagline {
            color: #c2d6ee;
            font-size: 14px;
            margin-top: 7px;
        }

        .aura-eyebrow {
            color: var(--aura-cyan);
            font-size: 11px;
            font-weight: 700;
            letter-spacing: 2px;
            text-transform: uppercase;
            margin-bottom: 8px;
        }

        .aura-divider {
            height: 1px;
            background: linear-gradient(
                90deg,
                transparent,
                rgba(53, 217, 255, 0.55),
                transparent
            );
            margin: 18px 0;
        }

        @media (max-width: 768px) {
            .aura-brand {
                padding: 19px 16px;
                border-radius: 15px;
            }

            [data-testid="stMetric"] {
                padding: 12px;
            }

            section.main > div {
                padding-left: 0.8rem;
                padding-right: 0.8rem;
            }
        }

        @media (prefers-reduced-motion: reduce) {
            *, *::before, *::after {
                transition-duration: 0.01ms !important;
                animation-duration: 0.01ms !important;
            }
        }
        </style>
        """,
        unsafe_allow_html=True
    )


def render_brand_header():
    """Render the main HK AURA AI brand banner."""

    st.markdown(
        """
        <div class="aura-brand">
            <div class="aura-eyebrow">
                AI POWERED VISUAL INTELLIGENCE
            </div>
            <div class="aura-brand-name">
                HK AURA <span>AI</span>
            </div>
            <div class="aura-tagline">
                One Vision. One Intelligence.
            </div>
            <div class="aura-divider"></div>
            <div class="aura-tagline">
                Intelligent video analysis · Visual search ·
                AI-assisted insights
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
  
