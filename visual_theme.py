
import streamlit as st


def apply_theme():
    """HK AURA AI — Premium Intelligence Interface."""

    st.markdown(
        """
        <style>
        :root {
            --aura-bg: #080f1c;
            --aura-panel: #111d2e;
            --aura-panel-light: #17263b;
            --aura-cyan: #55c8ef;
            --aura-purple: #9184d9;
            --aura-text: #edf3fb;
            --aura-muted: #a3b1c4;
            --aura-border: rgba(145, 174, 207, 0.18);
        }

        /* Preserve familiar system typography */
        html, body, [class*="css"] {
            font-family: Arial, Helvetica, sans-serif;
        }

        .stApp {
            background: var(--aura-bg);
            color: var(--aura-text);
        }

        [data-testid="stHeader"] {
            background: rgba(8, 15, 28, 0.96);
        }

        [data-testid="stSidebar"] {
            background: #0c1727;
            border-right: 1px solid var(--aura-border);
        }

        [data-testid="stSidebar"] * {
            color: var(--aura-text);
        }

        h1, h2, h3, h4 {
            color: var(--aura-text) !important;
            letter-spacing: -0.35px;
            text-shadow: none !important;
        }

        p, label, li {
            color: var(--aura-muted);
        }

        /* Professional metric cards */
        [data-testid="stMetric"] {
            background: var(--aura-panel);
            border: 1px solid var(--aura-border);
            border-radius: 13px;
            padding: 15px;
            box-shadow: none;
        }

        [data-testid="stMetricLabel"] {
            color: var(--aura-muted) !important;
        }

        [data-testid="stMetricValue"] {
            color: var(--aura-cyan) !important;
            font-weight: 700;
        }

        /* Consistent buttons */
        div.stButton > button {
            background: #17618b;
            color: white;
            border: 1px solid #287ca7;
            border-radius: 9px;
            min-height: 43px;
            font-weight: 600;
            box-shadow: none;
            transition: background 0.18s ease;
        }

        div.stButton > button:hover {
            background: #2079a8;
            border-color: var(--aura-cyan);
            box-shadow: none;
            transform: none;
        }

        input, textarea, [data-baseweb="select"] {
            border-radius: 9px !important;
        }

        /* Video uploader */
        [data-testid="stFileUploader"] {
            background: var(--aura-panel);
            border: 1px dashed rgba(85, 200, 239, 0.4);
            border-radius: 12px;
            padding: 12px;
        }

        /* Tables and expanders */
        [data-testid="stDataFrame"],
        [data-testid="stTable"] {
            border: 1px solid var(--aura-border);
            border-radius: 10px;
            overflow: hidden;
        }

        [data-testid="stExpander"] {
            border: 1px solid var(--aura-border);
            border-radius: 10px;
            background: var(--aura-panel);
        }

        [data-testid="stProgressBar"] > div > div {
            background: var(--aura-cyan);
        }

        /* HK AURA brand banner */
        .aura-brand {
            padding: 25px 24px;
            margin-bottom: 20px;
            border: 1px solid var(--aura-border);
            border-radius: 15px;
            background: linear-gradient(
                115deg,
                #142a42,
                #17243b
            );
        }

        .aura-brand-name {
            font-size: clamp(27px, 5vw, 40px);
            font-weight: 800;
            letter-spacing: 0.5px;
            color: #ffffff;
            margin: 0;
        }

        .aura-brand-name span {
            color: var(--aura-cyan);
        }

        .aura-tagline {
            color: #bdcce0;
            font-size: 14px;
            margin-top: 7px;
            line-height: 1.6;
        }

        .aura-eyebrow {
            color: var(--aura-cyan);
            font-size: 10px;
            font-weight: 700;
            letter-spacing: 1.8px;
            text-transform: uppercase;
            margin-bottom: 9px;
        }

        .aura-divider {
            height: 1px;
            background: var(--aura-border);
            margin: 17px 0;
        }

        @media (max-width: 768px) {
            .aura-brand {
                padding: 19px 16px;
                border-radius: 12px;
            }

            [data-testid="stMetric"] {
                padding: 11px;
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
    """Render the HK AURA AI brand banner."""

    st.markdown(
        """
        <div class="aura-brand">
            <div class="aura-eyebrow">
                HK HYPERTECH · VISUAL INTELLIGENCE
            </div>

            <div class="aura-brand-name">
                HK AURA <span>AI</span>
            </div>

            <div class="aura-tagline">
                One Vision. One Intelligence.
            </div>

            <div class="aura-divider"></div>

            <div class="aura-tagline">
                Intelligent Video Analysis · Semantic Search ·
                AI-Assisted Insights
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
    
