
import streamlit as st


# ============================================================
# HK HYPERTECH — AURA AI
# VISUAL EFFECTS ENGINE VERSION 10.0
# ============================================================


def apply_aura_fx():

    st.markdown(
        """
        <style>

        /* AURA SCANNER PANEL */

        .aura-scanner-panel {
            position: relative;
            overflow: hidden;

            padding: 22px;
            margin: 15px 0;

            border-radius: 15px;

            background: linear-gradient(
                135deg,
                rgba(12, 29, 56, 0.96),
                rgba(16, 43, 79, 0.9)
            );

            border: 1px solid
                rgba(100, 165, 255, 0.3);
        }

        .aura-scanner-line {
            height: 3px;
            width: 100%;

            background: linear-gradient(
                90deg,
                transparent,
                #55a4ff,
                #b8dcff,
                #55a4ff,
                transparent
            );

            box-shadow:
                0 0 14px #398dff;

            animation: aura_scan 3s ease-in-out infinite;
        }

        @keyframes aura_scan {

            0% {
                transform: translateX(-100%);
                opacity: 0.3;
            }

            50% {
                opacity: 1;
            }

            100% {
                transform: translateX(100%);
                opacity: 0.3;
            }

        }


        /* GLOW EFFECT */

        .aura-glow {
            text-shadow:
                0 0 8px rgba(80, 160, 255, 0.7),
                0 0 20px rgba(60, 120, 255, 0.35);
        }


        /* STATUS INDICATOR */

        .aura-status {
            display: inline-flex;
            align-items: center;
            gap: 8px;

            color: #a9d0ff;
            font-size: 13px;
            font-weight: 700;
        }

        .aura-status-dot {
            height: 9px;
            width: 9px;

            border-radius: 50%;

            background: #43d9a3;

            box-shadow:
                0 0 10px rgba(67, 217, 163, 0.8);
        }


        /* ANIMATION ACCESSIBILITY */

        @media (prefers-reduced-motion: reduce) {

            .aura-scanner-line {
                animation: none;
            }

        }

        </style>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# AURA SCANNER
# ============================================================

def render_aura_scanner(
    message="AURA visual intelligence ready."
):

    st.markdown(
        f"""
        <div class="aura-scanner-panel">

            <div class="aura-status">

                <span class="aura-status-dot"></span>

                <span class="aura-glow">
                    HK AURA AI SYSTEM
                </span>

            </div>

            <div style="
                color:#d8e8ff;
                font-size:17px;
                font-weight:700;
                margin-top:14px;
            ">
                {message}
            </div>

            <div style="
                color:#8faed6;
                font-size:11px;
                margin-top:7px;
            ">
                VISUAL ANALYSIS INTERFACE
            </div>

            <div style="
                overflow:hidden;
                margin-top:20px;
                border-radius:5px;
                background:rgba(80,140,220,0.12);
            ">

                <div class="aura-scanner-line"></div>

            </div>

        </div>
        """,
        unsafe_allow_html=True
    )


# ============================================================
# AURA STATUS
# ============================================================

def render_aura_status(
    status="SYSTEM READY",
    color="#43d9a3"
):

    st.markdown(
        f"""
        <div style="
            display:flex;
            align-items:center;
            gap:9px;
            padding:10px 13px;
            background:rgba(20,40,70,0.65);
            border:1px solid rgba(120,165,220,0.2);
            border-radius:9px;
            margin:8px 0;
        ">

            <span style="
                width:9px;
                height:9px;
                border-radius:50%;
                background:{color};
                box-shadow:0 0 9px {color};
            "></span>

            <span style="
                color:#d8e8ff;
                font-size:12px;
                font-weight:750;
                letter-spacing:1px;
            ">
                {status}
            </span>

        </div>
        """,
        unsafe_allow_html=True
    )
    
