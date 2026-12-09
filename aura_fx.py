
import streamlit as st
import streamlit.components.v1 as components


def apply_aura_fx():
    """
    Keep this function for compatibility.
    Main application styling is handled by visual_theme.py.
    No duplicate global CSS or screen overlays.
    """
    return


def render_aura_scanner():
    """Render a minimal AURA brand indicator."""

    components.html(
        """
        <div style="
            width: 130px;
            height: 130px;
            margin: 12px auto;
            display: flex;
            align-items: center;
            justify-content: center;
            border: 2px solid #287da8;
            border-radius: 50%;
            background: #101d30;
            box-sizing: border-box;
        ">
            <div style="
                width: 104px;
                height: 104px;
                display: flex;
                align-items: center;
                justify-content: center;
                border: 1px solid #345c80;
                border-radius: 50%;
                color: #70c9ed;
                font-family: Arial, sans-serif;
                font-size: 21px;
                font-weight: 700;
                letter-spacing: 4px;
            ">
                AURA
            </div>
        </div>
        """,
        height=150,
        scrolling=False
    )
    
