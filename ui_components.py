
import html
import streamlit as st


def render_section_header(title, subtitle=None, eyebrow="AURA INTELLIGENCE"):
    """Render a styled section heading."""

    safe_title = html.escape(str(title))
    safe_eyebrow = html.escape(str(eyebrow))

    safe_subtitle = (
        html.escape(str(subtitle)) if subtitle else ""
    )

    subtitle_html = (
        f'<p style="margin:6px 0 0;color:#9aabc2;">'
        f'{safe_subtitle}</p>'
        if safe_subtitle else ""
    )

    st.markdown(
        f"""
        <div style="margin:22px 0 16px;">
            <div style="
                color:#35d9ff;
                font-size:10px;
                font-weight:800;
                letter-spacing:2px;
                margin-bottom:6px;">
                {safe_eyebrow}
            </div>
            <h2 style="
                color:#edf4ff;
                font-size:25px;
                font-weight:800;
                margin:0;">
                {safe_title}
            </h2>
            {subtitle_html}
            <div style="
                height:1px;
                margin-top:14px;
                background:linear-gradient(
                    90deg,#35d9ff55,transparent
                );">
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_status(label, status="Online", color="#35d9ff"):
    """Render a compact system status indicator."""

    safe_label = html.escape(str(label))
    safe_status = html.escape(str(status))
    safe_color = html.escape(str(color))

    st.markdown(
        f"""
        <div style="
            display:flex;
            align-items:center;
            justify-content:space-between;
            gap:10px;
            padding:12px 14px;
            margin:5px 0;
            background:#111a2b;
            border:1px solid #8290aa33;
            border-radius:12px;">
            <span style="color:#dce8f7;font-weight:600;">
                {safe_label}
            </span>
            <span style="
                color:{safe_color};
                font-size:12px;
                font-weight:700;">
                ● {safe_status}
            </span>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_info_card(title, value, description=""):
    """Render a reusable information card."""

    safe_title = html.escape(str(title))
    safe_value = html.escape(str(value))
    safe_description = html.escape(str(description))

    st.markdown(
        f"""
        <div style="
            padding:17px;
            min-height:112px;
            background:linear-gradient(
                145deg,#192a43,#101a2b
            );
            border:1px solid #8290aa33;
            border-radius:15px;
            margin-bottom:10px;">
            <div style="
                color:#9aabc2;
                font-size:12px;
                font-weight:600;">
                {safe_title}
            </div>
            <div style="
                color:#35d9ff;
                font-size:25px;
                font-weight:800;
                margin-top:9px;
                overflow-wrap:anywhere;">
                {safe_value}
            </div>
            <div style="
                color:#9aabc2;
                font-size:11px;
                margin-top:5px;">
                {safe_description}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_metric_cards(metrics):
    """
    Render a row of metric cards.

    Example:
    render_metric_cards([
        ("Videos", 3, "Uploaded"),
        ("Frames", 120, "Analysed")
    ])
    """

    if not metrics:
        return

    columns = st.columns(len(metrics))

    for column, metric in zip(columns, metrics):
        title, value, description = (
            list(metric) + [""] * 3
        )[:3]

        with column:
            render_info_card(
                title,
                value,
                description
            )


def render_empty_state(title, message):
    """Render a friendly empty-state panel."""

    safe_title = html.escape(str(title))
    safe_message = html.escape(str(message))

    st.markdown(
        f"""
        <div style="
            text-align:center;
            padding:30px 18px;
            margin:12px 0;
            background:rgba(17,26,43,0.75);
            border:1px dashed #35d9ff55;
            border-radius:16px;">
            <div style="
                color:#35d9ff;
                font-size:30px;
                margin-bottom:10px;">
                ◈
            </div>
            <div style="
                color:#edf4ff;
                font-size:18px;
                font-weight:700;">
                {safe_title}
            </div>
            <div style="
                color:#9aabc2;
                font-size:13px;
                margin-top:8px;">
                {safe_message}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )


def render_image_caption(title, description=""):
    """Render a caption below an image or video preview."""

    safe_title = html.escape(str(title))
    safe_description = html.escape(str(description))

    st.markdown(
        f"""
        <div style="
            padding:10px 12px;
            margin-top:-8px;
            margin-bottom:12px;
            background:#111a2b;
            border:1px solid #8290aa33;
            border-radius:0 0 11px 11px;">
            <div style="
                color:#edf4ff;
                font-size:13px;
                font-weight:700;">
                {safe_title}
            </div>
            <div style="
                color:#9aabc2;
                font-size:11px;
                margin-top:4px;">
                {safe_description}
            </div>
        </div>
        """,
        unsafe_allow_html=True
    )
  
