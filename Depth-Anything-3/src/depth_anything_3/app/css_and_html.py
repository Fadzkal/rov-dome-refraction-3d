# flake8: noqa: E501

# Copyright (c) 2025 ByteDance Ltd. and/or its affiliates
#
# Licensed under the Apache License, Version 2.0 (the "License");
# you may not use this file except in compliance with the License.
# You may obtain a copy of the License at
#
#   http://www.apache.org/licenses/LICENSE-2.0
#
# Unless required by applicable law or agreed to in writing, software
# distributed under the License is distributed on an "AS IS" BASIS,
# WITHOUT WARRANTIES OR CONDITIONS OF ANY KIND, either express or implied.
# See the License for the specific language governing permissions and
# limitations under the License.

"""
CSS and HTML content for the Depth Anything 3 Gradio application.
Clean white studio theme matching DA3 3D Explorer.
"""

GRADIO_CSS = """
html, body {
    background: #ffffff !important;
    color: #0f172a !important;
    font-family: system-ui, -apple-system, "Segoe UI", Roboto, sans-serif !important;
}

.gradio-container {
    background: #ffffff !important;
    color: #0f172a !important;
    max-width: 1460px !important;
    margin: 0 auto !important;
    padding: 14px 20px 24px 20px !important;
}

.gradio-container .panel,
.gradio-container .block,
.gradio-container .form {
    background: #ffffff !important;
    border: 1px solid rgba(15, 23, 42, 0.11) !important;
    border-radius: 14px !important;
    box-shadow: 0 4px 16px rgba(15, 23, 42, 0.04) !important;
}

.gradio-container label,
.gradio-container .label-wrap span {
    color: #334155 !important;
    font-weight: 500 !important;
}

.gradio-container .tabs .tab-nav button {
    border-radius: 10px 10px 0 0 !important;
    font-weight: 600 !important;
    color: #475569 !important;
}

.gradio-container .tabs .tab-nav button.selected {
    color: #0284c7 !important;
    border-bottom: 2px solid #0284c7 !important;
    background: #f8fafc !important;
}

/* Header bar */
.da3-topbar {
    display: flex;
    align-items: center;
    justify-content: space-between;
    gap: 16px;
    padding: 14px 18px;
    background: #ffffff;
    border: 1px solid rgba(15, 23, 42, 0.11);
    border-radius: 14px;
    box-shadow: 0 6px 20px rgba(15, 23, 42, 0.05);
    flex-wrap: wrap;
}

.da3-brand-wrap {
    display: flex;
    align-items: center;
    gap: 12px;
    flex-wrap: wrap;
}

.da3-brand {
    display: inline-flex;
    align-items: center;
    gap: 8px;
    font-size: 18px;
    font-weight: 700;
    color: #0f172a !important;
    letter-spacing: -0.02em;
}

.da3-dot {
    width: 10px;
    height: 10px;
    border-radius: 999px;
    background: #0284c7;
    display: inline-block;
}

.da3-badge {
    font-size: 11.5px;
    font-weight: 600;
    color: #0284c7 !important;
    background: rgba(2, 132, 199, 0.10);
    border: 1px solid rgba(2, 132, 199, 0.22);
    border-radius: 999px;
    padding: 2px 9px;
}

.da3-sub {
    font-size: 13px;
    color: #475569 !important;
}

.da3-links {
    display: flex;
    align-items: center;
    gap: 8px;
    flex-wrap: wrap;
}

.link-btn {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    text-decoration: none !important;
    padding: 6px 12px;
    border-radius: 9px;
    font-size: 12.5px;
    font-weight: 500;
    color: #0f172a !important;
    background: #f8fafc;
    border: 1px solid rgba(15, 23, 42, 0.12);
    transition: all 0.15s ease;
}

.link-btn:hover {
    border-color: #0284c7;
    color: #0284c7 !important;
    background: #f0f9ff;
}

/* Status banner */
.custom-log {
    background: #f8fafc !important;
    border: 1px solid rgba(15, 23, 42, 0.10) !important;
    border-radius: 10px !important;
    padding: 8px 14px !important;
    margin-bottom: 4px !important;
}

.custom-log * {
    font-size: 13.5px !important;
    font-weight: 600 !important;
    color: #0f172a !important;
    text-align: left !important;
    margin: 0 !important;
}

/* White 3D viewer frame */
#reconstruction_3d_viewer {
    background: #ffffff !important;
}

/* Alignment for measure navigation row */
.navigation-row {
    display: flex !important;
    align-items: flex-end !important;
    gap: 8px !important;
}

.navigation-row > div:nth-child(1),
.navigation-row > div:nth-child(3) {
    align-self: flex-end !important;
}

.navigation-row > div:nth-child(2) {
    flex: 1 !important;
}

/* Example thumbnails */
.clickable-thumbnail {
    padding: 6px !important;
}

.clickable-thumbnail img {
    cursor: pointer !important;
    border-radius: 8px;
}

.clickable-thumbnail:hover img {
    opacity: 0.85;
    transition: opacity 0.2s ease;
}

.scene-info {
    text-align: center !important;
    padding: 4px 2px !important;
    margin: 0 !important;
    font-size: 12.5px !important;
    color: #334155 !important;
}

.da3-tip-strip {
    font-size: 12.5px;
    color: #475569;
    padding: 4px 4px 2px 4px;
}

.da3-footer {
    text-align: center;
    padding: 12px 16px;
    margin-top: 12px;
    font-size: 12.5px;
    color: #64748b;
    border-top: 1px solid rgba(15, 23, 42, 0.08);
}

.da3-footer a {
    color: #0284c7 !important;
    text-decoration: none;
    font-weight: 500;
}
"""


def get_header_html(logo_base64=None):
    """Generate a clean top header bar matching DA3 3D Explorer."""
    return """
    <div class="da3-topbar">
        <div class="da3-brand-wrap">
            <span class="da3-brand"><span class="da3-dot"></span>ROV Dome 3D</span>
            <span class="da3-badge">Studio</span>
            <span class="da3-sub">Rekonstruksi 3D bawah air, estimasi kedalaman &amp; koreksi refraksi dome port</span>
        </div>
        <div class="da3-links">
            <a href="https://github.com/Fadzkal/rov-dome-refraction-3d" target="_blank" class="link-btn">GitHub Repo</a>
        </div>
    </div>
    """


def get_description_html():
    """Generate a subtle single-line tip strip."""
    return """
    <div class="da3-tip-strip">
        <strong>Tip:</strong> Upload 2+ overlapping landscape photos or a short video, then click <strong>Reconstruct</strong>.
    </div>
    """


def get_acknowledgements_html():
    """Generate a clean minimal footer."""
    return """
    <div class="da3-footer">
        <a href="https://github.com/Fadzkal/rov-dome-refraction-3d" target="_blank">ROV Dome-Port 3D Reconstruction</a>
        &nbsp;·&nbsp;
        <span>Powered by DA3-SMALL (Apache 2.0)</span>
    </div>
    """


def get_gradio_theme():
    """Configure a clean white Gradio theme consistent across light and dark OS preferences."""
    import gradio as gr

    white = "#ffffff"
    surface = "#f8fafc"
    text_main = "#0f172a"
    text_muted = "#475569"
    border = "rgba(15, 23, 42, 0.12)"
    accent = "#0284c7"
    accent_hover = "#0369a1"

    base = gr.themes.Base(
        primary_hue=gr.themes.Color(
            c50="#f0f9ff",
            c100="#e0f2fe",
            c200="#bae6fd",
            c300="#7dd3fc",
            c400="#38bdf8",
            c500="#0ea5e9",
            c600="#0284c7",
            c700="#0369a1",
            c800="#075985",
            c900="#0c4a6e",
            c950="#082f49",
        ),
        neutral_hue=gr.themes.Color(
            c50="#f8fafc",
            c100="#f1f5f9",
            c200="#e2e8f0",
            c300="#cbd5e1",
            c400="#94a3b8",
            c500="#64748b",
            c600="#475569",
            c700="#334155",
            c800="#1e293b",
            c900="#0f172a",
            c950="#020617",
        ),
    )

    return base.set(
        body_background_fill=white,
        body_background_fill_dark=white,
        body_text_color=text_main,
        body_text_color_dark=text_main,
        body_text_color_subdued=text_muted,
        body_text_color_subdued_dark=text_muted,
        background_fill_primary=white,
        background_fill_primary_dark=white,
        background_fill_secondary=surface,
        background_fill_secondary_dark=surface,
        border_color_primary=border,
        border_color_primary_dark=border,
        border_color_accent=accent,
        border_color_accent_dark=accent,
        block_background_fill=white,
        block_background_fill_dark=white,
        block_border_color=border,
        block_border_color_dark=border,
        block_border_width="1px",
        block_border_width_dark="1px",
        block_radius="14px",
        block_label_background_fill=surface,
        block_label_background_fill_dark=surface,
        block_label_text_color="#334155",
        block_label_text_color_dark="#334155",
        block_title_text_color=text_main,
        block_title_text_color_dark=text_main,
        block_info_text_color=text_muted,
        block_info_text_color_dark=text_muted,
        panel_background_fill=white,
        panel_background_fill_dark=white,
        panel_border_color=border,
        panel_border_color_dark=border,
        input_background_fill=white,
        input_background_fill_dark=white,
        input_background_fill_hover=surface,
        input_background_fill_hover_dark=surface,
        input_border_color=border,
        input_border_color_dark=border,
        input_border_color_focus=accent,
        input_border_color_focus_dark=accent,
        input_radius="10px",
        checkbox_background_color=white,
        checkbox_background_color_dark=white,
        checkbox_background_color_selected=accent,
        checkbox_background_color_selected_dark=accent,
        checkbox_border_color=border,
        checkbox_border_color_dark=border,
        checkbox_label_background_fill=surface,
        checkbox_label_background_fill_dark=surface,
        checkbox_label_text_color=text_main,
        checkbox_label_text_color_dark=text_main,
        button_primary_background_fill=accent,
        button_primary_background_fill_dark=accent,
        button_primary_background_fill_hover=accent_hover,
        button_primary_background_fill_hover_dark=accent_hover,
        button_primary_text_color=white,
        button_primary_text_color_dark=white,
        button_secondary_background_fill=surface,
        button_secondary_background_fill_dark=surface,
        button_secondary_background_fill_hover="#f1f5f9",
        button_secondary_background_fill_hover_dark="#f1f5f9",
        button_secondary_text_color=text_main,
        button_secondary_text_color_dark=text_main,
        button_secondary_border_color=border,
        button_secondary_border_color_dark=border,
        button_medium_radius="10px",
        button_large_radius="10px",
    )


MEASURE_INSTRUCTIONS_HTML = """
### Click two points on the RGB image to measure distance.
> Note: Metric scale estimation is less accurate on aerial/drone images.
"""
