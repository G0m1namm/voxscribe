"""Google / Material-style look for the Gradio UI.

Fonts: "Google Sans" and "Roboto" are used when installed; otherwise the system UI font.
No web font is fetched, so the app stays fully offline and private.
"""

from __future__ import annotations

import gradio as gr

BLUE = "#1a73e8"
BLUE_HOVER = "#1765cc"
TEXT = "#202124"
TEXT_2 = "#5f6368"
BORDER = "#dadce0"
SURFACE = "#f8f9fa"
SHADOW = "0 1px 2px rgba(60,64,67,.3), 0 1px 3px 1px rgba(60,64,67,.15)"

_FONT_STACK = [
    gr.themes.Font("Google Sans"),
    gr.themes.Font("Roboto"),
    gr.themes.Font("Segoe UI"),
    "system-ui",
    "-apple-system",
    "sans-serif",
]
_MONO_STACK = [gr.themes.Font("Roboto Mono"), "ui-monospace", "Menlo", "Consolas", "monospace"]

_blue = gr.themes.Color(
    c50="#e8f0fe",
    c100="#d2e3fc",
    c200="#aecbfa",
    c300="#8ab4f8",
    c400="#669df6",
    c500="#4285f4",
    c600="#1a73e8",
    c700="#1967d2",
    c800="#185abc",
    c900="#174ea6",
    c950="#0d3a85",
    name="google_blue",
)
_gray = gr.themes.Color(
    c50="#f8f9fa",
    c100="#f1f3f4",
    c200="#e8eaed",
    c300="#dadce0",
    c400="#bdc1c6",
    c500="#9aa0a6",
    c600="#80868b",
    c700="#5f6368",
    c800="#3c4043",
    c900="#202124",
    c950="#171717",
    name="google_gray",
)


def build_theme() -> gr.themes.Base:
    return gr.themes.Base(
        primary_hue=_blue,
        secondary_hue=_blue,
        neutral_hue=_gray,
        font=_FONT_STACK,
        font_mono=_MONO_STACK,
        radius_size=gr.themes.sizes.radius_md,
        text_size=gr.themes.sizes.text_md,
    ).set(
        body_background_fill="#ffffff",
        body_background_fill_dark="#ffffff",
        body_text_color=TEXT,
        body_text_color_dark=TEXT,
        body_text_color_subdued=TEXT_2,
        body_text_color_subdued_dark=TEXT_2,
        background_fill_primary="#ffffff",
        background_fill_primary_dark="#ffffff",
        background_fill_secondary=SURFACE,
        background_fill_secondary_dark=SURFACE,
        border_color_primary=BORDER,
        border_color_primary_dark=BORDER,
        block_background_fill="#ffffff",
        block_background_fill_dark="#ffffff",
        block_border_color=BORDER,
        block_border_color_dark=BORDER,
        block_border_width="0px",
        block_radius="8px",
        block_shadow="none",
        block_label_text_color=TEXT_2,
        block_label_text_color_dark=TEXT_2,
        block_label_background_fill="transparent",
        block_label_background_fill_dark="transparent",
        block_title_text_color=TEXT,
        block_title_text_color_dark=TEXT,
        block_info_text_color=TEXT_2,
        block_info_text_color_dark=TEXT_2,
        input_background_fill="#ffffff",
        input_background_fill_dark="#ffffff",
        input_border_color=BORDER,
        input_border_color_dark=BORDER,
        input_border_color_focus=BLUE,
        input_border_color_focus_dark=BLUE,
        input_radius="8px",
        input_shadow="none",
        input_shadow_focus=f"0 0 0 1px {BLUE}",
        button_primary_background_fill=BLUE,
        button_primary_background_fill_dark=BLUE,
        button_primary_background_fill_hover=BLUE_HOVER,
        button_primary_background_fill_hover_dark=BLUE_HOVER,
        button_primary_border_color=BLUE,
        button_primary_border_color_dark=BLUE,
        button_primary_text_color="#ffffff",
        button_primary_text_color_dark="#ffffff",
        button_primary_shadow=SHADOW,
        button_secondary_background_fill="#ffffff",
        button_secondary_background_fill_dark="#ffffff",
        button_secondary_background_fill_hover=SURFACE,
        button_secondary_background_fill_hover_dark=SURFACE,
        button_secondary_border_color=BORDER,
        button_secondary_border_color_dark=BORDER,
        button_secondary_text_color=BLUE,
        button_secondary_text_color_dark=BLUE,
        button_large_radius="999px",
        button_medium_radius="999px",
        button_small_radius="999px",
        button_large_text_weight="500",
        button_medium_text_weight="500",
        checkbox_border_width="2px",
        checkbox_label_border_width="1px",
        checkbox_label_shadow="none",
        checkbox_label_padding="8px 14px",
        checkbox_label_gap="8px",
        checkbox_background_color="#ffffff",
        checkbox_background_color_dark="#ffffff",
        checkbox_background_color_selected=BLUE,
        checkbox_background_color_selected_dark=BLUE,
        checkbox_border_color=TEXT_2,
        checkbox_border_color_dark=TEXT_2,
        checkbox_border_color_selected=BLUE,
        checkbox_border_color_selected_dark=BLUE,
        checkbox_label_background_fill="transparent",
        checkbox_label_background_fill_dark="transparent",
        checkbox_label_background_fill_hover=SURFACE,
        checkbox_label_background_fill_hover_dark=SURFACE,
        checkbox_label_background_fill_selected="#e8f0fe",
        checkbox_label_background_fill_selected_dark="#e8f0fe",
        checkbox_label_border_color=BORDER,
        checkbox_label_border_color_dark=BORDER,
        checkbox_label_border_color_selected=BLUE,
        checkbox_label_border_color_selected_dark=BLUE,
        checkbox_label_text_color=TEXT,
        checkbox_label_text_color_dark=TEXT,
        checkbox_label_text_color_selected="#174ea6",
        checkbox_label_text_color_selected_dark="#174ea6",
        slider_color=BLUE,
        slider_color_dark=BLUE,
        loader_color=BLUE,
        loader_color_dark=BLUE,
        table_even_background_fill="#ffffff",
        table_even_background_fill_dark="#ffffff",
        table_odd_background_fill=SURFACE,
        table_odd_background_fill_dark=SURFACE,
        table_border_color=BORDER,
        table_border_color_dark=BORDER,
        table_row_focus="#e8f0fe",
        table_row_focus_dark="#e8f0fe",
        color_accent=BLUE,
        color_accent_soft="#e8f0fe",
        color_accent_soft_dark="#e8f0fe",
    )


# Always render in the light Google style, whatever the operating system theme is.
HEAD = (
    '<meta name="color-scheme" content="light">'
    "<script>try{var u=new URL(location.href);if(u.searchParams.get('__theme')!=='light')"
    "{u.searchParams.set('__theme','light');location.replace(u.toString())}}catch(e){}</script>"
    # Browser tab title: the progress card (or the "done" marker) carries the title in
    # data-title. Scripts inside gr.HTML do not run, so this has to live in the page head.
    "<script>(function(){var base='VoxScribe';function update(){"
    "var el=document.querySelector('.vs-prog[data-title]')||"
    "document.querySelector('.vs-final[data-title]');"
    "var title=el?el.getAttribute('data-title'):base;"
    "if(document.title!==title){document.title=title}}"
    "function start(){update();new MutationObserver(update).observe(document.body,"
    "{childList:true,subtree:true,attributes:true,attributeFilter:['data-title']})}"
    "if(document.body){start()}else{document.addEventListener('DOMContentLoaded',start)}"
    "})()</script>"
)

CSS = f"""
footer, .built-with, .show-api, .settings-btn {{ display: none !important; }}
body, .gradio-container {{ background: #ffffff !important; color: {TEXT}; }}
.gradio-container {{
  max-width: 880px !important; margin: 0 auto !important;
  padding: 24px 16px 40px !important;
}}
.gradio-container .main, .gradio-container .contain {{ padding: 0 !important; }}

/* header */
.vs-header {{ display: flex; align-items: center; gap: 14px; padding: 8px 0 4px; }}
.vs-logo {{
  width: 44px; height: 44px; border-radius: 12px; background: {BLUE};
  display: flex; align-items: center; justify-content: center; flex: none;
  box-shadow: {SHADOW};
}}
.vs-title {{ font-size: 28px; font-weight: 500; line-height: 1.2; color: {TEXT}; margin: 0; }}
.vs-tagline {{ font-size: 15px; color: {TEXT_2}; margin: 2px 0 0; line-height: 1.4; }}
#vs-lang {{ min-width: 220px !important; max-width: 240px; margin-left: auto; padding: 0 !important;
  background: none; border: none !important; }}
#vs-lang .wrap {{ gap: 4px; justify-content: flex-end; flex-wrap: nowrap !important;
  flex-direction: row !important; }}
#vs-lang label {{ border-radius: 999px !important; padding: 4px 14px !important; white-space: nowrap; }}

/* tabs */
#vs-tabs [role="tab"] {{ font-size: 16px; font-weight: 500; padding: 10px 20px; color: {TEXT_2}; }}
#vs-tabs [role="tab"].selected {{ color: {BLUE}; }}
#vs-tabs [role="tab"]:hover {{ color: {BLUE}; background: #f1f6fe; }}

/* cards */
.vs-card {{
  background: #ffffff; border: 1px solid {BORDER}; border-radius: 8px;
  box-shadow: {SHADOW}; padding: 24px !important; margin-top: 20px; gap: 16px !important;
}}
.vs-card > .block, .vs-card .form {{ box-shadow: none !important; }}
.vs-step {{ font-size: 20px; font-weight: 500; color: {TEXT}; margin: 0; }}
.vs-hint {{ font-size: 14px; color: {TEXT_2}; margin: 0; }}
.vs-formats {{ font-size: 13px; color: {TEXT_2}; margin: 0; }}
.vs-footer {{ text-align: center; font-size: 13px; color: {TEXT_2}; margin-top: 28px; }}

/* upload area */
#vs-upload, #vs-upload-2 {{
  border: 2px dashed {BORDER} !important; border-radius: 12px !important;
  background: {SURFACE} !important; min-height: 190px;
  transition: border-color .15s, background .15s;
}}
#vs-upload:hover, #vs-upload:focus-within, #vs-upload-2:hover, #vs-upload-2:focus-within {{ border-color: {BLUE} !important; background: #e8f0fe !important; }}
/* replace Gradio's default drop text with plain words (set from i18n via --vs-drop) */
#vs-upload button > .wrap, #vs-upload-2 button > .wrap {{ font-size: 0 !important; gap: 8px; color: {TEXT_2}; }}
#vs-upload button > .wrap .icon-wrap, #vs-upload-2 button > .wrap .icon-wrap {{ width: 56px; height: 56px; color: {BLUE}; margin-bottom: 4px; }}
#vs-upload button > .wrap .or, #vs-upload-2 button > .wrap .or {{ display: none !important; }}
#vs-upload button > .wrap::after, #vs-upload-2 button > .wrap::after {{
  content: var(--vs-drop); font-size: 18px; line-height: 1.4; color: {TEXT};
  max-width: 460px; text-align: center; padding: 0 12px;
}}
#vs-upload .file-preview, #vs-upload table, #vs-upload-2 .file-preview, #vs-upload-2 table {{ font-size: 15px; }}

input[type="checkbox"], input[type="radio"] {{ border-width: 2px !important; }}
input[type="checkbox"]:not(:checked) {{ border-color: {TEXT_2} !important; background: #fff !important; }}
.vs-card .wrap label {{ border-radius: 999px; }}

/* buttons */
.vs-primary button, button.vs-primary {{
  font-size: 18px !important; padding: 14px 40px !important; min-height: 52px;
}}
button:disabled, button[disabled] {{ opacity: .45 !important; cursor: not-allowed !important; }}
.vs-dl button, .vs-dl a {{ text-align: left; }}
:focus-visible {{ outline: 3px solid #8ab4f8 !important; outline-offset: 2px; }}

/* status / progress */
#vs-status, #vs-status-2 {{ min-height: 4px; border: none !important; box-shadow: none !important; }}
.vs-stop button, button.vs-stop {{ font-size: 16px !important; min-height: 44px; }}
.vs-help {{ font-size: 15px; line-height: 1.6; color: {TEXT}; }}
.vs-help ol {{ padding-left: 22px; margin: 4px 0 10px; }}
.vs-help li {{ margin: 4px 0; }}
.vs-help p {{ margin: 6px 0 0; color: {TEXT_2}; }}
.vs-prog {{ padding: 4px 0 0; }}
.vs-prog-msg {{ display: flex; align-items: center; gap: 12px; font-size: 16px; color: {TEXT};
  margin-bottom: 10px; }}
.vs-prog-time {{ margin-left: auto; color: {TEXT_2}; font-size: 13px;
  font-variant-numeric: tabular-nums; }}
.vs-bar {{ height: 6px; border-radius: 3px; background: #e8f0fe; overflow: hidden; }}
.vs-bar i {{ display: block; height: 100%; background: {BLUE}; border-radius: 3px; }}
.vs-bar-ind i {{ width: 35%; animation: vs-slide 1.6s ease-in-out infinite; }}
.vs-spin {{ width: 18px; height: 18px; border-radius: 50%; border: 3px solid #d2e3fc;
  border-top-color: {BLUE}; animation: vs-rot 0.9s linear infinite; flex: none; }}
@keyframes vs-rot {{ to {{ transform: rotate(360deg); }} }}
@keyframes vs-slide {{ from {{ transform: translateX(-100%); }} to {{ transform: translateX(290%); }} }}
.vs-prog-detail {{ margin-top: 8px; font-size: 14px; color: {TEXT_2};
  font-variant-numeric: tabular-nums; }}
.vs-prog-line {{ margin-top: 6px; font-size: 14px; font-style: italic; color: {TEXT_2};
  white-space: nowrap; overflow: hidden; text-overflow: ellipsis; }}
.vs-prog-hint {{ margin-top: 8px; font-size: 14px; color: #174ea6; background: #e8f0fe;
  border-radius: 8px; padding: 8px 12px; }}
.vs-steps {{ display: flex; flex-wrap: wrap; gap: 6px; list-style: none; margin: 14px 0 0;
  padding: 0; }}
.vs-steps li {{ font-size: 13px; padding: 3px 10px; border-radius: 999px; color: {TEXT_2};
  border: 1px solid {BORDER}; }}
.vs-steps li.done {{ color: #137333; border-color: #ceead6; background: #e6f4ea; }}
.vs-steps li.now {{ color: #174ea6; border-color: {BLUE}; background: #e8f0fe; font-weight: 500; }}
.vs-note {{ padding: 12px 16px; border-radius: 8px; background: {SURFACE}; color: {TEXT};
  border: 1px solid {BORDER}; font-size: 15px; }}
@media (prefers-reduced-motion: reduce) {{ .vs-spin, .vs-bar-ind i {{ animation-duration: 4s; }} }}
.vs-banner {{
  display: flex; gap: 12px; align-items: flex-start; padding: 16px; border-radius: 8px;
  background: #e6f4ea; color: #0d652d; border: 1px solid #ceead6;
}}
.vs-banner b {{ font-size: 18px; font-weight: 500; display: block; }}
.vs-banner span {{ color: #137333; font-size: 14px; }}
.vs-warn {{
  padding: 12px 16px; border-radius: 8px; background: #fef7e0; color: #7a4f01;
  border: 1px solid #feefc3; font-size: 14px; margin-top: 8px;
}}

/* transcript */
.vs-tr {{ border: 1px solid {BORDER}; border-radius: 8px; background: #fff; }}
.vs-tr-bar {{
  display: flex; justify-content: flex-end; padding: 8px 12px;
  border-bottom: 1px solid {BORDER}; background: {SURFACE}; border-radius: 8px 8px 0 0;
}}
.vs-copy {{
  border: 1px solid {BORDER}; background: #fff; color: {BLUE}; border-radius: 999px;
  padding: 6px 16px; font-weight: 500; font-size: 14px; cursor: pointer; font-family: inherit;
}}
.vs-copy:hover {{ background: #e8f0fe; }}
.vs-tr-body {{ max-height: 380px; overflow-y: auto; padding: 8px 4px; }}
.vs-row {{ display: flex; gap: 14px; padding: 6px 12px; line-height: 1.55; font-size: 16px; }}
.vs-row:hover {{ background: {SURFACE}; }}
.vs-ts {{
  color: {TEXT_2}; font-size: 12px; font-variant-numeric: tabular-nums; flex: none;
  padding-top: 4px; min-width: 56px; opacity: .9;
}}
.vs-tx {{ color: {TEXT}; }}
"""
