import socket

import gradio as gr
import pytest

from voxscribe import app, i18n
from voxscribe.__main__ import build_parser
from voxscribe.transcribe import Segment


def test_build_ui_returns_blocks_without_launching():
    for lang in ("en", "es"):
        demo = app.build_ui(lang)
        assert isinstance(demo, gr.Blocks)
        assert not demo.is_running


def test_ui_text_complete_in_both_languages():
    assert set(i18n.TEXT["en"]) == set(i18n.TEXT["es"])
    for lang in i18n.UI_LANGS:
        for key in i18n.TEXT[lang]:
            assert i18n.TEXT[lang][key].strip()
    for code in app.TARGET_ORDER:
        assert code in i18n.LANG_NAMES["en"]
        assert code in i18n.LANG_NAMES["es"]
        assert code in i18n.SHORT_NAMES["es"]


def test_text_placeholders_can_be_filled():
    t = i18n.t
    assert "Spanish" in t("en", "p_translating", lang="Spanish")
    assert "45%" in t("es", "p_transcribing", pct=45, eta="")
    assert t("xx", "run") == "Transcribe"  # unknown language falls back to English


def test_locale_detection_parsing():
    assert i18n._from_locale_string("es_MX") == "es"
    assert i18n._from_locale_string("es-ES") == "es"
    assert i18n._from_locale_string("en_US.UTF-8") == "en"
    assert i18n._from_locale_string("zh_CN") == "en"
    assert i18n._from_locale_string("") is None
    assert i18n.detect_ui_language() in i18n.UI_LANGS


def test_transcript_html_is_escaped_and_has_timestamps():
    out = app.transcript_html("en", [Segment(61, 62, "a <b>bold</b> & claim")], "Copied!")
    assert "&lt;b&gt;bold&lt;/b&gt; &amp; claim" in out
    assert "<b>bold</b>" not in out
    assert "00:01:01" in out
    assert "Copy text" in out


def test_status_html_progress_bar():
    out = app.status_html(0.45, "Cleaning audio…", 75)
    assert 'aria-valuenow="45"' in out
    assert "Cleaning audio…" in out
    assert "1:15" in out


def test_eta_text():
    assert app._eta_text("en", 3) == ""
    assert "sec" in app._eta_text("en", 40)
    assert "2 min" in app._eta_text("en", 120)


def test_friendly_errors_are_plain_language():
    from voxscribe.audio import AudioError
    from voxscribe.pipeline import NoSpeechError

    assert "MP3, WAV, MP4 or MOV" in app.friendly_error("en", AudioError("boom"))
    assert "speech" in app.friendly_error("en", NoSpeechError("x"))
    assert "Traceback" not in app.friendly_error("en", RuntimeError("weird"))


def test_find_free_port_skips_busy_port():
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0))
        s.listen()
        busy = s.getsockname()[1]
        chosen = app.find_free_port(busy)
        assert chosen != busy
    assert app.find_free_port(chosen) == chosen


def test_cli_parser_defaults():
    args = build_parser().parse_args([])
    assert args.model == "small"
    assert args.port == 7860
    assert not args.no_browser
    assert not args.share
    assert not args.download_models
    args = build_parser().parse_args(["--download-models", "--model", "tiny", "--no-browser"])
    assert args.download_models and args.model == "tiny" and args.no_browser


def test_cli_rejects_unknown_model():
    with pytest.raises(SystemExit):
        build_parser().parse_args(["--model", "gigantic"])
