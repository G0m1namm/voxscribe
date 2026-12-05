import socket
from pathlib import Path

import gradio as gr
import numpy as np
import pytest
import soundfile as sf

from voxscribe import app, cleaning, denoise, i18n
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


def test_tabs_are_labelled_in_both_languages():
    for lang, labels in (
        ("en", ["Transcribe", "Clean audio"]),
        ("es", ["Transcribir", "Limpiar audio"]),
    ):
        demo = app.build_ui(lang)
        assert [b.label for b in demo.blocks.values() if isinstance(b, gr.Tab)] == labels


def test_language_switch_updates_the_clean_tab():
    demo = app.build_ui("en")
    fn = next(f for f in demo.fns.values() if f.fn.__name__ == "apply_language_clean")
    out = fn.fn("es", None, None)
    assert len(out) == len(fn.outputs)
    assert out[0]["label"] == "Transcribir" and out[1]["label"] == "Limpiar audio"
    labels = {str(u.get("label") or u.get("value")) for u in out}
    assert {"Antes", "Después", "Descargar WAV (mejor calidad)", "Limpiar audio"} <= labels
    assert "Light" not in str(out) and "Suave" in str(out)
    # A DownloadButton's text is its label; its value is the file and must be left alone.
    pairs = zip(fn.outputs, out, strict=True)
    buttons = [u for c, u in pairs if isinstance(c, gr.DownloadButton)]
    assert len(buttons) == 2
    for update in buttons:
        assert "value" not in update and update["label"].startswith("Descargar")


def test_clean_tab_has_the_expected_controls():
    demo = app.build_ui("en")
    radios = [b for b in demo.blocks.values() if isinstance(b, gr.Radio) and b.label]
    level = next(r for r in radios if r.label == "How much noise to remove")
    assert [v for _, v in level.choices] == ["light", "medium", "strong"]
    assert level.value == "medium"
    assert [lbl for lbl, _ in level.choices][1] == "Medium (recommended)"
    even = next(b for b in demo.blocks.values() if getattr(b, "label", "") == "Even out the volume")
    assert even.value is True
    run = [b for b in demo.blocks.values() if isinstance(b, gr.Button) and b.value == "Clean audio"]
    assert run and run[0].interactive is False


@pytest.fixture
def clean_env(tmp_path, monkeypatch, speechlike):
    monkeypatch.setenv("VOXSCRIBE_HOME", str(tmp_path / "home"))
    monkeypatch.setattr(cleaning, "preview_dir", lambda: tmp_path / "previews")
    monkeypatch.setattr(denoise, "denoise", lambda x, atten=None, progress=None, **kw: x)
    monkeypatch.setattr(denoise, "is_model_cached", lambda: True)
    path = tmp_path / "talk.wav"
    sf.write(path, speechlike(4, 16_000, level=0.05), 16_000)
    return path


def test_clean_handler_yields_a_result_with_both_downloads(clean_env):
    outputs = list(
        app.process_clean(str(clean_env), "medium", True, "en", progress=lambda *a, **k: None)
    )
    final = outputs[-1]
    assert len(final) == app.CLEAN_N_OUTPUTS
    status, results, banner, before, after, wav_btn, mp3_btn, state = final
    assert results["visible"] is True
    assert "All done" in banner["value"] and "YouTube" in banner["value"]
    assert Path(wav_btn["value"]).exists() and wav_btn["value"].endswith(".clean.wav")
    assert Path(mp3_btn["value"]).exists() and mp3_btn["value"].endswith(".clean.mp3")
    assert Path(before["value"]).exists() and Path(after["value"]).exists()
    assert state["out_dir"] and state["even_out"] is True
    # the preview is not in the outputs folder (it is a temporary file)
    assert not Path(before["value"]).is_relative_to(state["out_dir"])
    # earlier yields are progress cards with the other outputs left alone
    assert any("vs-prog" in str(o[0]) for o in outputs[:-1]) or len(outputs) == 1


def test_clean_handler_reports_friendly_errors(clean_env, tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"not audio")
    with pytest.raises(gr.Error) as err:
        list(app.process_clean(str(bad), "light", False, "en", progress=lambda *a, **k: None))
    assert "couldn't be read" in str(err.value)
    with pytest.raises(gr.Error):
        list(app.process_clean(None, "light", False, "en", progress=lambda *a, **k: None))


def test_offline_error_for_the_clean_tab_names_the_right_model():
    exc = ConnectionError("Cannot reach huggingface.co")
    msg = app.friendly_error("en", exc, offline_key="err_offline_clean")
    assert "noise-removal model" in msg
    assert "speech model" in app.friendly_error("en", exc)


def test_clean_text_placeholders_can_be_filled():
    assert "45%" in i18n.t("es", "p_denoising", pct=45, eta="")
    assert "9 MB" in i18n.t("en", "p_download_denoiser", size="9 MB")
    assert "0:05" in app.clean_banner_html({"duration": 5, "out_dir": "/x", "even_out": True}, "en")


def test_clean_state_is_plain_strings(clean_env, tmp_path):
    res = cleaning.run_clean(clean_env, output_root=tmp_path / "o", preview_root=tmp_path / "p")
    state = app.clean_state(res, True)
    assert all(isinstance(v, str | float | bool | None) for v in state.values())
    assert np.isfinite(state["duration"])
