import socket
import threading
import time
from pathlib import Path
from types import SimpleNamespace

import gradio as gr
import numpy as np
import pytest
import soundfile as sf

from voxscribe import app, cleaning, denoise, i18n, pipeline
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
    assert "42% · Writing the transcript" in t(
        "en", "tab_title_pct", pct=42, title="Writing the transcript"
    )
    assert "680 MB de 1.6 GB" == t("es", "d_download", done="680 MB", total="1.6 GB")
    assert "Spanish (1 of 2)" == t("en", "d_translating", lang="Spanish", index=1, count=2)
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
    assert 'data-title="✓ Done — VoxScribe"' in status["value"]  # the browser tab title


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
    assert "Quitando el ruido de fondo" == i18n.t("es", "s_denoising")
    assert "Downloading the noise-removal model" in i18n.t("en", "s_download_denoiser")
    assert "0:05" in app.clean_banner_html({"duration": 5, "out_dir": "/x", "even_out": True}, "en")


def test_clean_state_is_plain_strings(clean_env, tmp_path):
    res = cleaning.run_clean(clean_env, output_root=tmp_path / "o", preview_root=tmp_path / "p")
    state = app.clean_state(res, True)
    assert all(isinstance(v, str | float | bool | None) for v in state.values())
    assert np.isfinite(state["duration"])


# ------------------------------------------------------------------ the Stop button
def _request(session):
    return SimpleNamespace(session_hash=session)


def _find_fn(demo, name):
    return next(f for f in demo.fns.values() if f.fn.__name__ == name)


def test_stop_button_is_hidden_until_a_job_runs_and_has_both_languages():
    for lang, label in (("en", "Stop"), ("es", "Detener")):
        demo = app.build_ui(lang)
        stops = [b for b in demo.blocks.values() if isinstance(b, gr.Button) and b.value == label]
        assert len(stops) == 2 and all(b.visible is False for b in stops)  # one per tab
    start = _find_fn(app.build_ui("en"), "on_start").fn()
    assert start[3]["visible"] is True  # the Stop button is shown when the job starts
    finish = _find_fn(app.build_ui("en"), "on_finish").fn("x.mp3")
    assert finish[0]["interactive"] is True and finish[1]["visible"] is False


def test_stop_buttons_use_queue_false_so_they_do_not_wait_behind_the_job():
    demo = app.build_ui("en")
    stops = [f for f in demo.fns.values() if f.fn.__name__ == "on_stop"]
    assert len(stops) == 2 and all(f.queue is False for f in stops)


def test_language_switch_translates_the_stop_buttons():
    demo = app.build_ui("en")
    fn = _find_fn(demo, "apply_language")
    out = fn.fn("es", None)
    assert len(out) == len(fn.outputs)
    assert sum(u.get("value") == "Detener" for u in out) == 1
    fn2 = _find_fn(demo, "apply_language_clean")
    assert sum(u.get("value") == "Detener" for u in fn2.fn("es", None, None)) == 1


def test_stop_click_sets_the_flag_of_that_session_and_tab_only():
    transcribe_flag = app.start_job("sess-1", "transcribe")
    clean_flag = app.start_job("sess-1", "clean")
    other_user = app.start_job("sess-2", "transcribe")
    handlers = [f for f in app.build_ui("en").fns.values() if f.fn.__name__ == "on_stop"]
    try:
        out = handlers[0].fn("en", request=_request("sess-1"))  # the Transcribe tab's button
        assert "Stopping…" in out[0]["value"] and out[1]["interactive"] is False
        assert transcribe_flag.is_set()
        assert not clean_flag.is_set() and not other_user.is_set()
    finally:
        app.end_job("sess-1", "transcribe", transcribe_flag)
        app.end_job("sess-1", "clean", clean_flag)
        app.end_job("sess-2", "transcribe", other_user)
    assert app._JOBS == {}


def test_stop_with_no_job_running_changes_nothing():
    assert app.stop_job("nobody", "clean") is False
    handler = next(f for f in app.build_ui("en").fns.values() if f.fn.__name__ == "on_stop")
    out = handler.fn("en", request=_request("nobody"))
    assert all(u == gr.skip() for u in out)


def _stoppable_job(run_name, monkeypatch):
    """Patch the job runner with one that reports stages until it is stopped."""
    started = threading.Event()

    def fake_run(*_a, on_stage=None, **_k):
        started.set()
        for _ in range(400):
            on_stage(0.1, "transcribing", {"pct": 10.0, "pos": 1.0, "dur": 10.0, "line": "hi"})
            time.sleep(0.02)
        raise AssertionError("the job was never stopped")

    monkeypatch.setattr(app, run_name, fake_run)
    return started


def test_stopped_clean_job_shows_the_neutral_note_and_no_error(monkeypatch, tmp_path):
    src = tmp_path / "a.wav"
    src.write_bytes(b"x")
    started = _stoppable_job("run_clean", monkeypatch)
    gen = app.process_clean(
        str(src), "medium", True, "en", progress=lambda *a, **k: None, request=_request("sess")
    )
    outputs = [next(gen)]  # first card
    assert started.wait(2) and "vs-prog" in outputs[0][0]
    assert app.stop_job("sess", "clean") is True
    outputs += list(gen)  # no gr.Error is raised
    status, *rest = outputs[-1]
    assert status == '<div class="vs-note" role="status">Stopped. Nothing was saved.</div>'
    assert all(r == gr.skip() for r in rest) and len(outputs[-1]) == app.CLEAN_N_OUTPUTS
    assert app._JOBS == {}  # the flag is gone


def test_stopped_transcribe_job_shows_the_neutral_note_in_spanish(monkeypatch, tmp_path):
    src = tmp_path / "a.wav"
    src.write_bytes(b"x")
    started = _stoppable_job("run_pipeline", monkeypatch)
    gen = app.process_transcribe(
        str(src), True, 0.8, "small", "auto", ["es"], "es",
        progress=lambda *a, **k: None, request=_request("sess"),
    )  # fmt: skip
    first = next(gen)
    assert started.wait(2) and "Escribiendo la transcripción" in first[0]
    assert app.stop_job("sess", "transcribe")
    last = list(gen)[-1]
    assert "Detenido. No se guardó nada." in last[0] and len(last) == app.TRANSCRIBE_N_OUTPUTS
    assert app._JOBS == {}


def test_the_worker_stops_through_on_stage_with_job_cancelled():
    cancel = app.start_job("sess", "clean")
    try:
        import queue

        events = queue.Queue()
        on_stage = app._stage_reporter(cancel, events, lambda *a, **k: None, "en")
        on_stage(0.1, "reading", None)
        assert events.get_nowait() == ("reading", None)
        cancel.set()
        with pytest.raises(pipeline.JobCancelled):
            on_stage(0.2, "denoising", {"pct": 5})
        on_stage(1.0, "done", None)  # a finished job is left alone
    finally:
        app.end_job("sess", "clean", cancel)


def test_closing_the_page_stops_the_worker(monkeypatch):
    import queue

    cancel = threading.Event()
    release = threading.Event()
    thread = threading.Thread(target=release.wait, daemon=True)
    thread.start()
    gen = app._stream_job("en", thread, queue.Queue(), 1, ["read", "save"], cancel)
    next(gen)
    gen.close()  # Gradio closes the generator when the client goes away
    assert cancel.is_set()
    release.set()


def test_a_running_job_shows_the_stopping_card_once_stop_was_asked():
    import queue

    release = threading.Event()
    thread = threading.Thread(target=release.wait, daemon=True)
    thread.start()
    cancel = threading.Event()
    gen = app._stream_job("en", thread, queue.Queue(), 2, ["read", "save"], cancel)
    assert "Reading your file" in next(gen)[0]
    cancel.set()
    card, *skipped = next(gen)
    assert "Stopping…" in card and len(skipped) == 2
    release.set()
    gen.close()


def test_a_job_that_stops_moving_writes_what_it_is_doing_to_the_log(monkeypatch, caplog):
    import queue

    monkeypatch.setattr(app, "STALL_SECONDS", 0.3)
    release = threading.Event()

    def stuck_in_detection():
        release.wait()

    thread = threading.Thread(target=stuck_in_detection, daemon=True)
    thread.start()
    gen = app._stream_job("en", thread, queue.Queue(), 1, ["read", "save"], threading.Event())
    with caplog.at_level("WARNING", logger="voxscribe"):
        deadline = time.monotonic() + 5
        while "No progress" not in caplog.text and time.monotonic() < deadline:
            next(gen)
    release.set()
    gen.close()
    assert "No progress" in caplog.text and "stuck_in_detection" in caplog.text
    assert caplog.text.count("No progress") == 1  # once per quiet spell, not every half second


def test_a_failed_job_is_written_to_the_log_with_its_traceback(caplog):
    def broken(**_kw):
        raise ValueError("boom in the speech model")

    outcome = {}
    with caplog.at_level("INFO", logger="voxscribe"):
        app._run_logged("Transcribe", broken, outcome, input_path=Path("/x/talk.mp4"), model="tiny")
    assert isinstance(outcome["err"], ValueError)
    assert "talk.mp4" in caplog.text and "/x/" not in caplog.text
    assert "Transcribe job failed" in caplog.text and "boom in the speech model" in caplog.text


def test_traditional_chinese_is_a_target_but_not_a_source():
    targets = [code for _name, code in app._translate_choices("en")]
    sources = [code for _name, code in app._source_choices("en")]
    assert "zh-Hant" in targets and "zh" in targets
    assert "zh-Hant" not in sources  # Whisper cannot be told the audio is "zh-Hant"
    assert "繁體中文" in dict((c, n) for n, c in app._translate_choices("es"))["zh-Hant"]
