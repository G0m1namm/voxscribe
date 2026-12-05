"""Gradio user interface (a simple 3-step flow, English / Spanish)."""

from __future__ import annotations

import html
import logging
import os
import queue
import shutil
import socket
import subprocess
import sys
import threading
import time
from pathlib import Path

import gradio as gr

from . import __version__
from .audio import AudioError
from .cleaning import DEFAULT_STRENGTH, STRENGTHS, CleanResult, run_clean
from .config import (
    DEFAULT_WHISPER,
    PRIORITY_TARGETS,
    TRANSLATION_ONLY,
    UI_LANGUAGES,
    WHISPER_SIZES,
    outputs_dir,
    preview_dir,
)
from .formats import format_clock
from .i18n import (
    LANG_NAMES,
    UI_LANGS,
    detect_ui_language,
    short_name,
    t,
)
from .logs import thread_stacks
from .pipeline import JobCancelled, NoSpeechError, PipelineResult, run_pipeline
from .progress import (
    JobProgress,
    clean_steps,
    done_marker_html,
    fmt_duration,
    render_stopping,
    stopped_html,
    transcribe_steps,
)
from .theme import CSS, HEAD, build_theme

AUDIO_EXTS = [
    ".mp3", ".wav", ".m4a", ".aac", ".flac", ".ogg", ".oga", ".opus", ".wma", ".aiff",
    ".aif", ".amr", ".caf",
]  # fmt: skip
VIDEO_EXTS = [
    ".mp4", ".mov", ".mkv", ".avi", ".webm", ".m4v", ".wmv", ".flv", ".mpg", ".mpeg", ".3gp",
    ".mts", ".m2ts",
]  # fmt: skip
FILE_TYPES = AUDIO_EXTS + VIDEO_EXTS

TARGET_ORDER = PRIORITY_TARGETS + [
    c for c in (*UI_LANGUAGES, *TRANSLATION_ONLY) if c not in PRIORITY_TARGETS
]
# Languages Whisper can be told the audio is in (no translation-only ones).
SOURCE_ORDER = [c for c in TARGET_ORDER if c in UI_LANGUAGES]
LOGO_SVG = (
    '<svg width="26" height="26" viewBox="0 0 24 24" aria-hidden="true" fill="#fff">'
    '<rect x="3" y="9" width="2.6" height="6" rx="1.3"/><rect x="7.5" y="5" width="2.6" '
    'height="14" rx="1.3"/><rect x="12" y="2" width="2.6" height="20" rx="1.3"/>'
    '<rect x="16.5" y="6" width="2.6" height="12" rx="1.3"/>'
    '<rect x="21" y="10" width="2" height="4" rx="1"/></svg>'
)


# --------------------------------------------------------------------------- helpers
def _header_html(lang: str) -> str:
    return (
        '<div class="vs-header"><div class="vs-logo">' + LOGO_SVG + "</div><div>"
        '<h1 class="vs-title">VoxScribe</h1>'
        f'<p class="vs-tagline">{html.escape(t(lang, "tagline"))}</p></div></div>'
    )


def _step_html(lang: str, key: str) -> str:
    return f'<h2 class="vs-step">{html.escape(t(lang, key))}</h2>'


def _drop_style(lang: str) -> str:
    text = t(lang, "drop").replace("\\", "\\\\").replace('"', '\\"')
    return f'<style>:root {{ --vs-drop: "{text}"; }}</style>'


def _hint_html(lang: str, has_file: bool) -> str:
    key = "hint_ready" if has_file else "hint_nofile"
    return f'<p class="vs-hint">{html.escape(t(lang, key))}</p>'


def _formats_html(lang: str) -> str:
    return f'<p class="vs-formats">{html.escape(t(lang, "formats"))}</p>'


def _footer_html(lang: str) -> str:
    return f'<p class="vs-footer">{html.escape(t(lang, "footer"))} · v{__version__}</p>'


def _model_choices(lang: str) -> list[tuple[str, str]]:
    return [(t(lang, f"model_{m}"), m) for m in WHISPER_SIZES]


def _level_choices(lang: str) -> list[tuple[str, str]]:
    return [(t(lang, f"c_level_{k}"), k) for k in STRENGTHS]


def _translate_choices(lang: str) -> list[tuple[str, str]]:
    return [(LANG_NAMES[lang][c], c) for c in TARGET_ORDER]


def _source_choices(lang: str) -> list[tuple[str, str]]:
    return [(t(lang, "auto"), "auto")] + [(LANG_NAMES[lang][c], c) for c in SOURCE_ORDER]


def transcript_html(lang: str, segments, copy_done: str) -> str:
    rows = "".join(
        f'<div class="vs-row"><span class="vs-ts">{format_clock(s.start)}</span>'
        f'<span class="vs-tx">{html.escape(s.text)}</span></div>'
        for s in segments
    )
    js = (
        "(function(b){var t=Array.from(b.closest('.vs-tr').querySelectorAll('.vs-tx'))"
        ".map(function(e){return e.textContent}).join('\\n');"
        "function ok(){var o=b.textContent;b.textContent=b.dataset.done;"
        "setTimeout(function(){b.textContent=o},1800)}"
        "function fb(){var a=document.createElement('textarea');a.value=t;"
        "document.body.appendChild(a);a.select();document.execCommand('copy');"
        "document.body.removeChild(a);ok()}"
        "if(navigator.clipboard&&navigator.clipboard.writeText){"
        "navigator.clipboard.writeText(t).then(ok,fb)}else{fb()}})(this)"
    )
    return (
        '<div class="vs-tr"><div class="vs-tr-bar">'
        f'<button type="button" class="vs-copy" data-done="{html.escape(copy_done, quote=True)}" '
        f'onclick="{html.escape(js, quote=True)}">{html.escape(t(lang, "copy"))}</button></div>'
        f'<div class="vs-tr-body" tabindex="0">{rows}</div></div>'
    )


def open_folder(path: str | os.PathLike[str]) -> None:
    """Show a folder in Finder / Explorer / the default file manager."""
    p = str(path)
    if sys.platform == "win32":
        os.startfile(p)  # type: ignore[attr-defined]  # noqa: S606
    elif sys.platform == "darwin":
        subprocess.Popen(["open", p])
    else:
        subprocess.Popen(["xdg-open", p])


def friendly_error(lang: str, exc: Exception, offline_key: str = "err_offline") -> str:
    if isinstance(exc, AudioError):
        return t(lang, "err_unreadable")
    if isinstance(exc, NoSpeechError):
        return t(lang, "err_nospeech")
    msg = str(exc)
    low = msg.lower()
    if any(w in low for w in ("connection", "offline", "resolve", "huggingface", "hub")):
        return t(lang, offline_key)
    return t(lang, "err_generic", err=msg[:200])


def find_free_port(preferred: int = 7860, host: str = "127.0.0.1") -> int:
    """Return ``preferred`` if it is free, otherwise any free port."""
    for port in (preferred, 0):
        with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as s:
            if sys.platform != "win32":  # same setting uvicorn uses; ignores TIME_WAIT leftovers
                s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
            try:
                s.bind((host, port))
                return s.getsockname()[1]
            except OSError:
                continue
    raise OSError("No free network port found")


# Stop buttons: one cancel flag per browser session and tab. A threading.Event cannot live in
# gr.State (it is deep-copied), so the flags are kept here, keyed by Gradio's session hash.
_JOBS: dict[str, dict[str, threading.Event]] = {}
_JOBS_LOCK = threading.Lock()


def _session_of(request: gr.Request | None) -> str:
    return getattr(request, "session_hash", None) or "local"


def start_job(session: str, tab: str) -> threading.Event:
    """Register a running job of ``tab`` for ``session``; the returned flag is set by Stop."""
    cancel = threading.Event()
    with _JOBS_LOCK:
        _JOBS.setdefault(session, {})[tab] = cancel
    return cancel


def end_job(session: str, tab: str, cancel: threading.Event) -> None:
    with _JOBS_LOCK:
        jobs = _JOBS.get(session, {})
        if jobs.get(tab) is cancel:
            del jobs[tab]
        if not jobs:
            _JOBS.pop(session, None)


def stop_job(session: str, tab: str) -> bool:
    """Ask the running job of ``tab`` to stop. False when nothing is running there."""
    with _JOBS_LOCK:
        cancel = _JOBS.get(session, {}).get(tab)
    if cancel is None:
        return False
    cancel.set()
    return True


log = logging.getLogger(__name__)

# A job that reports nothing for this long gets a snapshot of every thread in the log file.
STALL_SECONDS = 300.0


def _run_logged(tab: str, job, outcome: dict, **params) -> None:
    """Run ``job(**params)`` in a worker, keeping its result or error in ``outcome`` and the log."""
    shown = {k: (Path(v).name if k == "input_path" else v) for k, v in params.items()}
    shown.pop("on_stage", None)
    log.info("%s job started: %s", tab, shown)
    start = time.monotonic()
    try:
        outcome["res"] = job(**params)
        log.info("%s job finished in %.1f s", tab, time.monotonic() - start)
    except JobCancelled as exc:
        log.info("%s job stopped by the user after %.1f s", tab, time.monotonic() - start)
        outcome["err"] = exc
    except Exception as exc:  # reported to the user in plain words by the caller
        log.exception("%s job failed after %.1f s", tab, time.monotonic() - start)
        outcome["err"] = exc


def _stage_reporter(cancel: threading.Event, events: queue.Queue, progress, lang: str):
    """The ``on_stage`` callback of a worker: stops on request, else queues the report."""
    start = time.monotonic()
    last = {"key": None}

    def on_stage(frac, key, extra):
        if cancel.is_set() and key != "done":  # a finished job has nothing left to stop
            raise JobCancelled
        if key != last["key"]:
            last["key"] = key
            log.info("step %s (at %.1f s)", key, time.monotonic() - start)
        events.put((key, extra))
        progress(frac, desc=t(lang, "s_saving" if key == "done" else f"s_{key}"))

    return on_stage


def _stream_job(
    lang: str,
    thread: threading.Thread,
    events: queue.Queue,
    n_skip: int,
    steps: list[str],
    cancel: threading.Event,
):
    """Yield progress cards (plus ``n_skip`` untouched outputs) until the worker thread ends."""
    skip_rest = [gr.skip()] * n_skip
    card = JobProgress(lang, steps)
    last_event = time.monotonic()
    stall_logged = False
    try:
        while thread.is_alive() or not events.empty():
            try:
                card.feed(*events.get(timeout=0.5))
                while not events.empty():
                    card.feed(*events.get_nowait())
                last_event, stall_logged = time.monotonic(), False
            except queue.Empty:
                if not stall_logged and time.monotonic() - last_event > STALL_SECONDS:
                    stall_logged = True  # once per quiet spell
                    log.warning(
                        "No progress for %.0f s. What VoxScribe is doing:\n%s",
                        STALL_SECONDS,
                        thread_stacks(),
                    )
            if cancel.is_set():
                yield (render_stopping(lang, card.elapsed), *skip_rest)
            else:
                yield (card.render(), *skip_rest)
            thread.join(timeout=0.25)  # at most four cards a second
    finally:
        if thread.is_alive():
            cancel.set()  # the page went away: do not leave the job running
    thread.join()


def clean_state(res: CleanResult, even_out: bool) -> dict:
    """What the Clean tab remembers about a finished job (plain strings, safe for gr.State)."""
    return {
        "out_dir": str(res.out_dir),
        "wav": str(res.wav_path),
        "mp3": str(res.mp3_path) if res.mp3_path else None,
        "before": str(res.before_path) if res.before_path else None,
        "duration": res.duration,
        "even_out": bool(even_out),
    }


TRANSCRIBE_N_OUTPUTS = 4  # status, results, audio, state
CLEAN_N_OUTPUTS = 8  # status, results, banner, before, after, wav button, mp3 button, state


def process_clean(
    file,
    strength,
    even_out,
    lang,
    progress=gr.Progress(),  # noqa: B008 (Gradio's own API)
    request: gr.Request = None,
):
    """Run the Clean audio job and stream progress; the last yield carries the result."""
    lang = lang if lang in UI_LANGS else "en"
    if not file:
        raise gr.Error(t(lang, "err_nofile"), print_exception=False)
    in_path = Path(file)
    session = _session_of(request)
    cancel = start_job(session, "clean")
    events: queue.Queue = queue.Queue()
    outcome: dict = {}

    def worker():
        _run_logged(
            "Clean",
            run_clean,
            outcome,
            input_path=in_path,
            strength=strength if strength in STRENGTHS else DEFAULT_STRENGTH,
            even_out=bool(even_out),
            on_stage=_stage_reporter(cancel, events, progress, lang),
        )

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    try:
        yield from _stream_job(lang, thread, events, CLEAN_N_OUTPUTS - 1, clean_steps(), cancel)
    finally:
        end_job(session, "clean", cancel)
    if isinstance(outcome.get("err"), JobCancelled):
        yield (stopped_html(lang), *[gr.skip()] * (CLEAN_N_OUTPUTS - 1))
        return
    if "err" in outcome:
        yield (gr.update(value=""), *[gr.skip()] * (CLEAN_N_OUTPUTS - 1))
        exc = outcome["err"]
        msg = friendly_error(lang, exc, offline_key="err_offline_clean")
        raise gr.Error(msg, print_exception=False) from exc
    res: CleanResult = outcome["res"]
    state = clean_state(res, bool(even_out))
    yield (
        gr.update(value=done_marker_html(lang)),
        gr.update(visible=True),
        gr.update(value=clean_banner_html(state, lang)),
        gr.update(value=state["before"], visible=bool(state["before"])),
        gr.update(value=state["mp3"] or state["wav"]),
        gr.update(value=state["wav"]),
        gr.update(value=state["mp3"], visible=bool(state["mp3"])),
        state,
    )


def process_transcribe(
    file,
    clean_audio,
    strength_v,
    model_v,
    source_v,
    targets,
    lang,
    progress=gr.Progress(),  # noqa: B008 (Gradio's own API)
    request: gr.Request = None,
):
    """Run the Transcribe job and stream progress; the last yield carries the result."""
    lang = lang if lang in UI_LANGS else "en"
    if not file:
        raise gr.Error(t(lang, "err_nofile"), print_exception=False)
    in_path = Path(file)
    session = _session_of(request)
    cancel = start_job(session, "transcribe")
    events: queue.Queue = queue.Queue()
    outcome: dict = {}

    def worker():
        _run_logged(
            "Transcribe",
            run_pipeline,
            outcome,
            input_path=in_path,
            clean=bool(clean_audio),
            strength=float(strength_v),
            model=model_v,
            language=None if source_v in (None, "auto") else source_v,
            targets=list(targets or []),
            on_stage=_stage_reporter(cancel, events, progress, lang),
        )

    thread = threading.Thread(target=worker, daemon=True)
    thread.start()
    steps = transcribe_steps(bool(clean_audio), bool(targets))
    try:
        yield from _stream_job(lang, thread, events, TRANSCRIBE_N_OUTPUTS - 1, steps, cancel)
    finally:
        end_job(session, "transcribe", cancel)
    if isinstance(outcome.get("err"), JobCancelled):
        yield (stopped_html(lang), *[gr.skip()] * (TRANSCRIBE_N_OUTPUTS - 1))
        return
    if "err" in outcome:
        yield (gr.update(value=""), *[gr.skip()] * (TRANSCRIBE_N_OUTPUTS - 1))
        exc = outcome["err"]
        raise gr.Error(friendly_error(lang, exc), print_exception=False) from exc
    res: PipelineResult = outcome["res"]
    state = {
        "out_dir": str(res.out_dir),
        "source": res.source_language,
        "duration": res.duration,
        "skipped": [tg for tg, _why in res.skipped],
        "transcripts": res.transcripts,
        "files": {c: {k: str(v) for k, v in f.items()} for c, f in res.files.items()},
        "zip": str(res.zip_path),
        "wav": str(res.cleaned_wav) if res.cleaned_wav else None,
    }
    yield (
        gr.update(value=done_marker_html(lang)),
        gr.update(visible=True),
        gr.update(
            value=str(res.cleaned_wav) if res.cleaned_wav else None,
            visible=bool(res.cleaned_wav),
        ),
        state,
    )


# ------------------------------------------------------------------------------- UI
def build_ui(initial_lang: str | None = None) -> gr.Blocks:
    """Build (but do not launch) the interface."""
    lang0 = initial_lang if initial_lang in UI_LANGS else detect_ui_language()

    with gr.Blocks(
        title="VoxScribe",
        theme=build_theme(),
        css=CSS,
        head=HEAD,
        analytics_enabled=False,
        fill_width=False,
    ) as demo:
        result_state = gr.State(None)
        drop_style = gr.HTML(_drop_style(lang0), elem_classes="vs-nostyle")

        with gr.Row(equal_height=True):
            header = gr.HTML(_header_html(lang0))
            lang_toggle = gr.Radio(
                choices=[("English", "en"), ("Español", "es")],
                value=lang0,
                show_label=False,
                container=False,
                elem_id="vs-lang",
                min_width=200,
                scale=0,
            )

        with gr.Tabs(elem_id="vs-tabs"):
            with gr.Tab(t(lang0, "tab_transcribe"), id="transcribe") as tab1:
                # ---- Step 1: file
                with gr.Column(elem_classes="vs-card"):
                    step1 = gr.HTML(_step_html(lang0, "step1"))
                    file_in = gr.File(
                        label=t(lang0, "file_label"),
                        show_label=False,
                        file_count="single",
                        file_types=FILE_TYPES,
                        type="filepath",
                        elem_id="vs-upload",
                        height=190,
                    )
                    formats = gr.HTML(_formats_html(lang0))

                # ---- Step 2: options
                with gr.Column(elem_classes="vs-card"):
                    step2 = gr.HTML(_step_html(lang0, "step2"))
                    clean = gr.Checkbox(
                        value=True,
                        label=t(lang0, "clean_label"),
                        info=t(lang0, "clean_info"),
                    )
                    translate = gr.CheckboxGroup(
                        choices=_translate_choices(lang0),
                        value=[],
                        label=t(lang0, "translate_label"),
                        info=t(lang0, "translate_info"),
                    )
                    with gr.Accordion(t(lang0, "adv"), open=False) as adv:
                        model = gr.Dropdown(
                            choices=_model_choices(lang0),
                            value=DEFAULT_WHISPER,
                            label=t(lang0, "model_label"),
                            info=t(lang0, "model_info"),
                        )
                        strength = gr.Slider(
                            0.0,
                            1.0,
                            value=0.8,
                            step=0.05,
                            label=t(lang0, "strength_label"),
                            info=t(lang0, "strength_info"),
                        )
                        source = gr.Dropdown(
                            choices=_source_choices(lang0),
                            value="auto",
                            label=t(lang0, "source_label"),
                        )

                # ---- Step 3: run + results
                with gr.Column(elem_classes="vs-card"):
                    step3 = gr.HTML(_step_html(lang0, "step3"))
                    run_btn = gr.Button(
                        t(lang0, "run"),
                        variant="primary",
                        size="lg",
                        interactive=False,
                        elem_classes="vs-primary",
                    )
                    stop_btn = gr.Button(
                        t(lang0, "stop"), variant="secondary", visible=False, elem_classes="vs-stop"
                    )
                    hint = gr.HTML(_hint_html(lang0, False))
                    status = gr.HTML('<div style="min-height:4px"></div>', elem_id="vs-status")

                    with gr.Column(visible=False) as results:

                        @gr.render(inputs=[result_state, lang_toggle])
                        def _render_transcripts(res, lang):
                            if res:
                                gr.HTML(banner_html(res, lang))
                                _render_transcript_tabs(res, lang)

                        audio_out = gr.Audio(
                            label=t(lang0, "listen"),
                            type="filepath",
                            interactive=False,
                            show_download_button=False,
                        )

                        @gr.render(inputs=[result_state, lang_toggle])
                        def _render_downloads(res, lang):
                            if res:
                                _render_download_buttons(res, lang)

                        open_btn = gr.Button(t(lang0, "open_folder"), variant="secondary")
            with gr.Tab(t(lang0, "tab_clean"), id="clean") as tab2:
                clean_state_box = gr.State(None)
                with gr.Column(elem_classes="vs-card"):
                    c_step1 = gr.HTML(_step_html(lang0, "step1"))
                    c_file = gr.File(
                        label=t(lang0, "file_label"),
                        show_label=False,
                        file_count="single",
                        file_types=FILE_TYPES,
                        type="filepath",
                        elem_id="vs-upload-2",
                        height=190,
                    )
                    c_formats = gr.HTML(_formats_html(lang0))

                with gr.Column(elem_classes="vs-card"):
                    c_step2 = gr.HTML(_step_html(lang0, "step2"))
                    c_level = gr.Radio(
                        choices=_level_choices(lang0),
                        value=DEFAULT_STRENGTH,
                        label=t(lang0, "c_level_label"),
                        info=t(lang0, "c_level_info"),
                    )
                    c_even = gr.Checkbox(
                        value=True,
                        label=t(lang0, "c_even_label"),
                        info=t(lang0, "c_even_info"),
                    )

                with gr.Column(elem_classes="vs-card"):
                    c_step3 = gr.HTML(_step_html(lang0, "c_step3"))
                    c_run = gr.Button(
                        t(lang0, "c_run"),
                        variant="primary",
                        size="lg",
                        interactive=False,
                        elem_classes="vs-primary",
                    )
                    c_stop = gr.Button(
                        t(lang0, "stop"), variant="secondary", visible=False, elem_classes="vs-stop"
                    )
                    c_hint = gr.HTML(_hint_html(lang0, False))
                    c_status = gr.HTML('<div style="min-height:4px"></div>', elem_id="vs-status-2")

                    with gr.Column(visible=False) as c_results:
                        c_banner = gr.HTML("")
                        c_before = gr.Audio(
                            label=t(lang0, "c_before"),
                            type="filepath",
                            interactive=False,
                            show_download_button=False,
                        )
                        c_after = gr.Audio(
                            label=t(lang0, "c_after"),
                            type="filepath",
                            interactive=False,
                            show_download_button=False,
                        )
                        with gr.Row():
                            c_dl_wav = gr.DownloadButton(
                                t(lang0, "c_dl_wav"), variant="primary", elem_classes="vs-dl"
                            )
                            c_dl_mp3 = gr.DownloadButton(
                                t(lang0, "c_dl_mp3"), variant="secondary", elem_classes="vs-dl"
                            )
                        c_open = gr.Button(t(lang0, "open_folder"), variant="secondary")

        footer = gr.HTML(_footer_html(lang0))

        # ------------------------------------------------------------ language toggle
        def apply_language(lang, has_file):
            lang = lang if lang in UI_LANGS else "en"
            return [
                gr.update(value=_drop_style(lang)),
                gr.update(value=_header_html(lang)),
                gr.update(value=_step_html(lang, "step1")),
                gr.update(label=t(lang, "file_label")),
                gr.update(value=_formats_html(lang)),
                gr.update(value=_step_html(lang, "step2")),
                gr.update(label=t(lang, "clean_label"), info=t(lang, "clean_info")),
                gr.update(
                    label=t(lang, "translate_label"),
                    info=t(lang, "translate_info"),
                    choices=_translate_choices(lang),
                ),
                gr.update(label=t(lang, "adv")),
                gr.update(
                    label=t(lang, "model_label"),
                    info=t(lang, "model_info"),
                    choices=_model_choices(lang),
                ),
                gr.update(label=t(lang, "strength_label"), info=t(lang, "strength_info")),
                gr.update(label=t(lang, "source_label"), choices=_source_choices(lang)),
                gr.update(value=_step_html(lang, "step3")),
                gr.update(value=t(lang, "run")),
                gr.update(value=t(lang, "stop")),
                gr.update(value=_hint_html(lang, bool(has_file))),
                gr.update(label=t(lang, "listen")),
                gr.update(value=t(lang, "open_folder")),
                gr.update(value=_footer_html(lang)),
            ]

        lang_components = [
            drop_style, header, step1, file_in, formats, step2, clean, translate, adv, model,
            strength, source, step3, run_btn, stop_btn, hint, audio_out, open_btn, footer,
        ]  # fmt: skip
        lang_toggle.change(
            apply_language,
            inputs=[lang_toggle, file_in],
            outputs=lang_components,
            queue=False,
        )

        # ---------------------------------------------------- enable button with a file
        def on_file_change(f, lang):
            return gr.update(interactive=bool(f)), gr.update(value=_hint_html(lang, bool(f)))

        file_in.change(
            on_file_change,
            inputs=[file_in, lang_toggle],
            outputs=[run_btn, hint],
            queue=False,
        )

        # ------------------------------------------------------------------- run job
        def on_start():
            return (
                gr.update(interactive=False),
                gr.update(visible=False),
                gr.update(value=None),
                gr.update(visible=True, interactive=True),  # the Stop button
            )

        def make_on_stop(tab):
            def on_stop(lang, request: gr.Request = None):
                """Ask the job of this tab to stop; the card says so until it has."""
                lang = lang if lang in UI_LANGS else "en"
                if not stop_job(_session_of(request), tab):
                    return gr.skip(), gr.skip()
                return gr.update(value=render_stopping(lang)), gr.update(interactive=False)

            return on_stop

        def on_finish(file):
            return gr.update(interactive=bool(file)), gr.update(visible=False)

        run_btn.click(
            on_start,
            outputs=[run_btn, results, status, stop_btn],
            queue=False,
        ).then(
            process_transcribe,
            inputs=[file_in, clean, strength, model, source, translate, lang_toggle],
            outputs=[status, results, audio_out, result_state],
            show_progress="hidden",
            api_name="transcribe",
        ).then(
            on_finish,
            inputs=[file_in],
            outputs=[run_btn, stop_btn],
            queue=False,
        )  # fmt: skip
        stop_btn.click(
            make_on_stop("transcribe"),
            inputs=[lang_toggle],
            outputs=[status, stop_btn],
            queue=False,
        )

        def on_open(res):
            if res and res.get("out_dir"):
                open_folder(res["out_dir"])

        open_btn.click(on_open, inputs=[result_state], outputs=None)

        # ------------------------------------------------------------ Clean audio tab
        def apply_language_clean(lang, has_file, res):
            lang = lang if lang in UI_LANGS else "en"
            return [
                gr.update(label=t(lang, "tab_transcribe")),
                gr.update(label=t(lang, "tab_clean")),
                gr.update(value=_step_html(lang, "step1")),
                gr.update(label=t(lang, "file_label")),
                gr.update(value=_formats_html(lang)),
                gr.update(value=_step_html(lang, "step2")),
                gr.update(
                    label=t(lang, "c_level_label"),
                    info=t(lang, "c_level_info"),
                    choices=_level_choices(lang),
                ),
                gr.update(label=t(lang, "c_even_label"), info=t(lang, "c_even_info")),
                gr.update(value=_step_html(lang, "c_step3")),
                gr.update(value=t(lang, "c_run")),
                gr.update(value=t(lang, "stop")),
                gr.update(value=_hint_html(lang, bool(has_file))),
                gr.update(value=clean_banner_html(res, lang) if res else ""),
                gr.update(label=t(lang, "c_before")),
                gr.update(label=t(lang, "c_after")),
                # DownloadButton: "label" is the text, "value" is the file (keep it).
                gr.update(label=t(lang, "c_dl_wav")),
                gr.update(label=t(lang, "c_dl_mp3")),
                gr.update(value=t(lang, "open_folder")),
            ]

        lang_toggle.change(
            apply_language_clean,
            inputs=[lang_toggle, c_file, clean_state_box],
            outputs=[
                tab1, tab2, c_step1, c_file, c_formats, c_step2, c_level, c_even, c_step3, c_run,
                c_stop, c_hint, c_banner, c_before, c_after, c_dl_wav, c_dl_mp3, c_open,
            ],
            queue=False,
        )  # fmt: skip

        c_file.change(
            on_file_change,
            inputs=[c_file, lang_toggle],
            outputs=[c_run, c_hint],
            queue=False,
        )

        c_run.click(
            on_start,
            outputs=[c_run, c_results, c_status, c_stop],
            queue=False,
        ).then(
            process_clean,
            inputs=[c_file, c_level, c_even, lang_toggle],
            outputs=[
                c_status, c_results, c_banner, c_before, c_after, c_dl_wav, c_dl_mp3,
                clean_state_box,
            ],
            show_progress="hidden",
            api_name="clean_audio",
        ).then(
            on_finish,
            inputs=[c_file],
            outputs=[c_run, c_stop],
            queue=False,
        )  # fmt: skip
        c_stop.click(
            make_on_stop("clean"),
            inputs=[lang_toggle],
            outputs=[c_status, c_stop],
            queue=False,
        )
        c_open.click(on_open, inputs=[clean_state_box], outputs=None)

    return demo


_CHECK_SVG = (
    '<svg width="28" height="28" viewBox="0 0 24 24" fill="#1e8e3e" aria-hidden="true">'
    '<path d="M12 2a10 10 0 100 20 10 10 0 000-20zm-1.6 14.6L6 12.2l1.4-1.4 3 3 6.2-6.2L18 '
    '9l-7.6 7.6z"/></svg>'
)


def _banner_card(title: str, detail: str, saved: str) -> str:
    return (
        f'<div class="vs-banner" role="status">{_CHECK_SVG}'
        f"<div><b>{html.escape(title)}</b>"
        f"<span>{html.escape(detail)}"
        f"<br>{html.escape(saved)}</span></div></div>"
    )


def banner_html(res: dict, lang: str) -> str:
    """Green success message (plus a note for any language that could not be translated)."""
    src = res["source"]
    warn = "".join(
        '<div class="vs-warn">'
        + html.escape(t(lang, "skipped", lang=short_name(lang, tg), src=short_name(lang, src)))
        + "</div>"
        for tg in res.get("skipped", [])
    )
    detail = t(lang, "done_detail", lang=short_name(lang, src), dur=fmt_duration(res["duration"]))
    return (
        _banner_card(t(lang, "done_title"), detail, t(lang, "saved_in", path=res["out_dir"])) + warn
    )


def clean_banner_html(res: dict, lang: str) -> str:
    """Success message for the Clean audio tab."""
    detail = t(lang, "c_done_detail", dur=fmt_duration(res["duration"]))
    if res.get("even_out"):
        detail += " · " + t(lang, "c_done_volume")
    return _banner_card(t(lang, "c_done_title"), detail, t(lang, "saved_in", path=res["out_dir"]))


def _language_order(res: dict) -> list[str]:
    """Source language first, then the translations in the standard order."""
    src = res["source"]
    others = [c for c in res["files"] if c != src]
    others.sort(key=lambda c: TARGET_ORDER.index(c) if c in TARGET_ORDER else 99)
    return [src, *others]


def _render_transcript_tabs(res: dict, lang: str) -> None:
    """Called inside ``gr.render``: one tab per language with the readable transcript."""
    src = res["source"]
    copied = t(lang, "copied")
    with gr.Tabs(selected=src):
        for code in _language_order(res):
            name = short_name(lang, code)
            label = t(lang, "orig", lang=name) if code == src else name
            with gr.Tab(label, id=code):
                gr.HTML(transcript_html(lang, res["transcripts"][code], copied))


def _render_download_buttons(res: dict, lang: str) -> None:
    """Called inside ``gr.render``: one download button per useful file."""
    order = _language_order(res)
    gr.HTML(f'<h3 class="vs-step" style="font-size:16px">{html.escape(t(lang, "downloads"))}</h3>')

    def per_language_row(key: str, file_key: str, variant: str) -> None:
        with gr.Row():
            for code in order:
                gr.DownloadButton(
                    t(lang, key, lang=short_name(lang, code)),
                    value=res["files"][code][file_key],
                    variant=variant,
                    elem_classes="vs-dl",
                )

    per_language_row("dl_srt", "srt", "primary")  # the main deliverable
    per_language_row("dl_txt", "txt", "secondary")
    with gr.Row():
        gr.DownloadButton(
            t(lang, "dl_zip"), value=res["zip"], variant="secondary", elem_classes="vs-dl"
        )
        if res.get("wav"):
            gr.DownloadButton(
                t(lang, "dl_wav"), value=res["wav"], variant="secondary", elem_classes="vs-dl"
            )
    with gr.Accordion(t(lang, "more_formats"), open=False):
        per_language_row("dl_vtt", "vtt", "secondary")
        per_language_row("dl_ts", "timestamps", "secondary")
        per_language_row("dl_json", "json", "secondary")
    with gr.Accordion(t(lang, "yt_help_title"), open=False):
        gr.HTML(f'<div class="vs-help">{t(lang, "yt_help")}</div>')


def launch(
    port: int = 7860,
    host: str = "127.0.0.1",
    inbrowser: bool = True,
    share: bool = False,
    block: bool = True,
):
    """Launch the app on a free port (opens the browser unless told otherwise)."""
    out = outputs_dir()
    out.mkdir(parents=True, exist_ok=True)
    previews = preview_dir()
    shutil.rmtree(previews, ignore_errors=True)  # leftovers of earlier runs
    previews.mkdir(parents=True, exist_ok=True)
    chosen = find_free_port(port, host)
    if chosen != port:
        print(f"Port {port} is busy, using {chosen} instead.", flush=True)
    demo = build_ui()
    demo.queue(default_concurrency_limit=1)
    return demo.launch(
        server_name=host,
        server_port=chosen,
        inbrowser=inbrowser,
        share=share,
        allowed_paths=[str(out), str(previews)],
        prevent_thread_lock=not block,
        quiet=False,
    )


__all__ = ["build_ui", "launch", "find_free_port", "open_folder"]
