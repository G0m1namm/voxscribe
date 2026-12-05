"""The log file: where it goes and what it holds."""

import logging

from voxscribe import logs


def test_the_log_goes_to_the_voxscribe_folder_and_records_the_computer(monkeypatch, tmp_path):
    monkeypatch.setenv("VOXSCRIBE_HOME", str(tmp_path))
    monkeypatch.setattr(logs.faulthandler, "enable", lambda *a, **k: None)  # keep pytest's own
    before = {n: list(logging.getLogger(n).handlers) for n in ("voxscribe", "faster_whisper")}
    try:
        path = logs.setup_logging()
        logging.getLogger("voxscribe.pipeline").info("step reading")
        for h in logging.getLogger("voxscribe").handlers:
            h.flush()
        text = path.read_text(encoding="utf-8")
    finally:
        for name, handlers in before.items():
            for h in logging.getLogger(name).handlers[:]:
                if h not in handlers:
                    logging.getLogger(name).removeHandler(h)
                    h.close()
        if logs._crash_file:
            logs._crash_file.close()
            logs._crash_file = None
    assert path == tmp_path / "logs" / "voxscribe.log"
    assert "VoxScribe" in text and "CPU threads" in text and "step reading" in text


def test_thread_stacks_show_what_each_thread_is_doing():
    def where_am_i():
        return logs.thread_stacks()

    assert "where_am_i" in where_am_i() and "MainThread" in where_am_i()


def test_quick_edit_switch_is_harmless_off_windows():
    logs.disable_console_quick_edit()
