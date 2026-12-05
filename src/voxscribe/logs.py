"""The log file (``~/VoxScribe/logs``): what each job did, errors, and crash or hang reports.

Two files, so they can be sent when something goes wrong:
- ``voxscribe.log``: startup facts (versions, CPU, GPU), every step of every job with its time,
  errors with their details, and what every thread was doing when a job stopped moving.
- ``crash.log``: Python's own report when the process dies in native code (Python's
  ``faulthandler``), which no ``except`` can catch.
"""

from __future__ import annotations

import faulthandler
import logging
import os
import platform
import sys
import threading
import traceback
from logging.handlers import RotatingFileHandler
from pathlib import Path

from . import __version__
from .config import home_dir

log = logging.getLogger("voxscribe")

_crash_file = None  # kept open for faulthandler for the life of the process


def logs_dir() -> Path:
    return home_dir() / "logs"


def log_path() -> Path:
    return logs_dir() / "voxscribe.log"


def setup_logging() -> Path | None:
    """Send the app's log to ``voxscribe.log`` (1 MB, 3 old copies). Returns its path, or None."""
    global _crash_file
    try:
        folder = logs_dir()
        folder.mkdir(parents=True, exist_ok=True)
        handler = RotatingFileHandler(
            log_path(), maxBytes=1_000_000, backupCount=3, encoding="utf-8"
        )
    except OSError:
        return None  # read-only home folder etc.: run without a log rather than not at all
    handler.setFormatter(
        logging.Formatter("%(asctime)s %(levelname)-7s [%(threadName)s] %(name)s: %(message)s")
    )
    for name in ("voxscribe", "faster_whisper"):
        logger = logging.getLogger(name)
        logger.setLevel(logging.INFO)
        logger.addHandler(handler)
    try:
        _crash_file = open(folder / "crash.log", "a", encoding="utf-8")  # noqa: SIM115
        faulthandler.enable(_crash_file, all_threads=True)
    except OSError:
        pass
    log.info("---- VoxScribe %s starting", __version__)
    log.info("%s", system_summary())
    return log_path()


def system_summary() -> str:
    parts = [
        f"Python {platform.python_version()}",
        f"{platform.system()} {platform.release()} ({platform.machine()})",
        f"{os.cpu_count()} CPU threads",
    ]
    try:
        import ctranslate2

        parts.append(f"ctranslate2 {ctranslate2.__version__}")
        parts.append(f"NVIDIA GPUs seen: {ctranslate2.get_cuda_device_count()}")
    except Exception as exc:  # the log must never stop the app
        parts.append(f"ctranslate2 not usable ({exc})")
    return ", ".join(parts)


def thread_stacks() -> str:
    """What every thread of this process is doing right now (for hang reports)."""
    names = {t.ident: t.name for t in threading.enumerate()}
    out = []
    for ident, frame in sys._current_frames().items():
        out.append(f"Thread {names.get(ident, ident)}:\n{''.join(traceback.format_stack(frame))}")
    return "\n".join(out)


def disable_console_quick_edit() -> None:
    """Windows: stop a click in the console window from freezing the app.

    With "Quick Edit" on, clicking the black window starts a text selection, and from then on any
    program that writes to that window waits until the selection ends: the app looks frozen.
    """
    if sys.platform != "win32":
        return
    try:
        import ctypes

        kernel32 = ctypes.windll.kernel32
        handle = kernel32.GetStdHandle(-10)  # STD_INPUT_HANDLE
        mode = ctypes.c_uint32()
        if not kernel32.GetConsoleMode(handle, ctypes.byref(mode)):
            return  # no console (started without a window)
        quick_edit, extended_flags = 0x0040, 0x0080
        kernel32.SetConsoleMode(handle, (mode.value & ~quick_edit) | extended_flags)
    except Exception:
        log.debug("Could not turn off Quick Edit", exc_info=True)
