"""Model downloads with byte progress.

``huggingface_hub`` reports progress through a ``tqdm`` class. We hand it a quiet one that
forwards the number of bytes received to a plain callback, so the GUI and the installers can
show a real progress bar. (Polling file sizes does not work: ``hf-xet`` writes each file in
one go at the end.)
"""

from __future__ import annotations

import io
import threading
import time
from collections.abc import Callable

BytesFn = Callable[[int, int], None]  # (bytes done, bytes total; 0 while unknown)

MIN_INTERVAL = 0.25  # seconds between two reports (about four per second)

_now = time.monotonic  # replaced in tests


def format_bytes(n: float) -> str:
    """Short size in plain words: ``512 KB``, ``680 MB``, ``1.6 GB`` (decimal units)."""
    if n >= 1e9:
        return f"{n / 1e9:.1f} GB"
    if n >= 1e6:
        return f"{n / 1e6:.0f} MB"
    return f"{max(n, 0) / 1e3:.0f} KB"


class _ByteTracker:
    """Collects the byte bars of one download and reports ``(done, total)`` at a steady pace."""

    def __init__(self, on_bytes: BytesFn) -> None:
        self.on_bytes = on_bytes
        self.error: BaseException | None = None  # raised by ``on_bytes`` (e.g. Stop)
        self._bars: dict[int, tuple[int, int]] = {}
        self._lock = threading.Lock()
        self._last_time = float("-inf")
        self._last_sent: tuple[int, int] | None = None

    def changed(self, bar, *, force: bool = False) -> None:
        """Called by a bar after every update. Never raises, except what ``on_bytes`` raises."""
        try:
            snapshot = self._snapshot(bar, force)
        except Exception:
            return  # a problem in this hook must never break the download
        self._send(snapshot)

    def flush(self) -> None:
        """Report the final numbers if the last report did not already carry them."""
        try:
            with self._lock:
                snapshot = self._totals() if self._bars else None
                if snapshot == self._last_sent:
                    snapshot = None
                self._last_sent = snapshot or self._last_sent
        except Exception:
            return
        self._send(snapshot)

    def _send(self, snapshot: tuple[int, int] | None) -> None:
        if snapshot is None:
            return
        try:
            self.on_bytes(*snapshot)
        except BaseException as exc:
            self.error = exc
            raise

    def _snapshot(self, bar, force: bool) -> tuple[int, int] | None:
        if getattr(bar, "unit", None) != "B":
            return None  # the file-count bar is not about bytes
        with self._lock:
            self._bars[id(bar)] = (int(bar.n or 0), int(bar.total or 0))
            now = _now()
            if not force and now - self._last_time < MIN_INTERVAL:
                return None
            self._last_time = now
            snapshot = self._totals()
            if snapshot == self._last_sent:
                return None  # nothing new (e.g. the second bar closing)
            self._last_sent = snapshot
            return snapshot

    def _totals(self) -> tuple[int, int]:
        """Most bytes done by any byte bar, and the largest total (the bars overlap)."""
        done = max((n for n, _ in self._bars.values()), default=0)
        total = max((total for _, total in self._bars.values()), default=0)
        return done, total


def _make_tqdm_class(tracker: _ByteTracker):
    from tqdm.auto import tqdm

    class ByteProgress(tqdm):
        def __init__(self, *args, **kwargs):
            kwargs.pop("name", None)  # huggingface_hub passes its own extra argument
            kwargs["disable"] = False  # keep counting even when hub progress bars are off
            kwargs["file"] = io.StringIO()  # ... but never print anything
            super().__init__(*args, **kwargs)

        def update(self, n=1):
            result = super().update(n)
            tracker.changed(self)
            return result

        def close(self):
            was_open = not getattr(self, "disable", True)
            super().close()
            if was_open:
                tracker.changed(self, force=True)

    return ByteProgress


def snapshot_download_with_progress(
    repo_id: str, *, on_bytes: BytesFn | None = None, **kwargs
) -> str:
    """``huggingface_hub.snapshot_download`` that reports ``on_bytes(done, total)``.

    Whatever ``on_bytes`` raises stops the download and reaches the caller (that is how the
    Stop button works). Any other problem inside the progress hook is ignored.
    """
    from huggingface_hub import snapshot_download

    tracker = _ByteTracker(on_bytes or (lambda done, total: None))
    try:
        path = snapshot_download(repo_id, tqdm_class=_make_tqdm_class(tracker), **kwargs)
    except TypeError:
        if tracker.error is not None:
            raise  # it came from on_bytes, not from an old huggingface_hub
        return snapshot_download(repo_id, **kwargs)
    tracker.flush()
    return path
