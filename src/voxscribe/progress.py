"""The progress card shown while a job runs (plain HTML, no Gradio dependency).

The worker reports ``(overall fraction, stage key, extra)`` (see ``pipeline.StageFn``).
:class:`JobProgress` remembers the latest report and turns it into a card with
:func:`render_card`, which shows the progress of the *current step* (not of the whole job).
"""

from __future__ import annotations

import html
import time
from collections import deque
from collections.abc import Callable, Sequence

from .download import format_bytes
from .i18n import short_name, t

# Which chip of the step list each stage belongs to.
STAGE_CHIP = {
    "reading": "read",
    "cleaning": "clean",
    "download_model": "model",
    "load_model": "model",
    "detect_language": "model",
    "transcribing": "transcribe",
    "download_translator": "translate",
    "load_translator": "translate",
    "translating": "translate",
    "saving": "save",
    "done": "save",
    "download_denoiser": "denoise",
    "denoising": "denoise",
    "polishing": "volume",
}

# Reassurance for slow steps that cannot show a percentage.
HINTS = {
    "load_model": "h_load",
    "load_translator": "h_load",
    "download_model": "h_download",
    "download_translator": "h_download",
    "download_denoiser": "h_download",
    "detect_language": "h_detect",
}
HINT_AFTER = 15.0  # seconds in one step before the hint appears
ETA_MIN_PCT = 5.0  # no estimate before this much of the step is done ...
ETA_MIN_SECONDS = 5.0  # ... and this many seconds have passed
BURST = 0.5  # real updates closer together than this count as one step
RATE_WINDOW = 5.0  # download speed is measured over the last few seconds
SPIN_PERIOD = 0.9  # seconds of one turn of the spinner (matches the CSS)
SLIDE_PERIOD = 1.6  # seconds of one sweep of the indeterminate bar (matches the CSS)


def transcribe_steps(clean: bool, translating: bool) -> list[str]:
    """Chips of the Transcribe tab for the options chosen."""
    steps = ["read"]
    if clean:
        steps.append("clean")
    steps += ["model", "transcribe"]
    if translating:
        steps.append("translate")
    return [*steps, "save"]


def clean_steps() -> list[str]:
    """Chips of the Clean audio tab."""
    return ["read", "denoise", "volume", "save"]


def fmt_duration(seconds: float) -> str:
    """``m:ss`` (or ``h:mm:ss`` from one hour on)."""
    hours, rem = divmod(int(seconds), 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours}:{minutes:02d}:{secs:02d}" if hours else f"{minutes}:{secs:02d}"


def eta_text(lang: str, seconds: float | None) -> str:
    """``about 2 min left``; empty when there is no estimate or it is a few seconds only."""
    if seconds is None or seconds < 8:
        return ""
    if seconds < 90:
        span = t(lang, "eta_sec", n=int(round(seconds / 5.0) * 5) or 5)
    else:
        span = t(lang, "eta_min", n=max(1, round(seconds / 60)))
    return t(lang, "eta", t=span)


# ---------------------------------------------------------------------- smooth movement
class ProgressSmoother:
    """Keeps a percentage moving between real updates (e.g. one per 30 s of audio).

    Between two real values it advances at the measured rate (the average gain per real
    update, over the average time between updates), but never more than ``ahead`` (90 %) of
    one average step past the last real value, and never backwards. A real value that is
    higher than what is shown always takes over; a lower one waits until it is caught up.
    """

    WINDOW = 8  # real updates used for the averages

    def __init__(self, ahead: float = 0.9) -> None:
        self._ahead = ahead
        self._points: deque[tuple[float, float]] = deque(maxlen=self.WINDOW)  # (time, value)
        self._shown = 0.0

    def update(self, value: float, now: float) -> None:
        """A real value arrived at time ``now``."""
        if self._points and value > self._points[-1][1] and now - self._points[-1][0] < BURST:
            # Segments of one 30 s window arrive together: they are one step, not several.
            self._points[-1] = (self._points[-1][0], value)
        elif not self._points or value > self._points[-1][1]:
            self._points.append((now, value))
        self._shown = max(self._shown, min(value, 100.0))

    def value(self, now: float) -> float:
        """What to show at time ``now`` (0..100)."""
        if len(self._points) >= 2:
            (t0, v0), (t1, v1) = self._points[0], self._points[-1]
            steps = len(self._points) - 1
            avg_time, avg_gain = (t1 - t0) / steps, (v1 - v0) / steps
            if avg_time > 0 and avg_gain > 0:
                ahead = min(avg_gain / avg_time * max(now - t1, 0.0), self._ahead * avg_gain)
                guess = min(v1 + ahead, max(v1, 99.0))  # 100 % only comes from a real value
                self._shown = max(self._shown, guess)
        return self._shown


class _RateWindow:
    """Bytes per second over the last few seconds."""

    def __init__(self) -> None:
        self._samples: deque[tuple[float, float]] = deque()

    def add(self, now: float, done: float) -> None:
        self._samples.append((now, done))
        self._prune(now)

    def rate(self, now: float) -> float | None:
        self._prune(now)
        if len(self._samples) < 2:
            return None
        (t0, d0), (t1, d1) = self._samples[0], self._samples[-1]
        return (d1 - d0) / (t1 - t0) if t1 > t0 and d1 > d0 else None

    def _prune(self, now: float) -> None:
        while self._samples and now - self._samples[0][0] > RATE_WINDOW:
            self._samples.popleft()


# ------------------------------------------------------------------------- the card
def _delay(elapsed: float, period: float) -> str:
    """Negative animation delay, so a card drawn mid-turn continues the turn."""
    return f"-{elapsed % period:.2f}s"


def _title_key(key: str) -> str:
    return "s_saving" if key == "done" else f"s_{key}"


def _join(*parts: str) -> str:
    return " · ".join(p for p in parts if p)


def _detail(lang: str, key: str, extra: dict, pct: int | None, eta: float | None) -> str:
    """The small line under the bar."""
    if key.startswith("download_"):
        done, total = extra.get("done") or 0, extra.get("total") or 0
        if total > 0:
            text = t(lang, "d_download", done=format_bytes(done), total=format_bytes(total))
        elif done > 0:
            text = t(lang, "d_downloaded", done=format_bytes(done))
        else:
            return t(lang, "d_download_start")
        return _join(text, eta_text(lang, eta))
    if key == "transcribing":
        dur = extra.get("dur") or 0
        pos = dur * pct / 100 if dur and pct is not None else extra.get("pos") or 0
        if pos <= 0:
            return t(lang, "d_first_lines")
        text = t(lang, "d_at", pos=fmt_duration(pos), dur=fmt_duration(dur)) if dur else ""
        return _join(text, eta_text(lang, eta))
    if key == "translating":
        name = short_name(lang, extra.get("lang"))
        count = extra.get("count") or 1
        if count > 1:
            return t(lang, "d_translating", lang=name, index=extra.get("index") or 1, count=count)
        return name
    return ""


def _chips(lang: str, steps: Sequence[str], key: str) -> str:
    current = steps.index(STAGE_CHIP[key]) if STAGE_CHIP.get(key) in steps else -1
    if key == "done":
        current = len(steps)
    items = []
    for i, step in enumerate(steps):
        if i < current:
            state, mark, extra = "done", "✓", ""
        elif i == current:
            state, mark, extra = "now", "●", ' aria-current="step"'
        else:
            state, mark, extra = "todo", "○", ""
        label = html.escape(t(lang, f"chip_{step}"))
        items.append(
            f'<li class="{state}"{extra}><span aria-hidden="true">{mark}</span> {label}</li>'
        )
    aria = html.escape(t(lang, "steps_label"))
    return f'<ol class="vs-steps" aria-label="{aria}">{"".join(items)}</ol>'


def render_card(
    lang: str,
    steps: Sequence[str],
    key: str,
    extra: dict | None = None,
    *,
    elapsed: float = 0.0,
    step_elapsed: float = 0.0,
    pct: float | None = None,
    eta: float | None = None,
) -> str:
    """The progress card for one stage.

    ``steps`` are the chips of this job, ``key``/``extra`` the latest stage report, ``elapsed``
    the seconds since the job began and ``step_elapsed`` the seconds in this step. ``pct``
    (0..100) is what to show for the step; it defaults to ``extra["pct"]`` and when neither
    is known the bar is indeterminate. ``eta`` is the estimated seconds left in the step.
    """
    extra = extra or {}
    if pct is None:
        pct = extra.get("pct")
    shown = None if pct is None else int(max(0.0, min(float(pct), 100.0)))
    title = t(lang, _title_key(key))
    heading = f"{title} · {shown}%" if shown is not None else title
    tab_title = (
        t(lang, "tab_title_pct", pct=shown, title=title)
        if shown is not None
        else t(lang, "tab_title", title=title)
    )

    if shown is None:
        bar = (
            '<div class="vs-bar vs-bar-ind" role="progressbar" aria-valuemin="0" '
            f'aria-valuemax="100"><i style="animation-delay:{_delay(elapsed, SLIDE_PERIOD)}">'
            "</i></div>"
        )
    else:
        bar = (
            '<div class="vs-bar" role="progressbar" aria-valuemin="0" aria-valuemax="100" '
            f'aria-valuenow="{shown}"><i style="width:{shown}%"></i></div>'
        )

    parts = [
        f'<div class="vs-prog" role="status" aria-live="polite" '
        f'data-title="{html.escape(tab_title, quote=True)}">',
        '<div class="vs-prog-msg">'
        f'<span class="vs-spin" style="animation-delay:{_delay(elapsed, SPIN_PERIOD)}" '
        'aria-hidden="true"></span>'
        f"<span>{html.escape(heading)}</span>"
        f'<span class="vs-prog-time">{fmt_duration(elapsed)}</span></div>',
        bar,
    ]
    detail = _detail(lang, key, extra, shown, eta)
    if detail:
        parts.append(f'<div class="vs-prog-detail">{html.escape(detail)}</div>')
    line = (extra.get("line") or "").strip() if key == "transcribing" else ""
    if line:
        parts.append(f'<div class="vs-prog-line">“{html.escape(line)}”</div>')
    if shown is None and step_elapsed > HINT_AFTER and key in HINTS:
        parts.append(f'<div class="vs-prog-hint">{html.escape(t(lang, HINTS[key]))}</div>')
    parts.append(_chips(lang, steps, key))
    parts.append("</div>")
    return "".join(parts)


def render_stopping(lang: str, elapsed: float = 0.0) -> str:
    """Card shown between the click on Stop and the moment the job has really stopped."""
    title = html.escape(t(lang, "s_stopping"))
    return (
        '<div class="vs-prog" role="status" aria-live="polite">'
        '<div class="vs-prog-msg">'
        f'<span class="vs-spin" style="animation-delay:{_delay(elapsed, SPIN_PERIOD)}" '
        f'aria-hidden="true"></span><span>{title}</span></div>'
        '<div class="vs-bar vs-bar-ind" role="progressbar" aria-valuemin="0" aria-valuemax="100">'
        f'<i style="animation-delay:{_delay(elapsed, SLIDE_PERIOD)}"></i></div></div>'
    )


def stopped_html(lang: str) -> str:
    """Neutral note (not an error) after a job was stopped."""
    return f'<div class="vs-note" role="status">{html.escape(t(lang, "stopped"))}</div>'


def done_marker_html(lang: str) -> str:
    """Empty element that tells the page script to show "Done" in the browser tab title."""
    title = html.escape(t(lang, "tab_title_done"), quote=True)
    return f'<div class="vs-final" data-title="{title}" style="min-height:4px"></div>'


# ------------------------------------------------------------------------ the tracker
class JobProgress:
    """Latest state of a running job; ``render()`` gives the card for this very moment."""

    def __init__(
        self, lang: str, steps: Sequence[str], clock: Callable[[], float] = time.monotonic
    ) -> None:
        self.lang = lang
        self.steps = list(steps)
        self._clock = clock
        self._started = clock()
        self._key = "reading"
        self._extra: dict = {}
        self._step_started = self._started
        self._smoother = ProgressSmoother()
        self._rate = _RateWindow()

    @property
    def elapsed(self) -> float:
        return self._clock() - self._started

    def feed(self, key: str, extra: dict | None) -> None:
        """A stage report from the worker."""
        now = self._clock()
        extra = dict(extra or {})
        if key != self._key:
            self._key, self._step_started = key, now
            self._smoother, self._rate = ProgressSmoother(), _RateWindow()
        elif not extra.get("line") and self._extra.get("line"):
            extra["line"] = self._extra["line"]  # keep showing the last sentence
        self._extra = extra
        if key == "transcribing" and extra.get("pct") is not None:
            self._smoother.update(extra["pct"], now)
        if key.startswith("download_") and "done" in extra:
            self._rate.add(now, extra["done"])

    def render(self) -> str:
        now = self._clock()
        pct = self._pct(now)
        return render_card(
            self.lang,
            self.steps,
            self._key,
            self._extra,
            elapsed=now - self._started,
            step_elapsed=now - self._step_started,
            pct=pct,
            eta=self._eta(now, pct),
        )

    def _pct(self, now: float) -> float | None:
        pct = self._extra.get("pct")
        if pct is not None and self._key == "transcribing":
            return self._smoother.value(now)
        return pct

    def _eta(self, now: float, pct: float | None) -> float | None:
        """Seconds left in this step; only once it is a little way in, never without a pct."""
        spent = now - self._step_started
        if pct is None or pct < ETA_MIN_PCT or spent < ETA_MIN_SECONDS:
            return None
        if self._key.startswith("download_"):
            rate = self._rate.rate(now)
            done, total = self._extra.get("done") or 0, self._extra.get("total") or 0
            return (total - done) / rate if rate and total > done else None
        return spent * (100 - pct) / pct
