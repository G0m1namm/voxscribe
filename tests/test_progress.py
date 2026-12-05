"""The progress card: smoothing, estimates, and the HTML itself (no Gradio needed)."""

import re

import pytest

from voxscribe import progress
from voxscribe.progress import JobProgress, ProgressSmoother, render_card

STEPS = progress.transcribe_steps(clean=True, translating=True)


# ------------------------------------------------------------------------ smoother
def test_smoother_stays_put_until_there_are_two_real_updates():
    s = ProgressSmoother()
    assert s.value(0) == 0
    s.update(10, now=0)
    assert s.value(30) == 10  # no rate known yet


def test_smoother_advances_at_the_measured_rate_but_never_a_full_step_ahead():
    s = ProgressSmoother()
    s.update(0, now=0)
    s.update(10, now=30)  # 10 points per 30 s window
    assert s.value(30) == 10
    assert s.value(36) == pytest.approx(12)  # 1/3 of a point per second
    assert s.value(60) == pytest.approx(19)  # capped at 90 % of one step past the real value
    assert s.value(300) == pytest.approx(19)


def test_smoother_real_values_win_and_it_never_goes_backwards():
    s = ProgressSmoother()
    s.update(0, now=0)
    s.update(10, now=30)
    shown = s.value(55)
    assert 10 < shown <= 19
    s.update(25, now=60)  # a real value above the shown one takes over
    assert s.value(60) == 25
    s.update(26, now=61)  # a small real step: what is on screen never drops
    values = [s.value(61 + k) for k in range(0, 40, 5)]
    assert values == sorted(values) and values[0] >= 26


def test_smoother_ignores_a_real_value_below_what_is_shown_until_it_catches_up():
    s = ProgressSmoother()
    s.update(0, now=0)
    s.update(20, now=20)
    before = s.value(38)  # ahead of 20
    s.update(21, now=40)
    assert s.value(40) >= before


def test_smoother_does_not_reach_one_hundred_by_itself():
    s = ProgressSmoother()
    s.update(90, now=0)
    s.update(98, now=10)
    assert s.value(1000) < 100
    s.update(100, now=1001)
    assert s.value(1001) == 100


def test_smoother_ignores_repeated_values():
    s = ProgressSmoother()
    s.update(50, now=0)
    s.update(50, now=10)  # same value again: not a new step
    assert s.value(100) == 50


# ---------------------------------------------------------------------- card html
def bar_of(html_text):
    return re.search(r'<div class="vs-bar[^"]*"[^>]*>', html_text).group(0)


def test_determinate_card_bar_and_text_agree():
    out = render_card("en", STEPS, "transcribing", {"pct": 42.7, "dur": 600}, elapsed=75, pct=42.7)
    assert 'aria-valuenow="42"' in bar_of(out) and "width:42%" in out
    assert "Writing the transcript · 42%" in out
    assert "1:15" in out  # elapsed clock
    assert 'role="status"' in out and 'aria-live="polite"' in out
    assert 'role="progressbar"' in bar_of(out)
    assert "vs-bar-ind" not in out
    assert 'data-title="42% · Writing the transcript — VoxScribe"' in out


def test_the_bar_percent_defaults_to_the_stage_report():
    out = render_card("en", STEPS, "cleaning", {"pct": 30.0})
    assert 'aria-valuenow="30"' in out and "Cleaning the audio · 30%" in out


def test_indeterminate_card_has_a_sliding_bar_and_no_value():
    out = render_card("en", STEPS, "load_model", {}, elapsed=3.2)
    bar = bar_of(out)
    assert "vs-bar-ind" in bar and "aria-valuenow" not in bar and 'role="progressbar"' in bar
    assert "%" not in re.sub(r"<[^>]+>", "", out)
    assert 'data-title="Getting the speech model ready — VoxScribe"' in out


def test_animations_keep_turning_between_redraws():
    a = render_card("en", STEPS, "load_model", {}, elapsed=10.0)
    b = render_card("en", STEPS, "load_model", {}, elapsed=10.5)
    delays = lambda text: re.findall(r"animation-delay:(-[\d.]+s)", text)  # noqa: E731
    assert delays(a) == ["-0.10s", "-0.40s"]  # 10 mod 0.9, 10 mod 1.6
    assert delays(b) == ["-0.60s", "-0.90s"]
    assert delays(a) != delays(b)


def test_latest_line_preview_is_escaped_and_quoted():
    out = render_card(
        "en", STEPS, "transcribing", {"pct": 5, "line": 'He said <b>"hi"</b> & left'}, pct=5
    )
    assert "&lt;b&gt;" in out and "<b>" not in out and "&amp; left" in out
    assert re.search(r'<div class="vs-prog-line">“.*”</div>', out)
    other = render_card("en", STEPS, "translating", {"line": "stale"}, pct=5)
    assert "vs-prog-line" not in other  # only while transcribing


def test_download_detail_shows_bytes_and_time_left():
    extra = {"done": 680_000_000, "total": 1_600_000_000, "pct": 42.5}
    out = render_card("en", STEPS, "download_model", extra, eta=120)
    assert "680 MB of 1.6 GB · about 2 min left" in out
    assert "Downloading the speech model" in out and "42%" in out
    unknown = render_card("en", STEPS, "download_model", {"done": 0, "total": 0})
    assert "Starting the download…" in unknown and "vs-bar-ind" in unknown
    partial = render_card("en", STEPS, "download_translator", {"done": 50_000_000, "total": 0})
    assert "50 MB downloaded" in partial


def test_transcribing_detail_position_and_first_lines():
    extra = {"pct": 34.0, "pos": 204, "dur": 600}
    out = render_card("en", STEPS, "transcribing", extra, pct=34.0, eta=360)
    assert "At 3:24 of 10:00 · about 6 min left" in out
    first = render_card("en", STEPS, "transcribing", {"pct": 0, "pos": 0, "dur": 600}, pct=0)
    assert "Writing the first lines…" in first and "At " not in first


def test_translating_detail_names_the_language_and_the_count():
    out = render_card("en", STEPS, "translating", {"lang": "es", "index": 1, "count": 2, "pct": 10})
    assert "Spanish (1 of 2)" in out and "Translating · 10%" in out
    single = render_card("es", STEPS, "translating", {"lang": "en", "index": 1, "count": 1})
    assert "Inglés" in single and "(1 de" not in single


def test_step_chips_follow_the_options_and_mark_progress():
    assert progress.transcribe_steps(clean=False, translating=False) == [
        "read", "model", "transcribe", "save",
    ]  # fmt: skip
    assert progress.clean_steps() == ["read", "denoise", "volume", "save"]
    out = render_card("en", STEPS, "load_model", {})
    chips = re.findall(
        r'<li class="(\w+)"[^>]*><span aria-hidden="true">(.)</span> ([^<]+)</li>', out
    )
    assert chips == [
        ("done", "✓", "Read file"),
        ("done", "✓", "Clean audio"),
        ("now", "●", "Speech model"),
        ("todo", "○", "Transcribe"),
        ("todo", "○", "Translate"),
        ("todo", "○", "Save"),
    ]
    assert out.count('aria-current="step"') == 1
    # download, load and language detection are all the "Speech model" chip
    for key in ("download_model", "load_model", "detect_language"):
        assert '<li class="now" aria-current="step"><span aria-hidden="true">●</span> Speech' in (
            render_card("en", STEPS, key, {})
        )
    done = render_card("en", STEPS, "done", {})
    assert done.count('class="done"') == len(STEPS)


def test_clean_tab_chips():
    out = render_card("es", progress.clean_steps(), "denoising", {"pct": 10})
    assert "Quitar ruido" in out and "Igualar volumen" in out and "Leer archivo" in out
    assert render_card("en", progress.clean_steps(), "polishing", {}).count("✓") == 2


def test_hint_only_after_fifteen_seconds_in_a_step_without_a_percentage():
    assert "vs-prog-hint" not in render_card("en", STEPS, "load_model", {}, step_elapsed=10)
    slow = render_card("en", STEPS, "load_model", {}, step_elapsed=16)
    assert "Bigger models take up to a minute to get ready." in slow
    assert "This happens only once. Next time it starts straight away." in render_card(
        "en", STEPS, "download_model", {"done": 0, "total": 0}, step_elapsed=20
    )
    assert "Listening to the start of the file to find the language." in render_card(
        "en", STEPS, "detect_language", {}, step_elapsed=20
    )
    with_pct = render_card(
        "en", STEPS, "download_model", {"pct": 10, "done": 1, "total": 10}, step_elapsed=60
    )
    assert "vs-prog-hint" not in with_pct
    assert "vs-prog-hint" not in render_card("en", STEPS, "reading", {}, step_elapsed=60)


def test_cards_exist_in_spanish_too():
    out = render_card("es", STEPS, "transcribing", {"pct": 10, "pos": 60, "dur": 600}, pct=10)
    assert "Escribiendo la transcripción · 10%" in out and "Va en 1:00 de 10:00" in out


def test_stopping_and_stopped_notes():
    assert "Stopping…" in progress.render_stopping(
        "en"
    ) and "Detener" not in progress.render_stopping("en")
    note = progress.stopped_html("en")
    assert "Stopped. Nothing was saved." in note and "vs-note" in note
    assert "Detenido. No se guardó nada." in progress.stopped_html("es")
    assert 'data-title="✓ Done — VoxScribe"' in progress.done_marker_html("en")


# -------------------------------------------------------------------- the tracker
class FakeClock:
    def __init__(self):
        self.t = 1000.0

    def __call__(self):
        return self.t


def test_eta_text():
    assert progress.eta_text("en", None) == ""
    assert progress.eta_text("en", 3) == ""
    assert "sec" in progress.eta_text("en", 40)
    assert progress.eta_text("en", 120) == "about 2 min left"
    assert progress.fmt_duration(75) == "1:15" and progress.fmt_duration(3725) == "1:02:05"


def test_no_estimate_before_five_percent_and_five_seconds_or_without_a_percentage():
    clock = FakeClock()
    job = JobProgress("en", STEPS, clock=clock)
    job.feed("transcribing", {"pct": 4.0, "pos": 24, "dur": 600})
    clock.t += 60
    assert "left" not in job.render()  # only 4 %
    job2 = JobProgress("en", STEPS, clock=clock)
    job2.feed("transcribing", {"pct": 10.0, "pos": 60, "dur": 600})
    clock.t += 2
    assert "left" not in job2.render()  # only 2 s into the step
    clock.t += 58
    assert "about 9 min left" in job2.render()  # 60 s for 10 % -> 540 s
    job3 = JobProgress("en", STEPS, clock=clock)
    job3.feed("load_model", {})
    clock.t += 100
    assert "left" not in job3.render()


def test_download_time_left_comes_from_the_last_seconds_of_speed():
    clock = FakeClock()
    job = JobProgress("en", STEPS, clock=clock)
    total = 1_000_000_000
    done = 0
    for second in range(30):
        clock.t += 1
        done += 1_000_000 if second < 20 else 20_000_000  # the connection got 20x faster
        job.feed("download_model", {"done": done, "total": total, "pct": done / total * 100})
    card = job.render()
    # last 5 s at 20 MB/s: (1000-220) MB left -> ~39 s ... not the slow 30-s average (~3 h)
    assert "220 MB of 1.0 GB" in card and "about 40 sec left" in card


def test_the_card_keeps_moving_between_real_transcription_updates():
    clock = FakeClock()
    job = JobProgress("en", STEPS, clock=clock)
    job.feed("transcribing", {"pct": 0.0, "pos": 0, "dur": 600})
    clock.t += 30
    job.feed("transcribing", {"pct": 10.0, "pos": 60, "dur": 600, "line": "first words"})
    assert 'aria-valuenow="10"' in job.render()
    clock.t += 15
    midway = int(re.search(r'aria-valuenow="(\d+)"', job.render()).group(1))
    assert 10 < midway < 20
    clock.t += 300
    capped = int(re.search(r'aria-valuenow="(\d+)"', job.render()).group(1))
    assert capped <= 19  # never more than one step ahead
    job.feed("transcribing", {"pct": 20.0, "pos": 120, "dur": 600})
    assert 'aria-valuenow="20"' in job.render()
    assert "first words" in job.render()  # the last sentence stays on screen


def test_a_new_step_starts_fresh():
    clock = FakeClock()
    job = JobProgress("en", STEPS, clock=clock)
    job.feed("transcribing", {"pct": 50.0, "pos": 300, "dur": 600, "line": "old"})
    clock.t += 50
    job.feed("translating", {"lang": "es", "index": 1, "count": 1})
    card = job.render()
    assert "vs-bar-ind" in card and "old" not in card


def test_every_stage_key_has_a_title_and_a_chip_in_both_languages():
    from voxscribe import cleaning, pipeline

    for key in (*pipeline.STAGES, *cleaning.STAGES):
        assert key in progress.STAGE_CHIP
        for lang in ("en", "es"):
            assert render_card(lang, STEPS, key, {})


def test_smoother_counts_a_burst_of_segments_as_one_step():
    # One 30 s window yields several segments within milliseconds; they are a single step.
    s = ProgressSmoother()
    for t0, base in ((0.0, 0.0), (10.0, 10.0)):
        s.update(base + 2, t0)
        s.update(base + 6, t0 + 0.01)
        s.update(base + 10, t0 + 0.02)
    assert 24.5 <= s.value(15.02) <= 25.5  # last real 20 %, plus 5 s at 1 %/s


def test_tiny_download_totals_count_as_unknown():
    from voxscribe.pipeline import _byte_extra

    assert _byte_extra(2_000, 2_000) == {"done": 0, "total": 0}
    assert _byte_extra(800_000_000, 1_600_000_000)["pct"] == 50.0
