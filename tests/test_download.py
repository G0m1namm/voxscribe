"""Byte progress of model downloads, with huggingface_hub's snapshot_download replaced."""

import os
import subprocess
import sys

import huggingface_hub
import pytest

from voxscribe import download, transcribe, translate


class Clock:
    """Replaces download._now so tests control the throttle."""

    def __init__(self):
        self.t = 100.0

    def __call__(self):
        return self.t


@pytest.fixture
def clock(monkeypatch):
    c = Clock()
    monkeypatch.setattr(download, "_now", c)
    return c


def fake_download(clock, steps, *, seen=None):
    """A snapshot_download that drives the given tqdm_class like the real one does.

    ``steps`` is a list of (seconds to wait, bytes to add); two byte bars count the same
    bytes (as "Downloading bytes" and "Reconstructing" do) next to one file-count bar.
    """

    def snapshot_download(repo_id, *, tqdm_class=None, **kwargs):
        if seen is not None:
            seen.update(repo=repo_id, kwargs=kwargs, tqdm_class=tqdm_class)
        files = tqdm_class(total=2, unit="it", desc="Fetching 2 files", name="huggingface_hub")
        raw = tqdm_class(total=1000, unit="B", unit_scale=True, desc="Downloading bytes")
        rebuilt = tqdm_class(total=1000, unit="B", unit_scale=True, desc="Reconstructing")
        for wait, n in steps:
            clock.t += wait
            raw.update(n)
            rebuilt.update(n)
        files.update(2)
        for bar in (rebuilt, raw, files):
            bar.close()
        return f"/cache/{repo_id}"

    return snapshot_download


def test_reports_bytes_done_and_total(monkeypatch, clock, capsys):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download(clock, [(1, 250)] * 4))
    calls = []
    path = download.snapshot_download_with_progress(
        "org/model", on_bytes=lambda done, total: calls.append((done, total))
    )
    assert path == "/cache/org/model"
    assert calls == [(250, 1000), (500, 1000), (750, 1000), (1000, 1000)]
    assert capsys.readouterr().err == "" and capsys.readouterr().out == ""  # nothing printed


def test_uses_the_most_advanced_byte_bar_and_the_largest_total(monkeypatch, clock):
    def snapshot_download(repo_id, *, tqdm_class=None, **_kw):
        a = tqdm_class(total=100, unit="B")
        b = tqdm_class(total=900, unit="B")
        clock.t += 1
        a.update(80)
        clock.t += 1
        b.update(30)  # the other bar is further along: its 80 is still the maximum
        return "/p"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    calls = []
    download.snapshot_download_with_progress("r", on_bytes=lambda d, t: calls.append((d, t)))
    assert calls[0] == (80, 100)
    assert calls[-1] == (80, 900)


def test_reports_at_most_four_times_a_second_and_once_more_at_the_end(monkeypatch, clock):
    steps = [(0.05, 10)] * 20  # 20 updates within one second
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download(clock, steps))
    calls = []
    download.snapshot_download_with_progress("r", on_bytes=lambda d, t: calls.append((d, t)))
    assert 3 <= len(calls) <= 6
    assert calls == sorted(calls)
    assert calls[-1] == (200, 1000)  # the final numbers are never lost to the throttle


def test_a_final_call_comes_even_when_the_bars_are_never_closed(monkeypatch, clock):
    def snapshot_download(repo_id, *, tqdm_class=None, **_kw):
        bar = tqdm_class(total=100, unit="B")
        bar.update(10)
        clock.t += 0.01
        bar.update(90)  # throttled away
        return "/p"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    calls = []
    download.snapshot_download_with_progress("r", on_bytes=lambda d, t: calls.append((d, t)))
    assert calls == [(10, 100), (100, 100)]


def test_the_file_count_bar_is_not_counted_as_bytes(monkeypatch, clock):
    def snapshot_download(repo_id, *, tqdm_class=None, **_kw):
        files = tqdm_class(total=3, unit="it")
        files.update(3)
        return "/p"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)
    calls = []
    download.snapshot_download_with_progress("r", on_bytes=lambda d, t: calls.append((d, t)))
    assert calls == []


def test_an_exception_from_on_bytes_stops_the_download(monkeypatch, clock):
    class Stop(Exception):
        pass

    after = []
    base = fake_download(clock, [(1, 100)] * 5)

    def snapshot_download(repo_id, **kw):
        try:
            return base(repo_id, **kw)
        finally:
            after.append("cleanup ran")

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)

    def on_bytes(done, total):
        if done >= 200:
            raise Stop

    with pytest.raises(Stop):
        download.snapshot_download_with_progress("r", on_bytes=on_bytes)
    assert after == ["cleanup ran"]


def test_a_type_error_from_on_bytes_is_not_mistaken_for_an_old_hub(monkeypatch, clock):
    runs = []
    base = fake_download(clock, [(1, 100)] * 3)

    def snapshot_download(repo_id, **kw):
        runs.append(kw.get("tqdm_class") is not None)
        return base(repo_id, **kw)

    monkeypatch.setattr(huggingface_hub, "snapshot_download", snapshot_download)

    def on_bytes(done, total):
        raise TypeError("a bug in the callback")

    with pytest.raises(TypeError, match="a bug"):
        download.snapshot_download_with_progress("r", on_bytes=on_bytes)
    assert runs == [True]  # no second attempt


def test_falls_back_when_snapshot_download_rejects_tqdm_class(monkeypatch):
    calls = []

    def old_hub(repo_id, **kwargs):
        calls.append(kwargs)
        if "tqdm_class" in kwargs:
            raise TypeError("snapshot_download() got an unexpected keyword argument 'tqdm_class'")
        return "/plain"

    monkeypatch.setattr(huggingface_hub, "snapshot_download", old_hub)
    path = download.snapshot_download_with_progress(
        "r", on_bytes=lambda d, t: None, allow_patterns=["*.bin"]
    )
    assert path == "/plain"
    assert "tqdm_class" in calls[0] and "tqdm_class" not in calls[1]
    assert calls[1] == {"allow_patterns": ["*.bin"]}  # other arguments are kept


def test_a_failure_inside_the_hook_never_breaks_the_download(monkeypatch, clock):
    monkeypatch.setattr(huggingface_hub, "snapshot_download", fake_download(clock, [(1, 500)] * 2))

    def broken(self):
        raise RuntimeError("tracker bug")

    monkeypatch.setattr(download._ByteTracker, "_totals", broken)
    calls = []
    path = download.snapshot_download_with_progress("r", on_bytes=lambda d, t: calls.append(d))
    assert path == "/cache/r" and calls == []


def test_works_without_a_callback_and_passes_arguments_through(monkeypatch, clock):
    seen = {}
    monkeypatch.setattr(
        huggingface_hub, "snapshot_download", fake_download(clock, [(1, 1000)], seen=seen)
    )
    path = download.snapshot_download_with_progress("org/m", allow_patterns=["a"], revision="v1")
    assert path == "/cache/org/m"
    assert seen["kwargs"] == {"allow_patterns": ["a"], "revision": "v1"}
    assert seen["tqdm_class"] is not None  # still quiet: no hub progress bars on screen


def test_format_bytes():
    assert download.format_bytes(0) == "0 KB"
    assert download.format_bytes(512_000) == "512 KB"
    assert download.format_bytes(680_000_000) == "680 MB"
    assert download.format_bytes(1_600_000_000) == "1.6 GB"


def test_whisper_model_download_goes_through_the_progress_hook(monkeypatch):
    import faster_whisper.utils

    def not_cached(size, **kwargs):
        raise FileNotFoundError("not cached")

    seen = {}

    def fake(repo_id, *, on_bytes=None, **kwargs):
        seen.update(repo=repo_id, on_bytes=on_bytes, kwargs=kwargs)
        return "/models/tiny"

    monkeypatch.setattr(faster_whisper.utils, "download_model", not_cached)
    monkeypatch.setattr(transcribe, "snapshot_download_with_progress", fake)
    cb = lambda d, t: None  # noqa: E731
    assert transcribe.resolve_model_path("tiny", cb) == "/models/tiny"
    assert seen["repo"] == "Systran/faster-whisper-tiny" and seen["on_bytes"] is cb
    assert "model.bin" in seen["kwargs"]["allow_patterns"]


def test_whisper_model_path_is_instant_when_cached(monkeypatch):
    import faster_whisper.utils

    monkeypatch.setattr(
        faster_whisper.utils, "download_model", lambda size, local_files_only=False: "/cached"
    )
    monkeypatch.setattr(
        transcribe,
        "snapshot_download_with_progress",
        lambda *a, **k: pytest.fail("must not download"),
    )
    assert transcribe.resolve_model_path("tiny", lambda d, t: None) == "/cached"


def test_whisper_falls_back_when_the_repo_table_is_missing(monkeypatch):
    import faster_whisper.utils

    calls = []

    def download_model(size, local_files_only=False):
        calls.append(local_files_only)
        if local_files_only:
            raise FileNotFoundError
        return "/plain"

    monkeypatch.setattr(faster_whisper.utils, "download_model", download_model)
    monkeypatch.setattr(transcribe, "_model_repo", lambda size: None)
    assert transcribe.resolve_model_path("tiny", lambda d, t: None) == "/plain"
    assert calls == [True, False]


def test_nllb_download_goes_through_the_progress_hook(monkeypatch, tmp_path):
    def not_cached(repo, **kwargs):
        raise FileNotFoundError

    monkeypatch.setattr(huggingface_hub, "snapshot_download", not_cached)
    seen = {}

    def fake(repo_id, *, on_bytes=None, **kwargs):
        seen.update(repo=repo_id, on_bytes=on_bytes)
        return str(tmp_path)

    monkeypatch.setattr(translate, "snapshot_download_with_progress", fake)
    cb = lambda d, t: None  # noqa: E731
    assert translate.resolve_nllb_path(cb) == tmp_path
    assert seen == {"repo": translate.NLLB_REPO, "on_bytes": cb}


def _xet_setting_after_import(env):
    code = "import voxscribe, huggingface_hub.constants as c;print(c.HF_HUB_DISABLE_XET)"
    out = subprocess.run(
        [sys.executable, "-c", code], env=env, capture_output=True, text=True, check=True
    )
    return out.stdout.strip()


def test_hf_xet_is_off_so_a_stalled_download_errors_instead_of_hanging():
    env = {k: v for k, v in os.environ.items() if k != "HF_HUB_DISABLE_XET"}
    assert _xet_setting_after_import(env) == "True"


def test_hf_xet_setting_chosen_by_the_user_is_kept():
    env = {**os.environ, "HF_HUB_DISABLE_XET": "0"}
    assert _xet_setting_after_import(env) == "False"
