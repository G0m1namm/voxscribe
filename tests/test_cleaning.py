"""run_clean end to end, with the neural denoiser replaced by a stub (no download)."""

import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from voxscribe import audio, cleaning, denoise, models, pipeline


@pytest.fixture
def source(tmp_path, speechlike):
    path = tmp_path / "my talk: v1?.wav"
    sf.write(path, speechlike(6, 16_000, level=0.05), 16_000)
    return path


@pytest.fixture
def stub_denoiser(monkeypatch):
    calls = []

    def fake(x, atten_lim_db=None, progress=None, **_kw):
        calls.append(atten_lim_db)
        for frac in (0.5, 1.0):
            if progress:
                progress(frac)
        return x

    monkeypatch.setattr(denoise, "denoise", fake)
    monkeypatch.setattr(denoise, "is_model_cached", lambda: True)
    return calls


def test_run_clean_writes_files_and_reports_stages(tmp_path, source, stub_denoiser):
    stages = []
    res = cleaning.run_clean(
        source,
        output_root=tmp_path / "out",
        preview_root=tmp_path / "prev",
        on_stage=lambda frac, key, extra: stages.append((frac, key, extra)),
    )
    expected = audio.decode(source, 48_000).size
    assert res.wav_path.name == "my talk_ v1_.clean.wav"
    assert res.out_dir.parent == tmp_path / "out"
    assert {p.name for p in res.out_dir.iterdir()} == {
        "my talk_ v1_.clean.wav",
        "my talk_ v1_.clean.mp3",
    }
    info = sf.info(res.wav_path)
    assert (info.samplerate, info.channels, info.subtype) == (48_000, 1, "PCM_16")
    assert info.frames == expected
    assert res.duration == pytest.approx(expected / 48_000)
    assert res.mp3_path is not None and res.mp3_path.stat().st_size > 1000
    assert abs(audio.decode(res.mp3_path, 48_000).size - expected) < 4800  # encoder padding
    # "Before" preview lives outside the outputs folder
    assert res.before_path is not None and res.before_path.exists()
    assert res.before_path.is_relative_to(tmp_path / "prev")
    assert not res.before_path.is_relative_to(res.out_dir)
    # volume polish ran: -14 LUFS, not above the -1 dBFS ceiling
    assert res.loudness_before is not None and res.loudness_before < -14
    # This synthetic signal is very peaky, so the top-up cap stops it a little short of
    # -14 LUFS (real speech reaches it: see test_polish). It must never be louder.
    assert -16.0 <= res.loudness_after <= -13.8
    data, _ = sf.read(res.wav_path)
    assert np.max(np.abs(data)) <= 10 ** (-1 / 20) + 1e-3  # 16-bit rounding
    # stages come in order, progress never goes backwards
    keys = [k for _, k, _ in stages]
    order = list(cleaning.STAGES)
    assert [k for k in order if k in keys] == list(dict.fromkeys(keys))
    assert keys[0] == "reading" and keys[-1] == "done"
    assert {"denoising", "polishing", "saving"} <= set(keys)
    assert "download_denoiser" not in keys
    fracs = [f for f, _, _ in stages]
    assert fracs == sorted(fracs)
    pcts = [e["pct"] for _, k, e in stages if k == "denoising"]
    assert pcts[0] == 0 and pcts[-1] == 100 and pcts == sorted(pcts)


def test_strength_maps_to_attenuation_limit(tmp_path, source, stub_denoiser):
    for strength, limit in (("light", 12.0), ("medium", 24.0), ("strong", None)):
        cleaning.run_clean(
            source, strength=strength, output_root=tmp_path / "o", preview_root=tmp_path / "p"
        )
        assert stub_denoiser[-1] == limit
    with pytest.raises(ValueError):
        cleaning.run_clean(source, strength="extreme", output_root=tmp_path / "o")


def test_without_volume_option_only_peak_normalises(tmp_path, source, stub_denoiser):
    res = cleaning.run_clean(
        source, even_out=False, output_root=tmp_path / "o", preview_root=tmp_path / "p"
    )
    data, _ = sf.read(res.wav_path)
    assert np.max(np.abs(data)) == pytest.approx(10 ** (-1 / 20), abs=1e-3)
    assert res.loudness_after != pytest.approx(-14.0, abs=0.5)


def test_download_stage_is_reported_when_model_is_missing(
    tmp_path, source, stub_denoiser, monkeypatch
):
    monkeypatch.setattr(denoise, "is_model_cached", lambda: False)
    keys = []
    cleaning.run_clean(
        source,
        output_root=tmp_path / "o",
        preview_root=tmp_path / "p",
        on_stage=lambda f, k, e: keys.append(k),
    )
    assert keys[:2] == ["reading", "download_denoiser"]


def test_missing_mp3_codec_is_skipped(tmp_path, source, stub_denoiser, monkeypatch):
    def no_mp3(*_a, **_k):
        raise audio.Mp3Unavailable("no libmp3lame")

    monkeypatch.setattr(audio, "write_mp3", no_mp3)
    res = cleaning.run_clean(source, output_root=tmp_path / "o", preview_root=tmp_path / "p")
    assert res.mp3_path is None and res.wav_path.exists()
    assert res.before_path is not None and res.before_path.suffix == ".wav"  # fallback preview


def test_unreadable_file_leaves_no_output_folder(tmp_path, stub_denoiser):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    with pytest.raises(audio.AudioError):
        cleaning.run_clean(bad, output_root=tmp_path / "out", preview_root=tmp_path / "prev")
    assert not (tmp_path / "out").exists()
    assert not (tmp_path / "prev").exists()


def test_silent_input_does_not_crash(tmp_path, stub_denoiser):
    path = tmp_path / "silent.wav"
    sf.write(path, np.zeros(16_000, np.float32), 16_000)
    res = cleaning.run_clean(path, output_root=tmp_path / "o", preview_root=tmp_path / "p")
    assert res.loudness_before is None and res.loudness_after is None
    data, _ = sf.read(res.wav_path)
    assert np.all(data == 0)


def test_cleaning_modules_do_not_import_gradio():
    code = (
        "import sys, voxscribe.cleaning, voxscribe.denoise, voxscribe.polish; "
        "sys.exit(1 if 'gradio' in sys.modules else 0)"
    )
    assert subprocess.run([sys.executable, "-c", code]).returncode == 0


def test_download_models_also_fetches_the_denoiser(tmp_path, monkeypatch):
    from voxscribe import transcribe, translate

    fake = tmp_path / "snap"
    fake.mkdir()
    (fake / "deepfilter.onnx").write_bytes(b"x")

    def fake_whisper(size, on_bytes=None):
        for done in (0, 750_000_000, 1_500_000_000, 1_600_000_000):
            on_bytes(done, 1_600_000_000)
        return str(fake)

    monkeypatch.setattr(transcribe, "resolve_model_path", fake_whisper)
    monkeypatch.setattr(translate, "resolve_nllb_path", lambda on_bytes=None: fake)
    monkeypatch.setattr(
        denoise, "fetch_model_files", lambda local_only=False: (fake / "deepfilter.onnx", fake)
    )
    logs = []
    paths = models.download_models("tiny", log=logs.append)
    assert paths["denoiser"] == str(fake)
    assert any("noise-removal" in line for line in logs)
    # the installer window is not silent: a line per 10 % step
    assert "  0% (0 KB of 1.6 GB)" in logs
    assert "  40% (750 MB of 1.6 GB)" in logs
    assert "  90% (1.5 GB of 1.6 GB)" in logs
    assert logs.count("  40% (750 MB of 1.6 GB)") == 1


def test_cancelled_clean_leaves_nothing_behind(tmp_path, source, stub_denoiser):
    def stop_when_saving(frac, key, extra):
        if key == "polishing":
            raise pipeline.JobCancelled

    with pytest.raises(pipeline.JobCancelled):
        cleaning.run_clean(
            source,
            output_root=tmp_path / "out",
            preview_root=tmp_path / "prev",
            on_stage=stop_when_saving,
        )
    assert not (tmp_path / "out").exists()
    assert list((tmp_path / "prev").iterdir()) == []  # the "before" preview is gone too


def test_cancel_in_the_middle_of_saving_removes_the_folder(
    tmp_path, source, stub_denoiser, monkeypatch
):
    def stopped_while_encoding(*_a, **_k):
        raise pipeline.JobCancelled

    monkeypatch.setattr(audio, "write_mp3", stopped_while_encoding)
    with pytest.raises(pipeline.JobCancelled):
        cleaning.run_clean(source, output_root=tmp_path / "out", preview_root=tmp_path / "prev")
    assert list((tmp_path / "out").iterdir()) == []  # no half-written WAV left in the folder


def test_download_stage_reports_no_bytes_for_the_small_denoiser(
    tmp_path, source, stub_denoiser, monkeypatch
):
    monkeypatch.setattr(denoise, "is_model_cached", lambda: False)
    seen = []
    cleaning.run_clean(
        source,
        output_root=tmp_path / "o",
        preview_root=tmp_path / "p",
        on_stage=lambda f, k, e: seen.append((k, e)),
    )
    assert ("download_denoiser", None) in seen  # no pct: the card shows a sliding bar
