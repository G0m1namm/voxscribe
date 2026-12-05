"""Pipeline wiring with the heavy models replaced by fakes (no downloads needed)."""

import json
import zipfile

import numpy as np
import pytest
import soundfile as sf

from voxscribe import pipeline, transcribe, translate
from voxscribe.audio import AudioError
from voxscribe.transcribe import Segment, TranscriptResult


@pytest.fixture
def wav(tmp_path):
    sr = 16_000
    t = np.arange(sr * 2) / sr
    path = tmp_path / "my talk: v1?.wav"
    sf.write(path, 0.3 * np.sin(2 * np.pi * 300 * t), sr)
    return path


@pytest.fixture
def fake_models(monkeypatch):
    segs = [Segment(0.0, 1.0, "hello"), Segment(1.0, 2.0, "world")]
    monkeypatch.setattr(transcribe, "is_model_cached", lambda size: True)
    monkeypatch.setattr(transcribe, "get_model", lambda size, force_cpu=False: object())
    monkeypatch.setattr(
        transcribe,
        "transcribe",
        lambda audio, model, language, progress=None: TranscriptResult(segs, "en", 0.99, 2.0),
    )

    class FakeTranslator:
        def translate_segments(self, segments, src, tgt, progress=None):
            if progress:
                progress(1.0, "Translating")
            return [Segment(s.start, s.end, f"[{tgt}] {s.text}") for s in segments]

    monkeypatch.setattr(translate, "is_nllb_cached", lambda: True)
    monkeypatch.setattr(translate, "get_translator", lambda: FakeTranslator())


def test_safe_stem():
    assert pipeline.safe_stem("/a/b/my talk: v1?.wav") == "my talk_ v1_"
    assert pipeline.safe_stem("....mp3") == "audio"


def test_full_run_writes_all_files(tmp_path, wav, fake_models):
    stages = []
    res = pipeline.run_pipeline(
        wav,
        clean=True,
        targets=["es", "zh", "en", "es"],  # source language and duplicates are skipped
        output_root=tmp_path / "out",
        on_stage=lambda frac, key, extra: stages.append((frac, key)),
    )
    assert res.source_language == "en"
    assert list(res.transcripts) == ["en", "es", "zh"]
    assert res.out_dir.parent == tmp_path / "out"
    names = {p.name for p in res.out_dir.iterdir()}
    # YouTube language codes in the file names (Chinese is zh-Hans)
    for code in ("en", "es", "zh-Hans"):
        for ext in ("srt", "vtt", "txt", "timestamps.txt", "json"):
            assert f"my talk_ v1_.{code}.{ext}" in names
    assert not any(".zh." in n for n in names)
    # plain txt has no timestamps, the timestamps.txt variant does
    assert res.files["es"]["txt"].read_text(encoding="utf-8") == "[es] hello\n[es] world\n"
    assert res.files["es"]["timestamps"].read_text(encoding="utf-8").startswith("[00:00:00] [es]")
    raw = res.files["zh"]["srt"].read_bytes()
    assert not raw.startswith(b"\xef\xbb\xbf") and b"\r" not in raw and raw.endswith(b"\n")
    assert res.files["en"]["vtt"].read_text(encoding="utf-8").startswith("WEBVTT\n\n")
    assert "my talk_ v1_.cleaned.wav" in names
    assert res.zip_path.name in names
    with zipfile.ZipFile(res.zip_path) as zf:
        assert len(zf.namelist()) == len(names) - 1  # everything but the zip itself
    es = json.loads(res.files["es"]["json"].read_text(encoding="utf-8"))
    assert es["segments"][0]["text"] == "[es] hello"
    assert es["source_language"] == "en"
    fracs = [f for f, _ in stages]
    assert fracs == sorted(fracs)
    assert stages[0][1] == "reading" and stages[-1][1] == "done"
    assert {"cleaning", "transcribing", "translating", "saving"} <= {k for _, k in stages}


def test_run_without_cleaning_has_no_wav(tmp_path, wav, fake_models):
    res = pipeline.run_pipeline(wav, clean=False, output_root=tmp_path / "out")
    assert res.cleaned_wav is None
    assert list(res.transcripts) == ["en"]
    assert not list(res.out_dir.glob("*.wav"))


def test_unsupported_source_language_is_reported(tmp_path, wav, fake_models, monkeypatch):
    monkeypatch.setattr(
        transcribe,
        "transcribe",
        lambda audio, model, language, progress=None: TranscriptResult(
            [Segment(0, 1, "x")], "xx", 0.5, 1.0
        ),
    )
    res = pipeline.run_pipeline(wav, clean=False, targets=["es"], output_root=tmp_path / "o")
    assert [t for t, _ in res.skipped] == ["es"]
    assert list(res.transcripts) == ["xx"]


def test_unreadable_file_leaves_no_output_folder(tmp_path):
    bad = tmp_path / "bad.mp4"
    bad.write_bytes(b"nope")
    with pytest.raises(AudioError):
        pipeline.run_pipeline(bad, output_root=tmp_path / "out")
    assert not (tmp_path / "out").exists()


def test_no_speech_raises_and_cleans_up(tmp_path, wav, fake_models, monkeypatch):
    monkeypatch.setattr(
        transcribe,
        "transcribe",
        lambda audio, model, language, progress=None: TranscriptResult([], "en", 1.0, 2.0),
    )
    with pytest.raises(pipeline.NoSpeechError):
        pipeline.run_pipeline(wav, output_root=tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []
