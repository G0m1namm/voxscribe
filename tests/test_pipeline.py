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

    def fake_transcribe(audio, model, language, progress=None, on_language=None):
        if language is None and on_language:
            on_language("en")
        return TranscriptResult(segs, "en", 0.99, 2.0)

    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)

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
    # language codes in capitals in the file names; Simplified Chinese is _CN
    for suffix in ("_EN", "_ES", "_CN"):
        for ext in ("srt", "vtt", "txt", "timestamps.txt", "json"):
            assert f"my talk_ v1_{suffix}.{ext}" in names
    assert not any(".zh." in n or ".en." in n or ".es." in n for n in names)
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
        assert "my talk_ v1__CN.srt" in zf.namelist()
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
        lambda audio, model, language, progress=None, on_language=None: TranscriptResult(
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
        lambda audio, model, language, progress=None, on_language=None: TranscriptResult(
            [], "en", 1.0, 2.0
        ),
    )
    with pytest.raises(pipeline.NoSpeechError):
        pipeline.run_pipeline(wav, output_root=tmp_path / "out")
    assert list((tmp_path / "out").iterdir()) == []


class _Recorder:
    """Collects every ``on_stage`` report; raises JobCancelled at the n-th report of a stage."""

    def __init__(self, cancel_at=None, nth=1):
        self.events = []
        self.cancel_at = cancel_at
        self.nth = nth

    def __call__(self, frac, key, extra):
        self.events.append((frac, key, extra))
        if key == self.cancel_at and self.keys().count(key) == self.nth:
            raise pipeline.JobCancelled

    def keys(self):
        return [k for _, k, _ in self.events]

    def of(self, key):
        return [e for _, k, e in self.events if k == key]


@pytest.fixture
def streaming_models(monkeypatch, fake_models):
    """Like fake_models, but the fake transcriber reports language and segment progress."""
    segs = [Segment(0.0, 1.0, "hello"), Segment(1.0, 2.0, "world")]

    def fake_transcribe(audio, model, language, progress=None, on_language=None):
        if language is None and on_language:
            on_language("en")
        if progress:
            progress(0.5, 1.0, "hello")
            progress(1.0, 2.0, "world")
            progress(1.0, 2.0, "")
        return TranscriptResult(segs, "en", 0.99, 2.0)

    monkeypatch.setattr(transcribe, "transcribe", fake_transcribe)


def test_stage_payloads_are_dicts_with_step_percent(tmp_path, wav, streaming_models):
    rec = _Recorder()
    pipeline.run_pipeline(wav, clean=True, output_root=tmp_path / "out", on_stage=rec)
    cleaning_pcts = [e["pct"] for e in rec.of("cleaning")]
    assert cleaning_pcts[0] == 0 and cleaning_pcts[-1] == pytest.approx(100)
    # starts decoding right after the language is known, then reports pos / dur / line
    first, *_, last = rec.of("transcribing")
    assert first["pct"] == 0 and first["lang"] == "en" and first["dur"] == pytest.approx(2.0)
    mid = rec.of("transcribing")[1]
    assert mid == {
        "pct": 50.0,
        "pos": 1.0,
        "dur": pytest.approx(2.0),
        "line": "hello",
        "lang": "en",
    }
    assert last["pct"] == 100 and last["line"] == "world"  # an empty text keeps the last line
    assert all(e is None or isinstance(e, dict) for _, _, e in rec.events)


def test_language_detection_stage_only_when_the_language_is_automatic(
    tmp_path, wav, streaming_models
):
    auto = _Recorder()
    pipeline.run_pipeline(wav, clean=False, output_root=tmp_path / "a", on_stage=auto)
    assert "detect_language" in auto.keys()
    assert auto.keys().index("detect_language") < auto.keys().index("transcribing")
    chosen = _Recorder()
    pipeline.run_pipeline(
        wav, clean=False, language="en", output_root=tmp_path / "b", on_stage=chosen
    )
    assert "detect_language" not in chosen.keys()
    assert chosen.of("transcribing")[0]["pct"] == 0  # decoding starts straight away
    assert chosen.of("transcribing")[0]["lang"] == "en"


MB = 1_000_000


def test_model_download_reports_bytes_when_not_cached(tmp_path, wav, streaming_models, monkeypatch):
    monkeypatch.setattr(transcribe, "is_model_cached", lambda size: False)
    asked = {}

    def fake_resolve(size, on_bytes=None):
        asked["size"] = size
        for done in (0, 400, 800):
            on_bytes(done * MB, 800 * MB)
        return "/models/x"

    monkeypatch.setattr(transcribe, "resolve_model_path", fake_resolve)
    rec = _Recorder()
    pipeline.run_pipeline(wav, clean=False, model="tiny", output_root=tmp_path / "o", on_stage=rec)
    assert asked["size"] == "tiny"
    steps = rec.of("download_model")
    assert steps[0] == {"done": 0, "total": 0}  # size not known yet: no pct
    assert steps[2] == {"done": 400 * MB, "total": 800 * MB, "pct": 50.0}
    assert steps[-1]["pct"] == 100
    keys = rec.keys()
    assert keys.index("download_model") < keys.index("load_model") < keys.index("transcribing")


def test_cached_model_has_no_download_stage(tmp_path, wav, streaming_models):
    rec = _Recorder()
    pipeline.run_pipeline(wav, clean=False, output_root=tmp_path / "o", on_stage=rec)
    assert "download_model" not in rec.keys() and "download_translator" not in rec.keys()


def test_translator_download_and_translation_payloads(tmp_path, wav, streaming_models, monkeypatch):
    monkeypatch.setattr(translate, "is_nllb_cached", lambda: False)

    def fake_resolve(on_bytes=None):
        on_bytes(300 * MB, 600 * MB)
        on_bytes(600 * MB, 600 * MB)

    monkeypatch.setattr(translate, "resolve_nllb_path", fake_resolve)
    rec = _Recorder()
    pipeline.run_pipeline(
        wav, clean=False, targets=["es", "zh"], output_root=tmp_path / "o", on_stage=rec
    )
    assert rec.of("download_translator")[-1] == {"done": 600 * MB, "total": 600 * MB, "pct": 100.0}
    translating = rec.of("translating")
    assert translating[0] == {"pct": 0.0, "lang": "es", "index": 1, "count": 2}
    assert {e["lang"] for e in translating} == {"es", "zh"}
    assert max(e["pct"] for e in translating if e["lang"] == "es") == 50.0
    assert translating[-1] == {"pct": 100.0, "lang": "zh", "index": 2, "count": 2}
    keys = rec.keys()
    assert keys.index("load_translator") < keys.index("translating") < keys.index("saving")


@pytest.mark.parametrize(
    "cancel_at",
    ["cleaning", "download_model", "load_model", "detect_language", "transcribing", "saving"],
)
def test_cancelling_leaves_no_output_folder(
    tmp_path, wav, streaming_models, monkeypatch, cancel_at
):
    monkeypatch.setattr(transcribe, "is_model_cached", lambda size: False)
    monkeypatch.setattr(transcribe, "resolve_model_path", lambda size, on_bytes=None: "/m")
    out = tmp_path / "out"
    with pytest.raises(pipeline.JobCancelled):
        pipeline.run_pipeline(
            wav, clean=True, targets=["es"], output_root=out, on_stage=_Recorder(cancel_at)
        )
    assert list(out.iterdir()) == []  # no folder, no cleaned.wav, no zip


def test_cancelling_while_translating_leaves_no_output_folder(tmp_path, wav, streaming_models):
    out = tmp_path / "out"
    with pytest.raises(pipeline.JobCancelled):
        pipeline.run_pipeline(
            wav, clean=True, targets=["es"], output_root=out, on_stage=_Recorder("translating")
        )
    assert list(out.iterdir()) == []


def test_cancel_during_the_model_download_reaches_the_caller(tmp_path, wav, monkeypatch):
    monkeypatch.setattr(transcribe, "is_model_cached", lambda size: False)
    calls = []

    def fake_resolve(size, on_bytes=None):
        calls.append("started")
        on_bytes(1, 100)  # on_stage raises JobCancelled from inside the download hook
        calls.append("kept downloading")

    monkeypatch.setattr(transcribe, "resolve_model_path", fake_resolve)
    with pytest.raises(pipeline.JobCancelled):
        pipeline.run_pipeline(
            wav,
            clean=False,
            output_root=tmp_path / "o",
            on_stage=_Recorder("download_model", nth=2),
        )
    assert calls == ["started"]
    assert list((tmp_path / "o").iterdir()) == []


def test_chinese_output_has_no_commas_or_full_stops(tmp_path, wav, fake_models, monkeypatch):
    class ChineseTranslator:
        def translate_segments(self, segments, src, tgt, progress=None):
            return [Segment(s.start, s.end, "你好，世界。") for s in segments]

    monkeypatch.setattr(translate, "get_translator", lambda: ChineseTranslator())
    res = pipeline.run_pipeline(
        wav, clean=False, targets=["zh-Hant"], output_root=tmp_path / "out", on_stage=None
    )
    assert [s.text for s in res.transcripts["zh-Hant"]] == ["你好 世界", "你好 世界"]
    for key in ("srt", "vtt", "txt", "timestamps"):
        text = res.files["zh-Hant"][key].read_text(encoding="utf-8")
        assert "你好 世界" in text and "，" not in text and "。" not in text
