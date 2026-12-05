"""transcribe.transcribe with a fake Whisper model: callbacks and progress payloads."""

from types import SimpleNamespace

import numpy as np
import pytest

from voxscribe import transcribe


class FakeModel:
    def __init__(self, detected="es", info_language="es", fail_detect=False):
        self.detected = detected
        self.info_language = info_language
        self.fail_detect = fail_detect
        self.asked_language = "unset"

    def detect_language(self, audio, vad_filter=True):
        if self.fail_detect:
            raise RuntimeError("no detection")
        return self.detected, 0.9, []

    def transcribe(self, audio, language=None, **_kw):
        self.asked_language = language
        segs = [
            SimpleNamespace(start=0.0, end=4.0, text=" hola ", words=[]),
            SimpleNamespace(start=4.0, end=4.5, text="   ", words=[]),
            SimpleNamespace(start=5.0, end=10.5, text="adiós", words=[]),  # past the end
        ]
        info = SimpleNamespace(language=self.info_language, language_probability=0.8, duration=10.0)
        return iter(segs), info


@pytest.fixture
def audio():
    return np.zeros(16_000 * 10, np.float32)


def test_progress_passes_position_and_the_segment_text(monkeypatch, audio):
    monkeypatch.setattr(transcribe, "get_model", lambda size, force_cpu=False: FakeModel())
    calls = []
    result = transcribe.transcribe(
        audio, "tiny", "es", lambda frac, pos, text: calls.append((frac, pos, text))
    )
    assert [s.text for s in result.segments] == ["hola", "adiós"]
    assert calls == [(0.4, 4.0, "hola"), (0.45, 4.5, ""), (1.0, 10.0, "adiós"), (1.0, 10.0, "")]


def test_on_language_fires_once_after_detection_and_never_for_a_chosen_language(monkeypatch, audio):
    model = FakeModel(detected="fr")
    monkeypatch.setattr(transcribe, "get_model", lambda size, force_cpu=False: model)
    found = []
    result = transcribe.transcribe(audio, "tiny", None, None, found.append)
    assert found == ["fr"] and model.asked_language == "fr"
    assert result.language_probability == pytest.approx(0.9)
    chosen = []
    transcribe.transcribe(audio, "tiny", "es", None, chosen.append)
    assert chosen == []


def test_on_language_uses_the_model_answer_when_detection_failed(monkeypatch, audio):
    model = FakeModel(fail_detect=True, info_language="de")
    monkeypatch.setattr(transcribe, "get_model", lambda size, force_cpu=False: model)
    found = []
    transcribe.transcribe(audio, "tiny", None, None, found.append)
    assert found == ["de"] and model.asked_language is None


def test_old_positional_arguments_still_work(monkeypatch, audio):
    monkeypatch.setattr(transcribe, "get_model", lambda size, force_cpu=False: FakeModel())
    result = transcribe.transcribe(audio, "tiny", "es", None)
    assert result.language == "es" and result.duration == 10.0


def test_a_callback_that_raises_stops_transcription(monkeypatch, audio):
    class Stop(Exception):
        pass

    monkeypatch.setattr(transcribe, "get_model", lambda size, force_cpu=False: FakeModel())

    def stop(frac, pos, text):
        raise Stop

    with pytest.raises(Stop):
        transcribe.transcribe(audio, "tiny", "es", stop)


class Done:
    def __init__(self, code):
        self.returncode, self.stdout, self.stderr = code, "", "cublas64_12.dll not found"


@pytest.fixture
def gpu_machine(monkeypatch):
    """A computer that shows an NVIDIA GPU; models load as ('size', device) tuples."""
    monkeypatch.setattr(transcribe, "_models", {})
    monkeypatch.setattr(transcribe, "_gpu_ok", None)
    monkeypatch.setattr(transcribe, "cuda_available", lambda: True)
    monkeypatch.setattr(transcribe, "resolve_model_path", lambda size, on_bytes=None: "/m")
    monkeypatch.setattr(transcribe, "_load", lambda size, device: (size, device))
    monkeypatch.delenv("VOXSCRIBE_DEVICE", raising=False)
    calls = []

    def run_check(code=None, timeout=False):
        def fake_run(cmd, **kw):
            calls.append(cmd)
            if timeout:
                raise transcribe.subprocess.TimeoutExpired(cmd, kw["timeout"])
            return Done(code)

        monkeypatch.setattr(transcribe.subprocess, "run", fake_run)
        return calls

    return run_check


def test_a_gpu_that_fails_the_separate_check_is_not_used(gpu_machine):
    calls = gpu_machine(code=3221226505)  # how Windows reports a crash
    assert transcribe.get_model("small") == ("small", "cpu")
    assert transcribe.get_model("small") == ("small", "cpu")
    assert len(calls) == 1 and calls[0][1:3] == ["-m", "voxscribe.gpucheck"]


def test_a_gpu_check_that_hangs_falls_back_to_the_cpu(gpu_machine):
    gpu_machine(timeout=True)
    assert transcribe.get_model("small") == ("small", "cpu")


def test_a_gpu_that_passes_the_check_is_used(gpu_machine):
    gpu_machine(code=0)
    assert transcribe.get_model("small") == ("small", "cuda")
    assert transcribe.get_model("small", force_cpu=True) == ("small", "cpu")


def test_voxscribe_device_cpu_skips_the_gpu_and_its_check(gpu_machine, monkeypatch):
    calls = gpu_machine(code=0)
    monkeypatch.setenv("VOXSCRIBE_DEVICE", "cpu")
    assert transcribe.get_model("small") == ("small", "cpu") and calls == []


def test_the_language_is_found_from_the_first_ten_minutes_only(monkeypatch):
    model = FakeModel(detected="es")
    heard = []
    original = model.detect_language
    model.detect_language = lambda audio, vad_filter=True: (
        heard.append(audio.size) or original(audio)
    )
    monkeypatch.setattr(transcribe, "get_model", lambda size, force_cpu=False: model)
    long_audio = np.zeros(16_000 * 60 * 30, np.float32)  # 30 minutes
    transcribe.transcribe(long_audio, "tiny", None)
    assert heard == [16_000 * transcribe.DETECT_SECONDS]
