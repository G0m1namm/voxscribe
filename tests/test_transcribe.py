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
