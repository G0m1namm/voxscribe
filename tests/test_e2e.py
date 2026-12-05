"""Opt-in end-to-end test: real Whisper 'tiny' model (downloads ~75 MB on first run).

Run with:  uv run pytest -m e2e
"""

import subprocess
import sys

import numpy as np
import pytest
import soundfile as sf

from voxscribe import audio, transcribe

pytestmark = pytest.mark.e2e


def _speech_fixture(tmp_path):
    """Generate speech with the OS text-to-speech (macOS `say`) when available."""
    if sys.platform != "darwin":
        return None
    out = tmp_path / "speech.aiff"
    try:
        subprocess.run(
            ["say", "-o", str(out), "Hello, this is a test of the transcription tool."],
            check=True,
            capture_output=True,
        )
    except (OSError, subprocess.CalledProcessError):
        return None
    return out


def test_tiny_model_transcribes_generated_audio(tmp_path):
    speech = _speech_fixture(tmp_path)
    if speech is None:
        # Fallback: a synthetic tone only checks that the pipeline runs end to end.
        speech = tmp_path / "tone.wav"
        t = np.arange(16_000 * 3) / 16_000
        sf.write(speech, 0.3 * np.sin(2 * np.pi * 220 * t), 16_000)
        audio_16k, duration = audio.prepare_audio(speech, clean=True)
        result = transcribe.transcribe(audio_16k, "tiny", "en")
        assert result.duration == pytest.approx(duration, abs=0.1)
        return
    audio_16k, duration = audio.prepare_audio(speech, clean=True, wav_out=tmp_path / "c.wav")
    result = transcribe.transcribe(audio_16k, "tiny")
    text = " ".join(s.text for s in result.segments).lower()
    assert result.language == "en"
    assert "test" in text
    assert result.segments[0].start >= 0
    assert result.segments[-1].end <= duration + 0.5
