import numpy as np
import pytest
import soundfile as sf

from voxscribe import audio


def synthetic(seconds=4.0, sr=audio.CLEAN_SR, seed=0):
    """A 440 Hz tone (the 'voice') buried in white noise, plus a low rumble."""
    rng = np.random.default_rng(seed)
    t = np.arange(int(seconds * sr)) / sr
    tone = 0.3 * np.sin(2 * np.pi * 440 * t)
    rumble = 0.2 * np.sin(2 * np.pi * 30 * t)
    noise = 0.05 * rng.standard_normal(t.size)
    return (tone + rumble + noise).astype(np.float32), tone.astype(np.float32)


def test_clean_signal_properties():
    x, tone = synthetic()
    y = audio.clean_signal(x, audio.CLEAN_SR, strength=0.9)
    assert y.shape == x.shape
    assert y.dtype == np.float32
    assert np.isfinite(y).all()
    assert np.max(np.abs(y)) <= 1.0
    # peak-normalised to -1 dBFS
    assert np.max(np.abs(y)) == pytest.approx(10 ** (-1 / 20), rel=1e-3)


def test_clean_signal_reduces_noise_energy():
    x, tone = synthetic()
    y = audio.clean_signal(x, audio.CLEAN_SR, strength=0.9)
    # compare residual (signal - reference tone) after matching gain
    gain = np.dot(y, tone) / np.dot(tone, tone)
    residual_clean = np.mean((y / gain - tone) ** 2)
    gain_in = np.dot(x, tone) / np.dot(tone, tone)
    residual_in = np.mean((x / gain_in - tone) ** 2)
    assert residual_clean < residual_in


def test_highpass_removes_rumble():
    x, _ = synthetic()
    y = audio.highpass(x.astype(np.float64), audio.CLEAN_SR)

    def band_power(sig, lo, hi):
        spec = np.abs(np.fft.rfft(sig)) ** 2
        freqs = np.fft.rfftfreq(sig.size, 1 / audio.CLEAN_SR)
        return spec[(freqs >= lo) & (freqs <= hi)].sum()

    assert band_power(y, 20, 40) < 0.01 * band_power(x, 20, 40)
    assert band_power(y, 400, 480) > 0.9 * band_power(x, 400, 480)


def test_chunked_cleaning_same_length_and_finite():
    x, _ = synthetic(seconds=7.0)
    y = audio.clean_signal(x, audio.CLEAN_SR, 0.5, chunk_seconds=2, overlap_seconds=0.5)
    assert y.shape == x.shape
    assert np.isfinite(y).all()
    assert np.max(np.abs(y)) <= 1.0


def test_clean_signal_strength_zero_and_silence():
    x, _ = synthetic(seconds=1.0)
    y = audio.clean_signal(x, audio.CLEAN_SR, 0.0)
    assert np.isfinite(y).all()
    silent = audio.clean_signal(np.zeros(48_000, dtype=np.float32), audio.CLEAN_SR, 0.8)
    assert np.all(silent == 0)


def test_resample_length():
    x = np.random.default_rng(1).standard_normal(48_000 * 3).astype(np.float32)
    y = audio.resample_to_16k(x, 48_000)
    assert y.size == 16_000 * 3
    assert y.dtype == np.float32
    assert audio.resample_to_16k(y, 16_000).size == y.size


def test_write_wav_roundtrip(tmp_path):
    x, _ = synthetic(seconds=1.0)
    path = audio.write_wav(tmp_path / "sub" / "out.wav", audio.peak_normalize(x))
    data, sr = sf.read(path)
    info = sf.info(path)
    assert sr == 48_000
    assert info.subtype == "PCM_16"
    assert data.shape[0] == x.size


def test_decode_and_prepare_audio(tmp_path):
    x, _ = synthetic(seconds=2.0, sr=16_000)
    src = tmp_path / "in.wav"
    sf.write(src, x, 16_000)
    plain, duration = audio.prepare_audio(src, clean=False)
    assert plain.size == pytest.approx(32_000, abs=2)
    assert duration == pytest.approx(2.0, abs=0.01)
    out = tmp_path / "clean.wav"
    cleaned, duration = audio.prepare_audio(src, clean=True, strength=0.8, wav_out=out)
    assert out.exists()
    assert sf.info(out).samplerate == 48_000
    assert cleaned.size == pytest.approx(32_000, abs=4)
    assert np.isfinite(cleaned).all()


def test_decode_errors(tmp_path):
    bad = tmp_path / "bad.mp3"
    bad.write_bytes(b"this is not audio")
    with pytest.raises(audio.AudioError):
        audio.decode(bad, 16_000)
    with pytest.raises(audio.AudioError):
        audio.decode(tmp_path / "missing.wav", 16_000)
