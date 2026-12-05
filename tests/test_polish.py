import numpy as np
import pyloudnorm as pyln
import pytest
from scipy import signal

from voxscribe import polish

SR = 48_000


def rms(x):
    return float(np.sqrt(np.mean(np.square(x, dtype=np.float64))))


@pytest.mark.parametrize("sr", [48_000, 44_100])
def test_loudness_matches_pyloudnorm(speechlike, sr):
    rng = np.random.default_rng(5)
    t = np.arange(sr * 5) / sr
    signals = {
        "sine": 0.2 * np.sin(2 * np.pi * 1000 * t),
        "noise": 0.05 * rng.standard_normal(t.size),
        "speech": speechlike(5, sr, level=0.1).astype(np.float64),
        "speech_quiet": speechlike(5, sr, level=0.01).astype(np.float64),
        "gaps": np.concatenate([0.1 * np.sin(2 * np.pi * 300 * t[:sr]), np.zeros(sr * 2),
                                0.02 * rng.standard_normal(sr * 2)]),
    }  # fmt: skip
    meter = pyln.Meter(sr)
    for name, x in signals.items():
        ours = polish.integrated_loudness(x, sr)
        ref = meter.integrated_loudness(x)
        assert ours == pytest.approx(ref, abs=0.1), name


def test_loudness_of_silence_and_very_short_audio():
    assert polish.integrated_loudness(np.zeros(SR), SR) == float("-inf")
    assert polish.integrated_loudness(np.zeros(0), SR) == float("-inf")
    short = (0.3 * np.sin(2 * np.pi * 1000 * np.arange(SR // 10) / SR)).astype(np.float32)
    assert np.isfinite(polish.integrated_loudness(short, SR))
    out = polish.normalize_loudness(np.zeros(SR, np.float32), SR)
    assert np.all(out == 0)


def test_normalize_boost_is_capped():
    quiet = (2e-3 * np.sin(2 * np.pi * 440 * np.arange(SR * 2) / SR)).astype(np.float32)
    out = polish.normalize_loudness(quiet, SR)
    assert rms(out) / rms(quiet) == pytest.approx(10 ** (24 / 20), rel=1e-3)


@pytest.mark.parametrize("level", [0.02, 0.05, 0.1])
def test_polish_chain_hits_target_and_ceiling(speechlike, level):
    x = speechlike(8, SR, level=level)
    y = polish.even_out(x, SR)
    assert y.dtype == np.float32 and y.shape == x.shape
    assert polish.integrated_loudness(y, SR) == pytest.approx(-14.0, abs=0.5)
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-6


def test_leveler_raises_quiet_speech_and_leaves_pauses_alone(speechlike):
    quiet = speechlike(8, SR, level=0.01, seed=1, pause_every=100)
    loud = speechlike(8, SR, level=0.1, seed=2, pause_every=100)
    pause = 0.0003 * np.random.default_rng(3).standard_normal(SR * 6).astype(np.float32)
    x = np.concatenate([quiet, loud, pause])
    y = polish.level(x, SR)
    assert y.shape == x.shape and y.dtype == np.float32
    q = slice(2 * SR, 6 * SR)
    lo = slice(8 * SR + 2 * SR, 8 * SR + 6 * SR)
    ratio_before = rms(x[q]) / rms(x[lo])
    ratio_after = rms(y[q]) / rms(y[lo])
    assert ratio_after > 1.5 * ratio_before  # quiet part came up relative to the loud part
    mid_pause = slice(16 * SR + 2 * SR, 16 * SR + 4 * SR)
    assert rms(y[mid_pause]) <= rms(x[mid_pause]) * 1.01  # the noise floor is not boosted


def test_leveler_handles_silence_and_tiny_input():
    z = np.zeros(SR, np.float32)
    assert np.array_equal(polish.level(z, SR), z)
    tiny = np.ones(100, np.float32) * 0.1
    assert np.array_equal(polish.level(tiny, SR), tiny)


def test_limiter_never_exceeds_ceiling(speechlike):
    ceiling = 10 ** (-1 / 20)
    x = 4.0 * speechlike(4, SR, level=0.3)
    x[SR] = 3.0  # an isolated spike
    x[2 * SR : 2 * SR + 3] = -2.5
    y = polish.limit(x, SR)
    assert np.max(np.abs(y)) <= ceiling + 1e-7
    true_peak = np.max(np.abs(signal.resample_poly(y.astype(np.float64), 4, 1)))
    assert true_peak <= ceiling * 1.03  # within 0.25 dB
    # smooth gain: no abrupt jumps, and the signal is still there
    assert rms(y) > 0.2 * rms(x)


def test_limiter_leaves_quiet_signal_untouched(speechlike):
    x = speechlike(3, SR, level=0.05)
    assert np.max(np.abs(x)) < 0.5
    assert np.array_equal(polish.limit(x, SR), x)
    assert polish.limit(np.zeros(0, np.float32), SR).size == 0


def test_k_weighting_matches_the_standard_at_48k():
    sos = polish._k_weighting_sos(48_000)
    # coefficients printed in ITU-R BS.1770-4 for 48 kHz
    assert sos[0, :3] == pytest.approx([1.53512485958697, -2.69169618940638, 1.19839281085285])
    assert sos[0, 4:] == pytest.approx([-1.69065929318241, 0.73248077421585])
    assert sos[1, 4:] == pytest.approx([-1.99004745483398, 0.99007225036621])


def _real_speech(seconds: int = 12) -> np.ndarray:
    """Real recorded speech (the noise-removal fixture), repeated to the wanted length."""
    from pathlib import Path

    import soundfile as sf

    x = sf.read(Path(__file__).parent / "data" / "dfn_reference.wav", dtype="float32")[0]
    return np.tile(x, int(np.ceil(seconds * SR / x.size)))[: seconds * SR]


def _at_lufs(x: np.ndarray, lufs: float) -> np.ndarray:
    return (x * 10 ** ((lufs - polish.integrated_loudness(x, SR)) / 20)).astype(np.float32)


@pytest.mark.parametrize("start_lufs", [-34.0, -22.0, -6.0])
def test_polish_chain_hits_target_on_real_speech(start_lufs):
    # Real speech has strong peaks, so limiting lowers the loudness; the chain must top it up.
    x = _at_lufs(_real_speech(), start_lufs)
    y = polish.even_out(x, SR)
    assert polish.integrated_loudness(y, SR) == pytest.approx(-14.0, abs=0.5)
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-6


def test_even_out_enforces_ceiling_when_already_at_target():
    x = _at_lufs(_real_speech(), -14.0)
    x[:: SR // 2] = 0.99  # a few clicks above the ceiling; loudness stays at the target
    assert abs(polish.integrated_loudness(x, SR) + 14.0) < 0.2
    y = polish.even_out(x, SR)
    assert np.max(np.abs(y)) <= 10 ** (-1 / 20) + 1e-6


def test_block_wise_processing_matches_one_pass(monkeypatch, speechlike):
    x = 3.0 * speechlike(6, SR, level=0.3)
    whole_limit = polish.limit(x, SR)
    whole_level = polish.level(x, SR)
    monkeypatch.setattr(polish, "_BLOCK", 30_000)  # force many small blocks
    assert np.allclose(polish.limit(x, SR), whole_limit, atol=1e-6)
    assert np.allclose(polish.level(x, SR), whole_level, atol=1e-6)


def test_inplace_works_on_the_same_array(speechlike):
    x = speechlike(4, SR, level=0.3) * 3
    expected = polish.even_out(x, SR)
    y = x.copy()
    assert polish.even_out(y, SR, inplace=True) is y
    assert np.allclose(y, expected)


def test_highpass_inplace_removes_rumble_and_keeps_voice():
    from voxscribe import audio

    t = np.arange(SR * 4) / SR
    rumble = np.sin(2 * np.pi * 25 * t).astype(np.float32)
    voice = np.sin(2 * np.pi * 1000 * t).astype(np.float32)
    r, v = rumble.copy(), voice.copy()
    audio.highpass_inplace(r, SR)
    audio.highpass_inplace(v, SR)
    assert rms(r[SR:]) < 0.05 * rms(rumble)
    assert rms(v[SR:]) == pytest.approx(rms(voice), rel=0.01)
