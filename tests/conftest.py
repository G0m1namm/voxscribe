import numpy as np
import pytest


def make_speechlike(seconds=6.0, sr=48_000, seed=0, level=0.1, pause_every=2.0):
    """Harmonic 'voice' with a 4 Hz syllable rhythm and short pauses (deterministic)."""
    rng = np.random.default_rng(seed)
    n = int(seconds * sr)
    t = np.arange(n) / sr
    f0 = 120 + 20 * np.sin(2 * np.pi * 0.5 * t)
    phase = 2 * np.pi * np.cumsum(f0) / sr
    voice = sum(np.sin(k * phase) / k for k in range(1, 12))
    syllables = 0.5 * (1 - np.cos(2 * np.pi * 4 * t))
    gate = (np.mod(t, pause_every) < pause_every - 0.5).astype(float)  # 0.5 s pause each cycle
    sig = voice * syllables * gate
    sig = sig / np.max(np.abs(sig)) * level * 3 + 0.0005 * rng.standard_normal(n)
    return sig.astype(np.float32)


@pytest.fixture
def speechlike():
    return make_speechlike
