"""DeepFilterNet3 DSP: identity with a fake session, golden parity with the real model."""

from pathlib import Path

import numpy as np
import pytest
import soundfile as sf

from voxscribe import denoise
from voxscribe.denoise import LA, N_ERB, NB, NDF, ORDER, N

DATA = Path(__file__).parent / "data"


class FakeSession:
    """Mask = 1 everywhere; deep-filter coefficients that just select the current frame."""

    def run(self, _outputs, feed):
        T = feed["feat_erb"].shape[2]
        m = np.ones((1, 1, T, N_ERB), np.float32)
        c = np.zeros((1, ORDER, T, NDF, 2), np.float32)
        c[0, ORDER - 1 - LA, :, :, 0] = 1.0
        return [m, c]


def fake_model():
    rng = np.random.default_rng(0)
    inv = np.zeros((N_ERB, NB), np.float32)
    inv[0] = 1.0  # mask row 0 (all ones) -> gain 1 for every bin
    win = np.sin(np.pi / 2 * np.sin(np.pi * (np.arange(N) + 0.5) / N) ** 2).astype(np.float32)
    fwd = rng.random((NB, N_ERB), dtype=np.float32)
    return denoise.DeepFilterNet(FakeSession(), fwd, inv, win)


def si_sdr(est, ref):
    est, ref = np.asarray(est, np.float64), np.asarray(ref, np.float64)
    target = np.dot(est, ref) / np.dot(ref, ref) * ref
    return 10 * np.log10(np.sum(target**2) / np.sum((est - target) ** 2))


def test_enhance_identity_with_fake_session():
    x = np.random.default_rng(1).uniform(-0.5, 0.5, 48_000 + 123).astype(np.float32)
    y = denoise.enhance(x, model=fake_model())
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.max(np.abs(y - x)) < 1e-4


@pytest.mark.parametrize("n", [1, 100, 959, 960, 961, 5000])
def test_enhance_keeps_length_for_odd_sizes(n):
    x = np.random.default_rng(n).uniform(-0.5, 0.5, n).astype(np.float32)
    y = denoise.enhance(x, model=fake_model())
    assert y.shape == x.shape
    assert np.max(np.abs(y - x)) < 1e-4


def test_attenuation_limit_mixes_the_original_back():
    x = np.random.default_rng(2).uniform(-0.5, 0.5, 20_000).astype(np.float32)
    # silence the "denoised" path completely, then the limit puts 12 dB of the input back
    model = fake_model()
    model.session.run = lambda _o, feed: [
        np.zeros((1, 1, feed["feat_erb"].shape[2], N_ERB), np.float32),
        np.zeros((1, ORDER, feed["feat_erb"].shape[2], NDF, 2), np.float32),
    ]
    y = denoise.enhance(x, atten_lim_db=12, model=model)
    assert np.sqrt(np.mean(y[2000:-2000] ** 2)) / np.sqrt(np.mean(x[2000:-2000] ** 2)) == (
        pytest.approx(10 ** (-12 / 20), rel=0.02)
    )


def test_chunked_path_is_identity_too_and_reports_progress():
    sr = denoise.SAMPLE_RATE
    x = np.random.default_rng(3).uniform(-0.5, 0.5, int(3.7 * sr)).astype(np.float32)
    seen = []
    y = denoise.denoise(
        x, model=fake_model(), chunk_seconds=1, context_seconds=0.3, progress=seen.append
    )
    assert y.shape == x.shape and y.dtype == np.float32
    assert np.max(np.abs(y - x)) < 1e-4
    assert len(seen) == 4  # 1 s, 1 s, 1 s and a 0.7 s tail
    assert seen == sorted(seen) and seen[-1] == 1.0


def test_tiny_tail_is_folded_into_the_previous_chunk():
    sr = denoise.SAMPLE_RATE
    x = np.random.default_rng(6).uniform(-0.5, 0.5, int(3.1 * sr)).astype(np.float32)
    seen = []
    y = denoise.denoise(
        x, model=fake_model(), chunk_seconds=1, context_seconds=0.3, progress=seen.append
    )
    assert len(seen) == 3 and np.max(np.abs(y - x)) < 1e-4


def test_single_chunk_for_short_audio():
    x = np.random.default_rng(4).uniform(-0.5, 0.5, 4800).astype(np.float32)
    seen = []
    y = denoise.denoise(x, model=fake_model(), progress=seen.append)
    assert seen == [1.0]
    assert np.max(np.abs(y - x)) < 1e-4


@pytest.fixture(scope="module")
def real_model():
    try:
        denoise.fetch_model_files()
    except Exception as exc:  # offline: the golden test cannot run
        pytest.skip(f"DeepFilterNet3 model could not be downloaded: {exc}")
    return denoise.DeepFilterNet.load()


def test_golden_parity_with_official_deepfilternet(real_model):
    noisy, sr = sf.read(DATA / "dfn_noisy.wav", dtype="float32")
    reference, _ = sf.read(DATA / "dfn_reference.wav", dtype="float32")
    assert sr == denoise.SAMPLE_RATE
    out = denoise.enhance(noisy, model=real_model)
    assert out.shape == noisy.shape
    assert si_sdr(out, reference) > 50  # measured 76.7 dB
    # the chunked entry point (one chunk here) gives the same thing
    assert si_sdr(denoise.denoise(noisy, model=real_model), reference) > 50
