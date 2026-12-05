"""Neural noise removal with DeepFilterNet3 (ONNX, runs on ``onnxruntime``).

The model is DeepFilterNet3 by Hendrik Schroeter (MIT / Apache-2.0), exported to ONNX as
``soniqo/DeepFilterNet3-ONNX`` (MIT). Only the network runs in ONNX; the signal processing
around it (STFT, ERB features, deep filtering, inverse STFT) is done here with NumPy/SciPy and
follows the official implementation. Audio is mono float32 at 48 kHz.

Long files are processed in chunks (with extra context on each side, cross-faded where they
join) so memory stays bounded even for hour-long videos.
"""

from __future__ import annotations

import threading
from collections.abc import Callable
from pathlib import Path

import numpy as np
from scipy import signal

REPO = "soniqo/DeepFilterNet3-ONNX"
REVISION = "63d8ba442ba900143c468b798e94a04009b2f0c9"
ONNX_FILE = "deepfilter.onnx"
AUX_FILE = "deepfilter-auxiliary.bin"
DOWNLOAD_SIZE = "9 MB"

SAMPLE_RATE = 48_000
N, H, NB, NDF, ORDER, LA, A = 960, 480, 481, 96, 5, 2, 0.99
N_ERB = 32

CHUNK_SECONDS = 30.0
CONTEXT_SECONDS = 2.0
FADE_SECONDS = 0.05

ProgressFn = Callable[[float], None]


class DenoiseError(Exception):
    """Raised when the noise-removal model cannot be loaded."""


# ------------------------------------------------------------------ model files
def fetch_model_files(local_only: bool = False) -> tuple[Path, Path]:
    """Return the local paths of the ONNX model and the auxiliary data, downloading if needed.

    Kept as a small function so tests can replace it. With ``local_only`` it never touches
    the network and raises if the files are not in the cache.
    """
    from huggingface_hub import hf_hub_download

    onnx = hf_hub_download(REPO, ONNX_FILE, revision=REVISION, local_files_only=local_only)
    aux = hf_hub_download(REPO, AUX_FILE, revision=REVISION, local_files_only=local_only)
    return Path(onnx), Path(aux)


def is_model_cached() -> bool:
    try:
        fetch_model_files(local_only=True)
    except Exception:
        return False
    return True


# --------------------------------------------------------------------- the model
class DeepFilterNet:
    """The ONNX session plus the constant matrices that go with it."""

    def __init__(self, session, fwd: np.ndarray, inv: np.ndarray, win: np.ndarray):
        self.session = session
        self.fwd = fwd  # [NB, 32]  power spectrum -> ERB band means
        self.inv = inv  # [32, NB]  band gains -> frequency bins
        self.win = win  # [N]       Vorbis window

    @classmethod
    def load(cls) -> DeepFilterNet:
        import onnxruntime as ort

        onnx_path, aux_path = fetch_model_files()
        aux = np.fromfile(aux_path, dtype="<f4")
        if aux.size < 2 * NB * N_ERB + N:
            raise DenoiseError("The noise-removal data file looks damaged.")
        fwd = aux[: NB * N_ERB].reshape(NB, N_ERB)
        inv = aux[NB * N_ERB : 2 * NB * N_ERB].reshape(N_ERB, NB)
        win = aux[-N:]
        session = ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        return cls(session, fwd, inv, win)


_model: DeepFilterNet | None = None
_model_lock = threading.Lock()


def get_model() -> DeepFilterNet:
    """Load the ONNX session once and keep it for the rest of the run."""
    global _model
    with _model_lock:
        if _model is None:
            _model = DeepFilterNet.load()
        return _model


# ------------------------------------------------------------------- the DSP core
def enhance(
    x: np.ndarray, atten_lim_db: float | None = None, model: DeepFilterNet | None = None
) -> np.ndarray:
    """Remove noise from one piece of audio (float32 mono, 48 kHz). Same length out as in."""
    model = model or get_model()
    fwd, inv, win = model.fwd, model.inv, model.win
    x = np.asarray(x, dtype=np.float32)
    n0 = len(x)
    xp = np.concatenate([np.zeros(H, np.float32), x, np.zeros(N, np.float32)])
    T = (len(xp) - N) // H + 1
    idx = np.arange(T)[:, None] * H + np.arange(N)[None, :]
    X = (np.fft.rfft(xp[idx] * win, axis=1) / N).astype(np.complex64)
    erb = 10 * np.log10((X.real**2 + X.imag**2) @ fwd + 1e-10)
    s0 = np.linspace(-60, -90, N_ERB)
    st = signal.lfilter([1 - A], [1, -A], erb, axis=0, zi=(A * s0)[None, :])[0]
    feat_erb = ((erb - st) / 40).astype(np.float32)
    Xd = X[:, :NDF]
    u0 = np.linspace(0.001, 0.0001, NDF)
    ust = signal.lfilter([1 - A], [1, -A], np.abs(Xd), axis=0, zi=(A * u0)[None, :])[0]
    fs = Xd / np.sqrt(ust)
    feat_spec = np.stack([fs.real, fs.imag])[None].astype(np.float32)
    m, c = model.session.run(None, {"feat_erb": feat_erb[None, None], "feat_spec": feat_spec})
    Y = X * (m[0, 0] @ inv)
    coef = c[0, ..., 0] + 1j * c[0, ..., 1]  # [5, T, 96]
    pad = np.concatenate(
        [np.zeros((ORDER - 1 - LA, NDF), X.dtype), Xd, np.zeros((LA, NDF), X.dtype)]
    )
    df = np.zeros_like(Xd)
    for i in range(ORDER):
        df += coef[i] * pad[i : i + T]
    Y[:, :NDF] = df
    if atten_lim_db:
        lim = 10 ** (-abs(atten_lim_db) / 20)
        Y = Y * (1 - lim) + X * lim
    fr = (np.fft.irfft(Y, n=N, axis=1) * N * win).astype(np.float32)
    # Overlap-add. N == 2 * H, so the first half of frame t lands in block t and the
    # second half in block t + 1.
    blocks = np.zeros((T + 1, H), np.float32)
    blocks[:T] += fr[:, :H]
    blocks[1:] += fr[:, H:]
    out = blocks.reshape(-1)
    return out[H : H + n0].astype(np.float32)


# --------------------------------------------------------------- chunked processing
def denoise(
    x: np.ndarray,
    atten_lim_db: float | None = None,
    progress: ProgressFn | None = None,
    model: DeepFilterNet | None = None,
    chunk_seconds: float = CHUNK_SECONDS,
    context_seconds: float = CONTEXT_SECONDS,
    fade_seconds: float = FADE_SECONDS,
    sr: int = SAMPLE_RATE,
) -> np.ndarray:
    """Remove noise from a whole recording, in chunks. Output length equals input length.

    Each chunk is processed together with ``context_seconds`` of audio on either side (kept
    out of the result) and neighbouring chunks are joined with a short linear cross-fade whose
    weights always sum to one. Memory: the input plus one output array, whatever the length.
    """
    x = np.asarray(x, dtype=np.float32)
    n = len(x)
    chunk = max(int(chunk_seconds * sr), 1)
    ctx = int(context_seconds * sr)
    fade = max(int(fade_seconds * sr), 2)
    fade += fade % 2  # even, so it splits evenly around a boundary

    bounds = list(range(0, n, chunk)) + [n]
    if len(bounds) > 2 and n - bounds[-2] < max(2 * fade, chunk // 4):
        del bounds[-2]  # fold a tiny tail into the chunk before it
    pieces = len(bounds) - 1
    model = model or get_model()

    if pieces == 1:
        out = enhance(x, atten_lim_db, model)
        if progress:
            progress(1.0)
        return out

    # The cross-fade weights of neighbouring chunks add up to exactly one, so the pieces
    # can be summed straight into the output (no second array to divide by).
    out = np.zeros(n, np.float32)
    for i in range(pieces):
        start, end = bounds[i], bounds[i + 1]
        a = max(0, start - fade // 2) if i > 0 else 0
        b = min(n, end + fade // 2) if i < pieces - 1 else n
        lo, hi = max(0, a - ctx), min(n, b + ctx)
        y = enhance(x[lo:hi], atten_lim_db, model)[a - lo : b - lo]
        w = np.ones(b - a, np.float32)
        ramp = np.arange(1, fade + 1, dtype=np.float32) / (fade + 1)
        if i > 0:
            w[:fade] = ramp
        if i < pieces - 1:
            w[-fade:] = ramp[::-1]
        out[a:b] += y * w
        if progress:
            progress((i + 1) / pieces)
    return out
