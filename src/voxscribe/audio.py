"""Audio decoding, noise cleaning, resampling and WAV writing.

Decoding goes through ``faster_whisper.decode_audio`` (PyAV with bundled FFmpeg
libraries), so no system ffmpeg is needed and video files work too.
"""

from __future__ import annotations

from collections.abc import Callable
from fractions import Fraction
from pathlib import Path

import numpy as np
import soundfile as sf
from scipy import signal

CLEAN_SR = 48_000  # sample rate used for cleaning and the cleaned WAV
ASR_SR = 16_000  # sample rate Whisper expects
HIGHPASS_HZ = 80.0
TARGET_PEAK_DBFS = -1.0
CHUNK_SECONDS = 60
OVERLAP_SECONDS = 1.0

ProgressFn = Callable[[float, str], None]


class AudioError(Exception):
    """Raised when an input file cannot be decoded into usable audio."""


class Mp3Unavailable(Exception):
    """Raised when the bundled FFmpeg has no MP3 encoder."""


def decode(path: str | Path, sampling_rate: int) -> np.ndarray:
    """Decode any audio/video file to a mono float32 array at ``sampling_rate``."""
    from faster_whisper import decode_audio

    path = Path(path)
    if not path.exists():
        raise AudioError(f"File not found: {path}")
    try:
        audio = decode_audio(str(path), sampling_rate=sampling_rate)
    except Exception as exc:  # PyAV raises many different error types
        raise AudioError(f"Could not read audio from {path.name}: {exc}") from exc
    audio = np.asarray(audio, dtype=np.float32)
    if audio.size == 0:
        raise AudioError(f"{path.name} does not contain any audio.")
    return audio


def highpass(x: np.ndarray, sr: int, cutoff: float = HIGHPASS_HZ) -> np.ndarray:
    """Zero-phase 4th-order Butterworth high-pass filter (removes rumble/hum)."""
    sos = signal.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    if x.size < 64:  # sosfiltfilt needs a minimum length
        return x
    return signal.sosfiltfilt(sos, x)


def _denoise(x: np.ndarray, sr: int, strength: float) -> np.ndarray:
    import noisereduce as nr

    y = highpass(x.astype(np.float64), sr)
    if strength > 0:
        y = nr.reduce_noise(y=y, sr=sr, stationary=False, prop_decrease=float(strength))
    return np.nan_to_num(y)


def highpass_inplace(x: np.ndarray, sr: int, cutoff: float = HIGHPASS_HZ) -> np.ndarray:
    """Causal version of :func:`highpass` that filters a float32 array in place, block by
    block, so long recordings need no extra full-length copies."""
    sos = signal.butter(4, cutoff, btype="highpass", fs=sr, output="sos")
    zi = np.zeros((sos.shape[0], 2))
    step = 1 << 20
    for a in range(0, x.size, step):
        b = min(x.size, a + step)
        y, zi = signal.sosfilt(sos, x[a:b], zi=zi)
        x[a:b] = y
    return x


def peak_normalize(x: np.ndarray, target_dbfs: float = TARGET_PEAK_DBFS) -> np.ndarray:
    peak = float(np.max(np.abs(x))) if x.size else 0.0
    if peak < 1e-9:
        return x
    return x * (10 ** (target_dbfs / 20.0) / peak)


def clean_signal(
    x: np.ndarray,
    sr: int = CLEAN_SR,
    strength: float = 0.8,
    progress: ProgressFn | None = None,
    chunk_seconds: float = CHUNK_SECONDS,
    overlap_seconds: float = OVERLAP_SECONDS,
) -> np.ndarray:
    """High-pass, denoise (in overlapping chunks, cross-faded) and peak-normalize.

    Chunking keeps the working memory of the denoiser bounded on long recordings.
    Returns float32 with the same length as the input.
    """
    strength = float(np.clip(strength, 0.0, 1.0))
    n = x.size
    chunk = max(int(chunk_seconds * sr), 1)
    ov = min(int(overlap_seconds * sr), chunk)
    starts = [s for s in range(0, n, chunk) if s == 0 or n - s > ov]
    out = np.zeros(n, dtype=np.float32)
    for i, start in enumerate(starts):
        end = min(n, start + chunk + ov)
        seg = _denoise(x[start:end], sr, strength).astype(np.float32)
        w = np.ones(seg.size, dtype=np.float32)
        if start > 0 and ov > 0:
            k = min(ov, seg.size)
            w[:k] = np.linspace(0.0, 1.0, k, dtype=np.float32)
        if end < n and ov > 0:
            k = min(ov, seg.size)
            w[-k:] *= np.linspace(1.0, 0.0, k, dtype=np.float32)
        out[start:end] += seg * w
        if progress:
            progress((i + 1) / len(starts), "Cleaning audio")
    return peak_normalize(out).astype(np.float32)


def resample_to_16k(x: np.ndarray, sr: int = CLEAN_SR) -> np.ndarray:
    """Polyphase resample to 16 kHz (48 kHz -> exact 1:3)."""
    if sr == ASR_SR:
        return x.astype(np.float32)
    g = np.gcd(sr, ASR_SR)
    return signal.resample_poly(x, ASR_SR // g, sr // g).astype(np.float32)


def write_wav(path: str | Path, x: np.ndarray, sr: int = CLEAN_SR) -> Path:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    sf.write(str(path), np.clip(x, -1.0, 1.0), sr, subtype="PCM_16")
    return path


def write_mp3(path: str | Path, x: np.ndarray, sr: int = CLEAN_SR, bitrate: int = 192_000) -> Path:
    """Write mono ``x`` as an MP3 with PyAV (``libmp3lame``). Raises ``Mp3Unavailable``."""
    import av

    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        container = av.open(str(path), "w", format="mp3")
        stream = container.add_stream("libmp3lame", rate=sr)
    except Exception as exc:  # codec or muxer missing from this FFmpeg build
        path.unlink(missing_ok=True)
        raise Mp3Unavailable(f"MP3 encoding is not available: {exc}") from exc
    try:
        stream.bit_rate = bitrate
        stream.layout = "mono"
        data = np.clip(np.asarray(x, dtype=np.float32), -1.0, 1.0)
        step = sr * 10
        for a in range(0, data.size, step):
            frame = av.AudioFrame.from_ndarray(
                data[None, a : a + step], format="flt", layout="mono"
            )
            frame.sample_rate = sr
            frame.pts = a
            frame.time_base = Fraction(1, sr)
            container.mux(stream.encode(frame))
        container.mux(stream.encode(None))
    finally:
        container.close()
    return path


def prepare_audio(
    path: str | Path,
    clean: bool = True,
    strength: float = 0.8,
    wav_out: str | Path | None = None,
    progress: ProgressFn | None = None,
) -> tuple[np.ndarray, float]:
    """Return ``(audio_16k, duration_seconds)`` ready for Whisper.

    With ``clean=True`` the audio is decoded at 48 kHz, cleaned, optionally written
    to ``wav_out`` (48 kHz 16-bit) and then resampled to 16 kHz. Otherwise it is
    decoded straight at 16 kHz.
    """
    if not clean:
        audio = decode(path, ASR_SR)
        return audio, audio.size / ASR_SR
    x48 = decode(path, CLEAN_SR)
    duration = x48.size / CLEAN_SR
    cleaned = clean_signal(x48, CLEAN_SR, strength, progress)
    del x48
    if wav_out is not None:
        write_wav(wav_out, cleaned, CLEAN_SR)
    return resample_to_16k(cleaned, CLEAN_SR), duration
