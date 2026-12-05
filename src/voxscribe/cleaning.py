"""Studio-quality voice cleaning: denoise (DeepFilterNet3), even out volume, save.

The GUI and the tests both call :func:`run_clean`; it has no Gradio dependency.
"""

from __future__ import annotations

import logging
import shutil
import tempfile
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from . import audio, denoise, polish
from .config import preview_dir
from .pipeline import JobCancelled, StageFn, make_output_dir, safe_stem

log = logging.getLogger(__name__)

# Stage keys reported to the callback.
STAGES = ("reading", "download_denoiser", "denoising", "polishing", "saving", "done")

# Noise-removal strength -> attenuation limit in dB (None = no limit).
STRENGTHS: dict[str, float | None] = {"light": 12.0, "medium": 24.0, "strong": None}
DEFAULT_STRENGTH = "medium"


@dataclass
class CleanResult:
    out_dir: Path
    wav_path: Path
    mp3_path: Path | None  # None when this FFmpeg build has no MP3 encoder
    before_path: Path | None  # preview of the original, in a temporary folder
    duration: float
    loudness_before: float | None  # LUFS, None for silence
    loudness_after: float | None


def _lufs(x: np.ndarray) -> float | None:
    value = polish.integrated_loudness(x, audio.CLEAN_SR)
    return value if np.isfinite(value) else None


def _write_preview(x: np.ndarray, stem: str, root: Path | None) -> Path | None:
    """Unprocessed copy of the original for the Before player (temporary folder)."""
    root = root or preview_dir()
    root.mkdir(parents=True, exist_ok=True)
    folder = Path(tempfile.mkdtemp(prefix="before-", dir=root))
    try:
        return audio.write_mp3(folder / f"{stem}.before.mp3", x, audio.CLEAN_SR)
    except audio.Mp3Unavailable:
        return audio.write_wav(folder / f"{stem}.before.wav", x, audio.CLEAN_SR)
    except Exception:
        log.warning("Could not write the 'before' preview", exc_info=True)
        shutil.rmtree(folder, ignore_errors=True)
        return None


def run_clean(
    input_path: str | Path,
    *,
    strength: str = DEFAULT_STRENGTH,
    even_out: bool = True,
    output_root: Path | None = None,
    preview_root: Path | None = None,
    on_stage: StageFn | None = None,
) -> CleanResult:
    """Clean the voice in a video/audio file. Raises ``AudioError`` on unreadable input.

    If ``on_stage`` raises :class:`JobCancelled` the job stops and leaves no files behind.
    """
    if strength not in STRENGTHS:
        raise ValueError(f"Unknown strength '{strength}'. Choose one of: {', '.join(STRENGTHS)}")

    def stage(frac: float, key: str, extra: dict | None = None) -> None:
        if on_stage:
            on_stage(min(max(frac, 0.0), 1.0), key, extra)

    input_path = Path(input_path)
    stem = safe_stem(input_path)

    # 1) Decode first, so an unreadable file never leaves an empty output folder behind.
    stage(0.0, "reading")
    x = np.ascontiguousarray(audio.decode(input_path, audio.CLEAN_SR), dtype=np.float32)
    duration = x.size / audio.CLEAN_SR
    before_path = _write_preview(x, stem, preview_root)
    loudness_before = _lufs(x)
    out_dir: Path | None = None
    try:
        # 2) Noise removal.
        if not denoise.is_model_cached():
            stage(0.05, "download_denoiser")
        stage(0.08, "denoising", {"pct": 0})
        # Memory: the steps below work in place, so at most two copies of the audio exist at
        # once (the input and the noise-removed output), even for hour-long recordings.
        audio.highpass_inplace(x, audio.CLEAN_SR)
        x = denoise.denoise(
            x,
            STRENGTHS[strength],
            lambda frac: stage(0.08 + 0.77 * frac, "denoising", {"pct": frac * 100}),
        )

        # 3) Volume.
        stage(0.86, "polishing")
        np.nan_to_num(x, copy=False)
        if even_out:
            polish.even_out(x, audio.CLEAN_SR, inplace=True)
        else:
            peak = float(np.max(np.abs(x))) if x.size else 0.0
            if peak > 1e-9:
                x *= np.float32(10 ** (audio.TARGET_PEAK_DBFS / 20) / peak)
        np.clip(x, -1.0, 1.0, out=x)
        loudness_after = _lufs(x)

        # 4) Save.
        stage(0.93, "saving")
        out_dir = make_output_dir(input_path, output_root)
        wav_path = audio.write_wav(out_dir / f"{stem}.clean.wav", x, audio.CLEAN_SR)
        mp3_path: Path | None = None
        try:
            mp3_path = audio.write_mp3(out_dir / f"{stem}.clean.mp3", x, audio.CLEAN_SR)
        except audio.Mp3Unavailable as exc:
            log.warning("Skipping the MP3 file: %s", exc)
    except Exception as exc:
        # Leave nothing behind: not a half-written file, not the "before" preview.
        if out_dir is not None:
            shutil.rmtree(out_dir, ignore_errors=True)
        if isinstance(exc, JobCancelled) and before_path is not None:
            shutil.rmtree(before_path.parent, ignore_errors=True)
        raise
    stage(1.0, "done")
    return CleanResult(
        out_dir=out_dir,
        wav_path=wav_path,
        mp3_path=mp3_path,
        before_path=before_path,
        duration=duration,
        loudness_before=loudness_before,
        loudness_after=loudness_after,
    )
