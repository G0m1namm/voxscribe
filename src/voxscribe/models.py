"""Model downloads (``voxscribe --download-models``)."""

from __future__ import annotations

from collections.abc import Callable

from .config import DEFAULT_WHISPER, NLLB_REPO, WHISPER_SIZES
from .download import BytesFn, format_bytes

LogFn = Callable[[str], None]


def _log_every_ten_percent(log: LogFn) -> BytesFn:
    """Progress callback for the installers: a line per 10 %, like ``  42% (680 MB of 1.6 GB)``."""
    last = [-1]

    def on_bytes(done: int, total: int) -> None:
        if total <= 0:
            return
        step = int(done / total * 10)
        if step > last[0]:
            last[0] = step
            log(f"  {step * 10}% ({format_bytes(done)} of {format_bytes(total)})")

    return on_bytes


def download_models(
    whisper_size: str = DEFAULT_WHISPER,
    include_translation: bool = True,
    log: LogFn = print,
) -> dict[str, str]:
    """Download the Whisper model, the NLLB translation model and the noise-removal model."""
    from .denoise import DOWNLOAD_SIZE, fetch_model_files
    from .transcribe import resolve_model_path
    from .translate import resolve_nllb_path

    if whisper_size not in WHISPER_SIZES:
        choices = ", ".join(WHISPER_SIZES)
        raise ValueError(f"Unknown model '{whisper_size}'. Choose one of: {choices}")
    paths: dict[str, str] = {}
    log(f"Downloading speech model '{whisper_size}' (one-time)...")
    paths["whisper"] = resolve_model_path(whisper_size, _log_every_ten_percent(log))
    log(f"  ready: {paths['whisper']}")
    if include_translation:
        log(f"Downloading translation model {NLLB_REPO} (one-time, ~600 MB)...")
        paths["nllb"] = str(resolve_nllb_path(_log_every_ten_percent(log)))
        log(f"  ready: {paths['nllb']}")
    log(f"Downloading noise-removal model (one-time, ~{DOWNLOAD_SIZE})...")
    onnx_path, _aux_path = fetch_model_files()
    paths["denoiser"] = str(onnx_path.parent)
    log(f"  ready: {paths['denoiser']}")
    return paths
