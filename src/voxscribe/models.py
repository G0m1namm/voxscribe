"""Model downloads (``voxscribe --download-models``)."""

from __future__ import annotations

from collections.abc import Callable

from .config import DEFAULT_WHISPER, NLLB_REPO, WHISPER_SIZES

LogFn = Callable[[str], None]


def download_models(
    whisper_size: str = DEFAULT_WHISPER,
    include_translation: bool = True,
    log: LogFn = print,
) -> dict[str, str]:
    """Download the Whisper model (and the NLLB translation model) into the HF cache."""
    from faster_whisper.utils import download_model
    from huggingface_hub import snapshot_download

    if whisper_size not in WHISPER_SIZES:
        choices = ", ".join(WHISPER_SIZES)
        raise ValueError(f"Unknown model '{whisper_size}'. Choose one of: {choices}")
    paths: dict[str, str] = {}
    log(f"Downloading speech model '{whisper_size}' (one-time)...")
    paths["whisper"] = download_model(whisper_size)
    log(f"  ready: {paths['whisper']}")
    if include_translation:
        log(f"Downloading translation model {NLLB_REPO} (one-time, ~600 MB)...")
        paths["nllb"] = snapshot_download(NLLB_REPO)
        log(f"  ready: {paths['nllb']}")
    return paths
