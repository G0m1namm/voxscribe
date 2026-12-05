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
    """Download the Whisper model, the NLLB translation model and the noise-removal model."""
    from faster_whisper.utils import download_model
    from huggingface_hub import snapshot_download

    from .denoise import DOWNLOAD_SIZE, fetch_model_files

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
    log(f"Downloading noise-removal model (one-time, ~{DOWNLOAD_SIZE})...")
    onnx_path, _aux_path = fetch_model_files()
    paths["denoiser"] = str(onnx_path.parent)
    log(f"  ready: {paths['denoiser']}")
    return paths
