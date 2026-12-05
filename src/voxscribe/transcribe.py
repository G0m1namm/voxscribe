"""Speech-to-text with faster-whisper (model cache, CUDA -> CPU fallback)."""

from __future__ import annotations

import threading
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .config import WHISPER_SIZES, ZH_INITIAL_PROMPT

ProgressFn = Callable[[float, str], None]


@dataclass
class Word:
    start: float
    end: float
    text: str


@dataclass
class Segment:
    start: float
    end: float
    text: str
    words: list[Word] = field(default_factory=list)


@dataclass
class TranscriptResult:
    segments: list[Segment]
    language: str
    language_probability: float
    duration: float


_models: dict[tuple[str, str], object] = {}
_lock = threading.Lock()


def cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def resolve_model_path(size: str) -> str:
    """Local path of the model, downloading it only if it is not cached yet."""
    from faster_whisper.utils import download_model

    try:
        return download_model(size, local_files_only=True)
    except Exception:
        return download_model(size)


def is_model_cached(size: str) -> bool:
    from faster_whisper.utils import download_model

    try:
        download_model(size, local_files_only=True)
        return True
    except Exception:
        return False


def _load(size: str, device: str):
    from faster_whisper import WhisperModel

    compute_type = "float16" if device == "cuda" else "int8"
    return WhisperModel(resolve_model_path(size), device=device, compute_type=compute_type)


def get_model(size: str, force_cpu: bool = False):
    """Load (once) and return the Whisper model; try CUDA first, fall back to CPU int8."""
    if size not in WHISPER_SIZES:
        raise ValueError(f"Unknown model '{size}'. Choose one of: {', '.join(WHISPER_SIZES)}")
    with _lock:
        if not force_cpu and cuda_available() and (size, "cuda") in _models:
            return _models[(size, "cuda")]
        if (size, "cpu") in _models and (force_cpu or not cuda_available()):
            return _models[(size, "cpu")]
        if not force_cpu and cuda_available():
            try:
                model = _load(size, "cuda")
                _models[(size, "cuda")] = model
                return model
            except Exception:
                pass  # missing CUDA libraries etc. -> CPU
        model = _load(size, "cpu")
        _models[(size, "cpu")] = model
        return model


def _run(model, audio, language, prompt, progress) -> TranscriptResult:
    seg_iter, info = model.transcribe(
        audio,
        language=language,
        task="transcribe",
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
        initial_prompt=prompt,
    )
    duration = float(getattr(info, "duration", 0.0)) or audio.size / 16_000
    segments: list[Segment] = []
    for seg in seg_iter:
        text = seg.text.strip()
        if text:
            words = [
                Word(float(w.start), float(w.end), w.word)
                for w in (getattr(seg, "words", None) or [])
            ]
            segments.append(Segment(float(seg.start), float(seg.end), text, words))
        if progress and duration > 0:
            progress(min(float(seg.end) / duration, 1.0), "Transcribing")
    if progress:
        progress(1.0, "Transcribing")
    return TranscriptResult(
        segments=segments,
        language=info.language,
        language_probability=float(getattr(info, "language_probability", 1.0)),
        duration=duration,
    )


def transcribe(
    audio: np.ndarray,
    model_size: str = "small",
    language: str | None = None,
    progress: ProgressFn | None = None,
) -> TranscriptResult:
    """Transcribe 16 kHz mono float32 audio. ``language=None`` means auto-detect."""
    model = get_model(model_size)
    lang = language or None
    detected_prob = 1.0
    if lang is None:
        # Detect first so we can steer Chinese towards Simplified characters.
        try:
            lang, detected_prob, _ = model.detect_language(audio, vad_filter=True)
        except Exception:
            lang = None
    prompt = ZH_INITIAL_PROMPT if lang == "zh" else None
    try:
        result = _run(model, audio, lang, prompt, progress)
    except RuntimeError:
        # CUDA libraries are sometimes only found at inference time: retry on CPU.
        if not cuda_available():
            raise
        result = _run(get_model(model_size, force_cpu=True), audio, lang, prompt, progress)
    if language is None and lang is not None:
        result.language_probability = float(detected_prob)
    return result
