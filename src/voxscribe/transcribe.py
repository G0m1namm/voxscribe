"""Speech-to-text with faster-whisper (model cache, checked GPU use, CPU fallback)."""

from __future__ import annotations

import logging
import os
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from dataclasses import dataclass, field

import numpy as np

from .config import WHISPER_SIZES, ZH_INITIAL_PROMPT
from .download import BytesFn, snapshot_download_with_progress

# (fraction 0..1, seconds of audio done, text of the segment just finished)
ProgressFn = Callable[[float, float, str], None]
LanguageFn = Callable[[str], None]

log = logging.getLogger(__name__)

# How long the separate GPU check may take before the CPU is used instead (loading a big model
# onto the GPU for the first time can take a minute).
GPU_CHECK_TIMEOUT = 180.0

# The spoken language is found from the speech in the first 10 minutes. Scanning the whole file
# for speech first took minutes on long videos and slow computers; when the start has no speech
# at all, the speech model finds the language itself while it transcribes.
DETECT_SECONDS = 600

# The files faster-whisper downloads for a model (see ``faster_whisper.utils.download_model``).
MODEL_FILES = [
    "config.json",
    "preprocessor_config.json",
    "model.bin",
    "tokenizer.json",
    "vocabulary.*",
]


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
_gpu_ok: bool | None = None  # result of the GPU check, done once per run


def cuda_available() -> bool:
    try:
        import ctranslate2

        return ctranslate2.get_cuda_device_count() > 0
    except Exception:
        return False


def _model_repo(size: str) -> str | None:
    """Hub repository of a Whisper size, or None if faster-whisper no longer exposes it."""
    try:
        from faster_whisper.utils import _MODELS

        return _MODELS.get(size)
    except Exception:
        return None


def resolve_model_path(size: str, on_bytes: BytesFn | None = None) -> str:
    """Local path of the model, downloading it (with byte progress) only if not cached."""
    from faster_whisper.utils import download_model

    try:
        return download_model(size, local_files_only=True)
    except Exception:
        pass
    repo = _model_repo(size)
    if repo is None:
        return download_model(size)  # no byte progress, but it still works
    return snapshot_download_with_progress(repo, on_bytes=on_bytes, allow_patterns=MODEL_FILES)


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


def _check_gpu(model_path: str) -> bool:
    """True when a separate process could run the model on the GPU within the time limit."""
    cmd = [sys.executable, "-m", "voxscribe.gpucheck", model_path]
    start = time.monotonic()
    try:
        done = subprocess.run(cmd, capture_output=True, text=True, timeout=GPU_CHECK_TIMEOUT)
    except subprocess.TimeoutExpired:
        log.warning("GPU check took more than %.0f s: using the CPU", GPU_CHECK_TIMEOUT)
        return False
    except Exception:
        log.warning("GPU check could not start: using the CPU", exc_info=True)
        return False
    took = time.monotonic() - start
    if done.returncode == 0:
        log.info("GPU check passed in %.1f s: using the NVIDIA GPU", took)
        return True
    tail = (done.stderr or done.stdout or "").strip()[-1500:]
    log.warning("GPU check failed (exit code %s): using the CPU\n%s", done.returncode, tail)
    return False


def gpu_usable(size: str) -> bool:
    """Whether to run Whisper on the NVIDIA GPU. ``VOXSCRIBE_DEVICE=cpu|cuda`` overrides it."""
    global _gpu_ok
    choice = os.environ.get("VOXSCRIBE_DEVICE", "").strip().lower()
    if choice == "cpu":
        return False
    if not cuda_available():
        return False
    if choice == "cuda":
        return True
    if _gpu_ok is None:
        _gpu_ok = _check_gpu(resolve_model_path(size))
    return _gpu_ok


def get_model(size: str, force_cpu: bool = False):
    """Load (once) and return the Whisper model: on the GPU when it really works, else CPU int8."""
    if size not in WHISPER_SIZES:
        raise ValueError(f"Unknown model '{size}'. Choose one of: {', '.join(WHISPER_SIZES)}")
    with _lock:
        device = "cuda" if not force_cpu and gpu_usable(size) else "cpu"
        if (size, device) in _models:
            return _models[(size, device)]
        if device == "cuda":
            try:
                model = _load(size, "cuda")
                _models[(size, "cuda")] = model
                return model
            except Exception:
                log.warning("Could not load the model on the GPU: using the CPU", exc_info=True)
        if (size, "cpu") not in _models:
            log.info("Loading the %s speech model on the CPU", size)
            _models[(size, "cpu")] = _load(size, "cpu")
        return _models[(size, "cpu")]


def _once(fn: Callable[[str], None] | None) -> Callable[[str], None] | None:
    """Wrap ``fn`` so that it only runs the first time it is called."""
    if fn is None:
        return None
    called = False

    def wrapper(value: str) -> None:
        nonlocal called
        if not called:
            called = True
            fn(value)

    return wrapper


def _run(model, audio, language, prompt, progress, on_language=None) -> TranscriptResult:
    seg_iter, info = model.transcribe(
        audio,
        language=language,
        task="transcribe",
        beam_size=5,
        vad_filter=True,
        word_timestamps=True,
        initial_prompt=prompt,
    )
    if on_language:
        on_language(info.language)  # the voice-activity scan is done, decoding starts now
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
            end = min(float(seg.end), duration)
            progress(end / duration, end, text)
    if progress:
        progress(1.0, duration, "")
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
    on_language: LanguageFn | None = None,
) -> TranscriptResult:
    """Transcribe 16 kHz mono float32 audio. ``language=None`` means auto-detect.

    ``on_language(code)`` is called once, as soon as the spoken language has been detected
    (never when the caller chose the language). ``progress(frac, seconds_done, text)`` is
    called after every transcribed segment.
    """
    model = get_model(model_size)
    lang = language or None
    detected_prob = 1.0
    notify = _once(on_language) if lang is None else None
    if lang is None:
        # Detect first so we can steer Chinese towards Simplified characters.
        try:
            start = time.monotonic()
            head = audio[: DETECT_SECONDS * 16_000]
            lang, detected_prob, _ = model.detect_language(head, vad_filter=True)
            took = time.monotonic() - start
            log.info("Language %s (%.2f) found in %.1f s", lang, detected_prob, took)
        except Exception:
            log.info("No language found in the first minutes; the speech model will find it")
            lang = None
        if lang is not None and notify:
            notify(lang)
    prompt = ZH_INITIAL_PROMPT if lang == "zh" else None
    try:
        result = _run(model, audio, lang, prompt, progress, notify)
    except RuntimeError:
        # A GPU that passed the check can still fail on a real file: retry on the CPU.
        if not gpu_usable(model_size):
            raise
        log.warning("Transcription failed on the GPU: retrying on the CPU", exc_info=True)
        cpu_model = get_model(model_size, force_cpu=True)
        result = _run(cpu_model, audio, lang, prompt, progress, notify)
    if language is None and lang is not None:
        result.language_probability = float(detected_prob)
    return result
