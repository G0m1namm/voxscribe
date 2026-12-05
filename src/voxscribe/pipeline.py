"""End-to-end pipeline: clean -> transcribe -> translate -> write files.

The GUI and the tests both call :func:`run_pipeline`; it has no Gradio dependency.
"""

from __future__ import annotations

import re
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import audio, formats, transcribe, translate
from .config import DEFAULT_WHISPER, NLLB_CODES, outputs_dir
from .cues import build_cues, build_cues_proportional

# (overall fraction 0..1, stage key, extra) -- extra is a language code, a percent, or None.
StageFn = Callable[[float, str, str | None], None]

# Stage keys reported to the callback.
STAGES = (
    "reading",
    "cleaning",
    "download_model",
    "load_model",
    "transcribing",
    "download_translator",
    "load_translator",
    "translating",
    "saving",
    "done",
)


class NoSpeechError(Exception):
    """The file was readable but no speech was found."""


@dataclass
class PipelineResult:
    out_dir: Path
    source_language: str
    language_probability: float
    duration: float
    transcripts: dict[str, list[transcribe.Segment]]  # segment level, source language first
    cues: dict[str, list[transcribe.Segment]]  # subtitle cues per language
    files: dict[str, dict[str, Path]]  # lang -> {"srt": path, ...}
    cleaned_wav: Path | None
    zip_path: Path
    skipped: list[tuple[str, str]] = field(default_factory=list)  # (lang, reason)

    def all_files(self) -> list[Path]:
        paths: list[Path] = []
        if self.cleaned_wav:
            paths.append(self.cleaned_wav)
        for per_lang in self.files.values():
            paths.extend(per_lang.values())
        paths.append(self.zip_path)
        return paths


def safe_stem(path: str | Path) -> str:
    stem = Path(path).stem
    stem = re.sub(r'[\\/:*?"<>|\x00-\x1f]', "_", stem).strip(" .")
    return stem[:80] or "audio"


def make_output_dir(input_path: str | Path, root: Path | None = None) -> Path:
    root = root or outputs_dir()
    base = f"{safe_stem(input_path)}-{datetime.now():%Y%m%d-%H%M%S}"
    out = root / base
    n = 2
    while out.exists():
        out = root / f"{base}-{n}"
        n += 1
    out.mkdir(parents=True)
    return out


def write_transcript_files(
    out_dir: Path,
    stem: str,
    lang: str,
    segments: Sequence[transcribe.Segment],
    cues: Sequence[transcribe.Segment],
    source_language: str,
    duration: float,
) -> dict[str, Path]:
    """Write ``<stem>.<yt-code>.{srt,vtt,txt,timestamps.txt,json}``.

    ``srt``/``vtt`` use the subtitle cues; ``txt`` is plain text with no timestamps
    (YouTube "Auto-sync"); ``timestamps`` is the ``[hh:mm:ss] text`` reading version.
    """
    contents = {
        "srt": ("srt", formats.to_srt(cues)),
        "vtt": ("vtt", formats.to_vtt(cues)),
        "txt": ("txt", formats.to_txt(segments)),
        "timestamps": ("timestamps.txt", formats.to_timestamped_txt(segments)),
        "json": ("json", formats.to_json(segments, lang, source_language, duration, cues)),
    }
    code = formats.youtube_code(lang)
    paths: dict[str, Path] = {}
    for key, (ext, text) in contents.items():
        p = out_dir / f"{stem}.{code}.{ext}"
        formats.write_text(p, text)
        paths[key] = p
    return paths


def make_zip(out_dir: Path, stem: str) -> Path:
    zip_path = out_dir / f"{stem}-all.zip"
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as zf:
        for p in sorted(out_dir.iterdir()):
            if p.is_file() and p != zip_path:
                zf.write(p, arcname=p.name)
    return zip_path


def run_pipeline(
    input_path: str | Path,
    *,
    clean: bool = True,
    strength: float = 0.8,
    model: str = DEFAULT_WHISPER,
    language: str | None = None,
    targets: Sequence[str] = (),
    output_root: Path | None = None,
    on_stage: StageFn | None = None,
) -> PipelineResult:
    """Run the whole job. Raises ``AudioError`` / ``NoSpeechError`` on bad input."""

    def stage(frac: float, key: str, extra: str | None = None) -> None:
        if on_stage:
            on_stage(min(max(frac, 0.0), 1.0), key, extra)

    input_path = Path(input_path)
    stem = safe_stem(input_path)

    # 1) Decode first, so an unreadable file never leaves an empty output folder behind.
    stage(0.0, "reading")
    if clean:
        x48 = audio.decode(input_path, audio.CLEAN_SR)
        duration = x48.size / audio.CLEAN_SR
        out_dir = make_output_dir(input_path, output_root)
        cleaned = audio.clean_signal(
            x48,
            audio.CLEAN_SR,
            strength,
            lambda frac, _msg: stage(0.05 + 0.15 * frac, "cleaning"),
        )
        del x48
        cleaned_wav: Path | None = audio.write_wav(
            out_dir / f"{stem}.cleaned.wav", cleaned, audio.CLEAN_SR
        )
        audio_16k = audio.resample_to_16k(cleaned, audio.CLEAN_SR)
        del cleaned
    else:
        audio_16k = audio.decode(input_path, audio.ASR_SR)
        duration = audio_16k.size / audio.ASR_SR
        out_dir = make_output_dir(input_path, output_root)
        cleaned_wav = None

    # 2) Transcribe.
    try:
        if not transcribe.is_model_cached(model):
            stage(0.20, "download_model")
        stage(0.22, "load_model")
        transcribe.get_model(model)
        stage(0.25, "transcribing", "0")
        result = transcribe.transcribe(
            audio_16k,
            model,
            language,
            lambda frac, _msg: stage(0.25 + 0.45 * frac, "transcribing", str(int(frac * 100))),
        )
    except Exception:
        _remove_if_empty(out_dir, cleaned_wav)
        raise
    if not result.segments:
        _remove_if_empty(out_dir, cleaned_wav)
        raise NoSpeechError("No speech was found in this file.")

    src = result.language
    transcripts: dict[str, list[transcribe.Segment]] = {src: result.segments}
    cues: dict[str, list[transcribe.Segment]] = {src: build_cues(result.segments, src)}
    skipped: list[tuple[str, str]] = []

    # 3) Translate (never into the source language itself).
    wanted = [t for t in dict.fromkeys(targets) if t != src]
    if wanted and src not in NLLB_CODES:
        skipped.extend((t, f"translation from '{src}' is not supported") for t in wanted)
        wanted = []
    if wanted:
        if not translate.is_nllb_cached():
            stage(0.70, "download_translator")
        stage(0.71, "load_translator")
        translator = translate.get_translator()
        for i, tgt in enumerate(wanted):
            base = 0.72 + 0.23 * i / len(wanted)
            span = 0.23 / len(wanted)
            stage(base, "translating", tgt)
            transcripts[tgt] = translator.translate_segments(
                result.segments,
                src,
                tgt,
                lambda frac, _msg, base=base, span=span, tgt=tgt: stage(
                    base + span * frac, "translating", tgt
                ),
            )
            # Translate whole segments, then split the translation across each segment's time.
            cues[tgt] = build_cues_proportional(transcripts[tgt], tgt)

    # 4) Save everything.
    stage(0.95, "saving")
    files = {
        lang: write_transcript_files(out_dir, stem, lang, segs, cues[lang], src, duration)
        for lang, segs in transcripts.items()
    }
    zip_path = make_zip(out_dir, stem)
    stage(1.0, "done")
    return PipelineResult(
        out_dir=out_dir,
        source_language=src,
        language_probability=result.language_probability,
        duration=duration,
        transcripts=transcripts,
        cues=cues,
        files=files,
        cleaned_wav=cleaned_wav,
        zip_path=zip_path,
        skipped=skipped,
    )


def _remove_if_empty(out_dir: Path, cleaned_wav: Path | None) -> None:
    """Drop a half-made output folder when a run fails before producing results."""
    try:
        if cleaned_wav and cleaned_wav.exists():
            cleaned_wav.unlink()
        out_dir.rmdir()
    except OSError:
        pass
