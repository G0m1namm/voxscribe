"""End-to-end pipeline: clean -> transcribe -> translate -> write files.

The GUI and the tests both call :func:`run_pipeline`; it has no Gradio dependency.
"""

from __future__ import annotations

import re
import shutil
import zipfile
from collections.abc import Callable, Sequence
from dataclasses import dataclass, field
from datetime import datetime
from pathlib import Path

from . import audio, formats, transcribe, translate
from .config import DEFAULT_WHISPER, NLLB_CODES, outputs_dir
from .cues import (
    build_cues,
    build_cues_proportional,
    is_chinese,
    without_chinese_punctuation,
)

# on_stage(overall fraction 0..1, stage key, extra). ``extra`` is None or a dict with any of:
#   pct         0..100, progress within this step (left out when unknown)
#   done, total bytes, for the download_* stages (total is 0 until known)
#   pos, dur    seconds of audio transcribed / in the whole file ("transcribing")
#   line        the latest transcribed sentence ("transcribing")
#   lang        language code: the target when translating, the spoken one once known
#   index,count which translation this is, out of how many ("translating")
# Whatever on_stage raises (see JobCancelled) stops the job.
StageFn = Callable[[float, str, dict | None], None]

# Stage keys reported to the callback.
STAGES = (
    "reading",
    "cleaning",
    "download_model",
    "load_model",
    "detect_language",
    "transcribing",
    "download_translator",
    "load_translator",
    "translating",
    "saving",
    "done",
)


class JobCancelled(Exception):
    """The user pressed Stop. Raised from ``on_stage`` and left to end the job."""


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
    """Write ``<stem><suffix>.{srt,vtt,txt,timestamps.txt,json}`` (see ``formats.file_suffix``).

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
    suffix = formats.file_suffix(lang)
    paths: dict[str, Path] = {}
    for key, (ext, text) in contents.items():
        p = out_dir / f"{stem}{suffix}.{ext}"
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


MIN_KNOWN_TOTAL = 1_000_000  # bytes; every model is far bigger than this


def _byte_extra(done: int, total: int) -> dict:
    """Stage payload of a download: bytes so far, plus the percent once the size is known.

    The small config files finish before the big model file has reported its size; until then
    the total is treated as unknown, so the card never flashes "100 % · 2 KB of 2 KB".
    """
    if total < MIN_KNOWN_TOTAL:
        done, total = 0, 0
    extra: dict = {"done": done, "total": total}
    if total > 0:
        extra["pct"] = min(done / total, 1.0) * 100
    return extra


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
    """Run the whole job. Raises ``AudioError`` / ``NoSpeechError`` on bad input.

    If ``on_stage`` raises :class:`JobCancelled` the job stops and leaves no files behind.
    """

    def stage(frac: float, key: str, extra: dict | None = None) -> None:
        if on_stage:
            on_stage(min(max(frac, 0.0), 1.0), key, extra)

    input_path = Path(input_path)
    stem = safe_stem(input_path)

    # 1) Decode first, so an unreadable file never leaves an empty output folder behind.
    stage(0.0, "reading")
    rate = audio.CLEAN_SR if clean else audio.ASR_SR
    samples = audio.decode(input_path, rate)
    duration = samples.size / rate
    out_dir = make_output_dir(input_path, output_root)
    cleaned_wav = out_dir / f"{stem}.cleaned.wav" if clean else None
    try:
        # 2) Clean the audio, then make the 16 kHz copy the speech model wants.
        try:
            if cleaned_wav is not None:
                stage(0.05, "cleaning", {"pct": 0})
                cleaned = audio.clean_signal(
                    samples,
                    rate,
                    strength,
                    lambda frac, _msg: stage(0.05 + 0.15 * frac, "cleaning", {"pct": frac * 100}),
                )
                del samples
                audio.write_wav(cleaned_wav, cleaned, rate)
                audio_16k = audio.resample_to_16k(cleaned, rate)
                del cleaned
            else:
                audio_16k = samples
        except Exception:
            _remove_if_empty(out_dir, cleaned_wav)
            raise

        # 3) Transcribe.
        spoken = {"lang": language, "line": ""}

        def transcribing(frac: float, pos: float, text: str = "") -> None:
            spoken["line"] = text.strip() or spoken["line"]
            extra = {"pct": frac * 100, "pos": pos, "dur": duration, "line": spoken["line"]}
            if spoken["lang"]:
                extra["lang"] = spoken["lang"]
            stage(0.25 + 0.45 * frac, "transcribing", extra)

        def language_found(code: str) -> None:
            spoken["lang"] = code
            transcribing(0.0, 0.0)

        def model_bytes(done: int, total: int) -> None:
            frac = done / total if total > 0 else 0.0
            stage(0.20 + 0.02 * frac, "download_model", _byte_extra(done, total))

        try:
            if not transcribe.is_model_cached(model):
                stage(0.20, "download_model", _byte_extra(0, 0))
                transcribe.resolve_model_path(model, model_bytes)
            stage(0.22, "load_model")
            transcribe.get_model(model)
            if language is None:
                stage(0.23, "detect_language")
            else:
                transcribing(0.0, 0.0)
            result = transcribe.transcribe(audio_16k, model, language, transcribing, language_found)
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

        # 4) Translate (never into the source language itself).
        wanted = [t for t in dict.fromkeys(targets) if t != src]
        if wanted and src not in NLLB_CODES:
            skipped.extend((t, f"translation from '{src}' is not supported") for t in wanted)
            wanted = []
        if wanted:
            if not translate.is_nllb_cached():

                def translator_bytes(done: int, total: int) -> None:
                    frac = done / total if total > 0 else 0.0
                    stage(0.70 + 0.01 * frac, "download_translator", _byte_extra(done, total))

                stage(0.70, "download_translator", _byte_extra(0, 0))
                translate.resolve_nllb_path(translator_bytes)
            stage(0.71, "load_translator")
            translator = translate.get_translator()
            for i, tgt in enumerate(wanted):
                base = 0.72 + 0.23 * i / len(wanted)
                span = 0.23 / len(wanted)

                def translating(frac: float, base=base, span=span, i=i, tgt=tgt) -> None:
                    extra = {
                        "pct": (i + frac) / len(wanted) * 100,
                        "lang": tgt,
                        "index": i + 1,
                        "count": len(wanted),
                    }
                    stage(base + span * frac, "translating", extra)

                translating(0.0)
                transcripts[tgt] = translator.translate_segments(
                    result.segments, src, tgt, lambda frac, _msg, fn=translating: fn(frac)
                )
                # Translate whole segments, then split the translation across each segment's time.
                cues[tgt] = build_cues_proportional(transcripts[tgt], tgt)

        # Chinese subtitles and transcripts leave out commas and full stops. Done last: the
        # cue splitting above uses the punctuation to find natural breaks.
        for lang in transcripts:
            if is_chinese(lang):
                transcripts[lang] = without_chinese_punctuation(transcripts[lang])
                cues[lang] = without_chinese_punctuation(cues[lang])

        # 5) Save everything.
        stage(0.95, "saving")
        files = {
            lang: write_transcript_files(out_dir, stem, lang, segs, cues[lang], src, duration)
            for lang, segs in transcripts.items()
        }
        zip_path = make_zip(out_dir, stem)
        stage(1.0, "done")
    except JobCancelled:
        shutil.rmtree(out_dir, ignore_errors=True)  # only holds what this run made
        raise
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
