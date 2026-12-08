"""Subtitle / transcript output formats (YouTube-ready SRT and VTT, plain text, JSON)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from pathlib import Path

from .transcribe import Segment

# Language codes as YouTube expects them in subtitle file names.
YOUTUBE_CODES = {"zh": "zh-Hans"}


# File names end in ``_`` and the language in capitals: ``name_ES.srt``, ``name_EN.srt``.
# Chinese gets a region tag so the two scripts are easy to tell apart: ``name_TW.srt`` is
# Traditional Chinese, ``name_CN.srt`` is Simplified Chinese.
FILE_SUFFIXES = {"zh-Hant": "_TW", "zh": "_CN"}


def youtube_code(lang: str) -> str:
    """``zh`` -> ``zh-Hans``; every other code (``zh-Hant`` included) is used as is."""
    return YOUTUBE_CODES.get(lang, lang)


def file_suffix(lang: str) -> str:
    """What follows the name in a file name: ``_TW``, ``_CN``, or ``_ES`` for other languages."""
    return FILE_SUFFIXES.get(lang) or f"_{youtube_code(lang).upper()}"


def format_timestamp(seconds: float, decimal_marker: str = ",") -> str:
    """``hh:mm:ss<marker>mmm`` with correct millisecond rounding and carry."""
    total_ms = max(0, round(float(seconds) * 1000))
    hours, rem = divmod(total_ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, ms = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}{decimal_marker}{ms:03d}"


def format_clock(seconds: float) -> str:
    """``hh:mm:ss`` (truncated) used by the timestamped text transcript."""
    total = max(0, int(float(seconds)))
    hours, rem = divmod(total, 3600)
    minutes, secs = divmod(rem, 60)
    return f"{hours:02d}:{minutes:02d}:{secs:02d}"


def _clean_cue_text(text: str) -> str:
    """No blank lines inside a cue (they would end the cue in SRT/VTT)."""
    return "\n".join(line.strip() for line in text.splitlines() if line.strip())


def to_srt(cues: Sequence[Segment]) -> str:
    """Strict SRT: numbered from 1, ``HH:MM:SS,mmm --> HH:MM:SS,mmm``, LF only, final newline."""
    blocks = []
    for i, cue in enumerate(cues, start=1):
        blocks.append(
            f"{i}\n{format_timestamp(cue.start, ',')} --> {format_timestamp(cue.end, ',')}\n"
            f"{_clean_cue_text(cue.text)}\n"
        )
    return "\n".join(blocks)


def to_vtt(cues: Sequence[Segment]) -> str:
    blocks = ["WEBVTT\n"]
    for cue in cues:
        blocks.append(
            f"{format_timestamp(cue.start, '.')} --> {format_timestamp(cue.end, '.')}\n"
            f"{_clean_cue_text(cue.text)}\n"
        )
    return "\n".join(blocks)


def to_txt(segments: Sequence[Segment]) -> str:
    """Plain transcript, one segment per line, NO timestamps (for YouTube "Auto-sync")."""
    return "".join(" ".join(seg.text.split()) + "\n" for seg in segments if seg.text.strip())


def to_timestamped_txt(segments: Sequence[Segment]) -> str:
    """Reading version: ``[hh:mm:ss] text`` per line."""
    return "".join(
        f"[{format_clock(seg.start)}] {' '.join(seg.text.split())}\n"
        for seg in segments
        if seg.text.strip()
    )


def to_json(
    segments: Sequence[Segment],
    language: str | None = None,
    source_language: str | None = None,
    duration: float | None = None,
    cues: Sequence[Segment] | None = None,
) -> str:
    def rows(items: Sequence[Segment]) -> list[dict]:
        return [
            {"id": i, "start": round(s.start, 3), "end": round(s.end, 3), "text": s.text}
            for i, s in enumerate(items)
        ]

    data: dict = {
        "language": language,
        "source_language": source_language,
        "duration": duration,
        "segments": rows(segments),
    }
    if cues is not None:
        data["cues"] = rows(cues)
    return json.dumps(data, ensure_ascii=False, indent=2) + "\n"


def write_text(path: Path, text: str) -> None:
    """Write UTF-8 without BOM and with ``\\n`` line endings on every OS."""
    path.write_bytes(text.encode("utf-8"))
