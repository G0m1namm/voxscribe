import json

import pytest

from voxscribe.formats import (
    file_suffix,
    format_clock,
    format_timestamp,
    to_json,
    to_srt,
    to_timestamped_txt,
    to_txt,
    to_vtt,
    youtube_code,
)
from voxscribe.transcribe import Segment

SEGS = [
    Segment(0.0, 2.5, "Hello there."),
    Segment(62.345, 3725.0, "Second line, with ünïcode and 中文."),
]


@pytest.mark.parametrize(
    ("seconds", "srt", "vtt"),
    [
        (0, "00:00:00,000", "00:00:00.000"),
        (1.5, "00:00:01,500", "00:00:01.500"),
        (62.345, "00:01:02,345", "00:01:02.345"),
        (3725.0, "01:02:05,000", "01:02:05.000"),
        (59.9996, "00:01:00,000", "00:01:00.000"),  # rounding carries into the next minute
        (-3, "00:00:00,000", "00:00:00.000"),  # never negative
        (360000.0, "100:00:00,000", "100:00:00.000"),
    ],
)
def test_timestamp_formatting(seconds, srt, vtt):
    assert format_timestamp(seconds, ",") == srt
    assert format_timestamp(seconds, ".") == vtt


def test_format_clock_truncates():
    assert format_clock(0) == "00:00:00"
    assert format_clock(62.9) == "00:01:02"
    assert format_clock(3725) == "01:02:05"


def test_srt():
    assert to_srt(SEGS) == (
        "1\n00:00:00,000 --> 00:00:02,500\nHello there.\n\n"
        "2\n00:01:02,345 --> 01:02:05,000\nSecond line, with ünïcode and 中文.\n"
    )


def test_vtt():
    out = to_vtt(SEGS)
    assert out.startswith("WEBVTT\n\n")
    assert "00:00:00.000 --> 00:00:02.500\nHello there." in out
    assert "00:01:02.345 --> 01:02:05.000" in out
    assert "," not in out.split("\n")[2]  # VTT uses a dot, never a comma, in cue timings


def test_txt_is_plain_without_timestamps():
    assert to_txt(SEGS) == "Hello there.\nSecond line, with ünïcode and 中文.\n"


def test_timestamped_txt():
    assert to_timestamped_txt(SEGS) == (
        "[00:00:00] Hello there.\n[00:01:02] Second line, with ünïcode and 中文.\n"
    )


def test_json_roundtrip():
    data = json.loads(to_json(SEGS, language="en", source_language="es", duration=3725.0))
    assert data["language"] == "en"
    assert data["source_language"] == "es"
    assert data["duration"] == 3725.0
    assert [s["id"] for s in data["segments"]] == [0, 1]
    assert data["segments"][1] == {
        "id": 1,
        "start": 62.345,
        "end": 3725.0,
        "text": "Second line, with ünïcode and 中文.",
    }


def test_json_keeps_non_ascii_readable():
    assert "中文" in to_json(SEGS)


def test_empty_outputs():
    assert to_srt([]) == ""
    assert to_txt([]) == ""
    assert to_vtt([]).startswith("WEBVTT")
    assert json.loads(to_json([]))["segments"] == []


def test_youtube_codes():
    assert youtube_code("zh") == "zh-Hans"
    assert youtube_code("zh-Hant") == "zh-Hant"
    assert youtube_code("es") == "es"
    assert youtube_code("en") == "en"
    assert youtube_code("fr") == "fr"


def test_file_suffixes():
    assert file_suffix("zh-Hant") == "_TW"  # Traditional Chinese
    assert file_suffix("zh") == "_CN"  # Simplified Chinese
    assert file_suffix("es") == "_ES"
    assert file_suffix("en") == "_EN"
    assert file_suffix("pt") == "_PT"
