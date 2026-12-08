import re

import pytest

from voxscribe import cues as cuemod
from voxscribe.cues import (
    CJK_LINE,
    HARD_MAX_DUR,
    LATIN_LINE,
    MIN_DUR,
    build_cues,
    build_cues_proportional,
    drop_chinese_punctuation,
    normalize_cjk_punctuation,
    split_segment,
    wrap_lines,
)
from voxscribe.formats import to_srt, to_vtt
from voxscribe.transcribe import Segment, Word

LONG_EN = (
    "So today we are going to talk about how to turn a long recording into a clean and "
    "readable transcript. First we remove the background noise, then we write down every "
    "sentence with its time, and finally we translate it into other languages for everybody."
)
LONG_ZH = (
    "今天我们要讲一讲，如何把一段很长的录音变成清晰易读的文字稿。首先去掉背景噪音，"
    "然后写下每一句话和它的时间，最后把它翻译成其他语言，让所有人都能看懂。"
)


def words_for(text, start, end):
    toks = text.split()
    step = (end - start) / len(toks)
    return [Word(start + i * step, start + (i + 1) * step, " " + t) for i, t in enumerate(toks)]


def assert_valid_cues(cues, lang):
    limit = CJK_LINE if cuemod.is_cjk(lang) else LATIN_LINE
    assert cues
    prev_end = 0.0
    for c in cues:
        assert c.text == c.text.strip() and c.text, "empty or untrimmed cue"
        lines = c.text.split("\n")
        assert len(lines) == 1, "every cue is a single line"
        assert all(ln and ln == ln.strip() for ln in lines)
        assert all(len(ln) <= limit for ln in lines), lines
        dur = c.end - c.start
        assert dur >= MIN_DUR - 1e-6, (c, dur)
        assert dur <= HARD_MAX_DUR + 1e-6, (c, dur)
        assert c.start >= prev_end - 1e-9, "overlap"
        assert c.end > c.start
        prev_end = c.end


# ------------------------------------------------------------------------ splitting
def test_long_english_segment_is_split_into_readable_cues():
    seg = Segment(0.0, 20.0, LONG_EN)
    out = build_cues_proportional([seg], "en")
    assert len(out) >= 3
    assert_valid_cues(out, "en")
    assert out[0].start == pytest.approx(0.0)
    assert out[-1].end == pytest.approx(20.0, abs=0.01)
    # no text is lost or reordered
    joined = " ".join(c.text.replace("\n", " ") for c in out)
    assert joined == LONG_EN


def test_short_segment_stays_one_single_line_cue():
    out = build_cues_proportional([Segment(1.0, 3.0, "Hello there, friend.")], "en")
    assert len(out) == 1
    assert out[0].text == "Hello there, friend."


def test_two_line_wrap_is_balanced_and_within_limit():
    text = "one two three four five six seven eight nine ten eleven twelve"
    lines = wrap_lines(text, 42, False, max_lines=2)
    assert lines is not None and len(lines) == 2
    assert all(len(ln) <= 42 for ln in lines)
    assert abs(len(lines[0]) - len(lines[1])) <= 12
    assert wrap_lines("x" * 100, 42, False, max_lines=2) is None  # needs a hard split
    assert wrap_lines(text, 42, False) is None  # one line by default: too long


def test_subtitles_are_always_one_line():
    for lang, text in (("en", LONG_EN), ("zh", LONG_ZH)):
        out = build_cues_proportional([Segment(0.0, 24.0, text)], lang)
        assert all("\n" not in c.text for c in out)


def test_very_long_token_is_hard_split():
    out = build_cues_proportional([Segment(0, 6, "https://" + "a" * 120)], "en")
    assert_valid_cues(out, "en")


def test_cues_never_exceed_max_duration_with_slow_speech():
    seg = Segment(0.0, 60.0, " ".join(["word"] * 40))
    out = build_cues_proportional([seg], "en")
    assert_valid_cues(out, "en")
    assert max(c.end - c.start for c in out) <= 7.0


def test_prefers_to_break_after_sentence_end():
    seg = Segment(0, 12, "I went home. Then I slept for a very long time because I was tired.")
    out = build_cues_proportional([seg], "en")
    assert out[0].text.endswith("home.")


def test_word_timestamps_drive_cue_boundaries():
    words = words_for(LONG_EN, 10.0, 30.0)
    seg = Segment(10.0, 30.0, LONG_EN, words)
    out = build_cues([seg], "en")
    assert_valid_cues(out, "en")
    assert out[0].start == pytest.approx(10.0)
    # every cue boundary coincides with a word boundary
    starts = {round(w.start, 3) for w in words}
    assert all(round(c.start, 3) in starts for c in out)


def test_min_duration_is_enforced_by_extending_into_gaps():
    segs = [Segment(0.0, 0.2, "Yes."), Segment(5.0, 7.0, "That is right.")]
    out = build_cues(segs, "en")
    assert_valid_cues(out, "en")
    assert out[0].end - out[0].start >= MIN_DUR


def test_no_overlaps_even_when_segments_overlap():
    segs = [Segment(0.0, 4.0, "First part of the sentence."), Segment(3.0, 6.0, "Second part.")]
    out = build_cues(segs, "en")
    for a, b in zip(out, out[1:], strict=False):
        assert a.end <= b.start


def test_empty_and_whitespace_segments_produce_no_cues():
    assert build_cues([Segment(0, 1, ""), Segment(1, 2, "   ")], "en") == []


# ---------------------------------------------------------------------------- Chinese
def test_chinese_wraps_by_character_count_and_prefers_punctuation():
    out = build_cues_proportional([Segment(0.0, 24.0, LONG_ZH)], "zh")
    assert len(out) >= 3
    assert_valid_cues(out, "zh")
    assert "".join(c.text.replace("\n", "") for c in out) == LONG_ZH
    # cues end on punctuation whenever the cue is long enough to have had a choice
    ends = [c.text.replace("\n", "")[-1] for c in out[:-1]]
    assert sum(ch in "。，！？、；" for ch in ends) >= len(ends) // 2


def test_chinese_two_line_split_uses_punctuation():
    text = "今天我们要讲一讲，如何把录音变成文字稿。"  # 20 chars
    lines = wrap_lines(text, 17, True, max_lines=2)
    assert lines is not None and len(lines) == 2
    assert lines[0].endswith("，")
    assert not lines[1].startswith(("，", "。"))


def test_chinese_lines_do_not_start_with_punctuation():
    out = build_cues_proportional([Segment(0, 20, LONG_ZH)], "zh")
    for c in out:
        for ln in c.text.split("\n"):
            assert ln[0] not in "，。！？、；：", ln


def test_chinese_does_not_split_embedded_ascii_words():
    out = build_cues_proportional(
        [Segment(0, 8, "我们使用 Python 和 JavaScript 来编写这个程序，非常方便。")], "zh"
    )
    joined = " ".join(c.text.replace("\n", "") for c in out)
    assert "Python" in joined and "JavaScript" in joined


def test_cjk_punctuation_normalisation():
    assert normalize_cjk_punctuation("您好,这是转录工具的测试.") == "您好，这是转录工具的测试。"
    assert normalize_cjk_punctuation("版本3.5很好") == "版本3.5很好"
    assert normalize_cjk_punctuation("你 好 吗?") == "你好吗？"
    assert normalize_cjk_punctuation("Hello, world.") == "Hello, world."


def test_split_segment_helper_uses_words_when_present():
    seg = Segment(0, 4, "alpha beta", [Word(0.5, 1.0, " alpha"), Word(1.2, 3.8, " beta")])
    out = split_segment(seg, "en")
    assert out[0].start == 0.5 and out[-1].end == 3.8


# ------------------------------------------------------------------------ strict SRT
SRT_TIME = r"(\d{2,}):([0-5]\d):([0-5]\d),(\d{3})"


def parse_srt_strict(raw: bytes):
    assert not raw.startswith(b"\xef\xbb\xbf"), "BOM"
    assert b"\r" not in raw, "CR characters"
    text = raw.decode("utf-8")
    assert text.endswith("\n") and not text.endswith("\n\n")
    cues = []
    for i, block in enumerate(text[:-1].split("\n\n"), start=1):
        lines = block.split("\n")
        assert lines[0] == str(i), f"numbering broke at {i}"
        m = re.fullmatch(f"{SRT_TIME} --> {SRT_TIME}", lines[1])
        assert m, lines[1]
        g = [int(x) for x in m.groups()]
        start = g[0] * 3600 + g[1] * 60 + g[2] + g[3] / 1000
        end = g[4] * 3600 + g[5] * 60 + g[6] + g[7] / 1000
        assert end > start
        body = lines[2:]
        assert body and all(ln.strip() for ln in body), "empty line inside a cue"
        cues.append((start, end, body))
    return cues


def test_srt_strict_format_roundtrip(tmp_path):
    from voxscribe.formats import write_text

    out = build_cues_proportional([Segment(0, 20, LONG_EN), Segment(21.5, 30, LONG_ZH[:30])], "en")
    path = tmp_path / "x.en.srt"
    write_text(path, to_srt(out))
    parsed = parse_srt_strict(path.read_bytes())
    assert len(parsed) == len(out)
    for (s, e, body), cue in zip(parsed, out, strict=True):
        assert s == pytest.approx(cue.start, abs=0.001)
        assert e == pytest.approx(cue.end, abs=0.001)
        assert "\n".join(body) == cue.text
    for a, b in zip(parsed, parsed[1:], strict=False):
        assert a[1] <= b[0]


def test_vtt_header_and_cues():
    out = build_cues_proportional([Segment(0, 5, "Hello world, this is VTT.")], "en")
    vtt = to_vtt(out)
    assert vtt.startswith("WEBVTT\n\n")
    assert re.search(r"\d\d:\d\d:\d\d\.\d{3} --> \d\d:\d\d:\d\d\.\d{3}\nHello world", vtt)
    assert vtt.endswith("\n")


def test_chinese_punctuation_is_dropped():
    assert drop_chinese_punctuation("你好，世界。") == "你好 世界"
    assert drop_chinese_punctuation("首先、然後；最後：完成……") == "首先 然後 最後 完成"
    assert drop_chinese_punctuation("真的嗎？太好了！") == "真的嗎？太好了！"  # ? and ! stay
    assert drop_chinese_punctuation("他說：「你好，朋友。」") == "他說「你好 朋友」"
    assert drop_chinese_punctuation("版本3.5很好,") == "版本3.5很好"  # numbers keep their dot
    assert drop_chinese_punctuation("。") == ""
