"""Turn transcript segments into readable, YouTube-friendly subtitle cues.

Rules (see the constants): one line per cue, at most about 50 characters for Latin
scripts and 16 for Chinese/Japanese (no spaces, so split by character count, preferring
to break after punctuation), cues last 0.7-6.5 s, never overlap, and are never empty.

Source-language cues use Whisper word timestamps when they are available. For text
without word times (translations) the segment's time span is shared out in proportion
to character count.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass

from .transcribe import Segment

MAX_LINES = 1  # one line on screen; a longer line would wrap on phones anyway
LATIN_LINE = 50
CJK_LINE = 16  # Chinese/Japanese characters, punctuation included
MAX_DUR = 6.5  # target upper bound for a cue
HARD_MAX_DUR = 7.0  # a single very slow word may stretch a cue up to this
MIN_DUR = 0.7

CJK_LANGS = {"zh", "ja", "yue"}
_SENT_END = set(".!?…。！？")
_CLAUSE_END = set(",;:，、；：")
_TRAILING_CLOSERS = set("\"'”’)»」』）]》")
_NO_LINE_START = set("，。！？、；：）」』”’》,.!?;:)")
_PUNCT_BREAK = set("，。！？、；：,.!?;:")
_ASCII_WORD = re.compile(r"[A-Za-z0-9]+(?:['’.\-][A-Za-z0-9]+)*|\S")


@dataclass
class _Unit:
    text: str
    start: float
    end: float


def is_cjk(lang: str | None) -> bool:
    return (lang or "").split("-")[0].lower() in CJK_LANGS


def line_limit(lang: str | None) -> int:
    return CJK_LINE if is_cjk(lang) else LATIN_LINE


# ------------------------------------------------------------------------ text helpers
def _join(texts: Sequence[str], cjk: bool) -> str:
    if not cjk:
        return " ".join(texts)
    out = ""
    for t in texts:
        if out and out[-1].isascii() and out[-1].isalnum() and t[:1].isascii() and t[:1].isalnum():
            out += " "
        out += t
    return out


def _ends_with(text: str, chars: set[str]) -> bool:
    text = text.rstrip()
    while text and text[-1] in _TRAILING_CLOSERS:
        text = text[:-1]
    return bool(text) and text[-1] in chars


def wrap_lines(
    text: str, max_chars: int, cjk: bool, max_lines: int = MAX_LINES
) -> list[str] | None:
    """Wrap ``text`` into at most ``max_lines`` (1 or 2) balanced lines, or ``None``."""
    text = " ".join(text.split()) if not cjk else re.sub(r"\s+", " ", text).strip()
    if len(text) <= max_chars:
        return [text]
    if max_lines < 2:
        return None
    if cjk:
        n = len(text)
        if n > 2 * max_chars:
            return None
        cands = [
            k
            for k in range(max(n - max_chars, 1), min(max_chars, n - 1) + 1)
            if text[k] not in _NO_LINE_START
            and not (
                text[k - 1].isascii()
                and text[k - 1].isalnum()
                and text[k].isascii()
                and text[k].isalnum()
            )
        ]
        if not cands:
            cands = list(range(max(n - max_chars, 1), min(max_chars, n - 1) + 1))
        if not cands:
            return None

        def cjk_score(k: int) -> float:
            return abs(k - n / 2) - (4 if text[k - 1] in _PUNCT_BREAK else 0)

        k = min(cands, key=cjk_score)
        return [text[:k].strip(), text[k:].strip()]
    words = text.split(" ")
    best: tuple[float, list[str]] | None = None
    for i in range(1, len(words)):
        a, b = " ".join(words[:i]), " ".join(words[i:])
        if len(a) > max_chars or len(b) > max_chars:
            continue
        score = abs(len(a) - len(b)) - (6 if a[-1] in ",;:.!?" else 0)
        if best is None or score < best[0]:
            best = (score, [a, b])
    return best[1] if best else None


def _tokens(text: str, cjk: bool) -> list[str]:
    if cjk:
        return _ASCII_WORD.findall(text)
    return text.split()


def _explode_long(units: list[_Unit], max_chars: int) -> list[_Unit]:
    """Hard-split a single token longer than a whole line (URLs, hashtags...)."""
    out: list[_Unit] = []
    for u in units:
        if len(u.text) <= max_chars:
            out.append(u)
            continue
        n = len(u.text)
        parts = [u.text[i : i + max_chars] for i in range(0, n, max_chars)]
        for i, part in enumerate(parts):
            s = u.start + (u.end - u.start) * (i * max_chars) / n
            e = u.start + (u.end - u.start) * min((i + 1) * max_chars, n) / n
            out.append(_Unit(part, s, e))
    return out


def _proportional_units(text: str, start: float, end: float, cjk: bool) -> list[_Unit]:
    tokens = _tokens(text, cjk)
    if not tokens:
        return []
    weights = [len(t) + (0 if cjk else 1) for t in tokens]
    total = float(sum(weights))
    units: list[_Unit] = []
    acc = 0
    for tok, w in zip(tokens, weights, strict=True):
        s = start + (end - start) * acc / total
        acc += w
        e = start + (end - start) * acc / total
        units.append(_Unit(tok, s, e))
    return units


def _word_units(seg: Segment) -> list[_Unit]:
    units: list[_Unit] = []
    for w in seg.words:
        text = w.text.strip()
        if not text:
            continue
        start = max(float(w.start), units[-1].end if units else float("-inf"))
        units.append(_Unit(text, start, max(float(w.end), start)))
    return units


# --------------------------------------------------------------------------- grouping
def _group(units: list[_Unit], lang: str | None) -> list[Segment]:
    cjk = is_cjk(lang)
    limit = line_limit(lang)
    cap = limit * MAX_LINES
    units = _explode_long(units, limit)

    groups: list[list[_Unit]] = []
    cur: list[_Unit] = []

    def emit(group: list[_Unit]) -> None:
        groups.append(list(group))

    def flush() -> None:
        if cur:
            emit(cur)
            cur.clear()

    def overflows(extra: _Unit) -> bool:
        candidate = _join([x.text for x in cur] + [extra.text], cjk)
        return wrap_lines(candidate, limit, cjk) is None or extra.end - cur[0].start > MAX_DUR

    def best_break() -> int | None:
        """Index of the last clause/sentence end inside the current cue (not its last unit)."""
        for j in range(len(cur) - 2, -1, -1):
            if _ends_with(cur[j].text, _SENT_END | _CLAUSE_END):
                if len(_join([x.text for x in cur[: j + 1]], cjk)) >= cap * 0.3:
                    return j
        return None

    for u in units:
        while cur and overflows(u):
            j = best_break()
            if j is not None:
                emit(cur[: j + 1])
                del cur[: j + 1]
            elif u.text[:1] in _NO_LINE_START and len(cur) > 1:
                # "。" may not open a cue: the character before it moves along with it
                carry = cur.pop()
                flush()
                cur.append(carry)
            else:
                flush()
        cur.append(u)
        text = _join([x.text for x in cur], cjk)
        if _ends_with(u.text, _SENT_END) and len(text) >= limit * 0.2:
            flush()
        elif _ends_with(u.text, _CLAUSE_END) and len(text) >= cap * 0.6:
            flush()
    flush()
    _rebalance(groups, limit, cjk)

    cues: list[Segment] = []
    for group in groups:
        text = _join([u.text for u in group], cjk)
        lines = wrap_lines(text, limit, cjk) or [text]
        cues.append(Segment(group[0].start, group[-1].end, "\n".join(lines)))
    return cues


def _rebalance(groups: list[list[_Unit]], limit: int, cjk: bool) -> None:
    """Move a forced break (one not at punctuation) to a better place, in place.

    Filling each cue greedily can leave a lone word such as "transcript." as its own,
    too-short cue. Where a cue had to end mid-sentence, the break between it and the
    next cue is chosen again over both: after punctuation if possible, else balanced.
    """
    pause = _SENT_END | _CLAUSE_END

    def fits(g: list[_Unit]) -> bool:
        return len(_join([u.text for u in g], cjk)) <= limit and g[-1].end - g[0].start <= MAX_DUR

    for i in range(len(groups) - 1):
        if _ends_with(groups[i][-1].text, pause):
            continue
        both = groups[i] + groups[i + 1]
        best: tuple[float, int] | None = None
        for k in range(1, len(both)):
            a, b = both[:k], both[k:]
            if b[0].text[:1] in _NO_LINE_START or not (fits(a) and fits(b)):
                continue
            diff = abs(len(_join([u.text for u in a], cjk)) - len(_join([u.text for u in b], cjk)))
            score = diff - (limit if _ends_with(a[-1].text, pause) else 0)
            if best is None or score < best[0]:
                best = (score, k)
        if best is not None:
            groups[i], groups[i + 1] = both[: best[1]], both[best[1] :]


def _finalize(cues: list[Segment]) -> list[Segment]:
    """Trim text, drop empties, enforce ordering, no overlaps and min/max duration."""
    cleaned = []
    for c in sorted((c for c in cues if c.text and c.text.strip()), key=lambda c: c.start):
        lines = [ln.strip() for ln in c.text.split("\n") if ln.strip()]
        cleaned.append(Segment(max(c.start, 0.0), max(c.end, c.start), "\n".join(lines)))

    out: list[Segment] = []
    for i, c in enumerate(cleaned):
        prev_end = out[-1].end if out else 0.0
        nxt = cleaned[i + 1].start if i + 1 < len(cleaned) else float("inf")
        start = max(c.start, prev_end)
        end = min(max(c.end, start), start + HARD_MAX_DUR)
        if end - start < MIN_DUR:
            end = max(end, min(start + MIN_DUR, nxt))
        if end - start < MIN_DUR:
            start = max(prev_end, end - MIN_DUR)
        end = min(end, nxt)
        start, end = round(start, 3), round(end, 3)
        if end - start < 0.05 and out:
            # Degenerate (identical timestamps): fold the text into the previous cue.
            out[-1] = Segment(
                out[-1].start, max(out[-1].end, end), out[-1].text + " " + c.text.replace("\n", " ")
            )
            continue
        out.append(Segment(start, max(end, start + 0.05), c.text))
    # final guard: rounding must never create overlaps
    for a, b in zip(out, out[1:], strict=False):
        if a.end > b.start:
            a.end = b.start
    return out


# ------------------------------------------------------------------------- public API
def split_segment(seg: Segment, lang: str | None) -> list[Segment]:
    """Split one segment into cues, using its word times when it has them."""
    cjk = is_cjk(lang)
    units = _word_units(seg) if seg.words else []
    if not units:
        units = _proportional_units(seg.text, seg.start, seg.end, cjk)
    return _group(units, lang)


def build_cues(segments: Sequence[Segment], lang: str | None) -> list[Segment]:
    """Cues for a whole transcript (source or translated)."""
    cues: list[Segment] = []
    for seg in segments:
        cues.extend(split_segment(seg, lang))
    return _finalize(cues)


def build_cues_proportional(segments: Sequence[Segment], lang: str | None) -> list[Segment]:
    """Like :func:`build_cues` but ignores word times (used for translated text)."""
    plain = [Segment(s.start, s.end, s.text) for s in segments]
    return build_cues(plain, lang)


# ------------------------------------------------------------- CJK punctuation cleanup
_CJK_CHAR = r"[぀-ヿ㐀-䶿一-鿿＀-￯]"
_PUNCT_MAP = {",": "，", ".": "。", "?": "？", "!": "！", ";": "；", ":": "："}


def normalize_cjk_punctuation(text: str) -> str:
    """NLLB emits ASCII punctuation in Chinese/Japanese: use full-width marks after CJK text."""
    text = re.sub(rf"(?<={_CJK_CHAR}) +(?={_CJK_CHAR})", "", text)
    text = re.sub(
        rf"(?<={_CJK_CHAR})([,.?!;:])",
        lambda m: _PUNCT_MAP[m.group(1)],
        text,
    )
    text = re.sub(rf"(?<={_CJK_CHAR}) +(?={_CJK_CHAR})", "", text)  # "你好， 世界" -> "你好，世界"
    return text.strip()


# ---------------------------------------------------------- Chinese subtitles: no punctuation
# Chinese subtitles usually leave out commas and full stops: a pause inside a line becomes a
# space and the end of a line has none. ？ and ！ stay, as do quotes and book-title marks.
_DROPPED = "，。、；：…‧·"
_CLOSERS = "？！」』”’）》"
_OPENERS = "「『“‘（《"


def is_chinese(lang: str | None) -> bool:
    return (lang or "").split("-")[0].lower() in {"zh", "yue"}


def drop_chinese_punctuation(text: str) -> str:
    """``"你好，世界。"`` -> ``"你好 世界"``; numbers such as ``3.5`` are left alone."""
    text = normalize_cjk_punctuation(text)  # ASCII marks after Chinese become full-width first
    lines = []
    for line in text.split("\n"):
        line = re.sub(f"[{_DROPPED}]+", " ", line)
        line = re.sub(rf"\s+(?=[{_CLOSERS}{_OPENERS}])", "", line)  # quotes need no gap
        line = re.sub(rf"(?<=[{_OPENERS}{_CLOSERS}])\s+", "", line)
        line = " ".join(line.split())
        if line:
            lines.append(line)
    return "\n".join(lines)


def without_chinese_punctuation(segments: Sequence[Segment]) -> list[Segment]:
    """The same segments with :func:`drop_chinese_punctuation` applied; empty ones are dropped."""
    out = []
    for s in segments:
        text = drop_chinese_punctuation(s.text)
        if text:
            out.append(Segment(s.start, s.end, text, s.words))
    return out
