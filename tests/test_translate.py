from types import SimpleNamespace

import pytest

from voxscribe.config import NLLB_CODES, TRANSLATION_ONLY, UI_LANGUAGES, nllb_code
from voxscribe.transcribe import Segment
from voxscribe.translate import Translator


class FakeSP:
    """Tiny stand-in for SentencePiece: words become tokens, tokens join with spaces."""

    def encode(self, text, out_type=str):
        assert out_type is str
        return text.split()

    def decode(self, tokens):
        return " ".join(tokens)


class FakeCT2:
    """Records the calls and 'translates' by upper-casing the source tokens."""

    def __init__(self):
        self.calls = []

    def translate_batch(self, batch, target_prefix, beam_size, max_decoding_length):
        self.calls.append(
            {
                "batch": batch,
                "target_prefix": target_prefix,
                "beam_size": beam_size,
                "max_decoding_length": max_decoding_length,
            }
        )
        out = []
        for src, prefix in zip(batch, target_prefix, strict=True):
            body = [tok.upper() for tok in src[1:-1]]
            out.append(SimpleNamespace(hypotheses=[[*prefix, *body]]))
        return out


def test_language_code_mapping():
    assert nllb_code("es") == "spa_Latn"
    assert nllb_code("en") == "eng_Latn"
    assert nllb_code("zh") == "zho_Hans"
    assert nllb_code("zh-Hant") == "zho_Hant"
    for whisper, nllb in {
        "fr": "fra_Latn",
        "pt": "por_Latn",
        "de": "deu_Latn",
        "it": "ita_Latn",
        "ja": "jpn_Jpan",
        "ko": "kor_Hang",
    }.items():
        assert nllb_code(whisper) == nllb
    with pytest.raises(ValueError):
        nllb_code("xx")


def test_every_ui_language_is_translatable():
    assert set(UI_LANGUAGES) | set(TRANSLATION_ONLY) <= set(NLLB_CODES)


def test_traditional_chinese_target_uses_zho_hant_and_full_width_punctuation():
    class EchoCT2(FakeCT2):
        def translate_batch(self, batch, target_prefix, beam_size, max_decoding_length):
            self.calls.append({"target_prefix": target_prefix})
            return [SimpleNamespace(hypotheses=[[*target_prefix[0], "你好,", "世界."]])]

    ct2 = EchoCT2()
    out = Translator(ct2, FakeSP()).translate_texts(["hello world"], "en", "zh-Hant")
    assert ct2.calls[0]["target_prefix"] == [["zho_Hant"]]
    assert out == ["你好，世界。"]


def test_tokenization_assembly_and_target_prefix():
    ct2 = FakeCT2()
    tr = Translator(ct2, FakeSP())
    out = tr.translate_texts(["hola mundo", "buenos días"], "es", "en")
    call = ct2.calls[0]
    assert call["batch"] == [
        ["spa_Latn", "hola", "mundo", "</s>"],
        ["spa_Latn", "buenos", "días", "</s>"],
    ]
    assert call["target_prefix"] == [["eng_Latn"], ["eng_Latn"]]
    assert call["beam_size"] == 4
    assert call["max_decoding_length"] == 256
    # the first output token (the language code) is dropped before decoding
    assert out == ["HOLA MUNDO", "BUENOS DÍAS"]


def test_batching_and_empty_texts():
    ct2 = FakeCT2()
    tr = Translator(ct2, FakeSP())
    texts = [f"palabra{i}" for i in range(5)]
    texts[2] = ""
    out = tr.translate_texts(texts, "es", "zh", batch_size=2)
    assert [len(c["batch"]) for c in ct2.calls] == [2, 2]  # 4 non-empty texts
    assert out[2] == ""
    assert out[0] == "PALABRA0"
    assert out[4] == "PALABRA4"


def test_translate_segments_keeps_timestamps():
    tr = Translator(FakeCT2(), FakeSP())
    segs = [Segment(0.0, 1.25, "hello there"), Segment(1.25, 3.0, "bye")]
    out = tr.translate_segments(segs, "en", "es")
    assert [(s.start, s.end) for s in out] == [(0.0, 1.25), (1.25, 3.0)]
    assert [s.text for s in out] == ["HELLO THERE", "BYE"]
    assert segs[0].text == "hello there"  # input is not mutated


def test_progress_callback():
    seen = []
    tr = Translator(FakeCT2(), FakeSP())
    tr.translate_texts(
        ["a b", "c d", "e f"], "en", "es", batch_size=2, progress=lambda f, m: seen.append(f)
    )
    assert seen[-1] == pytest.approx(1.0)
