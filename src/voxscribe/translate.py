"""Offline translation with NLLB-200 (distilled 600M) through CTranslate2.

Only ``sentencepiece`` and ``ctranslate2`` are used (no torch, no transformers).
Model license: CC-BY-NC-4.0 (non-commercial use).
"""

from __future__ import annotations

import threading
from collections.abc import Callable, Sequence
from pathlib import Path

from .config import NLLB_REPO, nllb_code
from .cues import is_cjk, normalize_cjk_punctuation
from .download import BytesFn, snapshot_download_with_progress
from .transcribe import Segment

ProgressFn = Callable[[float, str], None]
BATCH_SIZE = 16


class Translator:
    """Thin wrapper around a CTranslate2 translator and a SentencePiece processor.

    ``translator`` and ``sp`` can be injected (used by the unit tests).
    """

    def __init__(self, translator, sp) -> None:
        self.translator = translator
        self.sp = sp

    def translate_texts(
        self,
        texts: Sequence[str],
        src: str,
        tgt: str,
        batch_size: int = BATCH_SIZE,
        progress: ProgressFn | None = None,
    ) -> list[str]:
        """Translate ``texts`` from Whisper language ``src`` to ``tgt`` (order preserved)."""
        src_code, tgt_code = nllb_code(src), nllb_code(tgt)
        results = [""] * len(texts)
        todo = [i for i, t in enumerate(texts) if t and t.strip()]
        for b in range(0, len(todo), batch_size):
            idx = todo[b : b + batch_size]
            batch = [[src_code, *self.sp.encode(texts[i], out_type=str), "</s>"] for i in idx]
            outputs = self.translator.translate_batch(
                batch,
                target_prefix=[[tgt_code]] * len(batch),
                beam_size=4,
                max_decoding_length=256,
            )
            for i, out in zip(idx, outputs, strict=True):
                tokens = out.hypotheses[0][1:]  # drop the target-language token
                text = self.sp.decode(tokens).strip()
                results[i] = normalize_cjk_punctuation(text) if is_cjk(tgt) else text
            if progress:
                progress(min(b + batch_size, len(todo)) / max(len(todo), 1), "Translating")
        return results

    def translate_segments(
        self,
        segments: Sequence[Segment],
        src: str,
        tgt: str,
        progress: ProgressFn | None = None,
    ) -> list[Segment]:
        """Translate every segment, keeping its original timestamps."""
        texts = self.translate_texts([s.text for s in segments], src, tgt, progress=progress)
        return [
            Segment(s.start, s.end, t if t else s.text)
            for s, t in zip(segments, texts, strict=True)
        ]


_translator: Translator | None = None
_lock = threading.Lock()


def resolve_nllb_path(on_bytes: BytesFn | None = None) -> Path:
    """Local folder with the NLLB model; downloads it (with byte progress) only if needed."""
    from huggingface_hub import snapshot_download

    try:
        return Path(snapshot_download(NLLB_REPO, local_files_only=True))
    except Exception:
        return Path(snapshot_download_with_progress(NLLB_REPO, on_bytes=on_bytes))


def is_nllb_cached() -> bool:
    from huggingface_hub import snapshot_download

    try:
        snapshot_download(NLLB_REPO, local_files_only=True)
        return True
    except Exception:
        return False


def get_translator() -> Translator:
    """Lazily load the NLLB model once and reuse it."""
    global _translator
    with _lock:
        if _translator is None:
            import ctranslate2
            import sentencepiece as spm

            path = resolve_nllb_path()
            translator = ctranslate2.Translator(str(path), device="cpu", compute_type="int8")
            sp = spm.SentencePieceProcessor()
            sp.load(str(path / "sentencepiece.bpe.model"))
            _translator = Translator(translator, sp)
        return _translator
