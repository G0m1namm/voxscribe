"""Shared paths, model names and language tables."""

from __future__ import annotations

import os
import tempfile
from pathlib import Path

WHISPER_SIZES = ["tiny", "base", "small", "medium", "large-v3-turbo"]
DEFAULT_WHISPER = "small"

NLLB_REPO = "JustFrederik/nllb-200-distilled-600M-ct2-int8"

# Languages exposed in the UI (Whisper code -> English name).
UI_LANGUAGES: dict[str, str] = {
    "es": "Spanish",
    "en": "English",
    "zh": "Chinese (Mandarin)",
    "fr": "French",
    "pt": "Portuguese",
    "de": "German",
    "it": "Italian",
    "ja": "Japanese",
    "ko": "Korean",
}

# Languages offered only as translation targets. Whisper writes spoken Chinese in Simplified
# characters ("zh"); Traditional Chinese (Taiwan, Hong Kong) comes from the translator.
TRANSLATION_ONLY: dict[str, str] = {
    "zh-Hant": "Chinese (Traditional)",
}

# Priority translation targets, shown first in the UI.
PRIORITY_TARGETS = ["es", "en", "zh-Hant", "zh"]

# Whisper language code -> NLLB-200 code. Extra entries (after Korean) are only used
# when Whisper detects one of those languages and the user asks for a translation.
NLLB_CODES: dict[str, str] = {
    "es": "spa_Latn",
    "en": "eng_Latn",
    "zh": "zho_Hans",
    "zh-Hant": "zho_Hant",
    "fr": "fra_Latn",
    "pt": "por_Latn",
    "de": "deu_Latn",
    "it": "ita_Latn",
    "ja": "jpn_Jpan",
    "ko": "kor_Hang",
    "ru": "rus_Cyrl",
    "ar": "arb_Arab",
    "hi": "hin_Deva",
    "nl": "nld_Latn",
    "tr": "tur_Latn",
    "pl": "pol_Latn",
    "sv": "swe_Latn",
    "uk": "ukr_Cyrl",
    "vi": "vie_Latn",
    "id": "ind_Latn",
    "ca": "cat_Latn",
}

# Whisper prompt that nudges Chinese output towards Simplified characters.
ZH_INITIAL_PROMPT = "以下是普通话的句子。"


def language_name(code: str | None) -> str:
    if not code:
        return "Unknown"
    return UI_LANGUAGES.get(code) or TRANSLATION_ONLY.get(code, code)


def nllb_code(lang: str) -> str:
    try:
        return NLLB_CODES[lang]
    except KeyError:
        raise ValueError(f"Translation is not supported for language '{lang}'.") from None


def home_dir() -> Path:
    """Root folder for outputs (``~/VoxScribe`` unless ``VOXSCRIBE_HOME`` is set)."""
    override = os.environ.get("VOXSCRIBE_HOME")
    return Path(override).expanduser() if override else Path.home() / "VoxScribe"


def outputs_dir() -> Path:
    return home_dir() / "outputs"


def preview_dir() -> Path:
    """Temporary folder for the "Before" audio previews (never the outputs folder)."""
    return Path(tempfile.gettempdir()) / "voxscribe-previews"
