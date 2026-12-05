"""Start-up check that the compiled parts of VoxScribe can load.

On Windows the speech engine (ctranslate2) and the voice detector (onnxruntime)
need Microsoft's Visual C++ Runtime. When it is missing, importing them fails
with a cryptic "DLL load failed" error, so we check early and explain it in
plain words.
"""

from __future__ import annotations

import importlib
import sys

NATIVE_MODULES = ("ctranslate2", "onnxruntime", "av", "soundfile", "sentencepiece")

VC_REDIST_URL = "https://aka.ms/vs/17/release/vc_redist.x64.exe"


def find_problem() -> str | None:
    """Return a plain-language explanation if a compiled library cannot load, else None."""
    for name in NATIVE_MODULES:
        try:
            importlib.import_module(name)
        except Exception as exc:  # any failure here means the app cannot run
            detail = f"{name}: {exc}"
            if sys.platform == "win32" and "dll" in str(exc).lower():
                return (
                    "VoxScribe cannot start because a free Microsoft component is missing "
                    "or out of date: the Microsoft Visual C++ Runtime.\n\n"
                    "How to fix it:\n"
                    f"  1. Download it from {VC_REDIST_URL}\n"
                    "  2. Open the downloaded file and click Install (Windows may ask for "
                    "permission; click Yes).\n"
                    "  3. Start VoxScribe again.\n\n"
                    "Running the VoxScribe install command again also fixes this.\n\n"
                    f"(Technical detail: {detail})"
                )
            return (
                "VoxScribe cannot start because one of its parts did not install correctly.\n"
                "Run the VoxScribe install command again to repair it.\n\n"
                f"(Technical detail: {detail})"
            )
    return None
