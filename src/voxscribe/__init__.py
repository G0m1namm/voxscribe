"""VoxScribe: local audio cleaner, transcriber and translator."""

import os

# Everything runs locally: keep third-party libraries quiet and offline-friendly.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")

__version__ = "0.1.0"
