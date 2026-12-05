"""VoxScribe: local audio cleaner, transcriber and translator."""

import os

# Everything runs locally: keep third-party libraries quiet and offline-friendly.
os.environ.setdefault("HF_HUB_DISABLE_TELEMETRY", "1")
os.environ.setdefault("HF_HUB_DISABLE_SYMLINKS_WARNING", "1")
os.environ.setdefault("GRADIO_ANALYTICS_ENABLED", "False")
# Download models over plain HTTP, not hf-xet. On a weak connection hf-xet can freeze with no
# error, which leaves the progress card stuck forever. Plain HTTP gives up after 10 s without
# data, retries, and resumes a half-downloaded file. Must be set before huggingface_hub loads.
os.environ.setdefault("HF_HUB_DISABLE_XET", "1")

__version__ = "0.1.0"
