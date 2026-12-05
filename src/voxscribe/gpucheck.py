"""Check, in a separate process, that a Whisper model really runs on the NVIDIA GPU.

``python -m voxscribe.gpucheck <model folder>`` exits with 0 when it does. Seeing a GPU is not
enough: without NVIDIA's cuBLAS and cuDNN libraries the first real computation can crash the
process or hang forever, and neither can be caught from inside the app. So the app asks this
throwaway process first, with a time limit, and uses the CPU when it fails or takes too long.
"""

from __future__ import annotations

import sys


def main(argv: list[str]) -> int:
    import numpy as np
    from faster_whisper import WhisperModel

    model = WhisperModel(argv[0], device="cuda", compute_type="float16")
    model.detect_language(np.zeros(16_000, np.float32))  # runs the encoder once on the GPU
    print("GPU OK", flush=True)
    return 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
