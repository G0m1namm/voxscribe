"""Command line entry point: ``voxscribe``."""

from __future__ import annotations

import argparse
import sys

from . import __version__
from .config import DEFAULT_WHISPER, WHISPER_SIZES


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        prog="voxscribe",
        description="VoxScribe: clean, transcribe and translate audio/video locally. "
        "Opens a web page on your own computer.",
    )
    p.add_argument(
        "--download-models",
        action="store_true",
        help="download the speech and translation models, then exit",
    )
    p.add_argument(
        "--model",
        default=DEFAULT_WHISPER,
        choices=WHISPER_SIZES,
        help=f"speech model to download with --download-models (default: {DEFAULT_WHISPER})",
    )
    p.add_argument("--port", type=int, default=7860, help="port to listen on (default: 7860)")
    p.add_argument(
        "--no-browser", action="store_true", help="do not open the web browser automatically"
    )
    p.add_argument(
        "--share",
        action="store_true",
        help="create a public Gradio link (off by default; sends your files through the internet)",
    )
    p.add_argument(
        "--check",
        action="store_true",
        help="check that everything needed to run is installed, then exit",
    )
    p.add_argument("--version", action="version", version=f"voxscribe {__version__}")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)

    from .selfcheck import find_problem

    problem = find_problem()
    if problem:
        print(problem, file=sys.stderr)
        return 2
    if args.check:
        print("Everything VoxScribe needs is installed.")
        return 0

    from .logs import disable_console_quick_edit, setup_logging

    disable_console_quick_edit()
    log_file = setup_logging()
    if log_file is not None:
        print(f"Log file (send it if something goes wrong): {log_file}", flush=True)

    if args.download_models:
        from .models import download_models

        download_models(args.model)
        print("All models are ready.")
        return 0

    from .app import launch

    launch(port=args.port, inbrowser=not args.no_browser, share=args.share)
    return 0


if __name__ == "__main__":
    sys.exit(main())
