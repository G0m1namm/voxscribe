#!/bin/sh
# Start VoxScribe from a source checkout (macOS / Linux).
PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PATH
cd "$(dirname "$0")" || exit 1
if ! command -v uv >/dev/null 2>&1; then
    echo "uv is not installed. Install it first: https://docs.astral.sh/uv/getting-started/installation/"
    exit 1
fi
uv sync || exit 1
exec uv run voxscribe "$@"
