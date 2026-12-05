#!/bin/sh
# VoxScribe installer for macOS (also works on Linux).
#
#   curl -LsSf https://raw.githubusercontent.com/G0m1namm/voxscribe/main/install.sh | sh
#
# What it does:
#   1. installs uv (a small Python manager) if it is missing
#   2. downloads VoxScribe into ~/VoxScribe/app (an older copy is replaced;
#      ~/VoxScribe/outputs is never touched)
#   3. installs the dependencies (uv downloads Python 3.12 by itself)
#   4. downloads the speech and translation models (about 1 GB)
#   5. creates ~/VoxScribe/VoxScribe.command (double-click to start again)
#   6. starts VoxScribe in your browser
#
# Environment variables (all optional):
#   VOXSCRIBE_SOURCE_DIR   use this local folder instead of downloading (CI / testing)
#   VOXSCRIBE_NO_LAUNCH=1  do not start the app at the end
#   VOXSCRIBE_SKIP_MODELS=1  do not download the models now (they download on first use)

set -eu

REPO_TARBALL="https://github.com/G0m1namm/voxscribe/archive/refs/heads/main.tar.gz"
UV_INSTALLER="https://astral.sh/uv/install.sh"

ROOT="$HOME/VoxScribe"
APP="$ROOT/app"
LAUNCHER="$ROOT/VoxScribe.command"

say() { printf '\n==> %s\n' "$1"; }
fail() {
    printf '\nSomething went wrong: %s\n' "$1" >&2
    printf 'Nothing else was changed. You can run the same command again.\n' >&2
    exit 1
}

have() { command -v "$1" >/dev/null 2>&1; }

# ---------------------------------------------------------------- 1. uv
add_uv_to_path() {
    PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
    export PATH
}

say "Step 1 of 5: checking uv"
add_uv_to_path
if have uv; then
    echo "uv is already installed ($(uv --version))."
else
    have curl || fail "curl is needed to download uv, but it was not found."
    echo "Installing uv..."
    curl -LsSf "$UV_INSTALLER" | sh || fail "could not install uv. Check your internet connection."
    add_uv_to_path
    have uv || fail "uv was installed but could not be found. Open a new Terminal and run the command again."
fi

# ---------------------------------------------------------------- 2. app files
say "Step 2 of 5: getting VoxScribe"
mkdir -p "$ROOT/outputs"
STAGE="$(mktemp -d "${TMPDIR:-/tmp}/voxscribe-install.XXXXXX")"
trap 'rm -rf "$STAGE"' EXIT
trap 'exit 130' INT TERM # stop on Ctrl+C (the EXIT trap still cleans up)

if [ -n "${VOXSCRIBE_SOURCE_DIR:-}" ]; then
    [ -f "$VOXSCRIBE_SOURCE_DIR/pyproject.toml" ] || fail "VOXSCRIBE_SOURCE_DIR does not look like VoxScribe: $VOXSCRIBE_SOURCE_DIR"
    echo "Using local folder: $VOXSCRIBE_SOURCE_DIR"
    mkdir -p "$STAGE/new"
    # Copy everything except virtualenvs, caches and git data.
    (
        cd "$VOXSCRIBE_SOURCE_DIR" &&
            tar -cf - --exclude='./.venv' --exclude='./.git' --exclude='./.ruff_cache' \
                --exclude='./.pytest_cache' --exclude='__pycache__' .
    ) | (cd "$STAGE/new" && tar -xf -) || fail "could not copy the local folder."
else
    have curl || fail "curl is needed to download VoxScribe, but it was not found."
    have tar || fail "tar is needed to unpack VoxScribe, but it was not found."
    echo "Downloading $REPO_TARBALL"
    curl -LsSf "$REPO_TARBALL" -o "$STAGE/voxscribe.tar.gz" || fail "download failed. Check your internet connection."
    mkdir -p "$STAGE/unpacked"
    tar -xzf "$STAGE/voxscribe.tar.gz" -C "$STAGE/unpacked" || fail "the download could not be unpacked."
    # The archive contains a single top-level folder (voxscribe-main).
    TOP="$(find "$STAGE/unpacked" -mindepth 1 -maxdepth 1 -type d | head -n 1)"
    [ -n "$TOP" ] && [ -f "$TOP/pyproject.toml" ] || fail "the download does not look like VoxScribe."
    mv "$TOP" "$STAGE/new"
fi

if [ -d "$APP" ]; then
    echo "Replacing the previous copy in $APP (your outputs are kept)."
    rm -rf "$APP"
fi
mv "$STAGE/new" "$APP" || fail "could not write to $APP."

# ---------------------------------------------------------------- 3. dependencies
say "Step 3 of 5: installing dependencies (a few minutes the first time)"
(cd "$APP" && uv sync --frozen --no-dev) || fail "could not install the dependencies."
(cd "$APP" && uv run --frozen --no-dev voxscribe --check) ||
    fail "VoxScribe was installed but cannot start (see the message above)."

# ---------------------------------------------------------------- 4. models
if [ "${VOXSCRIBE_SKIP_MODELS:-0}" = "1" ]; then
    say "Step 4 of 5: skipping the model download (VOXSCRIBE_SKIP_MODELS=1)"
else
    say "Step 4 of 5: downloading the speech and translation models (about 1 GB)"
    (cd "$APP" && uv run --frozen --no-dev voxscribe --download-models) ||
        fail "the models could not be downloaded. Check your internet connection and run the command again."
fi

# ---------------------------------------------------------------- 5. launcher
say "Step 5 of 5: creating the launcher"
cat >"$LAUNCHER" <<'EOF'
#!/bin/sh
# Double-click this file to start VoxScribe.
PATH="$HOME/.local/bin:$HOME/.cargo/bin:$PATH"
export PATH
cd "$(dirname "$0")/app" || exit 1
echo "Starting VoxScribe... (close this window to stop it)"
exec uv run --frozen --no-dev voxscribe
EOF
chmod +x "$LAUNCHER"
# Clear the macOS "downloaded from the internet" flag if present (harmless elsewhere).
have xattr && xattr -d com.apple.quarantine "$LAUNCHER" >/dev/null 2>&1 || true

printf '\nVoxScribe is installed.\n'
printf '  Start it again any time by double-clicking:\n    %s\n' "$LAUNCHER"
printf '  Your transcripts are saved in:\n    %s\n' "$ROOT/outputs"

if [ "${VOXSCRIBE_NO_LAUNCH:-0}" = "1" ]; then
    printf '\nNot starting the app (VOXSCRIBE_NO_LAUNCH=1).\n'
    exit 0
fi

printf '\nStarting VoxScribe now. Your browser will open in a moment.\n'
rm -rf "$STAGE" # exec below replaces this shell, so the EXIT trap would not run
cd "$APP"
exec uv run --frozen --no-dev voxscribe
