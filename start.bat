@echo off
rem Start VoxScribe on Windows (from a source checkout).
setlocal
set "PATH=%USERPROFILE%\.local\bin;%PATH%"
cd /d "%~dp0"
where uv >nul 2>nul
if errorlevel 1 (
    echo uv is not installed. Install it first: https://docs.astral.sh/uv/getting-started/installation/
    pause
    exit /b 1
)
uv sync
if errorlevel 1 (
    pause
    exit /b 1
)
uv run voxscribe %*
if errorlevel 1 pause
endlocal
