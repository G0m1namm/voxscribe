# VoxScribe installer for Windows (Windows PowerShell 5.1 or newer; PowerShell 7 also works).
#
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/G0m1namm/voxscribe/main/install.ps1 | iex"
#
# What it does:
#   1. installs uv (a small Python manager) if it is missing
#   2. downloads VoxScribe into %USERPROFILE%\VoxScribe\app (an older copy is replaced;
#      %USERPROFILE%\VoxScribe\outputs is never touched)
#   3. installs the dependencies (uv downloads Python 3.12 by itself)
#   4. downloads the speech and translation models (about 1 GB)
#   5. creates VoxScribe.bat and a "VoxScribe" shortcut on your Desktop
#   6. starts VoxScribe in your browser
#
# Environment variables (all optional):
#   VOXSCRIBE_SOURCE_DIR     use this local folder instead of downloading (CI / testing)
#   VOXSCRIBE_NO_LAUNCH=1    do not start the app at the end
#   VOXSCRIBE_SKIP_MODELS=1  do not download the models now (they download on first use)
#
# Notes for maintainers: this file is run through "iex", so it must not use param(),
# must not call exit, and must stay ASCII-only. Everything lives in one function.

function Invoke-VoxScribeNative {
    # Runs a program, shows its output, and returns its exit code. Errors printed by the
    # program on stderr must not become PowerShell exceptions, hence 'Continue'.
    param([string]$Exe, [string[]]$Arguments)
    $previous = $ErrorActionPreference
    $ErrorActionPreference = 'Continue'
    try {
        & $Exe @Arguments | Out-Host
        $code = $LASTEXITCODE
    }
    finally {
        $ErrorActionPreference = $previous
    }
    return $code
}

function Install-VoxScribe {
    $ErrorActionPreference = 'Stop'
    $ProgressPreference = 'SilentlyContinue'   # makes Invoke-WebRequest much faster on 5.1
    try {
        [Net.ServicePointManager]::SecurityProtocol = [Net.ServicePointManager]::SecurityProtocol -bor [Net.SecurityProtocolType]::Tls12
    }
    catch {
        # Newer systems already negotiate TLS 1.2 or higher.
    }

    $repoZip = 'https://github.com/G0m1namm/voxscribe/archive/refs/heads/main.zip'
    $uvInstaller = 'https://astral.sh/uv/install.ps1'

    $root = Join-Path $env:USERPROFILE 'VoxScribe'
    $app = Join-Path $root 'app'
    $launcher = Join-Path $root 'VoxScribe.bat'
    $stage = Join-Path ([IO.Path]::GetTempPath()) ('voxscribe-install-' + [Guid]::NewGuid().ToString('N'))

    try {
        # ------------------------------------------------------------ 1. uv
        Write-Host ''
        Write-Host '==> Step 1 of 5: checking uv'
        $env:Path = (Join-Path $env:USERPROFILE '.local\bin') + ';' + (Join-Path $env:USERPROFILE '.cargo\bin') + ';' + $env:Path
        if (Get-Command uv -ErrorAction SilentlyContinue) {
            Write-Host ('uv is already installed (' + (& uv --version) + ').')
        }
        else {
            Write-Host 'Installing uv...'
            Invoke-RestMethod $uvInstaller | Invoke-Expression
            $env:Path = (Join-Path $env:USERPROFILE '.local\bin') + ';' + (Join-Path $env:USERPROFILE '.cargo\bin') + ';' + $env:Path
            if (-not (Get-Command uv -ErrorAction SilentlyContinue)) {
                throw 'uv was installed but could not be found. Open a new PowerShell window and run the command again.'
            }
        }

        # ------------------------------------------------------------ 2. app files
        Write-Host ''
        Write-Host '==> Step 2 of 5: getting VoxScribe'
        New-Item -ItemType Directory -Force -Path (Join-Path $root 'outputs') | Out-Null
        New-Item -ItemType Directory -Force -Path $stage | Out-Null
        $newApp = Join-Path $stage 'new'

        if ($env:VOXSCRIBE_SOURCE_DIR) {
            $source = $env:VOXSCRIBE_SOURCE_DIR
            if (-not (Test-Path (Join-Path $source 'pyproject.toml'))) {
                throw ('VOXSCRIBE_SOURCE_DIR does not look like VoxScribe: ' + $source)
            }
            Write-Host ('Using local folder: ' + $source)
            # robocopy exit codes below 8 mean success.
            $null = & robocopy $source $newApp /MIR /XD .venv .git .ruff_cache .pytest_cache __pycache__ /NFL /NDL /NJH /NJS /NP
            if ($LASTEXITCODE -ge 8) {
                throw 'could not copy the local folder.'
            }
            $global:LASTEXITCODE = 0
        }
        else {
            $zipPath = Join-Path $stage 'voxscribe.zip'
            Write-Host ('Downloading ' + $repoZip)
            Invoke-WebRequest -Uri $repoZip -OutFile $zipPath -UseBasicParsing
            $unpacked = Join-Path $stage 'unpacked'
            Expand-Archive -Path $zipPath -DestinationPath $unpacked -Force
            # The archive contains a single top-level folder (voxscribe-main).
            $top = Get-ChildItem -Path $unpacked | Where-Object { $_.PSIsContainer } | Select-Object -First 1
            if (-not $top -or -not (Test-Path (Join-Path $top.FullName 'pyproject.toml'))) {
                throw 'the download does not look like VoxScribe.'
            }
            Move-Item -Path $top.FullName -Destination $newApp
        }

        if (Test-Path $app) {
            Write-Host ('Replacing the previous copy in ' + $app + ' (your outputs are kept).')
            Remove-Item -Recurse -Force $app
        }
        Move-Item -Path $newApp -Destination $app

        # ------------------------------------------------------------ 3. dependencies
        Write-Host ''
        Write-Host '==> Step 3 of 5: installing dependencies (a few minutes the first time)'
        Push-Location $app
        try {
            $code = Invoke-VoxScribeNative 'uv' @('sync', '--frozen', '--no-dev')
        }
        finally {
            Pop-Location
        }
        if ($code -ne 0) {
            throw 'could not install the dependencies.'
        }

        # ------------------------------------------------------------ 4. models
        Write-Host ''
        if ($env:VOXSCRIBE_SKIP_MODELS -eq '1') {
            Write-Host '==> Step 4 of 5: skipping the model download (VOXSCRIBE_SKIP_MODELS=1)'
        }
        else {
            Write-Host '==> Step 4 of 5: downloading the speech and translation models (about 1 GB)'
            Push-Location $app
            try {
                $code = Invoke-VoxScribeNative 'uv' @('run', '--frozen', '--no-dev', 'voxscribe', '--download-models')
            }
            finally {
                Pop-Location
            }
            if ($code -ne 0) {
                throw 'the models could not be downloaded. Check your internet connection and run the command again.'
            }
        }

        # ------------------------------------------------------------ 5. launcher + shortcut
        Write-Host ''
        Write-Host '==> Step 5 of 5: creating the launcher'
        $batLines = @(
            '@echo off',
            'rem Double-click to start VoxScribe.',
            'set "PATH=%USERPROFILE%\.local\bin;%USERPROFILE%\.cargo\bin;%PATH%"',
            'cd /d "%~dp0app"',
            'echo Starting VoxScribe... (close this window to stop it)',
            'uv run --frozen --no-dev voxscribe',
            'if errorlevel 1 pause'
        )
        Set-Content -Path $launcher -Value ($batLines -join "`r`n") -Encoding ASCII

        try {
            $desktop = [Environment]::GetFolderPath('Desktop')
            $shell = New-Object -ComObject WScript.Shell
            $shortcut = $shell.CreateShortcut((Join-Path $desktop 'VoxScribe.lnk'))
            $shortcut.TargetPath = $launcher
            $shortcut.WorkingDirectory = $root
            $shortcut.Description = 'Clean, transcribe and translate audio on your own computer'
            $shortcut.Save()
            Write-Host 'A "VoxScribe" shortcut was added to your Desktop.'
        }
        catch {
            Write-Host ('Could not create the Desktop shortcut (' + $_.Exception.Message + '). You can still use ' + $launcher)
        }

        Write-Host ''
        Write-Host 'VoxScribe is installed.'
        Write-Host ('  Start it again any time with the Desktop shortcut, or by opening: ' + $launcher)
        Write-Host ('  Your transcripts are saved in: ' + (Join-Path $root 'outputs'))

        if ($env:VOXSCRIBE_NO_LAUNCH -eq '1') {
            Write-Host ''
            Write-Host 'Not starting the app (VOXSCRIBE_NO_LAUNCH=1).'
        }
        else {
            Write-Host ''
            Write-Host 'Starting VoxScribe now. Your browser will open in a moment.'
            Start-Process -FilePath $launcher -WorkingDirectory $root
        }
    }
    catch {
        Write-Host ''
        Write-Host ('Something went wrong: ' + $_.Exception.Message) -ForegroundColor Red
        Write-Host 'You can run the same command again.' -ForegroundColor Red
        throw 'VoxScribe installation failed.'
    }
    finally {
        if (Test-Path $stage) {
            Remove-Item -Recurse -Force $stage -ErrorAction SilentlyContinue
        }
    }
}

Install-VoxScribe
