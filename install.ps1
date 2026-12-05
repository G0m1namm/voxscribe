# VoxScribe installer for Windows (Windows PowerShell 5.1 or newer; PowerShell 7 also works).
#
#   powershell -ExecutionPolicy ByPass -c "irm https://raw.githubusercontent.com/G0m1namm/voxscribe/main/install.ps1 | iex"
#
# What it does:
#   1. installs uv (a small Python manager) if it is missing, and the Microsoft
#      Visual C++ Runtime if it is missing or too old (Windows asks for permission once)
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
#   VOXSCRIBE_FORCE_VCREDIST=1  install the Visual C++ Runtime even if it looks present (CI)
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

function Get-VoxScribeVCRuntimeVersion {
    # Version of the installed Microsoft Visual C++ 2015-2022 Runtime (x64), or $null.
    $keys = @(
        'HKLM:\SOFTWARE\Microsoft\VisualStudio\14.0\VC\Runtimes\x64',
        'HKLM:\SOFTWARE\WOW6432Node\Microsoft\VisualStudio\14.0\VC\Runtimes\x64'
    )
    foreach ($key in $keys) {
        $r = Get-ItemProperty -Path $key -ErrorAction SilentlyContinue
        if ($r -and $r.Installed -eq 1) {
            return [version]('{0}.{1}.{2}' -f $r.Major, $r.Minor, $r.Bld)
        }
    }
    # Fall back to the DLL itself (some installs do not write the registry key).
    $dll = Join-Path $env:SystemRoot 'System32\msvcp140_1.dll'
    if (Test-Path $dll) {
        $info = (Get-Item $dll).VersionInfo
        return [version]('{0}.{1}.{2}' -f $info.FileMajorPart, $info.FileMinorPart, $info.FileBuildPart)
    }
    return $null
}

function Install-VoxScribeVCRuntime {
    # The speech engine needs the Visual C++ Runtime 14.40 or newer (older ones crash).
    param([string]$Stage)
    $minimum = [version]'14.40.0'
    $current = Get-VoxScribeVCRuntimeVersion
    if ($current -and $current -ge $minimum -and $env:VOXSCRIBE_FORCE_VCREDIST -ne '1') {
        Write-Host ('Microsoft Visual C++ Runtime is already installed (' + $current + ').')
        return
    }
    if ($current -and $current -ge $minimum) {
        Write-Host ('Reinstalling the Microsoft Visual C++ Runtime ' + $current + ' (VOXSCRIBE_FORCE_VCREDIST=1).')
    }
    elseif ($current) {
        Write-Host ('Microsoft Visual C++ Runtime ' + $current + ' is too old; updating it.')
    }
    else {
        Write-Host 'VoxScribe needs the free Microsoft Visual C++ Runtime. Installing it now.'
    }
    Write-Host 'Windows will ask for permission: please click "Yes".'
    $exe = Join-Path $Stage 'vc_redist.x64.exe'
    Invoke-WebRequest -Uri 'https://aka.ms/vs/17/release/vc_redist.x64.exe' -OutFile $exe -UseBasicParsing
    try {
        $proc = Start-Process -FilePath $exe -ArgumentList '/install', '/quiet', '/norestart' -Verb RunAs -Wait -PassThru
    }
    catch {
        throw 'the Microsoft Visual C++ Runtime was not installed (permission was not given). Run the command again and click "Yes" when Windows asks.'
    }
    # 0 = done, 3010 = done (restart suggested), 1638 = a newer version is already installed.
    if (@(0, 3010, 1638) -notcontains $proc.ExitCode) {
        throw ('the Microsoft Visual C++ Runtime installer failed (code ' + $proc.ExitCode + '). You can install it by hand from https://aka.ms/vs/17/release/vc_redist.x64.exe and run the command again.')
    }
    Write-Host 'Microsoft Visual C++ Runtime is installed.'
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
        Write-Host '==> Step 1 of 6: checking uv'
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

        New-Item -ItemType Directory -Force -Path $stage | Out-Null

        # ------------------------------------------------------------ 2. Visual C++ Runtime
        Write-Host ''
        Write-Host '==> Step 2 of 6: checking the Microsoft Visual C++ Runtime'
        Install-VoxScribeVCRuntime -Stage $stage

        # ------------------------------------------------------------ 3. app files
        Write-Host ''
        Write-Host '==> Step 3 of 6: getting VoxScribe'
        New-Item -ItemType Directory -Force -Path (Join-Path $root 'outputs') | Out-Null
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

        # ------------------------------------------------------------ 4. dependencies
        Write-Host ''
        Write-Host '==> Step 4 of 6: installing dependencies (a few minutes the first time)'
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
        Push-Location $app
        try {
            $code = Invoke-VoxScribeNative 'uv' @('run', '--frozen', '--no-dev', 'voxscribe', '--check')
        }
        finally {
            Pop-Location
        }
        if ($code -ne 0) {
            throw 'VoxScribe was installed but cannot start (see the message above).'
        }

        # ------------------------------------------------------------ 5. models
        Write-Host ''
        if ($env:VOXSCRIBE_SKIP_MODELS -eq '1') {
            Write-Host '==> Step 5 of 6: skipping the model download (VOXSCRIBE_SKIP_MODELS=1)'
        }
        else {
            Write-Host '==> Step 5 of 6: downloading the speech and translation models (about 1 GB)'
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

        # ------------------------------------------------------------ 6. launcher + shortcut
        Write-Host ''
        Write-Host '==> Step 6 of 6: creating the launcher'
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
