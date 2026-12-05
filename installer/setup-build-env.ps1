<#
.SYNOPSIS
    Prepares a clean Windows PC to run installer\build.ps1.

.DESCRIPTION
    build.ps1 copies site-packages from .venv and the window shell from window\,
    so both must exist first. This script makes them, from pinned inputs only:

      1. .venv on Python 3.13 (from python.org, with tcl/tk - overlay.py needs tkinter);
      2. every package from requirements-lock.txt, installed with --no-deps so pip
         can never swap onnxruntime-directml for plain onnxruntime;
      3. window\neutralino-win_x64.exe from the Neutralinojs v6.9.0 release,
         checked against a pinned sha256 (MIT licence, not kept in git);
      4. a check that Inno Setup 6 is installed (only needed for the final EXE).

    Safe to run again: it reuses what is already there and correct.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File installer\setup-build-env.ps1
    powershell -ExecutionPolicy Bypass -File installer\build.ps1
#>
[CmdletBinding()]
param(
    # Interpreter to build the venv from. Default: the py launcher's 3.13.
    [string] $Python = ""
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest
function Step($text) { Write-Host "`n=== $text" -ForegroundColor Cyan }
function Note($text) { Write-Host "    $text" -ForegroundColor DarkGray }
# Plain .NET, so it works even when Get-FileHash is missing (a pwsh 7 PSModulePath
# leaking into Windows PowerShell 5.1 hides it).
function Sha256($path) {
    $s = [IO.File]::OpenRead($path)
    try { ([BitConverter]::ToString([Security.Cryptography.SHA256]::Create().ComputeHash($s))) -replace "-", "" }
    finally { $s.Dispose() }
}

$Root  = Split-Path -Parent $PSScriptRoot
$Venv  = Join-Path $Root ".venv"
$VenvPy = Join-Path $Venv "Scripts\python.exe"
$Cache = Join-Path $Root "build\cache"
New-Item -ItemType Directory -Force -Path $Cache | Out-Null

# Pinned window shell. Bump all three together.
$NeuVersion = "6.9.0"
$NeuZipSha  = "ff33dd68979cffc36e4e7e73d1bab4cbcdf2c036aad72ca32876fde51a32df14"
$NeuExeSha  = "0eecd0c7f6c955b441e586def6e89c27c295f144d6d9061dd358c3f3907ff3b3"

# ------------------------------------------------------------- 1. venv ------
Step "Python 3.13 virtual environment"
if (-not (Test-Path $VenvPy)) {
    if (-not $Python) {
        if (Get-Command py -EA SilentlyContinue) { $exe = "py"; $pre = @("-3.13") }
        else { $exe = "python"; $pre = @() }
    } else { $exe = $Python; $pre = @() }
    $ver = (& $exe @pre -c "import sys;print('%d.%d' % sys.version_info[:2])").Trim()
    if ($ver -ne "3.13") {
        throw "Need Python 3.13 (found '$ver'). Install it from https://www.python.org/downloads/ with 'tcl/tk and IDLE' ticked."
    }
    & $exe @pre -m venv $Venv
    if ($LASTEXITCODE -ne 0) { throw "python -m venv failed." }
    Note "created $Venv"
} else { Note "reusing $Venv" }

& $VenvPy -c "import tkinter" 2>$null
if ($LASTEXITCODE -ne 0) {
    throw "This Python has no tkinter. Reinstall Python 3.13 from python.org with 'tcl/tk and IDLE' ticked, delete .venv, run again."
}

# --------------------------------------------------------- 2. packages ------
Step "Packages from requirements-lock.txt (--no-deps)"
& $VenvPy -m pip install --upgrade pip --quiet
& $VenvPy -m pip install --no-deps -r (Join-Path $Root "requirements-lock.txt")
if ($LASTEXITCODE -ne 0) { throw "pip install failed." }
Note "pip may say onnxruntime is missing: expected, onnxruntime-directml provides it."
$prov = (& $VenvPy -c "import onnxruntime as o;print(','.join(o.get_available_providers()))").Trim()
Note "onnxruntime providers: $prov"
if ($prov -notmatch "DmlExecutionProvider") { Write-Warning "No DirectML provider - the GPU path will be missing." }

# ------------------------------------------------------ 3. window shell ------
Step "Neutralinojs window shell v$NeuVersion"
$Exe = Join-Path $Root "window\neutralino-win_x64.exe"
if ((Test-Path $Exe) -and ((Sha256 $Exe) -eq $NeuExeSha)) {
    Note "already in place"
} else {
    $zip = Join-Path $Cache "neutralinojs-v$NeuVersion.zip"
    if (-not (Test-Path $zip) -or (Sha256 $zip) -ne $NeuZipSha) {
        $url = "https://github.com/neutralinojs/neutralinojs/releases/download/v$NeuVersion/neutralinojs-v$NeuVersion.zip"
        Note "downloading $url"
        Invoke-WebRequest -Uri $url -OutFile $zip -UseBasicParsing
    }
    if ((Sha256 $zip) -ne $NeuZipSha) {
        Remove-Item -LiteralPath $zip -Force
        throw "Neutralinojs zip sha256 mismatch - refusing to use it."
    }
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    $z = [IO.Compression.ZipFile]::OpenRead($zip)
    try {
        $entry = $z.Entries | Where-Object { $_.FullName -eq "neutralino-win_x64.exe" } | Select-Object -First 1
        if (-not $entry) { throw "neutralino-win_x64.exe not found in the zip." }
        [IO.Compression.ZipFileExtensions]::ExtractToFile($entry, $Exe, $true)
    } finally { $z.Dispose() }
    if ((Sha256 $Exe) -ne $NeuExeSha) {
        Remove-Item -LiteralPath $Exe -Force
        throw "neutralino-win_x64.exe sha256 mismatch - removed."
    }
    Note "installed $Exe"
}

# ------------------------------------------------------- 4. Inno Setup ------
Step "Inno Setup 6 (only for the final EXE)"
$iscc = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1
if ($iscc) { Note "found $iscc" }
else { Write-Warning "Not installed. Install it with:  winget install -e --id JRSoftware.InnoSetup" }

Step "Ready. Next:"
Write-Host "    powershell -ExecutionPolicy Bypass -File installer\build.ps1" -ForegroundColor Green
