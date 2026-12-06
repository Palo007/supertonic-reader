<#
.SYNOPSIS
    Builds the self-contained Supertonic payload and, unless told not to, the
    single-file installer EXE.

.DESCRIPTION
    See installer\PLAN.md for why each step is here. The short version:

      * a .venv is not portable, so the payload carries a Python EMBEDDABLE
        distribution instead;
      * site-packages is COPIED from the dev .venv rather than re-resolved with
        pip, because re-resolving risks pulling plain `onnxruntime` over
        `onnxruntime-directml` and silently killing the GPU path;
      * the embeddable distribution has no tkinter, and overlay.py needs it;
      * ffmpeg and the nltk punkt_tab tokenizer are the only two things the app
        used to fetch at runtime that are not models, so both are baked in.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File installer\build.ps1
    powershell -ExecutionPolicy Bypass -File installer\build.ps1 -SkipInstaller
#>
[CmdletBinding()]
param(
    # Patch version of the Python embeddable distribution to bundle. Defaults to
    # whatever the dev .venv runs, so the copied wheels always match the ABI.
    [string] $PythonVersion = "",
    # Stop after build\payload. Run build\payload\run.bat to test the bundle.
    [switch] $SkipInstaller,
    # Re-download the embeddable zip even if it is already cached.
    [switch] $Refresh,
    # Put the 147 MB LGPL ffmpeg INSIDE the installer instead of letting setup
    # fetch it. Off by default: it buys exactly one feature (`atempo` in
    # app._faster, speed above the model's own cap) and costs more than a
    # third of the download. tools\fetch-ffmpeg.ps1 makes a failed fetch
    # repairable rather than permanent, which is the rule that lets this be
    # a download at all.
    [switch] $BundleFfmpeg
)

$ErrorActionPreference = "Stop"
Set-StrictMode -Version Latest

$Root     = Split-Path -Parent $PSScriptRoot
$Build    = Join-Path $Root  "build"
$Cache    = Join-Path $Build "cache"
$Payload  = Join-Path $Build "payload"
$DevPy    = Join-Path $Root  ".venv\Scripts\python.exe"

function Step($text) { Write-Host "`n=== $text" -ForegroundColor Cyan }
function Note($text) { Write-Host "    $text" -ForegroundColor DarkGray }
function SizeOf($path) {
    if (-not (Test-Path $path)) { return "0 MB" }
    $b = (Get-ChildItem -LiteralPath $path -Recurse -File -Force -EA SilentlyContinue |
          Measure-Object -Property Length -Sum).Sum
    if (-not $b) { $b = 0 }
    "{0:N0} MB" -f ([math]::Round($b / 1MB))
}

# ---------------------------------------------------------------- 0. checks --
Step "Checking the build machine"
if (-not (Test-Path $DevPy)) { throw "No dev venv at $DevPy - this build copies its site-packages." }

if (-not $PythonVersion) {
    $PythonVersion = (& $DevPy -c "import sys;print('.'.join(map(str,sys.version_info[:3])))").Trim()
}
$PyTag = "python" + ($PythonVersion.Split('.')[0]) + ($PythonVersion.Split('.')[1])   # python313
Note "bundling Python $PythonVersion  ($PyTag)"

# The base install the venv sits on - the only place tkinter can be copied from.
# Ask the interpreter for sys.base_prefix rather than reading pyvenv.cfg: on a
# Microsoft Store Python the cfg `home=` is the WindowsApps *alias* stub, and
# the real files are under C:\Program Files\WindowsApps\... The files there are
# readable by exact path even though the folder does not list.
$BasePy = (& $DevPy -c "import sys;print(sys.base_prefix)").Trim()
if (-not (Test-Path (Join-Path $BasePy "Lib\tkinter"))) {
    throw "No Lib\tkinter under '$BasePy'. overlay.py needs it, so the build stops here."
}
Note "base Python for tkinter: $BasePy"

# Only for the size/licence comparison printed in step 4. The bundled ffmpeg is
# downloaded, never taken from PATH: the one on a dev PC is usually a GPL build.
$FfmpegCmd = Get-Command ffmpeg -EA SilentlyContinue
$FfmpegSrc = if ($FfmpegCmd) { $FfmpegCmd.Source } else { "" }
Note "ffmpeg: $FfmpegSrc"

New-Item -ItemType Directory -Force -Path $Cache | Out-Null
if (Test-Path $Payload) { Remove-Item -LiteralPath $Payload -Recurse -Force }
New-Item -ItemType Directory -Force -Path $Payload | Out-Null

# Inno only overwrites an installer of the SAME name, so every version bump
# used to leave its predecessor behind - and the newest file in build\ is then
# not obviously the one to hand out. Clear them, the cache is untouched.
Get-ChildItem -LiteralPath $Build -Filter "SupertonicSetup-*.exe" -EA SilentlyContinue |
    ForEach-Object { Note "removing stale installer: $($_.Name)"; Remove-Item -LiteralPath $_.FullName -Force }

# ------------------------------------------------- 1. embeddable Python ------
Step "Python embeddable distribution"
$Zip = Join-Path $Cache "python-$PythonVersion-embed-amd64.zip"
if ($Refresh -and (Test-Path $Zip)) { Remove-Item $Zip -Force }
if (-not (Test-Path $Zip)) {
    $url = "https://www.python.org/ftp/python/$PythonVersion/python-$PythonVersion-embed-amd64.zip"
    Note "downloading $url"
    try { Invoke-WebRequest -Uri $url -OutFile $Zip -UseBasicParsing }
    catch { throw "Could not fetch $url. Pass -PythonVersion <x.y.z> with a release that has an embed zip." }
} else { Note "cached: $Zip" }

$Runtime = Join-Path $Payload "runtime"
Expand-Archive -LiteralPath $Zip -DestinationPath $Runtime -Force

# The ._pth file IS the whole sys.path for an embedded interpreter. Without
# `import site` there is no site-packages at all, and without `..` the app's own
# modules (app.py's siblings) are not importable.
$Pth = Join-Path $Runtime "$PyTag._pth"
@(
    "$PyTag.zip"
    "."
    ".."                     # <- the app folder, one level up from runtime\
    "Lib\site-packages"
    ""
    "import site"
) | Set-Content -LiteralPath $Pth -Encoding ascii
Note "runtime: $(SizeOf $Runtime)"

# ------------------------------------------------------ 2. site-packages -----
Step "Copying site-packages from the dev venv"
$SP    = Join-Path $Runtime "Lib\site-packages"
$SrcSP = Join-Path $Root ".venv\Lib\site-packages"
New-Item -ItemType Directory -Force -Path $SP | Out-Null

# Test-only and build-only packages. Everything else is copied untouched - the
# working set is reproduced exactly as it works today, not re-resolved.
$Drop = @("pip", "pip-*", "setuptools", "setuptools-*", "pkg_resources", "_distutils_hack",
          "distutils-precedence.pth", "wheel", "wheel-*", "pytest", "pytest-*", "_pytest",
          "pluggy", "pluggy-*", "iniconfig", "iniconfig-*", "pygments", "pygments-*",
          "__pycache__")

Get-ChildItem -LiteralPath $SrcSP -Force | ForEach-Object {
    $name = $_.Name
    # "~nnxruntime" and friends are corpses of a half-finished pip run.
    if ($name.StartsWith("~")) { Note "skip (pip leftover): $name"; return }
    foreach ($pat in $Drop) { if ($name -like $pat) { return } }
    Copy-Item -LiteralPath $_.FullName -Destination $SP -Recurse -Force
}
Get-ChildItem -LiteralPath $SP -Recurse -Directory -Filter "__pycache__" -Force -EA SilentlyContinue |
    Remove-Item -Recurse -Force -EA SilentlyContinue

$ort = Join-Path $SP "onnxruntime\capi"
if (-not (Get-ChildItem -LiteralPath $ort -Filter "*DirectML*" -EA SilentlyContinue)) {
    Write-Warning "No DirectML DLL under onnxruntime\capi - the GPU path may be missing. Check the dev venv."
}
Note "site-packages: $(SizeOf $SP)"

# ------------------------------------------------------------ 3. tkinter ----
Step "Grafting tkinter in (the embeddable distribution has none)"
Copy-Item -LiteralPath (Join-Path $BasePy "Lib\tkinter") -Destination $SP -Recurse -Force
foreach ($f in @("DLLs\_tkinter.pyd", "DLLs\tcl86t.dll", "DLLs\tk86t.dll", "DLLs\zlib1.dll")) {
    $src = Join-Path $BasePy $f
    if (Test-Path $src) { Copy-Item -LiteralPath $src -Destination $Runtime -Force }
    else { Note "not present, skipped: $f" }
}
Copy-Item -LiteralPath (Join-Path $BasePy "tcl") -Destination $Runtime -Recurse -Force
Note "tkinter + Tcl/Tk added"

# ------------------------------------------------------------- 4. ffmpeg ----
$FfTop = ""
if (-not $BundleFfmpeg) {
    Step "ffmpeg: fetched by setup, not bundled"
    Note "tools\fetch-ffmpeg.ps1 ships instead - pinned URL + sha256, refuses a GPL build."
    Note "The app works without it; only speed above the model cap needs it."
    Note "Pass -BundleFfmpeg to put all 147 MB inside the installer."
} else {
Step "Bundling ffmpeg (LGPL build - no GPL components)"
# The build on PATH here is gyan.dev's "full" one: --enable-gpl, --enable-x264
# and so on. Fine on your own PC, wrong to redistribute beside Apache-2.0 code.
# This is the LGPL variant of the same well-known Windows build service, and
# the SHARED one on purpose: LGPL asks that the recipient be able to replace
# the library, which separate DLLs give for free and a static link does not.
# The app only ever runs it as a child process, so nothing here links to it.
$FfmpegZip = Join-Path $Cache "ffmpeg-lgpl.zip"
$FfmpegUrl = "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-09-18-13-22/ffmpeg-n9.0.1-84-g946fcce07b-win64-lgpl-shared-9.0.zip"
# The known-good build, for the record. The tag is immutable, but BtbN can
# still replace the asset under it, so a hash mismatch here is only a
# WARNING - the licence and feature asserts below are the hard failures.
$FfmpegSha = "A2A50423B631CB51E91C2668C16A4807197C50D1F5FC56DD4516CA188A0D731F"

if ($Refresh -and (Test-Path $FfmpegZip)) { Remove-Item $FfmpegZip -Force }
if (-not (Test-Path $FfmpegZip)) {
    Note "downloading $FfmpegUrl"
    Invoke-WebRequest -Uri $FfmpegUrl -OutFile $FfmpegZip -UseBasicParsing
} else { Note "cached: $FfmpegZip" }

$got = (Get-FileHash $FfmpegZip -Algorithm SHA256).Hash
if ($got -ne $FfmpegSha) {
    Write-Warning "ffmpeg zip sha256 is $got, not the recorded $FfmpegSha (BtbN rebuilds daily). The licence and feature checks below still run."
}

$FfmpegX = Join-Path $Cache "ffmpeg-lgpl-x"
if (Test-Path $FfmpegX) { Remove-Item -LiteralPath $FfmpegX -Recurse -Force }
Expand-Archive -LiteralPath $FfmpegZip -DestinationPath $FfmpegX -Force
$FfTop = (Get-ChildItem -LiteralPath $FfmpegX -Directory | Select-Object -First 1).FullName
$FfBin = Join-Path $FfTop "bin"

$Bin = Join-Path $Payload "bin"
New-Item -ItemType Directory -Force -Path $Bin | Out-Null
# ffmpeg.exe plus the DLLs it loads. ffplay.exe (18 MB) and ffprobe.exe are
# never called by this app, so they are left behind.
Copy-Item -LiteralPath (Join-Path $FfBin "ffmpeg.exe") -Destination $Bin -Force
Get-ChildItem -LiteralPath $FfBin -Filter "*.dll" |
    ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $Bin -Force }

# Prove it is the right build, from the binary that is about to ship. A grep of
# a hopeful string is not a proof, so this runs it and reads the answer.
$Ff = Join-Path $Bin "ffmpeg.exe"
$ver = (& $Ff -hide_banner -version 2>&1 | Out-String)
if ($ver -match "--enable-gpl")     { throw "The bundled ffmpeg is a GPL build (--enable-gpl). Refusing to ship it beside Apache-2.0 code." }
if ($ver -match "--enable-nonfree") { throw "The bundled ffmpeg is a non-free build (--enable-nonfree). Refusing to ship it." }
$encoders = (& $Ff -hide_banner -encoders 2>&1 | Out-String)
$filters  = (& $Ff -hide_banner -filters  2>&1 | Out-String)
if ($filters  -notmatch "atempo")      { throw "The bundled ffmpeg has no atempo filter - app._faster needs it." }
if ($encoders -notmatch "libmp3lame")  { throw "The bundled ffmpeg has no libmp3lame - the jobs.py MP3 fallback needs it." }
if ($encoders -notmatch "pcm_f32le")   { throw "The bundled ffmpeg has no pcm_f32le - the _faster pipe needs it." }
Note (($ver -split "`n")[0].Trim())
Note "licence: no --enable-gpl, no --enable-nonfree; atempo, libmp3lame, pcm_f32le all present"
if ($FfmpegSrc) {
    Note "bin: $(SizeOf $Bin)   (the GPL build on this PC's PATH is $([math]::Round((Get-Item $FfmpegSrc).Length / 1MB)) MB on its own)"
} else { Note "bin: $(SizeOf $Bin)" }
}   # end: if ($BundleFfmpeg)

# --------------------------------------------------------- 5. nltk data -----
Step "Pre-fetching the nltk punkt_tab tokenizer"
$NltkDir = Join-Path $Payload "nltk_data"
New-Item -ItemType Directory -Force -Path $NltkDir | Out-Null
& $DevPy -c "import nltk,sys; sys.exit(0 if nltk.download('punkt_tab', download_dir=r'$NltkDir', quiet=True) else 1)"
if ($LASTEXITCODE -ne 0) { throw "nltk punkt_tab download failed - sumy would then download it on the user's machine." }
Note "downloaded: $(SizeOf $NltkDir)"

# punkt_tab arrives as 18 languages AND a copy of itself still zipped: 14.5 MB
# for a tokenizer this app asks exactly two questions of. `summarize.py`
# normalises every language it is given to `english` or `czech` - Slovak
# aliases to czech at summarize.py:76 and anything unrecognised falls to
# english at :75 - so the other sixteen can never be reached.
# `tests/test_nltk_languages_shipped.py` pins that claim against the real
# function, so this list cannot quietly stop matching the code.
$KeepLangs = @("english", "czech")
$PunktDir  = Join-Path $NltkDir "tokenizers\punkt_tab"
if (Test-Path $PunktDir) {
    Get-ChildItem -LiteralPath $PunktDir -Directory |
        Where-Object { $KeepLangs -notcontains $_.Name } |
        Remove-Item -Recurse -Force
    foreach ($lang in $KeepLangs) {
        if (-not (Test-Path (Join-Path $PunktDir $lang))) {
            throw "punkt_tab has no '$lang' folder - summarize.py asks for it by name."
        }
    }
}
# The .zip is the same data a second time; nltk prefers the unpacked folder.
Remove-Item -LiteralPath (Join-Path $NltkDir "tokenizers\punkt_tab.zip") -Force -EA SilentlyContinue
Note "nltk_data: $(SizeOf $NltkDir)   ($($KeepLangs -join ' + ') only)"

# ------------------------------------------------------------- 6. the app ---
Step "Copying the application"
Push-Location $Root
# quotepath=false + UTF-8: otherwise a non-ASCII name comes back as "...\303\272..."
# in quotes, and Test-Path stops the build on the quote character.
$prevEnc = [Console]::OutputEncoding
[Console]::OutputEncoding = [Text.Encoding]::UTF8
try { $tracked = & git -c core.quotepath=false ls-files } finally { [Console]::OutputEncoding = $prevEnc }
Pop-Location

# Dev-only paths. `installer` and `tests` are the point; the rest is plan noise.
#
# `data/` is here for a different reason and it is worth the sentence: it is
# 29 MB of word lists, frequency tables and measurement reports, and the APP
# reads exactly FIVE files out of it - `slovak.py` opens
# the two per-engine fix files `data/sk_fixes.supertonic.json` and `.diff.json` (see
# `slovak.fix_paths`), and also opens
# `data/sk_hard_words.json`, 4 KB, and `data/sk_adj_plural.json`, 53 KB, and
# `normalize.py` opens `data/sk_nouns_a.json` for the Slovak `-a` ordinal
# noun classes. Everything else is INPUT to `tools/build_sk_data.py`,
# `tools/build_sk_adj_plural.py` and `tools/build_sk_nouns.py`,
# which made those files, and `tools/` is already excluded. Shipping the
# inputs beside the output is shipping the sawdust with the table. `$KeepData`
# below is the allow-list, and `tests/test_payload_trimming.py` pins it
# against what the app really opens.
$SkipDirs  = @("tests/", "ui_qt/", "scripts/", "tools/", "gate-samples/", "installer/", "out/",
               ".omo/", ".cline/", ".kilo/", ".github/", "jobs/", "data/", "docs/evidence/")
$KeepData  = @("data/sk_hard_words.json", "data/sk_nouns_a.json", "data/sk_adj_plural.json",
               "data/sk_fixes.supertonic.json", "data/sk_fixes.supertonic.diff.json")
$SkipFiles = @("CLAUDE.md", "CLAUDE.md.bkp", "AGENTS.md", "pytest.ini", "requirements.txt", "base.txt",
               ".gitignore", ".gitattributes", "requirements-lock.txt",
               ".public-tree", ".gitleaks.toml", "CONTRIBUTING.md", "SECURITY.md",
               "check_sk_word.py", "supertonic-respelling-webui.md")

$copied = 0
foreach ($rel in $tracked) {
    if (-not $rel) { continue }
    $skip = $false
    foreach ($d in $SkipDirs)  { if ($rel.StartsWith($d))    { $skip = $true } }
    foreach ($f in $SkipFiles) { if ($rel -eq $f)            { $skip = $true } }
    if ($rel.StartsWith("zvec-grep-setup-plan")) { $skip = $true }
    # The allow-list wins over the skip: `data/` is excluded wholesale and
    # only the file the app opens is let back through.
    if ($KeepData -contains $rel) { $skip = $false }
    if ($skip) { continue }

    $src = Join-Path $Root ($rel -replace '/', '\')
    if (-not (Test-Path $src)) { continue }
    $dst = Join-Path $Payload ($rel -replace '/', '\')
    New-Item -ItemType Directory -Force -Path (Split-Path -Parent $dst) | Out-Null
    Copy-Item -LiteralPath $src -Destination $dst -Force
    $copied++
}

# window\neutralino-win_x64.exe is gitignored but the window cannot open without it.
$WinDst = Join-Path $Payload "window"
New-Item -ItemType Directory -Force -Path $WinDst | Out-Null
Get-ChildItem -LiteralPath (Join-Path $Root "window") -File |
    Where-Object { $_.Name -ne "neutralinojs.log" } |
    ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $WinDst -Force }

# NOT copied, deliberately: pronunciation.json, clipboard.json, profiles.json,
# mixes.json, history.jsonl, history\. app.seed_runtime_files() writes the
# *.default.json seeds on first run. The user's live word list is never read.
Note "$copied tracked files + the window shell"

# The ffmpeg fetcher. Shipped in BOTH modes: with -BundleFfmpeg it is the
# repair path if a DLL is ever lost, and without it, it is how ffmpeg arrives.
$Tools = Join-Path $Payload "tools"
New-Item -ItemType Directory -Force -Path $Tools | Out-Null
Copy-Item -LiteralPath (Join-Path $PSScriptRoot "fetch-ffmpeg.ps1") -Destination $Tools -Force

# A hidden launcher, so the Start-menu shortcut does not park a console window.
@'
' Starts Supertonic with no console window. The "Supertonic (console)" shortcut
' runs run.bat directly when you want to see the server output.
Set sh = CreateObject("WScript.Shell")
sh.CurrentDirectory = CreateObject("Scripting.FileSystemObject").GetParentFolderName(WScript.ScriptFullName)
sh.Run """" & sh.CurrentDirectory & "\run.bat""", 0, False
'@ | Set-Content -LiteralPath (Join-Path $Payload "start.vbs") -Encoding ascii

# Run by the uninstaller before it deletes anything. It matches on the
# executable PATH, not the process name: a plain "kill pythonw.exe" would also
# kill the copy running out of the development checkout.
@'
@echo off
powershell -NoProfile -Command "Get-Process neutralino-win_x64 -EA SilentlyContinue | Stop-Process -Force -EA SilentlyContinue; $d='%~dp0runtime'; Get-CimInstance Win32_Process | Where-Object { $_.ExecutablePath -and $_.ExecutablePath.StartsWith($d) } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -EA SilentlyContinue }"
exit /b 0
'@ | Set-Content -LiteralPath (Join-Path $Payload "uninstall-stop.cmd") -Encoding ascii

Push-Location $Root
$Version = (& git describe --tags --always 2>$null)
if (-not $Version) { $Version = (Get-Date -Format "yyyy.MM.dd") }
Pop-Location
$Version = "$Version".Trim()
"Supertonic $Version`nBuilt $(Get-Date -Format u)`nPython $PythonVersion (embedded)" |
    Set-Content -LiteralPath (Join-Path $Payload "VERSION.txt") -Encoding utf8

# --------------------------------------------------------- 7. licences -----
Step "Licences and third-party notices"
$Lic = Join-Path $Payload "licences"
New-Item -ItemType Directory -Force -Path $Lic | Out-Null
Copy-Item -LiteralPath (Join-Path $Root "LICENSE") -Destination (Join-Path $Lic "Supertonic-Apache-2.0.txt") -Force
Get-ChildItem -LiteralPath (Join-Path $PSScriptRoot "licences") -Filter "*.txt" |
    ForEach-Object { Copy-Item -LiteralPath $_.FullName -Destination $Lic -Force }
if ($FfTop) {
    Copy-Item -LiteralPath (Join-Path $FfTop "LICENSE.txt") -Destination (Join-Path $Lic "ffmpeg-LICENSE.txt") -Force
} else {
    # Not downloaded here, so tools\fetch-ffmpeg.ps1 copies it in when it runs.
    Note "ffmpeg licence travels with the fetch"
}

# The notice is generated from the payload, never typed out: a hand-kept list
# goes stale the first time a dependency moves, and a stale notice is worse
# than none, because it is a claim nobody checked.
$licOut = & (Join-Path $Runtime "python.exe") (Join-Path $PSScriptRoot "collect_licences.py") $SP $Lic
if ($LASTEXITCODE -ne 0) { throw "collect_licences.py failed." }
$licOut | ForEach-Object { Note $_ }

Set-Content -LiteralPath (Join-Path $Lic "INSTALLER-LICENSE.txt") -Encoding utf8 -Value @"
LICENCE OF THIS INSTALLER
=========================

The Supertonic source code is licensed under the Apache License 2.0
(licences\Supertonic-Apache-2.0.txt).

THIS INSTALLER IS NOT. It bundles espeak-ng and phonemizer, which are licensed
under the GNU General Public License version 3, and which the application
imports into its own process in order to pronounce Piper voices, Kokoro voices
and Slovak softening. A program that links GPL-3.0 code must itself be
distributed under the GPL-3.0, so:

  * the SOURCE CODE is Apache-2.0 - reuse it under those terms;
  * this INSTALLER, as one combined work, is GPL-3.0.

The full GPL-3.0 text is in licences\GPL-3.0.txt.

WRITTEN OFFER OF SOURCE
-----------------------
The complete corresponding source for every GPL and LGPL component here is
available from its upstream project, and on request from whoever gave you this
installer, for no more than the cost of distribution:

  espeak-ng    https://github.com/espeak-ng/espeak-ng
  phonemizer   https://github.com/bootphon/phonemizer
  ffmpeg       https://ffmpeg.org/download.html

FFMPEG
------
bin\ffmpeg.exe is an LGPL build - no GPL-licensed components. Setup downloads
it, and tools\fetch-ffmpeg.ps1 checks the sha256 and then RUNS the binary and
refuses to install it if it reports --enable-gpl or --enable-nonfree, because a
filename containing "lgpl" is a hope and not a proof.

The application runs it as a separate child process and never links to it. It
is installed as ffmpeg.exe plus separate DLLs on purpose: the LGPL asks that you
be able to replace the library, and separate DLLs give you that.

It is optional. Without it the app works, except that it cannot read faster than
the speaking model manages on its own.

PYTHON, TCL/TK
--------------
runtime\ is the CPython embeddable distribution (PSF License) with Tcl/Tk
(BSD-style) added. licences\python-packages\ holds every bundled package's own
licence file, and THIRD-PARTY.md is the summary.

MODELS AND VOICES
-----------------
No model and no voice ships in this installer. They are downloaded on first use
into %USERPROFILE%\.cache\supertonic3, each under its own licence, which the
Voices tab shows per voice.
"@

Note "licences: $(SizeOf $Lic)"

# --------------------------------------------------------- 8. smoke test ----
Step "Smoke test: does the bundled runtime import the app?"
$RtPy = Join-Path $Runtime "python.exe"
$env:NLTK_DATA   = $NltkDir
$env:TCL_LIBRARY = Join-Path $Runtime "tcl\tcl8.6"
$env:TK_LIBRARY  = Join-Path $Runtime "tcl\tk8.6"
$env:SUPERTONIC_BUILD_BUNDLES_FFMPEG = if ($BundleFfmpeg) { "1" } else { "0" }
Push-Location $Payload
# Importing `app` is the real test: it runs seed_runtime_files() at module
# level, so a pass also proves the payload seeds a fresh word list. The ffmpeg
# assert is what stops a build silently shipping without it.
& $RtPy -c @"
import onnxruntime, numpy, fastapi, tkinter, nltk, soundfile, os
print('providers:', onnxruntime.get_available_providers())
assert 'DmlExecutionProvider' in onnxruntime.get_available_providers(), 'DirectML missing'
import app, speak_clipboard, overlay, tabhook, jobs, summarize
if os.environ.get('SUPERTONIC_BUILD_BUNDLES_FFMPEG') == '1':
    assert os.path.basename(os.path.dirname(app._FFMPEG)) == 'bin', app._FFMPEG
    assert os.path.exists(app._FFMPEG), 'bundled ffmpeg missing'
else:
    assert not os.path.exists(os.path.join('bin', 'ffmpeg.exe')), \
        'bin/ffmpeg.exe is present although this build does not bundle it'
assert os.path.exists('pronunciation.json'), 'seed_runtime_files did not seed'
print('app import ok, ffmpeg wiring ok, seeds ok')
"@
$smoke = $LASTEXITCODE
Pop-Location
if ($smoke -ne 0) { throw "The bundled runtime failed its smoke test. Payload left at $Payload for inspection." }
# The seeds were written by the test above; ship the *.default.json only, so the
# installed copy seeds itself on the user's first run exactly as a repo does.
foreach ($f in @("pronunciation.json", "clipboard.json", "profiles.json", "mixes.json")) {
    $p = Join-Path $Payload $f
    if (Test-Path $p) { Remove-Item -LiteralPath $p -Force }
}
# ...and the .pyc files the smoke-test import just wrote. They are built again
# on first run, and shipping them only makes the installer bigger.
Get-ChildItem -LiteralPath $Payload -Recurse -Directory -Filter "__pycache__" -Force -EA SilentlyContinue |
    Remove-Item -Recurse -Force -EA SilentlyContinue

Write-Host "`n    payload total: $(SizeOf $Payload)" -ForegroundColor Green

# --------------------------------------------------------- 9. installer -----
if ($SkipInstaller) {
    Step "Skipped (-SkipInstaller). Test it with: $Payload\run.bat"
    return
}

Step "Building the installer with Inno Setup"
# winget installs Inno per-user by default, so LOCALAPPDATA is checked too.
$Iscc = @(
    "$env:LOCALAPPDATA\Programs\Inno Setup 6\ISCC.exe"
    "${env:ProgramFiles(x86)}\Inno Setup 6\ISCC.exe"
    "$env:ProgramFiles\Inno Setup 6\ISCC.exe"
) | Where-Object { Test-Path $_ } | Select-Object -First 1

if (-not $Iscc) {
    Write-Warning "Inno Setup is not installed on this build machine (end users never need it)."
    Write-Host   "    Install it once with:  winget install -e --id JRSoftware.InnoSetup" -ForegroundColor Yellow
    Write-Host   "    Then re-run this script. The payload is ready at $Payload" -ForegroundColor Yellow
    return
}

& $Iscc "/DAppVersion=$Version" (Join-Path $PSScriptRoot "supertonic.iss")
if ($LASTEXITCODE -ne 0) { throw "ISCC failed." }

$Out = Get-ChildItem -LiteralPath $Build -Filter "SupertonicSetup-*.exe" |
       Sort-Object LastWriteTime -Descending | Select-Object -First 1
Write-Host "`nDone: $($Out.FullName)  ($([math]::Round($Out.Length / 1MB)) MB)" -ForegroundColor Green
