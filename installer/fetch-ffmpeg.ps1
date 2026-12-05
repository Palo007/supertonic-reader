<#
.SYNOPSIS
    Downloads the LGPL ffmpeg build this app uses and installs it into <app>\bin.

.DESCRIPTION
    Shipped to <app>\tools\fetch-ffmpeg.ps1 and run once by the installer. It is
    also the "Download or repair ffmpeg" Start-menu item, because a declined or
    failed download must never be permanent.

    Why ffmpeg is a download and not part of the installer: the smallest
    licence-clean build is 147 MB on disk for a 0.5 MB ffmpeg.exe - the rest is
    avcodec (86 MB), avfilter and avformat. It buys exactly one feature,
    `atempo` in `app._faster`: speed above an engine's own `model_speed_limit`,
    which is 1.5 for supertonic and kokoro and 1.0 for piper (it declares
    `handles_speed=False`, so ffmpeg does all of its speed). Ask for more
    without it and `_faster` keeps the engine's own pace instead. Everything
    else works, MP3 jobs included: the bundled libsndfile writes
    MPEG_LAYER_III itself.

    Three rules, the same ones `downloads.py` follows for models:

      * the URL is VERSION-PINNED to an immutable BtbN autobuild tag, not to
        the `latest` release, whose assets are rebuilt daily - a `latest` URL
        plus a checksum is a check that fails every day;
      * the sha256 is verified BEFORE anything is installed;
      * SUPERTONIC_OFFLINE=1 refuses to touch the network at all.

    And one of its own: it refuses to install a GPL build. It runs the
    downloaded binary and reads the answer, because a filename containing
    "lgpl" is a hope, not a proof.

    NO MODULE CMDLETS. Not Invoke-WebRequest, Get-FileHash or Expand-Archive.
    The installer runs this with whatever environment launched setup, and a
    PSModulePath pointing at another PowerShell's modules makes Windows
    PowerShell 5.1 unable to find its OWN - which is exactly how this failed the
    first time, silently, because the run was hidden. Everything below is .NET,
    which cannot be taken away, and every line is written to
    <app>\ffmpeg-fetch.log so a hidden run can still be read afterwards.

.EXAMPLE
    powershell -ExecutionPolicy Bypass -File tools\fetch-ffmpeg.ps1
    powershell -ExecutionPolicy Bypass -File tools\fetch-ffmpeg.ps1 -Force
#>
[CmdletBinding()]
param(
    # Re-download and reinstall even if <app>\bin\ffmpeg.exe is already there.
    [switch] $Force,
    # Where to install. Defaults to <app>\bin, one level up from this script.
    [string] $Dest = "",
    # Use this already-downloaded zip instead of fetching one.
    [string] $Zip = ""
)

$ErrorActionPreference = "Stop"

# Pinned to an immutable autobuild tag. To move it: pick a newer `autobuild-*`
# release from github.com/BtbN/FFmpeg-Builds, take the `win64-lgpl-shared`
# asset, and update all three lines.
$URL = "https://github.com/BtbN/FFmpeg-Builds/releases/download/autobuild-2026-09-18-13-22/ffmpeg-n9.0.1-84-g946fcce07b-win64-lgpl-shared-9.0.zip"
$SHA = "A2A50423B631CB51E91C2668C16A4807197C50D1F5FC56DD4516CA188A0D731F"
$MB  = 73

$App = Split-Path -Parent $PSScriptRoot
if (-not $Dest) { $Dest = Join-Path $App "bin" }
$Exe = Join-Path $Dest "ffmpeg.exe"
$LogFile = Join-Path $App "ffmpeg-fetch.log"

function Say($t) {
    $line = "{0}  {1}" -f (Get-Date -Format "yyyy-MM-dd HH:mm:ss"), $t
    Write-Output $t
    try { [System.IO.File]::AppendAllText($LogFile, $line + "`r`n") } catch { }
}
function Fail($t) { Say "ffmpeg NOT installed: $t"; exit 1 }

function Sha256OfFile($path) {
    $algo = [System.Security.Cryptography.SHA256]::Create()
    $fs = [System.IO.File]::OpenRead($path)
    try { $bytes = $algo.ComputeHash($fs) } finally { $fs.Dispose(); $algo.Dispose() }
    ($bytes | ForEach-Object { $_.ToString("X2") }) -join ""
}

Say "--- fetch-ffmpeg starting (Force=$Force, PSVersion=$($PSVersionTable.PSVersion)) ---"

if ((Test-Path $Exe) -and -not $Force) {
    Say "ffmpeg is already installed at $Exe. Pass -Force to replace it."
    exit 0
}

# The app can fetch ffmpeg for itself now (`ffmpeg_setup.py`, the Download
# button beside the speed cap), and it installs into the shared cache that the
# development copy and every installed copy share. If it is already there,
# pulling a second 73 MB into this folder buys nothing: `_resolve_ffmpeg()`
# looks in <app>\bin FIRST and that cache SECOND, so either one answers. This
# is the same courtesy `_ffmpeg_candidates()` does - nobody is offered a
# download for something they already have.
$Cache = Join-Path $env:USERPROFILE ".cache\supertonic3\ffmpeg\bin\ffmpeg.exe"
if ((Test-Path $Cache) -and -not $Force) {
    Say "ffmpeg is already installed in the shared cache at $Cache. Nothing to download."
    exit 0
}

if ($env:SUPERTONIC_OFFLINE -eq "1" -and -not $Zip) {
    Fail "SUPERTONIC_OFFLINE=1 is set, so nothing was downloaded. Unset it and run this again."
}

$tmp = Join-Path ([System.IO.Path]::GetTempPath()) ("supertonic-ffmpeg-" + [guid]::NewGuid().ToString("N").Substring(0, 8))
[void][System.IO.Directory]::CreateDirectory($tmp)
try {
    if ($Zip) {
        if (-not (Test-Path $Zip)) { Fail "-Zip '$Zip' does not exist." }
        $zipPath = $Zip
    } else {
        $zipPath = Join-Path $tmp "ffmpeg.zip"
        $part    = "$zipPath.part"
        Say "Downloading ffmpeg ($MB MB, LGPL build) from $URL"
        try {
            # TLS 1.2 has to be asked for on Windows PowerShell 5.1; the default
            # protocol list there still leads with SSL3/TLS1.0, which GitHub refuses.
            [System.Net.ServicePointManager]::SecurityProtocol =
                [System.Net.SecurityProtocolType]::Tls12
            $wc = New-Object System.Net.WebClient
            # .part first, then rename: a half-finished file can never be
            # mistaken for a complete one, the stance downloads.py takes.
            $wc.DownloadFile($URL, $part)
            $wc.Dispose()
            [System.IO.File]::Delete($zipPath)
            [System.IO.File]::Move($part, $zipPath)
        } catch {
            Fail "the download failed ($($_.Exception.Message)). Top speed stays 1.5x for Supertonic and Kokoro voices and 1.0x for Piper voices until you run this again."
        }
    }

    $got = Sha256OfFile $zipPath
    if ($got -ne $SHA) { Fail "checksum mismatch. Expected $SHA, got $got. Nothing was installed." }
    Say "Checksum ok."

    $x = Join-Path $tmp "x"
    Add-Type -AssemblyName System.IO.Compression.FileSystem
    [System.IO.Compression.ZipFile]::ExtractToDirectory($zipPath, $x)
    $top = [System.IO.Directory]::GetDirectories($x) | Select-Object -First 1
    if (-not $top) { Fail "the archive has no top-level folder." }
    $bin = Join-Path $top "bin"
    $src = Join-Path $bin "ffmpeg.exe"
    if (-not (Test-Path $src)) { Fail "the archive has no bin\ffmpeg.exe." }

    # Run it and read the answer. A filename with "lgpl" in it proves nothing.
    $ver = (& $src -hide_banner -version 2>&1 | Out-String)
    if ($ver -match "--enable-gpl")     { Fail "that build is GPL (--enable-gpl). Refusing to install it." }
    if ($ver -match "--enable-nonfree") { Fail "that build is non-free (--enable-nonfree). Refusing to install it." }
    $filters = (& $src -hide_banner -filters 2>&1 | Out-String)
    if ($filters -notmatch "atempo") { Fail "that build has no atempo filter, which is the only reason to install it." }
    Say "Licence ok: no --enable-gpl, no --enable-nonfree. atempo present."

    [void][System.IO.Directory]::CreateDirectory($Dest)
    # ffmpeg.exe plus the DLLs it loads. ffplay.exe (18 MB) and ffprobe.exe are
    # never called by this app, so they stay behind.
    [System.IO.File]::Copy($src, $Exe, $true)
    foreach ($dll in [System.IO.Directory]::GetFiles($bin, "*.dll")) {
        [System.IO.File]::Copy($dll, (Join-Path $Dest ([System.IO.Path]::GetFileName($dll))), $true)
    }

    # Its licence has to travel with it.
    $licSrc = Join-Path $top "LICENSE.txt"
    if (Test-Path $licSrc) {
        $lic = Join-Path $App "licences"
        [void][System.IO.Directory]::CreateDirectory($lic)
        [System.IO.File]::Copy($licSrc, (Join-Path $lic "ffmpeg-LICENSE.txt"), $true)
    }

    $total = 0
    foreach ($f in [System.IO.Directory]::GetFiles($Dest)) { $total += (New-Object System.IO.FileInfo $f).Length }
    Say ("ffmpeg installed to {0} ({1} MB). {2}" -f $Dest, [math]::Round($total / 1MB), (($ver -split "`n")[0]).Trim())
    exit 0
}
finally {
    try { [System.IO.Directory]::Delete($tmp, $true) } catch { }
}
