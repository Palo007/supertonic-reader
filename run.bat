@echo off
cd /d "%~dp0"

set "PORT=%SUPERTONIC_PORT%"
if "%PORT%"=="" set "PORT=7860"

rem Which Python? The repo you develop in has a .venv. The packaged copy has a
rem bundled "runtime" folder instead and no .venv at all, so it falls through to
rem the second line. Nothing else in the repo has to know packaging exists.
set "PY=%~dp0.venv\Scripts\python.exe"
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PY%" set "PY=%~dp0runtime\python.exe"
if not exist "%PYW%" set "PYW=%~dp0runtime\pythonw.exe"

rem Bundled copies of the two things that would otherwise be downloaded on first
rem use: the sumy sentence tokenizer, and Tcl/Tk for the reading card overlay.
rem Absent in the repo, so these set nothing there.
if exist "%~dp0nltk_data" set "NLTK_DATA=%~dp0nltk_data"
if exist "%~dp0runtime\tcl\tcl8.6" set "TCL_LIBRARY=%~dp0runtime\tcl\tcl8.6"
if exist "%~dp0runtime\tcl\tk8.6" set "TK_LIBRARY=%~dp0runtime\tcl\tk8.6"

rem Stop an older server first, so this one can take the port.
powershell -NoProfile -Command "Get-NetTCPConnection -LocalPort %PORT% -State Listen -ErrorAction SilentlyContinue | Select-Object -ExpandProperty OwningProcess -Unique | ForEach-Object { Stop-Process -Id $_ -Force -ErrorAction SilentlyContinue }"

rem Wait for the old reader to really be gone first: Windows only gives a
rem hotkey back when the thread holding it has finished dying, and the new
rem reader used to lose that race, fail to grab Ctrl+Alt+S and quit on the
rem spot - leaving no hotkeys at all while the web UI looked fine.
rem The clipboard hotkeys now run as a thread of the server (app.py), so this
rem line only clears out an old separate reader that would hold the keys.
rem Set SUPERTONIC_HOTKEYS_EXTERNAL=1 to start the separate reader as before;
rem its process number is kept so we can close it again at the end. It stops
rem itself when clipboard.json says "enabled": false. Set
rem SUPERTONIC_NO_CLIPBOARD=1 to skip the hotkeys just this once.
set "CLIP_PID="
rem No pipes below on purpose - cmd mangles them inside for /f.
if not "%SUPERTONIC_NO_CLIPBOARD%"=="1" for /f %%i in ('powershell -NoProfile -Command "$old = @(); foreach ($p in Get-CimInstance Win32_Process) { if (($p.Name -eq 'pythonw.exe' -or $p.Name -eq 'python.exe') -and $p.CommandLine -like '*speak_clipboard*') { $old += $p.ProcessId } }; if ($old) { Stop-Process -Id $old -Force -ErrorAction SilentlyContinue; Wait-Process -Id $old -Timeout 10 -ErrorAction SilentlyContinue }; if ($env:SUPERTONIC_HOTKEYS_EXTERNAL -eq '1') { (Start-Process -FilePath '%PYW%' -ArgumentList 'speak_clipboard.py' -PassThru).Id }"') do set "CLIP_PID=%%i"

rem Poll server then open window (or browser if NO_WINDOW).
rem The watcher below closes the window when the server is gone. It needs
rem THREE failed probes in a row, not one: a single missed connect while the
rem server is busy synthesizing used to kill the window on its own, leaving
rem the server and the hotkeys running with no web UI at all.
rem Set SUPERTONIC_NO_WINDOW=1 to open browser instead of window (mirrors NO_CLIPBOARD).
start "" /b powershell -NoProfile -WindowStyle Hidden -Command "$port='%PORT%'; $pidFile='%TEMP%\tts-win.pid'; $deadline=(Get-Date).AddSeconds(30); $ok=$false; while ((Get-Date) -lt $deadline) { try { $r=Invoke-WebRequest -Uri ('http://127.0.0.1:'+$port+'/') -UseBasicParsing -TimeoutSec 2; if ($r.StatusCode -eq 200) { $ok=$true; break } } catch {}; Start-Sleep -Seconds 1 }; if (-not $ok) { Write-Host 'server did not answer in 30 s - window not opened'; exit }; if ($env:SUPERTONIC_NO_WINDOW -eq '1') { Start-Process ('http://127.0.0.1:'+$port+'/'); exit }; if ($env:SUPERTONIC_HOST -and $env:SUPERTONIC_HOST -notin '127.0.0.1', '0.0.0.0') { Write-Host 'window uses 127.0.0.1 regardless of SUPERTONIC_HOST' }; Get-Process neutralino-win_x64 -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue; $exe='%~dp0window\neutralino-win_x64.exe'; $p=(Start-Process -FilePath $exe -ArgumentList ('--url=http://127.0.0.1:'+$port+'/') -PassThru); $p.Id | Out-File -FilePath $pidFile -Encoding ascii; $misses=0; while ($misses -lt 3) { $up=$false; try { $c=New-Object Net.Sockets.TcpClient; if ($c.ConnectAsync('127.0.0.1',[int]$port).Wait(2000) -and $c.Connected) { $up=$true }; $c.Close() } catch {}; if ($up) { $misses=0 } else { $misses++ }; Start-Sleep -Seconds 1 }; if (Test-Path $pidFile) { $id=([string](Get-Content $pidFile -TotalCount 1 -EA SilentlyContinue)).Trim(); if ($id) { $proc=Get-Process -Id $id -ErrorAction SilentlyContinue; if ($proc -and $proc.ProcessName -like 'neutralino*') { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue } }; Remove-Item $pidFile -Force -ErrorAction SilentlyContinue }"

"%PY%" app.py

rem The server has quit. Take our own clipboard reader down with it - by number,
rem so a newer one started by a second run.bat keeps working.
if defined CLIP_PID powershell -NoProfile -Command "Stop-Process -Id %CLIP_PID% -Force -ErrorAction SilentlyContinue"
rem Window launcher pidfile %TEMP%\tts-win.pid belt-and-braces: kill only a stale neutralino process, then drop the pidfile.
powershell -NoProfile -Command "$id=([string](Get-Content '%TEMP%\tts-win.pid' -TotalCount 1 -ErrorAction SilentlyContinue)).Trim(); if ($id) { $proc=Get-Process -Id $id -ErrorAction SilentlyContinue; if ($proc -and $proc.ProcessName -like 'neutralino*') { Stop-Process -Id $id -Force -ErrorAction SilentlyContinue } }; Remove-Item '%TEMP%\tts-win.pid' -Force -ErrorAction SilentlyContinue"
