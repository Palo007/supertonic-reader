@echo off
rem Starts the clipboard reader with no window.
rem By default Ctrl+Alt+S speaks selected text or the clipboard, Ctrl+Alt+P
rem pauses, Ctrl+Alt+X stops. The "hotkeys" block in clipboard.json changes
rem them, and "enabled": false switches the reader off.
rem Running this again replaces the copy that is already there.
rem run.bat already starts this for you - use this file only on its own.
cd /d "%~dp0"

rem Same two-line Python pick as run.bat: the repo has a .venv, the packaged
rem copy has a bundled runtime\ folder instead.
set "PYW=%~dp0.venv\Scripts\pythonw.exe"
if not exist "%PYW%" set "PYW=%~dp0runtime\pythonw.exe"
if exist "%~dp0nltk_data" set "NLTK_DATA=%~dp0nltk_data"
if exist "%~dp0runtime\tcl\tcl8.6" set "TCL_LIBRARY=%~dp0runtime\tcl\tcl8.6"
if exist "%~dp0runtime\tcl\tk8.6" set "TK_LIBRARY=%~dp0runtime\tcl\tk8.6"

rem Stop an older copy first, so the hotkeys are free for this one.
powershell -NoProfile -Command "Get-CimInstance Win32_Process | Where-Object { ($_.Name -eq 'pythonw.exe' -or $_.Name -eq 'python.exe') -and $_.CommandLine -like '*speak_clipboard*' } | ForEach-Object { Stop-Process -Id $_.ProcessId -Force -ErrorAction SilentlyContinue }"

start "" "%PYW%" speak_clipboard.py
