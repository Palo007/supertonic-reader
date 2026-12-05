@echo off
rem Starts the Neutralino window for the web UI.
rem Kill any old window, start a new one. Useful for testing without
rem restarting the server.
rem The server does not need to be running - you'll see a WebView2 error
rem page if it is down, which is expected.
cd /d "%~dp0"

set "PORT=%SUPERTONIC_PORT%"
if "%PORT%"=="" set "PORT=7860"

rem Stop an older copy first, so we don't get duplicates.
powershell -NoProfile -Command "Get-Process neutralino-win_x64 -ErrorAction SilentlyContinue | Stop-Process -Force -ErrorAction SilentlyContinue"

rem Launch the window. The --url flag overrides the port in config.
start "" "%~dp0window\neutralino-win_x64.exe" --url=http://127.0.0.1:%PORT%/
