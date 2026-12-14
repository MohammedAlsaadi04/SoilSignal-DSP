@echo off
setlocal
cd /d "%~dp0"

where uv >nul 2>&1
if errorlevel 1 (
    echo Install uv from https://docs.astral.sh/uv/getting-started/installation/ and run this launcher again.
    pause
    exit /b 1
)

if not defined SOILSIGNAL_PORT set "SOILSIGNAL_PORT=5000"

uv sync --locked --no-dev
if errorlevel 1 goto failed

.venv\Scripts\soilsignal.exe serve --port "%SOILSIGNAL_PORT%" --showcase --open-browser
if errorlevel 1 goto failed
exit /b 0

:failed
echo SoilSignal could not start. Review the error above.
if not defined SOILSIGNAL_NO_PAUSE pause
exit /b 1
