@echo off
setlocal
cd /d "%~dp0"
set "PYTHON=.venv-tracking\Scripts\python.exe"
if defined TRACKING_PYTHON set "PYTHON=%TRACKING_PYTHON%"
if not exist "%PYTHON%" set "PYTHON=python"
"%PYTHON%" -m tracking_app.check
if errorlevel 1 goto failed
"%PYTHON%" -m tracking_app
if not errorlevel 1 exit /b 0
:failed
pause
exit /b 1
