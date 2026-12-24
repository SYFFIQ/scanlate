@echo off
setlocal
cd /d "%~dp0"
if exist "%~dp0.venv\Scripts\scanlate-gui.exe" (
    start "" "%~dp0.venv\Scripts\scanlate-gui.exe" %*
    exit /b 0
)
if exist "%~dp0.venv\Scripts\pythonw.exe" (
    start "" "%~dp0.venv\Scripts\pythonw.exe" -m scanlation.cli gui %*
    exit /b 0
)
echo Virtual environment (.venv) not found.
echo Run install.bat first to install Scanlate.
pause
exit /b 1
