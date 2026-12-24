@echo off
setlocal
cd /d "%~dp0"
if not exist "%~dp0.venv\Scripts\scanlate.exe" (
    echo Virtual environment ^(.venv^) not found.
    echo Run install.bat first to install Scanlate.
    pause
    exit /b 1
)
"%~dp0.venv\Scripts\scanlate.exe" ui %*
if not "%ERRORLEVEL%"=="0" pause
