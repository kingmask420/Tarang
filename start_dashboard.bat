@echo off
setlocal
title Tarang dashboard
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\tarang-venv"
if not exist "%VENV%\Scripts\python.exe" (
  echo [1/3] Creating a Python environment in %VENV% ...
  py -3 -m venv "%VENV%" 2>nul || python -m venv "%VENV%"
)
if not exist "%VENV%\Scripts\python.exe" (
  echo Could not create a Python environment. Is Python 3.10+ installed?
  pause & exit /b 1
)
echo [2/3] Installing Tarang (first run takes a minute) ...
"%VENV%\Scripts\python.exe" -m pip install -q --upgrade pip
"%VENV%\Scripts\python.exe" -m pip install -q -e .
if errorlevel 1 ( echo pip install failed & pause & exit /b 1 )
echo [3/3] Starting the server - the dashboard opens in your browser in a few seconds.
echo        Keep this window open; close it to stop the server.
start "" cmd /c "timeout /t 6 /nobreak >nul & start http://127.0.0.1:8000"
set "CFG=configs\demo_sim.yaml"
if exist "..\data\mmfi\E01" if "%1"=="mmfi" (
  "%VENV%\Scripts\tarang.exe" serve --mmfi ..\data\mmfi --envs E01 E04
  goto :end
)
"%VENV%\Scripts\tarang.exe" serve --config %CFG%
:end
pause
