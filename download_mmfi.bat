@echo off
setlocal
title MM-Fi download (E04 + E03, waits for Google's daily limit)
cd /d "%~dp0"
set "VENV=%LOCALAPPDATA%\tarang-venv"
set "RAW=%~dp0..\data\mmfi_raw"
if not exist "%VENV%\Scripts\python.exe" ( py -3 -m venv "%VENV%" 2>nul || python -m venv "%VENV%" )
echo Downloading MM-Fi E04 (19.5 GB) then E03 (17.6 GB) into data\mmfi_raw - no Save dialogs.
echo If Google says the daily limit is reached, this waits and retries every 30 min by itself.
echo Leave this window open. Progress every 10 s; log: data\mmfi_raw\download_log.txt
echo.
"%VENV%\Scripts\python.exe" tools\download_mmfi.py "%RAW%" E04 E03
if errorlevel 1 ( echo. & echo Download stopped - see the messages above. & pause & exit /b 1 )
echo.
echo Downloads complete. Claude will build the training caches from the zips.
pause
