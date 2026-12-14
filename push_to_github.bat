@echo off
REM One-time publish of Tarang to https://github.com/kingmask420/tarang
REM 1) On github.com (signed in as kingmask420): New repository -> name: tarang -> Public -> do NOT add README/license -> Create.
REM 2) Double-click this file. Git for Windows must be installed (https://git-scm.com/download/win).
cd /d "%~dp0"
where git >nul 2>nul || (echo Git is not installed. Get it from https://git-scm.com/download/win & pause & exit /b 1)
if exist tarang-git rmdir /s /q tarang-git
git clone -b main tarang.bundle tarang-git || (pause & exit /b 1)
cd tarang-git
git remote set-url origin https://github.com/kingmask420/tarang.git
git push -u origin main
echo.
echo Done if you see "main -> main" above. Open https://github.com/kingmask420/tarang
pause
