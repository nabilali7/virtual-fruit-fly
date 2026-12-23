@echo off
rem Starts the virtual fly. The first run installs what it needs into %USERPROFILE%\.flysim
rem (a short path on purpose: Windows cannot load some libraries from very long ones).
setlocal
cd /d "%~dp0"
rem Use the NVIDIA graphics chip when there is one
set SHIM_MCCOMPAT=0x800000001
set "ENV=%USERPROFILE%\.flysim\env"
fc /b requirements.txt "%ENV%\installed.txt" >nul 2>&1 && goto run
echo Installing what the fly needs. This takes a few minutes, only the first time...
if not exist "%ENV%\Scripts\python.exe" py -3 -m venv "%ENV%" || goto fail
"%ENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -q --only-binary=:all: -r requirements.txt || goto fail
copy /y requirements.txt "%ENV%\installed.txt" >nul
:run
if "%~1"=="--install-only" exit /b 0
"%ENV%\Scripts\python.exe" run.py %*
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo Something went wrong. Copy the text above and send it to Claude.
pause
exit /b 1
