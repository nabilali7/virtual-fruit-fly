@echo off
rem Starts the virtual fly. The first run installs what it needs into .venv
cd /d "%~dp0"
rem Use the NVIDIA graphics chip when there is one
set SHIM_MCCOMPAT=0x800000001
if exist .venv\ready.txt goto run
echo First run: installing, this takes a few minutes...
py -3 -m venv .venv || goto fail
.venv\Scripts\python.exe -m pip install --only-binary=:all: -r requirements.txt || goto fail
echo ok> .venv\ready.txt
:run
.venv\Scripts\python.exe run.py %*
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo Something went wrong. Copy the text above and send it to Claude.
pause
exit /b 1
