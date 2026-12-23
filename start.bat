@echo off
rem Starts the virtual fly. The first run installs what it needs into %USERPROFILE%\.flysim
rem (a short path on purpose: Windows cannot load some libraries from very long ones).
setlocal
cd /d "%~dp0"
rem Use the NVIDIA graphics chip when there is one
set SHIM_MCCOMPAT=0x800000001
set "ENV=%USERPROFILE%\.flysim\env"
fc /b requirements.txt "%ENV%\installed.txt" >nul 2>&1 && goto run
rem Find a Python that the packages support: 3.12 to 3.14, 64-bit
set "CHECK=import sys; sys.exit(not ((3,12) <= sys.version_info[:2] <= (3,14) and sys.maxsize > 2**32))"
set "PY="
for %%P in ("py -3.14" "py -3.13" "py -3.12" "python") do if not defined PY (
  %%~P -c "%CHECK%" >nul 2>&1 && set "PY=%%~P"
)
if not defined PY goto nopython
echo Installing what the fly needs. This takes a few minutes, only the first time...
if not exist "%ENV%\Scripts\python.exe" %PY% -m venv "%ENV%" || goto fail
"%ENV%\Scripts\python.exe" -m pip install --disable-pip-version-check -q --only-binary=:all: -r requirements.txt || goto fail
copy /y requirements.txt "%ENV%\installed.txt" >nul
:run
if "%~1"=="--install-only" exit /b 0
"%ENV%\Scripts\python.exe" run.py %*
if errorlevel 1 goto fail
exit /b 0
:fail
echo.
echo Something went wrong. The text above says what. See "If something goes wrong" in README.md,
echo or open an issue: https://github.com/nabilali7/virtual-fruit-fly/issues
pause
exit /b 1
:nopython
echo.
echo Python was not found. The fly needs Python 3.12, 3.13 or 3.14 (64-bit).
echo Get it from https://www.python.org/downloads/windows/ and start this again.
pause
exit /b 1
