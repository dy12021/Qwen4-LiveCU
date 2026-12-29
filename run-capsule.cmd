@echo off
setlocal
pushd "%~dp0"
set "NODE_OPTIONS="
set "NODE_PATH="
set "ELECTRON_RUN_AS_NODE="
if not exist ".venv\Scripts\python.exe" goto missing
if not exist "runtime\electron-v45.5.0\electron.exe" goto setup
if /i "%~1"=="--choose" (
    start "" /D "%~dp0" "%~dp0runtime\electron-v45.5.0\electron.exe" "%~dp0frontend" --choose
) else (
    start "" /D "%~dp0" "%~dp0runtime\electron-v45.5.0\electron.exe" "%~dp0frontend"
)
popd
exit /b 0
:setup
echo Install the optional desktop runtime once with:
echo .venv\Scripts\python.exe scripts\setup_capsule.py
goto done
:missing
echo Local Python environment missing. See REPRODUCE.md.
:done
pause
popd
exit /b 1
