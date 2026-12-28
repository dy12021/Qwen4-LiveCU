@echo off
setlocal
pushd "%~dp0"
if not exist ".venv\Scripts\pythonw.exe" goto :missing
start "" /D "%~dp0" "%~dp0.venv\Scripts\pythonw.exe" -B -X utf8 "%~dp0app.py"
popd
exit /b 0
:missing
echo Local Python runtime is missing. See README.md.
pause
popd
exit /b 1
