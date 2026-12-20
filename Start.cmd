@echo off
setlocal
pushd "%~dp0" || exit /b 1
where py.exe >nul 2>nul
if errorlevel 1 (
    python -B -X utf8 start.py
) else (
    py -3 -B -X utf8 start.py
)
set "result=%ERRORLEVEL%"
popd
pause
exit /b %result%
