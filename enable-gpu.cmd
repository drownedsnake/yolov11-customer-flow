@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "PYEXE=python\python.exe"
if not exist "%PYEXE%" set "PYEXE=.venv\Scripts\python.exe"
if not exist "%PYEXE%" (
    echo Please run start.cmd first.
    pause
    exit /b 1
)
"%PYEXE%" -s -B setup_gpu.py
if errorlevel 1 echo GPU setup failed. CPU training remains available.
pause
