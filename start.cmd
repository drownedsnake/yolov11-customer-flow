@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
if exist "python\python.exe" goto portable
if exist ".venv\Scripts\python.exe" goto source
py -3.12 -m venv .venv
if errorlevel 1 goto needpython
:source
if not exist ".venv\flow26-train-v1.ready" (
    ".venv\Scripts\python.exe" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
    if errorlevel 1 goto failed
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    type nul > ".venv\flow26-train-v1.ready"
)
if not exist "models\flow26n-person.onnx" (
    ".venv\Scripts\python.exe" prepare_model.py
    if errorlevel 1 goto failed
)
if not exist "models\yolo26n.pt" (
    ".venv\Scripts\python.exe" train_local.py --prepare
    if errorlevel 1 goto failed
)
".venv\Scripts\python.exe" -s local_app.py
if errorlevel 1 goto failed
exit /b 0
:portable
set "TCL_LIBRARY=%CD%\python\tcl\tcl8.6"
set "TK_LIBRARY=%CD%\python\tcl\tk8.6"
"python\python.exe" -s -B local_app.py
if errorlevel 1 goto failed
exit /b 0
:needpython
echo Please install Python 3.12 x64 with Tk and the py launcher or use the Windows portable build.
:failed
echo Could not start Flow26. See the message above.
pause
exit /b 1
