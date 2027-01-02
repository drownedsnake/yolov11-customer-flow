@echo off
setlocal
cd /d "%~dp0"
set "PYTHONHOME="
set "PYTHONPATH="
set "PYTHONUTF8=1"
set "ORT_DISABLE_TELEMETRY=1"
if exist "python\python.exe" goto portable
if exist "Flow26.exe" goto incomplete
if exist ".venv\Scripts\python.exe" goto source
py -3.12 -m venv .venv
if errorlevel 1 goto needpython
:source
if not exist ".venv\flow26-train-v2.ready" (
    ".venv\Scripts\python.exe" -m pip install torch==2.9.1 torchvision==0.24.1 --index-url https://download.pytorch.org/whl/cpu
    if errorlevel 1 goto failed
    ".venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 goto failed
    type nul > ".venv\flow26-train-v2.ready"
)
if not exist "models\flow26n-person.onnx" (
    ".venv\Scripts\python.exe" prepare_model.py
    if errorlevel 1 goto failed
)
if not exist "models\yolo26s.onnx" (
    ".venv\Scripts\python.exe" -c "from prepare_alternates import export_yolo; export_yolo()"
    if errorlevel 1 goto failed
)
if not exist "models\person-attributes.onnx" (
    ".venv\Scripts\python.exe" prepare_attributes.py
    if errorlevel 1 goto failed
)
if not exist "models\orientation.onnx" (
    ".venv\Scripts\python.exe" prepare_orientation.py
    if errorlevel 1 goto failed
)
if not exist "models\yolo26n.pt" (
    ".venv\Scripts\python.exe" train_local.py --prepare
    if errorlevel 1 goto failed
)
if not exist "gpu\torch\lib\torch_cuda.dll" if exist "%SystemRoot%\System32\nvcuda.dll" if not exist ".venv\cuda-attempted" (
    ".venv\Scripts\python.exe" -s -B setup_gpu.py
    if errorlevel 1 echo Could not set up CUDA for this source build. CPU training is available.
    type nul > ".venv\cuda-attempted"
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
:incomplete
echo Please extract the entire portable ZIP to a local folder.
goto failed
:needpython
echo Please install Python 3.12 x64 with Tk and the py launcher or use the Windows portable build.
:failed
echo Could not start Flow26. See the message above.
pause
exit /b 1
