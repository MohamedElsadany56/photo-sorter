@echo off
setlocal
cd /d "%~dp0"
set "LOG=%~dp0install_log.txt"
echo Install started %date% %time% > "%LOG%"
echo.
echo ==== Photo sorter setup (keep this window open; takes 10-30 min) ====
echo.

echo [1/5] Looking for Python 3.10 - 3.13...
call :findpy
if not defined PY (
  echo       No suitable Python found - downloading Python 3.11 from python.org...
  echo STEP download-python >> "%LOG%"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest 'https://www.python.org/ftp/python/3.11.9/python-3.11.9-amd64.exe' -OutFile \"$env:TEMP\python-3.11.9-amd64.exe\"" >> "%LOG%" 2>&1
  if exist "%TEMP%\python-3.11.9-amd64.exe" (
    echo       Installing Python 3.11 for your user account...
    start "" /wait "%TEMP%\python-3.11.9-amd64.exe" /quiet InstallAllUsers=0 Include_launcher=1 PrependPath=0 Include_test=0
  )
  call :findpy
)
if not defined PY (
  echo ERROR: could not find or install Python. >> "%LOG%"
  echo ERROR: could not find or install Python. See install_log.txt
  goto :end
)
echo       Using: %PY%
echo PY=%PY% >> "%LOG%"
%PY% --version >> "%LOG%" 2>&1

echo [2/5] Creating a private Python environment in the venv folder...
if not exist "venv\Scripts\python.exe" %PY% -m venv venv >> "%LOG%" 2>&1
set VPY="%~dp0venv\Scripts\python.exe"
if not exist "venv\Scripts\python.exe" (
  echo ERROR: venv creation failed >> "%LOG%"
  echo ERROR: could not create the environment. See install_log.txt
  goto :end
)
%VPY% -m pip install --upgrade pip wheel setuptools >> "%LOG%" 2>&1

echo [3/5] Installing PyTorch with CUDA - about 2.5 GB download...
echo STEP torch >> "%LOG%"
%VPY% -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu124 >> "%LOG%" 2>&1
if errorlevel 1 (
  echo ERROR: PyTorch install failed >> "%LOG%"
  echo ERROR: PyTorch install failed. See install_log.txt
  goto :end
)

echo [4/5] Installing face + image model libraries...
echo STEP libs >> "%LOG%"
%VPY% -m pip install -r requirements.txt >> "%LOG%" 2>&1
%VPY% -c "import insightface" >nul 2>&1
if errorlevel 1 (
  echo       insightface needs the Microsoft C++ Build Tools - downloading them from Microsoft...
  echo STEP build-tools >> "%LOG%"
  powershell -NoProfile -ExecutionPolicy Bypass -Command "$ProgressPreference='SilentlyContinue'; Invoke-WebRequest 'https://aka.ms/vs/17/release/vs_BuildTools.exe' -OutFile \"$env:TEMP\vs_BuildTools.exe\"" >> "%LOG%" 2>&1
  echo       ** Windows will ask for admin permission: please click YES. **
  echo       The Build Tools installer shows its own progress - several minutes.
  start "" /wait "%TEMP%\vs_BuildTools.exe" --passive --wait --norestart --add Microsoft.VisualStudio.Workload.VCTools --includeRecommended
  echo       Retrying...
  %VPY% -m pip install -r requirements.txt >> "%LOG%" 2>&1
)
%VPY% -c "import insightface" >nul 2>&1
if errorlevel 1 (
  echo ERROR: insightface install failed >> "%LOG%"
  echo ERROR: insightface could not be installed. See install_log.txt
  goto :end
)

rem insightface pulls in the CPU-only "onnxruntime", which hides the GPU build.
rem Remove it and reinstall onnxruntime-gpu so face detection runs on the GPU.
echo STEP onnxruntime-gpu >> "%LOG%"
%VPY% -m pip uninstall -y onnxruntime >> "%LOG%" 2>&1
%VPY% -m pip install --force-reinstall --no-deps onnxruntime-gpu >> "%LOG%" 2>&1

echo [5/5] Checking the graphics card...
echo STEP check >> "%LOG%"
%VPY% -c "import torch, onnxruntime as ort, insightface, open_clip; print('PyTorch CUDA:', torch.cuda.is_available(), torch.cuda.get_device_name(0) if torch.cuda.is_available() else '(no NVIDIA GPU found - will use CPU)'); print('Face model GPU:', 'CUDAExecutionProvider' in ort.get_available_providers())" > check.txt 2>&1
type check.txt
type check.txt >> "%LOG%"
del check.txt
echo INSTALL_OK >> "%LOG%"
echo.
echo ==== Setup finished. Put your photos in the "photos" folder and double-click run_sort.bat ====
goto :end

:findpy
set PY=
for %%V in (3.11 3.12 3.10 3.13) do (
  if not defined PY (
    py -%%V -c "import sys" >nul 2>&1 && set PY=py -%%V
  )
)
for %%V in (311 312 310 313) do (
  if not defined PY if exist "%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe" set PY="%LOCALAPPDATA%\Programs\Python\Python%%V\python.exe"
  if not defined PY if exist "%ProgramFiles%\Python%%V\python.exe" set PY="%ProgramFiles%\Python%%V\python.exe"
)
if not defined PY (
  python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,13) else 1)" >nul 2>&1 && set PY=python
)
exit /b

:end
echo INSTALL_END >> "%LOG%"
echo.
pause
