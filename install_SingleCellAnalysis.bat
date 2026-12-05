@echo off
setlocal EnableExtensions
title SingleCellAnalysis - installer
cd /d "%~dp0"

rem ==========================================================================
rem  Installs everything the CZI Group Intensity Analyzer needs into its own
rem  Python environment (folder "czi_env" next to this file), so it never
rem  clashes with other Python packages on this PC.
rem  Put this file in the same folder as the script and double-click it.
rem ==========================================================================

set "SCRIPT=SingleCellAnalysis.py"
set "ENV=%~dp0czi_env"

echo.
echo [1/6] Looking for Python 3.12, 3.11 or 3.10 ...
set "PYEXE="
for %%V in (3.12 3.11 3.10) do (
    if not defined PYEXE (
        py -%%V -c "import sys" >nul 2>&1 && set "PYEXE=py -%%V"
    )
)
if not defined PYEXE (
    python -c "import sys; sys.exit(0 if (3,10) <= sys.version_info[:2] <= (3,12) else 1)" >nul 2>&1 && set "PYEXE=python"
)
if not defined PYEXE goto :nopython
echo       Using: %PYEXE%

echo.
echo [2/6] Creating the environment in "%ENV%" ...
if exist "%ENV%\Scripts\python.exe" (
    echo       Already exists, reusing it.
) else (
    %PYEXE% -m venv "%ENV%" || goto :fail
)
set "VPY=%ENV%\Scripts\python.exe"
"%VPY%" -m pip install --upgrade pip setuptools wheel || goto :fail

echo.
echo [3/6] Installing PyTorch ...
where nvidia-smi >nul 2>&1
if errorlevel 1 goto :torch_cpu
echo       NVIDIA GPU found - installing the CUDA build so Cellpose runs on the GPU.
"%VPY%" -m pip install torch torchvision --index-url https://download.pytorch.org/whl/cu128 || goto :fail
goto :torch_done
:torch_cpu
echo       No NVIDIA GPU found - installing the CPU build. Segmentation will be slower.
"%VPY%" -m pip install torch torchvision || goto :fail
:torch_done

echo.
echo [4/6] Installing Cellpose and the other packages ...
"%VPY%" -m pip install cellpose PyQt6 aicspylibczi numpy pandas matplotlib scipy openpyxl tifffile pillow || goto :fail

echo.
echo [5/6] Checking that everything imports ...
"%VPY%" -c "import torch, cellpose, PyQt6.QtWidgets, aicspylibczi, numpy, pandas, matplotlib, scipy, openpyxl, tifffile, PIL; from importlib.metadata import version; print('      cellpose', version('cellpose'), '| torch', torch.__version__, '| GPU:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'none, using CPU')" || goto :fail

echo.
echo [6/6] Making a launcher: run_SingleCellAnalysis.bat
(
    echo @echo off
    echo cd /d "%%~dp0"
    echo "%%~dp0czi_env\Scripts\python.exe" "%%~dp0%SCRIPT%"
    echo if errorlevel 1 pause
) > "%~dp0run_SingleCellAnalysis.bat"

echo.
echo ==========================================================================
echo  Done. Start the analyzer by double-clicking run_SingleCellAnalysis.bat
echo  The script must be named %SCRIPT% and sit in this folder.
echo ==========================================================================
pause
exit /b 0

:nopython
echo.
echo  Python 3.10, 3.11 or 3.12 was not found.
echo  Install Python 3.12 from https://www.python.org/downloads/
echo  and tick "Add python.exe to PATH" during setup, then run this file again.
pause
exit /b 1

:fail
echo.
echo  Something went wrong - see the messages above.
echo  Check your internet connection and run this file again; it picks up where it left off.
pause
exit /b 1
