@echo off
setlocal
title STCray U-Net Training
cd /d "%~dp02D_colorization"
if errorlevel 1 goto :missing_project
set "STCRAY_PYTHON=%LOCALAPPDATA%\Python\pythoncore-3.14-64\python.exe"
if not exist "%STCRAY_PYTHON%" set "STCRAY_PYTHON=C:\Users\Anigma_PC\anaconda3\envs\qwen_VL\python.exe"
if not exist "%STCRAY_PYTHON%" goto :missing_python
if not exist "outputs\stcray_unet_256_01\last.pt" goto :missing_checkpoint
set "OMP_NUM_THREADS=4"
set "MKL_NUM_THREADS=4"
set "OPENBLAS_NUM_THREADS=1"
echo Resuming STCray U-Net training from the latest saved epoch.
echo Dataset checks appear first, followed by live training progress.
echo Keep this window open while training runs.
echo.
"%STCRAY_PYTHON%" -u run.py train-colors --manifest color_dataset/stcray/manifest.csv --output outputs/stcray_unet_256_01 --resume outputs/stcray_unet_256_01/last.pt --epochs 50 --device cuda
set "STCRAY_EXIT=%ERRORLEVEL%"
echo.
if "%STCRAY_EXIT%"=="0" (echo Training finished.) else (echo Training stopped with error code %STCRAY_EXIT%. The error is shown above.)
pause
exit /b %STCRAY_EXIT%

:missing_project
echo Cannot find the 2D_colorization project beside this launcher.
pause
exit /b 1

:missing_python
echo Cannot find the training Python environment: %STCRAY_PYTHON%
pause
exit /b 1

:missing_checkpoint
echo Cannot find outputs\stcray_unet_256_01\last.pt to resume training.
pause
exit /b 1
