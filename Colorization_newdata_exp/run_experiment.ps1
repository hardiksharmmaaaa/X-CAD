param([string]$Python = $env:COLORIZATION_PYTHON)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
$env:TEMP=Join-Path $PSScriptRoot 'temp'
$env:TMP=$env:TEMP
$env:PYTHONDONTWRITEBYTECODE='1'
$env:OMP_NUM_THREADS='4'
$env:MKL_NUM_THREADS='4'
$env:OPENBLAS_NUM_THREADS='1'
$env:CUDA_CACHE_PATH=Join-Path $env:TEMP 'cuda'
$env:TORCH_HOME=Join-Path $env:TEMP 'torch'
$env:XDG_CACHE_HOME=Join-Path $env:TEMP 'cache'
if (-not $Python) {
    $localPython = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
    $Python = if (Test-Path -LiteralPath $localPython) { $localPython } else { 'python' }
}
$knifePython = $Python
New-Item -ItemType Directory -Force -Path $env:TEMP | Out-Null
& $knifePython -c 'import torch, numpy, PIL'
if ($LASTEXITCODE -ne 0) { throw 'Select a Python environment with PyTorch using -Python or COLORIZATION_PYTHON.' }
& $knifePython -u run.py train-colors --manifest color_dataset/knife_manifest.csv --output outputs/knife_scratch_256_seed42 --epochs 150 --size 256 --batch-size 8 --base-channels 32 --learning-rate 0.0003 --weight-decay 0.0001 --workers 0 --seed 42 --augment --amp --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Training failed' }
& $knifePython -u run.py evaluate-colors --manifest color_dataset/knife_manifest.csv --checkpoint outputs/knife_scratch_256_seed42/best.pt --split test --examples 8 --output outputs/knife_scratch_test --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Evaluation failed' }
& $knifePython summarize_experiment.py
