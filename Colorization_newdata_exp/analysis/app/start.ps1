param([string]$Python = $env:COLORIZATION_PYTHON, [int]$Port = 8000)
$ErrorActionPreference = 'Stop'
Set-Location -LiteralPath $PSScriptRoot
if (-not $Python) {
    $candidate = Join-Path $env:LOCALAPPDATA 'Python\pythoncore-3.14-64\python.exe'
    $Python = if (Test-Path -LiteralPath $candidate) { $candidate } else { 'python' }
}
& $Python -B -c 'import torch, fastapi, uvicorn, cv2, PIL, numpy, multipart'
if ($LASTEXITCODE -ne 0) { throw 'Select an environment with the dependencies in requirements.txt using -Python.' }
if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'dist\index.html'))) {
    if (-not (Test-Path -LiteralPath (Join-Path $PSScriptRoot 'node_modules'))) {
        & npm.cmd ci --no-audit --no-fund
        if ($LASTEXITCODE -ne 0) { throw 'Frontend dependency installation failed.' }
    }
    & npm.cmd run build
    if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
}
Write-Host "Baggage Studio: http://127.0.0.1:$Port"
& $Python -B serve.py --port $Port
