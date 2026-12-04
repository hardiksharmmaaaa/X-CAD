param([string]$Python = $env:COLORIZATION_PYTHON, [switch]$Build)
$ErrorActionPreference = 'Stop'
$projectRoot = $PSScriptRoot
$frontendRoot = Join-Path $projectRoot 'frontend'
$logRoot = Join-Path $projectRoot '.web-logs'
New-Item -ItemType Directory -Force -Path $logRoot | Out-Null

if (-not $Python) {
    $candidates = @(
        (Join-Path $env:LOCALAPPDATA 'Python/pythoncore-3.14-64/python.exe'),
        (Get-Command python -ErrorAction SilentlyContinue).Source
    )
    foreach ($candidate in $candidates) {
        if ($candidate -and (Test-Path -LiteralPath $candidate)) {
            & $candidate -B -c 'import torch, fastapi, uvicorn, multipart' 2>$null
            if ($LASTEXITCODE -eq 0) { $Python = $candidate; break }
        }
    }
}
if (-not $Python) { throw 'Set COLORIZATION_PYTHON or pass -Python with an interpreter containing backend/requirements.txt.' }
& $Python -B -c 'import torch, fastapi, uvicorn, multipart'
if ($LASTEXITCODE -ne 0) { throw 'The selected Python is missing backend dependencies.' }
$node = (Get-Command node -ErrorAction Stop).Source
if (-not (Test-Path -LiteralPath (Join-Path $frontendRoot 'node_modules/next/dist/bin/next'))) {
    throw 'Run npm ci inside frontend first.'
}
if ($Build -or -not (Test-Path -LiteralPath (Join-Path $frontendRoot '.next-production/BUILD_ID'))) {
    Push-Location $frontendRoot
    try {
        & npm.cmd run build
        if ($LASTEXITCODE -ne 0) { throw 'Frontend build failed.' }
    } finally { Pop-Location }
}

function Test-WebReady([string]$Url) {
    try { return (Invoke-WebRequest -UseBasicParsing -Uri $Url -TimeoutSec 3).StatusCode -eq 200 }
    catch { return $false }
}

if (-not (Test-WebReady 'http://127.0.0.1:8000/health')) {
    $backendProcess = Start-Process -FilePath $Python -ArgumentList '-B -m uvicorn app.main:app --host 127.0.0.1 --port 8000' `
        -WorkingDirectory (Join-Path $projectRoot 'backend') -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logRoot 'backend.log') -RedirectStandardError (Join-Path $logRoot 'backend-error.log')
    $backendProcess.Id | Set-Content (Join-Path $logRoot 'backend.pid')
}
if (-not (Test-WebReady 'http://127.0.0.1:3000')) {
    $env:API_BASE_URL = 'http://127.0.0.1:8000'
    $env:HOSTNAME = '127.0.0.1'
    $env:PORT = '3000'
    $standaloneSource = Join-Path $frontendRoot '.next-production/standalone'
    $standalone = Join-Path $logRoot ('runtime-' + (Get-Date -Format 'yyyyMMdd-HHmmss'))
    New-Item -ItemType Directory -Path $standalone | Out-Null
    Get-ChildItem -LiteralPath $standaloneSource -Force | ForEach-Object {
        Copy-Item -LiteralPath $_.FullName -Destination $standalone -Recurse -Force
    }
    Copy-Item -LiteralPath (Join-Path $frontendRoot 'public') -Destination $standalone -Recurse -Force
    Copy-Item -LiteralPath (Join-Path $frontendRoot '.next-production/static') -Destination (Join-Path $standalone '.next-production') -Recurse -Force
    $frontendProcess = Start-Process -FilePath $node -ArgumentList 'server.js' `
        -WorkingDirectory $standalone -WindowStyle Hidden -PassThru `
        -RedirectStandardOutput (Join-Path $logRoot 'frontend.log') -RedirectStandardError (Join-Path $logRoot 'frontend-error.log')
    $frontendProcess.Id | Set-Content (Join-Path $logRoot 'frontend.pid')
}
for ($attempt = 0; $attempt -lt 20; $attempt++) {
    if ((Test-WebReady 'http://127.0.0.1:3000/api/health') -and (Test-WebReady 'http://127.0.0.1:3000')) {
        Write-Output 'X-CAD is running: http://localhost:3000'
        Write-Output "Logs: $logRoot"
        exit 0
    }
    Start-Sleep -Seconds 1
}
throw "Startup did not complete. Inspect logs in $logRoot."
