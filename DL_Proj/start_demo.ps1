param([string]$Python = $env:COLORIZATION_PYTHON, [int]$Port = 8000)
$ErrorActionPreference = 'Stop'
$scratch = Join-Path $PSScriptRoot '.demo_tmp'
New-Item -ItemType Directory -Force -Path $scratch | Out-Null
$env:TEMP = $scratch
$env:TMP = $scratch
$env:npm_config_cache = Join-Path $scratch 'npm-cache'
if (-not $Python) {
    $candidate = 'C:\Users\Hardik Sharma\AppData\Local\Python\pythoncore-3.14-64\python.exe'
    $Python = if (Test-Path -LiteralPath $candidate) { $candidate } else { 'python' }
}
$app = Join-Path (Split-Path $PSScriptRoot -Parent) 'Colorization_newdata_exp\analysis\app\start.ps1'
& $app -Python $Python -Port $Port
