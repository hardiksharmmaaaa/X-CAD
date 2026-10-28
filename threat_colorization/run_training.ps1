param(
    [string]$Python = '',
    [int]$Epochs = 150,
    [string]$RunName = 'region_scratch_256_seed42'
)
$ErrorActionPreference = 'Stop'
if (-not $Python) {
    $regionPython = 'C:/Users/Hardik Sharma/AppData/Local/Python/pythoncore-3.14-64/python.exe'
    $Python = if (Test-Path -LiteralPath $regionPython) { $regionPython } else { 'python' }
}
$regionOutput = Join-Path $PSScriptRoot "outputs/$RunName"
& $Python (Join-Path $PSScriptRoot 'run.py') train --output $regionOutput --epochs $Epochs --device cuda
if ($LASTEXITCODE -ne 0) { throw 'Region-only training failed; see the message above.' }
