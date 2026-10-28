param(
    [Parameter(Mandatory=$true)][string]$Threat,
    [string]$XrayDir = '',
    [string]$TestDir = '',
    [string]$Pretrained = '',
    [int]$EpochsPretrained = 100,
    [int]$EpochsFresh = 150,
    [switch]$GenerateMasks,
    [switch]$SkipPrepare,
    [switch]$SkipTrain
)
$ErrorActionPreference = 'Stop'
if (-not $XrayDir) { $XrayDir = Join-Path $PSScriptRoot "${Threat}_Xray\${Threat}" }
if (-not $TestDir) { $TestDir = Join-Path $PSScriptRoot "..\CT_Volumes\${threat}-images" }
if (-not $Pretrained) { $Pretrained = Join-Path $PSScriptRoot '..\threat_colorization\outputs\region_scratch_256_seed42\final.pt' }
$cmd = @((Join-Path $PSScriptRoot 'run_pipeline.py'), '--threat', $Threat,
         '--xray-dir', $XrayDir, '--test-dir', $TestDir,
         '--pretrained', $Pretrained, '--epochs-pretrained', $EpochsPretrained, '--epochs-fresh', $EpochsFresh)
if ($GenerateMasks) { $cmd += '--generate-masks' }
if ($SkipPrepare)   { $cmd += '--skip-prepare' }
if ($SkipTrain)     { $cmd += '--skip-train' }
python @cmd
if ($LASTEXITCODE -ne 0) { throw 'Pipeline failed; see the message above.' }
