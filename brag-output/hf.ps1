param([Parameter(ValueFromRemainingArguments=$true)][string[]]$CliArgs)
$ErrorActionPreference = 'Stop'
$encoderBin = 'C:\Users\Hardik Sharma\AppData\Local\Microsoft\WinGet\Packages\Gyan.FFmpeg_Microsoft.Winget.Source_8wekyb3d8bbwe\ffmpeg-9.0.2-full_build\bin'
$env:PATH = $encoderBin + ';' + $env:PATH
$env:HYPERFRAMES_BROWSER_PATH = 'C:\Program Files\Google\Chrome\Application\chrome.exe'
Set-Location -LiteralPath (Join-Path $PSScriptRoot 'composition')
& node 'C:\Users\Hardik Sharma\AppData\Local\npm-cache\_npx\702923228c2ce1e6\node_modules\hyperframes\bin\hyperframes.mjs' @CliArgs
exit $LASTEXITCODE
