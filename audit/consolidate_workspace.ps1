$ErrorActionPreference = 'Stop'
$workspace = [IO.Path]::GetFullPath('D:\2D_Colorization')
$destinationRoot = [IO.Path]::GetFullPath((Join-Path $workspace 'X-CAD'))
$record = [Collections.Generic.List[object]]::new()
$recovery = [Collections.Generic.List[object]]::new()

function Assert-WorkspacePath([string]$Path) {
    $absolute = [IO.Path]::GetFullPath($Path)
    if (-not $absolute.StartsWith($workspace + '\', [StringComparison]::OrdinalIgnoreCase)) {
        throw "Path is outside the workspace: $absolute"
    }
    if ($absolute -match '\\.git(\\|$)' -or $absolute -match '\\.agents(\\|$)') {
        throw "Protected metadata path: $absolute"
    }
    return $absolute
}

function Merge-Into([string]$Source, [string]$Destination) {
    $sourcePath = Assert-WorkspacePath $Source
    $destinationPath = Assert-WorkspacePath $Destination
    $item = Get-Item -LiteralPath $sourcePath -Force
    if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Refusing reparse point: $sourcePath" }
    if (-not (Test-Path -LiteralPath $destinationPath)) {
        Move-Item -LiteralPath $sourcePath -Destination $destinationPath
        $record.Add(@{action='move'; source=$sourcePath; destination=$destinationPath})
        return
    }
    $target = Get-Item -LiteralPath $destinationPath -Force
    if ($item.PSIsContainer -ne $target.PSIsContainer) { throw "File/directory conflict: $sourcePath" }
    if ($item.PSIsContainer) {
        foreach ($child in @(Get-ChildItem -LiteralPath $sourcePath -Force)) {
            Merge-Into $child.FullName (Join-Path $destinationPath $child.Name)
        }
        # No recursive deletion: the directory must be empty after its children are merged.
        if (@(Get-ChildItem -LiteralPath $sourcePath -Force).Count -ne 0) { throw "Source is not empty: $sourcePath" }
        Remove-Item -LiteralPath $sourcePath -Force
        return
    }
    $sourceHash = (Get-FileHash -LiteralPath $sourcePath -Algorithm SHA256).Hash
    $targetHash = (Get-FileHash -LiteralPath $destinationPath -Algorithm SHA256).Hash
    if ($sourceHash -eq $targetHash) {
        Remove-Item -LiteralPath $sourcePath -Force
        $record.Add(@{action='remove_verified_duplicate'; source=$sourcePath; retained=$destinationPath; sha256=$sourceHash})
        return
    }
    $relative = $sourcePath.Substring($workspace.Length + 1)
    $allowed = @('2D_colorization\README.md', '2D_colorization\colorization\cli.py')
    if ($relative -notin $allowed -and $relative -notmatch '(^|\\)(__pycache__|\.mplconfig)(\\|$)') {
        throw "Unreviewed conflict: $sourcePath"
    }
    if ($relative -in $allowed) {
        $recovery.Add(@{path=$destinationPath; sha256=$targetHash; text=[IO.File]::ReadAllText($destinationPath)})
        # Persist recovery before replacing the older file.
        $recovery | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $workspace 'archive\consolidation_previous_files.json') -Encoding UTF8
    }
    Move-Item -LiteralPath $sourcePath -Destination $destinationPath -Force
    $record.Add(@{action='replace_older_copy'; source=$sourcePath; destination=$destinationPath; kept_sha256=$sourceHash; previous_sha256=$targetHash})
}

# Resolve and verify every recursive-move target and reject all reparse points first.
$folders = @('2D_colorization', 'brag-output', 'Colorization_newdata_exp', 'archive', 'audit')
foreach ($name in $folders) {
    $from = Assert-WorkspacePath (Join-Path $workspace $name)
    $to = Assert-WorkspacePath (Join-Path $destinationRoot $name)
    if (-not $to.StartsWith($destinationRoot + '\', [StringComparison]::OrdinalIgnoreCase)) { throw "Invalid target: $to" }
    foreach ($item in @(Get-Item -LiteralPath $from -Force) + @(Get-ChildItem -LiteralPath $from -Recurse -Force)) {
        if ($item.Attributes -band [IO.FileAttributes]::ReparsePoint) { throw "Reparse point under source: $($item.FullName)" }
    }
}

# Readmes contain distinct content. Preserve the original texts before authoring the new landing page.
foreach ($path in @((Join-Path $workspace 'README.md'), (Join-Path $destinationRoot 'README.md'))) {
    $recovery.Add(@{path=$path; sha256=(Get-FileHash -LiteralPath $path -Algorithm SHA256).Hash; text=[IO.File]::ReadAllText($path)})
}
$recovery | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $workspace 'archive\consolidation_previous_files.json') -Encoding UTF8

Merge-Into (Join-Path $workspace '2D_colorization') (Join-Path $destinationRoot '2D_colorization')
Merge-Into (Join-Path $workspace 'brag-output') (Join-Path $destinationRoot 'brag-output')

$video = Assert-WorkspacePath (Join-Path $workspace 'pitch-demo.mp4')
$retainedVideo = Assert-WorkspacePath (Join-Path $destinationRoot 'brag-output\brag.mp4')
if ((Get-FileHash -LiteralPath $video).Hash -ne (Get-FileHash -LiteralPath $retainedVideo).Hash) { throw 'Video differs; refusing removal.' }
Remove-Item -LiteralPath $video
$record.Add(@{action='remove_verified_duplicate'; source=$video; retained=$retainedVideo})

foreach ($name in @('Colorization_newdata_exp', 'model_training_Unet.md', 'run_training.cmd', 'skills-lock.json', 'archive', 'audit')) {
    Merge-Into (Join-Path $workspace $name) (Join-Path $destinationRoot $name)
}
$record | ConvertTo-Json -Depth 5 | Set-Content -LiteralPath (Join-Path $destinationRoot 'audit\consolidation_actions.json') -Encoding UTF8
Write-Output "Consolidated into $destinationRoot; recorded $($record.Count) operations."
