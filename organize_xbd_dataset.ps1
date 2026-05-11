param(
    [string]$ArchivePath = ".\train_images_labels_targets",
    [string]$ExtractDir = ".\xbd_extracted",
    [string]$OutputDir = ".\dataset"
)

$ErrorActionPreference = "Stop"

if (-not (Test-Path -LiteralPath $ArchivePath)) {
    throw "Archive not found: $ArchivePath"
}

New-Item -ItemType Directory -Force -Path $ExtractDir | Out-Null
New-Item -ItemType Directory -Force -Path "$OutputDir\satellite_images\before" | Out-Null
New-Item -ItemType Directory -Force -Path "$OutputDir\satellite_images\after" | Out-Null
New-Item -ItemType Directory -Force -Path "$OutputDir\labels\before" | Out-Null
New-Item -ItemType Directory -Force -Path "$OutputDir\labels\after" | Out-Null
New-Item -ItemType Directory -Force -Path "$OutputDir\targets\before" | Out-Null
New-Item -ItemType Directory -Force -Path "$OutputDir\targets\after" | Out-Null

if (-not (Test-Path -LiteralPath "$ExtractDir\train")) {
    Write-Host "Extracting archive. This can take several minutes..."
    tar -xf $ArchivePath -C $ExtractDir
}

Write-Host "Copying satellite images..."
Copy-Item -Path "$ExtractDir\train\images\*_pre_disaster.png" -Destination "$OutputDir\satellite_images\before"
Copy-Item -Path "$ExtractDir\train\images\*_post_disaster.png" -Destination "$OutputDir\satellite_images\after"

Write-Host "Copying JSON labels..."
Copy-Item -Path "$ExtractDir\train\labels\*_pre_disaster.json" -Destination "$OutputDir\labels\before"
Copy-Item -Path "$ExtractDir\train\labels\*_post_disaster.json" -Destination "$OutputDir\labels\after"

Write-Host "Copying target masks..."
Copy-Item -Path "$ExtractDir\train\targets\*_pre_disaster_target.png" -Destination "$OutputDir\targets\before"
Copy-Item -Path "$ExtractDir\train\targets\*_post_disaster_target.png" -Destination "$OutputDir\targets\after"

Write-Host "Done."
Write-Host "Created:"
Write-Host "  $OutputDir\satellite_images\before"
Write-Host "  $OutputDir\satellite_images\after"
Write-Host "  $OutputDir\labels\before"
Write-Host "  $OutputDir\labels\after"
Write-Host "  $OutputDir\targets\before"
Write-Host "  $OutputDir\targets\after"
