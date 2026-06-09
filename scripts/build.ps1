# Build tamandua-scan binary for Windows
$ErrorActionPreference = "Stop"

$ScriptDir = Split-Path -Parent $MyInvocation.MyCommand.Path
$ProjectDir = Split-Path -Parent $ScriptDir

Push-Location $ProjectDir

Write-Host "=== Building tamandua-scan binary ===" -ForegroundColor Cyan

# Clean previous builds
if (Test-Path "build") { Remove-Item -Recurse -Force "build" }
if (Test-Path "dist") { Remove-Item -Recurse -Force "dist" }

# Create virtual environment if not exists
if (-not (Test-Path "venv")) {
    Write-Host "Creating virtual environment..."
    python -m venv venv
}

# Activate virtual environment
& .\venv\Scripts\Activate.ps1

# Install dependencies
Write-Host "Installing dependencies..."
pip install --upgrade pip
pip install -e ".[cli]"

# Build with PyInstaller
Write-Host "Running PyInstaller..."
pyinstaller tamandua-scan.spec --clean --distpath dist --workpath build

# Verify binary
Write-Host "Verifying binary..."
& .\dist\tamandua-scan.exe --version
& .\dist\tamandua-scan.exe --help

# Print results
Write-Host ""
Write-Host "=== Build complete ===" -ForegroundColor Green
Write-Host "Binary location: dist\tamandua-scan.exe"
Get-ChildItem dist\tamandua-scan.exe | Select-Object Name, Length

Write-Host ""
Write-Host "Test with: .\dist\tamandua-scan.exe <model-file>"

Pop-Location
