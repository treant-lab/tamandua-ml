#!/bin/bash
# Build tamandua-scan binary for Linux/macOS
set -e

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_DIR="$(dirname "$SCRIPT_DIR")"

cd "$PROJECT_DIR"

echo "=== Building tamandua-scan binary ==="

# Clean previous builds
rm -rf build/ dist/

# Create virtual environment if not exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install --upgrade pip
pip install -e ".[cli]"

# Build with PyInstaller
echo "Running PyInstaller..."
pyinstaller tamandua-scan.spec --clean --distpath dist --workpath build

# Verify binary
echo "Verifying binary..."
./dist/tamandua-scan --version
./dist/tamandua-scan --help

# Print results
echo ""
echo "=== Build complete ==="
echo "Binary location: dist/tamandua-scan"
ls -lh dist/tamandua-scan

echo ""
echo "Test with: ./dist/tamandua-scan <model-file>"
