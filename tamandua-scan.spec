# -*- mode: python ; coding: utf-8 -*-
"""PyInstaller spec file for tamandua-scan CLI."""

import sys
from pathlib import Path

block_cipher = None

# Get absolute path to src directory
src_path = Path(SPECPATH) / 'src'

a = Analysis(
    ['src/cli/main.py'],
    pathex=[str(SPECPATH)],
    binaries=[],
    datas=[],
    hiddenimports=[
        # CLI modules
        'src.cli.main',
        'src.cli.scanner',
        'src.cli.formatters',
        'src.cli.formatters.json',
        'src.cli.formatters.text',
        'src.cli.formatters.sarif',
        'src.cli.watch',
        # AI Security guards
        'src.ai_security',
        'src.ai_security.pickle_guard',
        'src.ai_security.gguf_guard',
        'src.ai_security.safetensors_guard',
        'src.ai_security.onnx_guard',
        # Dependencies with dynamic imports
        'fickling',
        'fickling.analysis',
        'gguf',
        'safetensors',
        'safetensors.torch',
        'onnx',
        'onnx.numpy_helper',
        'jinja2',
        'jinja2.nodes',
        'click',
        'rich',
        'rich.console',
        'rich.table',
        'rich.progress',
        'structlog',
        'watchdog',
        'watchdog.observers',
        'watchdog.events',
        # Pickle internals (for pickletools)
        'pickletools',
        # NumPy and SciPy (used by some guards)
        'numpy',
        'scipy',
        # Standard library that might be missed
        'io',
        'zipfile',
        'py7zr',
    ],
    hookspath=[],
    hooksconfig={},
    runtime_hooks=[],
    excludes=[
        # Exclude dev/test dependencies to reduce size
        'pytest',
        'pytest_cov',
        'black',
        'ruff',
        'mypy',
        'coverage',
        # Exclude ML training (not needed for scanning)
        'torch.cuda',
        'torch.distributed',
        'tensorboard',
        # Exclude FastAPI (CLI doesn't need server)
        'fastapi',
        'uvicorn',
        'starlette',
    ],
    win_no_prefer_redirects=False,
    win_private_assemblies=False,
    cipher=block_cipher,
    noarchive=False,
)

pyz = PYZ(a.pure, a.zipped_data, cipher=block_cipher)

exe = EXE(
    pyz,
    a.scripts,
    a.binaries,
    a.zipfiles,
    a.datas,
    [],
    name='tamandua-scan',
    debug=False,
    bootloader_ignore_signals=False,
    strip=False,
    upx=True,  # Compress with UPX if available
    upx_exclude=[],
    runtime_tmpdir=None,
    console=True,
    disable_windowed_traceback=False,
    argv_emulation=False,
    target_arch=None,
    codesign_identity=None,
    entitlements_file=None,
    icon=None,  # Add icon path if desired
)
