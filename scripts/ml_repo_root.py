#!/usr/bin/env python3
"""Resolve the Tamandua ML repository root across monorepo and mirror layouts."""

from __future__ import annotations

import os
from pathlib import Path


def resolve_root(file: str | Path) -> Path:
    current = Path(file).resolve()
    env_root = os.environ.get("TAMANDUA_ROOT")
    candidates: list[Path] = []
    if env_root:
        candidates.append(Path(env_root).expanduser().resolve())
    candidates.extend([current.parents[3], current.parents[1]])

    for candidate in candidates:
        if (candidate / "tools/detection_validation/validate_ml_contracts.py").is_file():
            return candidate
        if (candidate / "schemas").is_dir() and (candidate / "scripts").is_dir():
            return candidate
        if (candidate / "apps/tamandua_ml").is_dir():
            return candidate
    return current.parents[3]
