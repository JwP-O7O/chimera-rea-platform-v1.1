#!/usr/bin/env python3
"""Executable CLI entrypoint for the Chimera Autonomous AI Harness."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = str(Path(__file__).resolve().parent)
if _REPO_ROOT not in sys.path:
    sys.path.insert(0, _REPO_ROOT)

from chimera.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
