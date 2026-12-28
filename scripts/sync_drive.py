#!/usr/bin/env python3
"""Thin wrapper kept for the repo layout: the logic lives in the package (zgpu.sync_drive).

  python scripts/sync_drive.py to_local | to_drive [--config PATH]
"""
from __future__ import annotations

import sys
from pathlib import Path

try:
    from zgpu.sync_drive import main
except ImportError:  # running from a clone without `pip install -e .`
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from src.sync_drive import main

if __name__ == "__main__":
    main()
