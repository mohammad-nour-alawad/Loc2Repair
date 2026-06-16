#!/usr/bin/env python3
from __future__ import annotations

import sys
from pathlib import Path

THIS_FILE = Path(__file__).resolve()
SRC_ROOT = THIS_FILE.parents[2]
if str(SRC_ROOT) not in sys.path:
    sys.path.insert(0, str(SRC_ROOT))

from loc2repair.localization.mini_swe_agent_adapter.cli import main


if __name__ == "__main__":
    raise SystemExit(main())
