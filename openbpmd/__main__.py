"""Allow running OpenBPMD via ``python -m openbpmd``."""

from __future__ import annotations

import sys

from openbpmd.cli import main

if __name__ == "__main__":
    raise SystemExit(main())
