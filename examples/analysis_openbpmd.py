#!/usr/bin/env python
"""Example CLI wrapper for analyzing OpenBPMD simulations.

Prefer invoking the installed console script ``openbpmd-analyze``.
"""

from __future__ import annotations

import sys

from openbpmd.cli import analyze_main

if __name__ == "__main__":
    sys.exit(analyze_main())
