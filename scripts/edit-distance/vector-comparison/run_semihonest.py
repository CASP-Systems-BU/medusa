#!/usr/bin/env python3
"""Semi-honest (-p 2) vector edit-distance sweep against SecurED.

Writes
scripts/edit-distance/data/vector-comparison/secure-edit-distance-semihonest.json.
See run_common.py for the experiment grid. Run this from the build directory.
"""

from run_common import sweep

PROTOCOL = 2
SECURITY = "semihonest"


if __name__ == "__main__":
    sweep(PROTOCOL, SECURITY)
