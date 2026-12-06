#!/usr/bin/env python3
"""Malicious (-p 5) vector edit-distance sweep against SecurED.

Identical to run_semihonest.py except for the protocol, and writes
scripts/edit-distance/data/vector-comparison/secure-edit-distance-malicious.json.
See run_common.py for the experiment grid. Run this from the build directory.
"""

from run_common import sweep

PROTOCOL = 5
SECURITY = "malicious"


if __name__ == "__main__":
    sweep(PROTOCOL, SECURITY)
