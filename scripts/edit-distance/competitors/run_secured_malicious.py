#!/usr/bin/env python3
"""SecurED under malicious security (BMR garbling): `run_secured.py --security malicious`.

Kept so existing invocations keep working; all logic lives in run_secured.py, which runs the same
SecurED programs under either security model. Extra arguments are passed through.
"""

import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))

if __name__ == "__main__":
    os.execv(sys.executable, [sys.executable, os.path.join(HERE, "run_secured.py"),
                              "--security", "malicious"] + sys.argv[1:])
