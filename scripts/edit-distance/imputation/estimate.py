#!/usr/bin/env python3
"""Bandwidth for the imputation figure, per database size and security model.

Writes scripts/edit-distance/data/imputation/bandwidth-<security>.json:

    {"results": [{"records": <M>, "bandwidth_mb": ...}]}

which plot.py prints above each bar. Bandwidth does not depend on the network,
so one number per (security, size) covers both the LAN and WAN panels.

Measured locally: one `mpirun -np 2 ./ed_openml` per size and security model with
the communicator statistics compiled in, using the same -G/-t/-P arguments
imputation/run.py passes, so the bytes are the ones the timed runs put on the
wire. In particular the edit-distance primitive is chosen the same way -- the two
kernels put very different volumes on the wire, so measuring one and timing the
other would put a number on the figure that describes neither run. credit-g ships
with the repo, so this needs no cluster and no rerun of the timed experiment.

Note the figure's y-axis is amortized -- seconds per candidate record -- but
these labels are the *total* bytes for the run, not bytes per record. Per-record
bandwidth would be flat and say nothing; the total is what grows with the
database and what a reader wants against the falling per-record time.

Usage
-----
From the build directory:

    python3 ../scripts/edit-distance/imputation/estimate.py
"""

import argparse
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from bandwidth_common import (REPO_ROOT, clear_extra, configure_and_build,
                              measure_mb)
from experiment_runner import SETTINGS
from primitive_select import primitive_flag, select_primitive

EXP_NAME = "ed_openml"
# Matched to imputation/run.py.
RECORDS = [125, 250, 500, 1000]
GC_ARGS = "-G -16"
COMPUTE_THREADS = 16
SECURITIES = [("semihonest", 2), ("malicious", 5)]
FIELD_LEN = 32
COMPARE_FIELDS = 12


def primitive_for(security, records):
    """The `-P` value run.py will use for this (security, size), on every network.

    Bandwidth does not depend on the network, which is why one number per (security, size) covers
    both panels -- but the *primitive* is chosen per network, and the two kernels do not put the
    same volume on the wire. On the fitted grid the choice happens to be uniform across LAN and
    WAN for a given security model, so the one-number-per-size file still holds. If that ever
    stops being true the file shape is wrong rather than the run, so say so instead of silently
    measuring one network's kernel and labelling it with both.
    """
    picks = {setting: select_primitive(security, setting, rows=records, cols=FIELD_LEN,
                                       calls=COMPARE_FIELDS)
             for setting, _ in SETTINGS}
    if len(set(picks.values())) > 1:
        raise SystemExit(
            f"{security} M={records}: the cost model wants different primitives per network "
            f"({picks}), so one bandwidth number can no longer stand for both panels. Split "
            f"bandwidth-<security>.json by network before rerunning this.")
    return primitive_flag(security, SETTINGS[0][0], rows=records, cols=FIELD_LEN,
                          calls=COMPARE_FIELDS)

DATA_DIR = Path(os.environ.get("ED_DATA_ROOT") or REPO_ROOT / "scripts" / "edit-distance" / "data") / "imputation"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--security", action="append",
                        choices=[key for key, _ in SECURITIES],
                        help="Only measure this security model (repeatable).")
    args = parser.parse_args()
    securities = [(k, p) for k, p in SECURITIES
                  if args.security is None or k in args.security]

    build_dir = Path.cwd()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Build dir : {build_dir}")
    print(f"Output dir: {DATA_DIR}\n", flush=True)

    try:
        for security, protocol in securities:
            configure_and_build(build_dir, protocol, EXP_NAME)
            results = []
            for records in RECORDS:
                flag = primitive_for(security, records)
                exp_args = f"-M {records} -P {flag} {GC_ARGS}"
                megabytes = measure_mb(build_dir, EXP_NAME, exp_args, COMPUTE_THREADS)
                if megabytes is None:
                    continue
                print(f"  [{security}] M={records}: {megabytes:.1f} MB (-P {flag})", flush=True)
                results.append({"records": records,
                                "bandwidth_mb": round(megabytes, 3),
                                "primitive_flag": flag})

            if not results:
                print(f"  ERROR: no measurements for {security}; leaving its file "
                      f"alone\n", flush=True)
                continue

            out_path = DATA_DIR / f"bandwidth-{security}.json"
            out_path.write_text(json.dumps({
                "system": "imputation-bandwidth",
                "security": security,
                "note": "Total megabytes on the wire across both parties for the "
                        "whole run; independent of the network.",
                "results": results,
            }, indent=2) + "\n", encoding="utf-8")
            print(f"  -> {out_path} ({len(results)} records)\n", flush=True)
    finally:
        clear_extra(build_dir)

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
