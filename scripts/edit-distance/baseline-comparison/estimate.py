#!/usr/bin/env python3
"""Bandwidth for the baseline-comparison figure, for every algorithm it plots.

Writes scripts/edit-distance/data/baseline-comparison/bandwidth-<group>.json for
group in {vector, table}:

    {"results": [{"category": "naive"|"myers"|"ours", "<x_key>": <x>,
                  "bandwidth_mb": ...}]}

where x_key is "m" for the vector group and "cols" for the table group, matching
the swept field of the corresponding timed data file. plot.py annotates its
points with these.

The figure is semi-honest only (the baselines are impractical under malicious
security, see evaluation.tex), so this measures PROTOCOL=2 and nothing else.
Bandwidth does not depend on the network, so one number per (category, x) covers
both the LAN and WAN panels.

Flags mirror run_vector.py and run_table.py exactly, including the detail that
the vector group runs the baselines single-threaded without -G while ours uses
-G -16 at 16 threads --
the thread count feeds the GC batch sizing, so measuring them all the same way would
misreport ours.

The iDASH dataset
-----------------
ed_idash reads the iDASH 2016 sequences committed at
bench/queries/edit-distance/data/idash/idash.txt. Run it from the build
directory:

    python3 ../scripts/edit-distance/baseline-comparison/estimate.py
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

EXP_NAME = "ed_idash"
# Semi-honest only, as the figure is.
PROTOCOL = 2
# Common-schema categories per group.
VECTOR_ALGS = ["naive", "myers", "ours"]
TABLE_ALGS = ["naive", "myers", "ours"]
TABLE_ALG_FLAG = {"naive": 0, "myers": 1, "ours": 2}

# Matched to run_vector.py.
VECTOR_SIZES = [25, 50, 75, 100]
# Matched to run_table.py.
TABLE_COLS = [1, 2, 4, 8]
TABLE_ROWS = 100
TABLE_CHAR_BITS = 8

DATA_DIR = Path(os.environ.get("ED_DATA_ROOT") or REPO_ROOT / "scripts" / "edit-distance" / "data") / "baseline-comparison"


def vector_case(category, size):
    """(exp_args, threads) for the vector group, as run_vector.py builds them."""
    if category == "ours":
        return f"-A 2 -G -16 -B 0 -M {size} -N {size}", 16
    # The baselines run single-threaded without -G.
    alg = {"naive": "-A 0", "myers": "-A 1"}[category]
    return f"{alg} -B 0 -M {size} -N {size}", 1


def table_case(category, cols):
    """(exp_args, threads) for the table group, as run_table.py builds them."""
    return (f"-A {TABLE_ALG_FLAG[category]} -B 1 -R {TABLE_ROWS} -C {cols} "
            f"-E {TABLE_CHAR_BITS}", 16)


# (group name, x-axis key, x values, categories, case builder)
GROUPS = [
    ("vector", "m", VECTOR_SIZES, VECTOR_ALGS, vector_case),
    ("table", "cols", TABLE_COLS, TABLE_ALGS, table_case),
]


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--group", action="append",
                        choices=[name for name, *_ in GROUPS],
                        help="Only measure this group (repeatable).")
    args = parser.parse_args()
    groups = [g for g in GROUPS if args.group is None or g[0] in args.group]

    build_dir = Path.cwd()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Build dir : {build_dir}")
    print(f"Output dir: {DATA_DIR}\n", flush=True)

    try:
        configure_and_build(build_dir, PROTOCOL, EXP_NAME)
        for name, x_key, xvalues, categories, case in groups:
            results = []
            for category in categories:
                for x in xvalues:
                    exp_args, threads = case(category, x)
                    megabytes = measure_mb(build_dir, EXP_NAME, exp_args, threads)
                    if megabytes is None:
                        continue
                    print(f"  [{name}/{category}] {x_key}={x}: {megabytes:.2f} MB",
                          flush=True)
                    results.append({"category": category, x_key: x,
                                    "bandwidth_mb": round(megabytes, 4)})

            if not results:
                print(f"  ERROR: no measurements for the {name} group; leaving its "
                      f"file alone\n", flush=True)
                continue

            out_path = DATA_DIR / f"bandwidth-{name}.json"
            out_path.write_text(json.dumps({
                "system": f"baseline-comparison-bandwidth-{name}",
                "security": "semihonest",
                "x_key": x_key,
                "note": "Total megabytes on the wire across both parties; "
                        "independent of the network.",
                "results": results,
            }, indent=2) + "\n", encoding="utf-8")
            print(f"  -> {out_path} ({len(results)} records)\n", flush=True)
    finally:
        clear_extra(build_dir)

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
