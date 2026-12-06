#!/usr/bin/env python3
"""Vector-based edit distance vs. both baselines, across input sizes.

Strings are slices of the iDASH 2016 sequences. Three algorithms are compared (the `-A` flag):

    A=0  naive Wagner-Fischer DP baseline (Boolean)   -> category "naive"
    A=1  baseline Myers bit-vector (Boolean)          -> category "myers"
    A=2  optimized vector implementation              -> category "ours"

"ours" uses the exact same parameters as the vector-comparison run (GC batch flag
-G -16 and 16 compute threads). The baselines run single-threaded without -G.
Sizes are {25, 50, 75, 100}.

--categories reruns only the named categories and keeps the other categories' results
already in the output file, e.g. `--categories ours`.

Writes scripts/edit-distance/data/baseline-comparison/vector-baseline.json. See
../experiment_runner.py for the schema. Run this from the build directory.
"""

import argparse
import json
import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from experiment_runner import (SETTINGS, env_list, output_json, run_case, time_stats,
                               write_results)

# Slices of the iDASH 2016 ZNF717 sequences supply every character.
EXP_NAME = "ed_idash"

SIZES = env_list("ED_SIZES", [25, 50, 75, 100])
# (algorithm flag, common-schema category).
# (category, exp args before the size, compute threads)
ALGS = [("naive", "-A 0", 1), ("myers", "-A 1", 1), ("ours", "-A 2 -G -16", 16)]

SYSTEM = "secure-edit-distance-baseline"
OUTPUT_JSON = output_json("baseline-comparison", "vector-baseline")


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--categories", default=None,
                    help="comma-separated categories to run (default: all); the others' "
                         "existing results are kept")
    args = ap.parse_args()
    algs = ALGS
    results = []
    if args.categories:
        wanted = args.categories.split(",")
        unknown = set(wanted) - {c for c, _, _ in ALGS}
        if unknown:
            ap.error(f"unknown categories: {sorted(unknown)}")
        algs = [a for a in ALGS if a[0] in wanted]
        if os.path.exists(OUTPUT_JSON):
            results = [r for r in json.load(open(OUTPUT_JSON))["results"]
                       if r["category"] not in wanted]
    for setting, comm_threads in SETTINGS:
        for category, alg_args, compute_threads in algs:
            for size in SIZES:
                exp_args = f"{alg_args} -B 0 -M {size} -N {size}"
                for samples in run_case(setting, comm_threads, exp_args, compute_threads,
                                        exp_name=EXP_NAME,
                                        label=f"{category} m=n={size}"):
                    results.append({
                        "category": category,
                        "network": setting,
                        "m": size,
                        "n": size,
                        "n_runs": len(samples),
                        "time_seconds": time_stats(samples),
                    })
                write_results(OUTPUT_JSON, SYSTEM, results)

    write_results(OUTPUT_JSON, SYSTEM, results)
    print(f"\nWrote {len(results)} results to {OUTPUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
