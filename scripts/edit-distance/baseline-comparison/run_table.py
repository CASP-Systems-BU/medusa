#!/usr/bin/env python3
"""Table-based edit distance vs. both baselines, across column counts.

The table/query counterpart of run_vector.py, exercising ``-B 1``: a query is
compared against a table with a fixed 100 rows and a growing number of columns,
using 8-bit elements throughout. The same three algorithms are compared:

    A=0  naive Wagner-Fischer DP baseline   -> category "naive"
    A=1  baseline Myers bit-vector          -> category "myers"
    A=2  optimized table implementation     -> category "ours"

Table/query mode uses no garbled circuits for any of the three, so unlike
run_vector.py all of them run with 16 compute threads.

Writes scripts/edit-distance/data/baseline-comparison/table-baseline.json. See
../experiment_runner.py for the schema. Run this from the build directory.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from experiment_runner import (SETTINGS, env_list, output_json, run_case, time_stats,
                               write_results)

# Slices of the iDASH 2016 ZNF717 sequences supply every character.
EXP_NAME = "ed_idash"

# Number of table columns (query width) on the x-axis; the number of rows is
# fixed.
COLS = env_list("ED_COLS", [1, 2, 4, 8])
ROWS = 100
# Element bit-width (-E).
CHAR_BITS = 8
# (algorithm flag, common-schema category).
ALGS = [(0, "naive"), (1, "myers"), (2, "ours")]

SYSTEM = "secure-edit-distance-table-baseline"
OUTPUT_JSON = output_json("baseline-comparison", "table-baseline")


def main():
    results = []
    for setting, comm_threads in SETTINGS:
        for alg, category in ALGS:
            for cols in COLS:
                exp_args = f"-A {alg} -B 1 -R {ROWS} -C {cols} -E {CHAR_BITS}"
                for samples in run_case(
                        setting, comm_threads, exp_args, exp_name=EXP_NAME,
                        label=f"A={alg} rows={ROWS} cols={cols} E={CHAR_BITS}"):
                    results.append({
                        "category": category,
                        "network": setting,
                        "rows": ROWS,
                        "cols": cols,
                        "char_bits": CHAR_BITS,
                        "n_runs": len(samples),
                        "time_seconds": time_stats(samples),
                    })
                write_results(OUTPUT_JSON, SYSTEM, results)

    write_results(OUTPUT_JSON, SYSTEM, results)
    print(f"\nWrote {len(results)} results to {OUTPUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
