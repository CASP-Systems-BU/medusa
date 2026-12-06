#!/usr/bin/env python3
"""Vector-based vs. table-based edit distance over the full (rows x columns) grid.

The two implementations answer the same query two ways:

    -B 2  batched vector/vector: one length-`cols` query against `rows`
          length-`cols` vectors in one bit-parallel Myers pass.  -> "sysed_v"
    -B 1  table/query: the query against a `rows` x `cols` table.  -> "sysed_t"

Element width (-W) is the narrowest of 32/64 that holds the query, and is the
same for both implementations in every cell under both security models. Keeping
it uniform is why the column axis stops at 64: at 128 the two implementations
would need different widths under malicious security, since the table version
routes to an unpacked SPDZ2k kernel that cannot carry a 128-bit element at all.
See element_bits in size_comparison_common.py.

Character width (-E) is 2, the width of the DNA alphabet the iDASH sequences
are encoded over. This only affects the vector version, whose per-character
equality is an AND-reduce over -E bits; the table kernel takes no character
width and compares over the full element. Setting -E to the element width, as
run_col.py did, therefore charged the vector version two orders of magnitude of
equality gates that the data never needed and that its counterpart never paid.

Writes scripts/edit-distance/data/size-comparison/time-grid.json. See
../experiment_runner.py for the schema. Run this from the build directory.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from experiment_runner import (SETTINGS, output_json, run_case, time_stats,
                               write_results)
from size_comparison_common import (CHAR_BITS, COLS, DEFAULT_MAX_ROWS,
                                    MEMORY_BUDGET, REPETITIONS, ROWS,
                                    SECURITIES, assert_supported, element_bits,
                                    exp_args_for,
                                    merge_results, planned_grid)

# Slices of the iDASH 2016 ZNF717 sequences supply every character.
EXP_NAME = "ed_idash"

SYSTEM = "secure-edit-distance-grid"
OUTPUT_JSON = output_json("size-comparison", "time-grid")

# (-B mode, common-schema category).
MODES = [(2, "sysed_v"), (1, "sysed_t")]

# Records are keyed on these when merging, so running one security model or one
# network at a time leaves the rest of the grid intact.
KEY_FIELDS = ("category", "security", "network", "rows", "cols")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rows", type=int, nargs="+", default=None,
        help="Row counts to sweep. Defaults to the whole axis for semi-honest "
             f"({' '.join(str(r) for r in ROWS)}) and to "
             f"<= {DEFAULT_MAX_ROWS['malicious']} for malicious; see "
             "DEFAULT_MAX_ROWS in size_comparison_common.py for why.")
    parser.add_argument(
        "--cols", type=int, nargs="+", default=COLS,
        help=f"Column counts to sweep, each <= 64 (default: "
             f"{' '.join(str(c) for c in COLS)})")
    parser.add_argument(
        "--security", action="append", choices=[key for key, _ in SECURITIES],
        help="Only run this security model (repeatable). The malicious grid is "
             "two orders of magnitude slower than the semi-honest one, so it is "
             "usually worth running the two separately.")
    parser.add_argument(
        "--network", action="append", choices=[key for key, _ in SETTINGS],
        help="Only run this network setting (repeatable).")
    parser.add_argument(
        "--reps", type=int, default=REPETITIONS,
        help=f"Repetitions per configuration (default: {REPETITIONS}; the rest "
             "of the edit-distance sweeps use five, see REPETITIONS in "
             "size_comparison_common.py for why this one differs).")
    parser.add_argument(
        "--memory-budget", type=float, default=MEMORY_BUDGET,
        help="Bytes of input shares one configuration may occupy; cells over it "
             "are skipped rather than attempted (default: "
             f"{MEMORY_BUDGET / 1e9:.0f} GB).")
    return parser.parse_args()


def main():
    args = parse_args()
    securities = [(key, p) for key, p in SECURITIES
                  if args.security is None or key in args.security]
    settings = [(key, n) for key, n in SETTINGS
                if args.network is None or key in args.network]

    # Fail before running anything, not twenty configurations in.
    for cols in args.cols:
        for security, _ in securities:
            assert_supported(cols, security)

    # Resolve the grid up front and print it, so a sweep that will run for days
    # says what it is going to do before it starts doing it.
    plans = {}
    for security, _ in securities:
        rows = args.rows or [r for r in ROWS if r <= DEFAULT_MAX_ROWS[security]]
        plan, skipped = planned_grid(rows, args.cols, security, args.memory_budget)
        plans[security] = plan
        cells = sum(len(rs) for _, rs in plan)
        print(f"{security}: {cells} cells x {len(settings)} network(s) x "
              f"{len(MODES)} implementations", flush=True)
        if skipped:
            print(f"  skipping {len(skipped)} cell(s) over the "
                  f"{args.memory_budget / 1e9:.0f} GB budget: "
                  + ", ".join(f"{r}x{c}" for r, c in skipped), flush=True)
    print(flush=True)

    results = []
    # Security is outermost because changing it rebuilds the binary. Both modes
    # of a cell run back to back, so an interrupted sweep still leaves whole
    # cells -- and therefore usable ratios -- behind.
    for security, protocol in securities:
        for setting, comm_threads in settings:
            for cols, row_values in plans[security]:
                for rows in row_values:
                    for mode, category in MODES:
                        elt_bits = element_bits(cols)
                        for samples in run_case(
                                setting, comm_threads,
                                exp_args_for(mode, rows, cols),
                                exp_name=EXP_NAME, protocol=protocol,
                                repetitions=args.reps,
                                label=f"{security} -B {mode} rows={rows} "
                                      f"cols={cols} W={elt_bits}"):
                            results.append({
                                "category": category,
                                "security": security,
                                "network": setting,
                                "rows": rows,
                                "cols": cols,
                                "elt_bits": elt_bits,
                                "char_bits": CHAR_BITS,
                                "n_runs": len(samples),
                                "time_seconds": time_stats(samples),
                            })
                        write_results(OUTPUT_JSON, SYSTEM,
                                      merge_results(OUTPUT_JSON, results, KEY_FIELDS))

    print(f"\nWrote {len(results)} results to {OUTPUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
