#!/usr/bin/env python3
"""Both implementations over a ladder of emulated networks, one knob at a time.

run_time.py measures the same grid on two networks, LAN (~0.1 ms RTT, 25 Gbps)
and WAN (13 ms, 12 Gbps). Both differ in latency *and* in bandwidth, so no fit
against those two points can say how much of the WAN slowdown is round trips and
how much is bytes -- and a cost model that takes an RTT and a bandwidth cap as
separate inputs needs exactly that split. Neither point is bandwidth-bound
either: at 25 Gbps even the 46 GB vector cell runs at ~960 MB/s, well under the
link, so the throughput term is nowhere identifiable in the existing data.

This sweep adds three shaped networks that each move one knob:

    lat13     13 ms RTT, no rate cap.  Against LAN, which shares its bandwidth,
              (T[lat13] - T[lan]) / RTT is the serialized round depth, measured
              rather than inferred from a counter.
    bw5       ~0.1 ms RTT, 5 Gbit cap. Against LAN, which shares its latency,
              this isolates the throughput term and the fraction of nominal
              bandwidth the protocol actually achieves.
    wan40x5   40 ms RTT and 5 Gbit. Both knobs moved, both to values no fitted
              point uses. Held out of the fit as the out-of-sample check.

5 Gbit rather than 1: malicious Hydra at 10^4 rows and 64 columns puts 409 GB on
the wire, which is 55 minutes per repetition at 1 Gbit and 11 at 5, and 5 Gbit is
still a fifth of the LAN link -- comfortably bandwidth-bound.

The grid is the corners and centre of run_time.py's, not all of it: three terms
(latency, bandwidth, compute) per implementation do not need 35 cells to
identify, and the full 5x7 grid on LAN and WAN stays untouched as the surface the
fitted model is validated against.

Every cell runs as `-s wan` with netem parameters, never as a new `-s` value:
run_experiment.py passes the setting string through to the binary, whose
parse_setting only knows same/lan/wan. The profile name lives here and in the
output records.

Writes scripts/edit-distance/data/size-comparison/network-ladder.json, in the
same schema as time-grid.json plus the nominal network parameters. Run this from
the build directory.
"""

import argparse
import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from experiment_runner import output_json, run_case, time_stats, write_results
from size_comparison_common import (CHAR_BITS, DEFAULT_MAX_ROWS, REPETITIONS,
                                    SECURITIES, assert_supported, element_bits,
                                    exp_args_for, merge_results, planned_grid)

EXP_NAME = "ed_idash"
SYSTEM = "secure-edit-distance-network-ladder"
OUTPUT_JSON = output_json("size-comparison", "network-ladder")

# (-B mode, common-schema category), as everywhere else in this comparison.
MODES = [(2, "sysed_v"), (1, "sysed_t")]

# Corners and centre of the run_time.py grid.
SUBGRID_ROWS = [1, 100, 10000]
SUBGRID_COLS = [1, 8, 64]

# (name, netem rate, netem PER-LINK delay, nominal RTT ms, nominal Gbps).
#
# "none" switches off that half of the emulation in wan-sim.py. The nominal
# figures are what the fit uses; run_experiment.py pings the nodes before and
# after enabling the simulator, so the logs record what was actually achieved.
#
# The unshaped bandwidth is the cluster's 25 Gbps line rate and the unshaped RTT
# is whatever the ping reports, nominally 0.1 ms -- both matching the `lan`
# records in time-grid.json, which is what makes the pairwise differences below
# meaningful.
PROFILES = [
    ("lat13",   "none",  "6.5ms", 13.0, 25.0),
    ("bw5",     "5Gbit", "none",   0.1,  5.0),
    ("wan40x5", "5Gbit", "20ms",  40.0,  5.0),
]

# Communicator threads. run_time.py uses 4 on LAN and -1 on WAN; every profile
# here runs as `-s wan`, so it takes the WAN value throughout, which also keeps
# the shaped points comparable with the `wan` panel they extend.
COMM_THREADS = -1

# Settle time between repetitions. The default 30 s exists to let nocopy's
# sockets drain between runs; at 9 cells x 2 implementations x 2 security models
# x 3 profiles x 3 repetitions it would add over two hours of pure sleeping to a
# sweep whose computation is around five, so this trades a little socket headroom
# for a materially shorter run. Raise it with --sleep if runs start failing.
SLEEP_SEC = 5

KEY_FIELDS = ("category", "security", "network", "rows", "cols")


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "--rows", type=int, nargs="+", default=SUBGRID_ROWS,
        help=f"Row counts to sweep (default: {' '.join(map(str, SUBGRID_ROWS))})")
    parser.add_argument(
        "--cols", type=int, nargs="+", default=SUBGRID_COLS,
        help=f"Column counts to sweep, each <= 64 (default: "
             f"{' '.join(map(str, SUBGRID_COLS))})")
    parser.add_argument(
        "--security", action="append", choices=[key for key, _ in SECURITIES],
        help="Only run this security model (repeatable). Changing it rebuilds "
             "the binary, so the two are usually worth running separately.")
    parser.add_argument(
        "--profile", action="append", choices=[name for name, *_ in PROFILES],
        help="Only run this network profile (repeatable). Note that wan40x5 is "
             "the held-out validation point; fitting against it defeats it.")
    parser.add_argument(
        "--reps", type=int, default=REPETITIONS,
        help=f"Repetitions per configuration (default: {REPETITIONS})")
    parser.add_argument(
        "--sleep", type=float, default=SLEEP_SEC,
        help=f"Seconds to settle between repetitions (default: {SLEEP_SEC}; "
             "run_experiment.py's own default is 30)")
    parser.add_argument(
        "--skip", action="append", default=[],
        help="Skip a cell, as ROWSxCOLS (repeatable). For dropping a corner that "
             "is too expensive under one profile without abandoning the sweep.")
    return parser.parse_args()


def parse_skips(tokens):
    """{(rows, cols)} from ROWSxCOLS tokens."""
    skips = set()
    for token in tokens:
        rows, _, cols = token.lower().partition("x")
        skips.add((int(rows), int(cols)))
    return skips


def main():
    args = parse_args()
    securities = [(key, p) for key, p in SECURITIES
                  if args.security is None or key in args.security]
    profiles = [p for p in PROFILES
                if args.profile is None or p[0] in args.profile]
    skips = parse_skips(args.skip)

    # Fail before running anything, not twenty configurations in.
    for cols in args.cols:
        for security, _ in securities:
            assert_supported(cols, security)

    plans = {}
    for security, _ in securities:
        rows = [r for r in args.rows if r <= DEFAULT_MAX_ROWS[security]]
        plan, skipped = planned_grid(rows, args.cols, security)
        plans[security] = plan
        cells = sum(len(rs) for _, rs in plan)
        print(f"{security}: {cells} cells x {len(profiles)} profile(s) x "
              f"{len(MODES)} implementations", flush=True)
        if skipped:
            print(f"  skipping {len(skipped)} cell(s) over the memory budget: "
                  + ", ".join(f"{r}x{c}" for r, c in skipped), flush=True)
    if skips:
        print(f"  skipping on request: "
              + ", ".join(f"{r}x{c}" for r, c in sorted(skips)), flush=True)
    print(flush=True)

    results = []
    # Security is outermost because changing it rebuilds the binary; the profile
    # is next because changing it reconfigures the network on every node. Both
    # implementations of a cell run back to back under one profile, so an
    # interrupted sweep leaves whole cells and therefore usable comparisons.
    for security, protocol in securities:
        for name, rate, delay, rtt_ms, gbps in profiles:
            for cols, row_values in plans[security]:
                for rows in row_values:
                    if (rows, cols) in skips:
                        continue
                    for mode, category in MODES:
                        elt_bits = element_bits(cols)
                        for samples in run_case(
                                "wan", COMM_THREADS,
                                exp_args_for(mode, rows, cols),
                                exp_name=EXP_NAME, protocol=protocol,
                                repetitions=args.reps,
                                wan_rate=rate, wan_delay=delay,
                                sleep=args.sleep,
                                label=f"{security} {name} -B {mode} rows={rows} "
                                      f"cols={cols} W={elt_bits}"):
                            results.append({
                                "category": category,
                                "security": security,
                                "network": name,
                                "rows": rows,
                                "cols": cols,
                                "elt_bits": elt_bits,
                                "char_bits": CHAR_BITS,
                                "rtt_ms": rtt_ms,
                                "bandwidth_gbps": gbps,
                                "n_runs": len(samples),
                                "time_seconds": time_stats(samples),
                            })
                        # After every configuration, so an interrupted sweep
                        # still leaves everything it did measure.
                        write_results(OUTPUT_JSON, SYSTEM,
                                      merge_results(OUTPUT_JSON, results, KEY_FIELDS))

    print(f"\nWrote {len(results)} results to {OUTPUT_JSON}", flush=True)


if __name__ == "__main__":
    main()
