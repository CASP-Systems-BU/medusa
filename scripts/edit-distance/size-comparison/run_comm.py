#!/usr/bin/env python3
"""Round and byte counts under the size-comparison grid, for both implementations.

The runtime figure (run_time.py) shows *where* the two implementations cross;
this measures *why*. On a link with round-trip time RTT and bandwidth BW, runtime
is driven by a latency term and a throughput term,

    depth * RTT    (latency)   and   bytes / BW   (throughput)

and the two implementations sit at opposite ends of that trade-off: the table
version is comparatively round-heavy and byte-cheap, the batched Yao version the
reverse, paying hundreds of bits per AND gate. Every crossing in the runtime
figure is a point where one implementation's latency term meets the other's
throughput term, so these two numbers explain all of it.

`depth` there is *not* the `rounds` this script records. There is one
communicator per compute thread and threads run concurrently, so `rounds`
(ROUNDS_TOTAL, the sum over threads) is how much round-trip work the protocol
does, not how deep it is; multiplying it by the RTT overpredicts measured
runtimes by up to three orders of magnitude. `rounds_max` (ROUNDS_MAX, the max
over threads, where rounds really are serialized) is the depth proxy, and
scripts/edit-distance/cost-model/ fits against it. Both are recorded: the
communication figure compares the work the two implementations do, and the cost
model needs the depth.

None of these quantities depends on the network, and all are deterministic, so
this runs locally over MPI and once per configuration. It follows the same recipe
as schema-matching/estimate.py: configure CMake with
-DPRINT_COMMUNICATOR_STATISTICS (off by default, so ordinary experiment builds
stay quiet), read the `ROUNDS_TOTAL:` / `ROUNDS_MAX:` / `BYTES_TOTAL:` lines that
RunTime::print_communicator_statistics emits, take each round count as the max
over parties and bytes as their sum -- total data on the wire, which matters
because Yao is heavily asymmetric between garbler and evaluator -- and clear the
CMake flag again on the way out.

This sweeps the whole (rows x columns) grid, the same cells run_time.py measures,
because the communication figure is a phase diagram over the same axes.

Writes scripts/edit-distance/data/size-comparison/comm-<security>.json. Run this
from the repo root.
"""

import argparse
import json
import os
import re
import subprocess
import sys
from pathlib import Path

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from experiment_runner import output_json
from size_comparison_common import (CHAR_BITS, COLS, DEFAULT_MAX_ROWS, ROWS,
                                    SECURITIES, assert_supported, element_bits,
                                    exp_args_for,
                                    merge_results, planned_grid)

EXP_NAME = "ed_idash"
SYSTEM = "secure-edit-distance-comm"

# (-B mode, common-schema category).
MODES = [(2, "sysed_v"), (1, "sysed_t")]

# Compute threads. Matched to the -T 16 the cluster sweeps pass, because the
# thread count feeds the kernels' batch sizing (`setBatchSize(-1 * threads)` in
# the table kernel, GC shards in the vector one) and therefore the round count.
COMPUTE_THREADS = 16

BYTES_PER_MB = 1e6

# Records are keyed on these when merging, so re-running one security model or
# one sweep leaves the rest of the file intact.
KEY_FIELDS = ("category", "security", "rows", "cols")


def parse_totals(text):
    """Per-party (rounds, rounds_max, bytes) lists from one run's output.

    ROUNDS_MAX postdates the first sweeps, so a build without it still parses;
    the caller records None for the depth in that case rather than failing.
    """
    rounds = [int(m) for m in re.findall(r"^ROUNDS_TOTAL:\s*(\d+)", text, re.M)]
    deepest = [int(m) for m in re.findall(r"^ROUNDS_MAX:\s*(\d+)", text, re.M)]
    written = [int(m) for m in re.findall(r"^BYTES_TOTAL:\s*(\d+)", text, re.M)]
    if not rounds or not written:
        return None
    return rounds, deepest, written


# Where MPI's stack trace starts. Everything the binary itself said -- the
# reason it aborted -- comes before this, so the trace is cut rather than
# tailed: the last lines of a crashed run are frame addresses, not the cause.
_TRACE_MARKERS = ("*** Process received signal ***", "prterun noticed that process")


def tail(text, lines=4):
    """The last few useful lines of a stream, for reporting a failed run."""
    kept = []
    for line in (text or "").splitlines():
        if any(m in line for m in _TRACE_MARKERS):
            break
        if line.strip():
            kept.append(line.rstrip())
    return kept[-lines:]


def configure_and_build(build_dir, security, protocol):
    print(f"Configuring CMake ({security}, PROTOCOL={protocol}, MPI)...", flush=True)
    subprocess.run(
        ["cmake", "..", f"-DPROTOCOL={protocol}", "-DCOMM=MPI", "-DOPT_LEVEL=3",
         "-DEXTRA=-DPRINT_COMMUNICATOR_STATISTICS"],
        cwd=build_dir, check=True, text=True)
    print(f"Building {EXP_NAME}...", flush=True)
    subprocess.run(["make", "-j", EXP_NAME], cwd=build_dir, check=True, text=True)
    print(flush=True)


def clear_extra(build_dir):
    """Drop EXTRA from the CMake cache.

    CMake caches it and run_experiment.py never passes -DEXTRA, so a leftover
    value would keep the statistics output switched on for every later build,
    including the actual cluster runs.
    """
    print("Clearing EXTRA from the CMake cache...", flush=True)
    subprocess.run(["cmake", "..", "-DEXTRA="], cwd=build_dir, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def measure(build_dir, mode, rows, cols):
    """(rounds, rounds_max, megabytes) for one configuration, or None if it produced none."""
    args = exp_args_for(mode, rows, cols).split()
    result = subprocess.run(
        ["mpirun", "-np", "2", f"./{EXP_NAME}", *args, "-b", "-1",
         "-t", str(COMPUTE_THREADS)],
        cwd=build_dir, capture_output=True, text=True)
    if result.returncode != 0:
        print(f"  WARNING: run exited {result.returncode}; skipping", flush=True)
        for line in tail(result.stderr) + tail(result.stdout):
            print(f"    | {line}", flush=True)
        return None
    totals = parse_totals(result.stdout)
    if totals is None:
        print("  WARNING: no totals in output; is the build missing "
              "-DPRINT_COMMUNICATOR_STATISTICS? skipping", flush=True)
        return None
    rounds, deepest, written = totals
    return (max(rounds), max(deepest) if deepest else None,
            sum(written) / BYTES_PER_MB)


def report_scaling(records):
    """Print how each metric moves along each axis of the measured grid.

    Not a correctness check -- the figure no longer assumes either quantity is
    flat in anything -- but the numbers that say which resource drives which
    panel, and the first place to look if a runtime cell surprises you.
    """
    for category in sorted({r["category"] for r in records}):
        group = [r for r in records if r["category"] == category]
        per_row = [r["bandwidth_mb"] / r["rows"] for r in group]
        rounds = [r["rounds"] for r in group]
        deep = [r["rounds_max"] for r in group if r["rounds_max"] is not None]
        depth = (f"depth {min(deep)}-{max(deep)}; " if deep else "")
        print(f"  {category}: rounds {min(rounds)}-{max(rounds)} "
              f"(x{max(rounds) / max(1, min(rounds)):.0f} across the grid); "
              f"{depth}"
              f"MB/row {min(per_row):.3g}-{max(per_row):.3g} "
              f"(x{max(per_row) / min(per_row):.2f})", flush=True)


def parse_args():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--rows", type=int, nargs="+", default=None,
                        help="Row counts to sweep (default: the same grid "
                             "run_time.py measures for this security model)")
    parser.add_argument("--cols", type=int, nargs="+", default=COLS,
                        help=f"Column counts to sweep (default: "
                             f"{' '.join(str(c) for c in COLS)})")
    parser.add_argument("--security", action="append",
                        choices=[key for key, _ in SECURITIES],
                        help="Only measure this security model (repeatable).")
    return parser.parse_args()


def main():
    args = parse_args()
    securities = [(key, p) for key, p in SECURITIES
                  if args.security is None or key in args.security]

    # Fail before building anything.
    for cols in args.cols:
        for security, _ in securities:
            assert_supported(cols, security)

    repo_root = Path(__file__).resolve().parents[3]
    build_dir = repo_root / "build"
    build_dir.mkdir(exist_ok=True)
    print(f"Repo root : {repo_root}")
    print(f"Build dir : {build_dir}\n", flush=True)

    # Sweeps that produced no measurement at all. Every cell failing looks
    # exactly like a sweep that ran, because the merge leaves the previous
    # file's records in place and the run still writes it back; without this a
    # missing dataset or a broken build reports "Done." and the stale numbers
    # stay in the figure.
    empty = []

    try:
        for security, protocol in securities:
            configure_and_build(build_dir, security, protocol)

            # The same cells run_time.py measures, so the two figures line up
            # square for square and one explains the other.
            rows = args.rows or [r for r in ROWS
                                 if r <= DEFAULT_MAX_ROWS[security]]
            plan, skipped = planned_grid(rows, args.cols, security)
            print(f"{security}: {sum(len(rs) for _, rs in plan)} cells"
                  + (f", skipping {len(skipped)}" if skipped else ""), flush=True)

            results = []
            for cols, row_values in plan:
                for rows_v in row_values:
                    for mode, category in MODES:
                        print(f"[{security}/{category}] rows={rows_v} cols={cols} "
                              f"W={element_bits(cols)}", flush=True)
                        measured = measure(build_dir, mode, rows_v, cols)
                        if measured is None:
                            continue
                        rounds, rounds_max, megabytes = measured
                        depth = "?" if rounds_max is None else rounds_max
                        print(f"  {rounds} rounds ({depth} deep), "
                              f"{megabytes:.2f} MB", flush=True)
                        results.append({
                            "category": category,
                            "security": security,
                            "rows": rows_v,
                            "cols": cols,
                            "elt_bits": element_bits(cols),
                            "char_bits": CHAR_BITS,
                            "rounds": rounds,
                            "rounds_max": rounds_max,
                            "bandwidth_mb": round(megabytes, 3),
                        })

            if not results:
                empty.append(security)

            out_path = output_json("size-comparison", f"comm-{security}")
            os.makedirs(os.path.dirname(out_path), exist_ok=True)
            merged = merge_results(out_path, results, KEY_FIELDS)
            with open(out_path, "w", encoding="utf-8") as f:
                json.dump({"system": SYSTEM, "security": security,
                           "results": merged}, f, indent=2)
                f.write("\n")
            print(f"\n  -> {out_path}", flush=True)
            print(f"  Scaling across the grid ({security}):", flush=True)
            report_scaling(results)
            print(flush=True)
    finally:
        clear_extra(build_dir)

    if empty:
        raise SystemExit(
            f"ERROR: measured nothing for {', '.join(empty)}; every cell failed. "
            f"The files on disk still hold the previous sweep's numbers.")

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
