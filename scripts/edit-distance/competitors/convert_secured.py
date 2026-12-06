#!/usr/bin/env python3
"""Convert SecurED's raw results into the vector-comparison data the figure reads.

run_secured.py (semi-honest) and run_secured_malicious.py (malicious) write one raw JSON per sweep
at the SecurED checkout's root:

    <SecurED>/secure_edit_distance_results.json             semi-honest (yao-party.x, semi2k)
    <SecurED>/secure_edit_distance_malicious_results.json   malicious (real-bmr-party.x)

Each entry is one (network, mode, n, threshold) configuration with its individual runs. This
script turns them into the schema of data/vector-comparison/securED-<security>.json:

    {"system": "securED", "generated_at": ..., "results": [
        {"category": "GC" | "SS", "network": "lan" | "wan", "m": n, "n": n, "n_runs": k,
         "time_seconds": {"mean", "median", "min", "max", "stdev", "count"}}, ...]}

The time of a run is the online time MP-SPDZ reports for party 0 ("Time = ... seconds", stored as
mpspdz.time_seconds), not the wall clock of the process, which also includes program loading.
Only runs that succeeded on both parties count, and stdev is the sample standard deviation. Only
the threshold the figure uses is kept (default 10%: SecurED's band is 10% of the input length).

Several raw files may be given (e.g. LAN and WAN swept separately); a later file's cell replaces
an earlier one's. With --merge, cells already in the output file that no input covers are kept.

Usage:
    python3 convert_secured.py semihonest $SECURED_ROOT/secure_edit_distance_results.json
    python3 convert_secured.py malicious  $SECURED_ROOT/secure_edit_distance_malicious_results.json \\
        [more.json ...] [--merge] [--out PATH] [--threshold-pct 10]
"""

import argparse
import datetime
import json
import os
import statistics
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ED_DIR = os.path.dirname(HERE)
DATA_DIR = os.path.join(os.environ.get("ED_DATA_ROOT") or os.path.join(ED_DIR, "data"), "vector-comparison")


def run_ok(run):
    return (run.get("returncode0") == 0 and run.get("returncode1") == 0
            and not run.get("timed_out")
            and run.get("mpspdz", {}).get("time_seconds") is not None)


def summarize(times):
    return {
        "mean": round(statistics.mean(times), 6),
        "median": round(statistics.median(times), 6),
        "min": round(min(times), 6),
        "max": round(max(times), 6),
        "stdev": round(statistics.stdev(times), 6) if len(times) > 1 else 0.0,
        "count": len(times),
    }


def cells_from(path, security, threshold_pct):
    raw = json.load(open(path))
    declared = raw.get("metadata", {}).get("security_model")
    if declared and declared.replace("-", "") != security:
        sys.exit(f"{path}: security_model is {declared!r}, not {security!r}")
    cells = {}
    for e in raw.get("results", []):
        if e.get("status") != "ok" or e.get("threshold_pct") != threshold_pct:
            continue
        times = [r["mpspdz"]["time_seconds"] for r in e.get("runs", []) if run_ok(r)]
        if not times:
            continue
        key = (e["mode"].upper(), e["network"], e["n"])
        cells[key] = {"category": key[0], "network": key[1], "m": key[2], "n": key[2],
                      "n_runs": len(times), "time_seconds": summarize(times)}
    return cells


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("security", choices=["semihonest", "malicious"])
    ap.add_argument("inputs", nargs="+", help="raw SecurED result JSON files, in order")
    ap.add_argument("--out", help="output path (default data/vector-comparison/securED-<security>.json)")
    ap.add_argument("--threshold-pct", type=int, default=10)
    ap.add_argument("--merge", action="store_true",
                    help="keep cells of the existing output that no input covers")
    args = ap.parse_args()
    out = args.out or os.path.join(DATA_DIR, f"securED-{args.security}.json")

    cells = {}
    if args.merge and os.path.exists(out):
        for r in json.load(open(out))["results"]:
            cells[(r["category"], r["network"], r["m"])] = r
    for path in args.inputs:
        cells.update(cells_from(path, args.security, args.threshold_pct))
    if not cells:
        sys.exit("no successful runs at the requested threshold")

    order = {"GC": 0, "SS": 1, "lan": 0, "wan": 1}
    results = [cells[k] for k in sorted(cells, key=lambda k: (order[k[0]], order[k[1]], k[2]))]
    doc = {"system": "securED",
           "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
           "results": results}
    with open(out, "w") as f:
        json.dump(doc, f, indent=2)
        f.write("\n")
    print(f"wrote {len(results)} cells to {out}")


if __name__ == "__main__":
    main()
