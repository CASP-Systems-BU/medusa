#!/usr/bin/env python3
"""Bandwidth for the SecurED comparison figure, for all three series.

Writes scripts/edit-distance/data/vector-comparison/bandwidth-<security>.json:

    {"results": [{"category": "ours"|"GC"|"SS", "m": <size>, "bandwidth_mb": ...}]}

which plot.py annotates its points with. Bandwidth does not depend on the
network, so there is one number per (category, size) rather than one per panel;
the SecurED numbers below confirm that empirically, being identical in the LAN
and WAN records of the same run.

The two sides come from different places, and neither needs the cluster:

``ours``
    Measured here, locally, one `mpirun -np 2 ./ed_idash` per size and security
    model with the communicator statistics compiled in, with the same flags and
    thread count vector-comparison/run_common.py passes.

    iDASH rather than the ed_pgp that run_common.py uses, because iDASH is what
    the figure compares against: SecurED's sweep reads iDASH, and the evaluation
    text describes both sides as slices of it. The choice does not affect the
    numbers -- MPC communication is oblivious, so the bytes depend on the input
    sizes and not on the sequences -- and that was checked rather than assumed:
    at 16 threads under semi-honest security the two benchmarks agree to the byte
    at every size (559.4 / 2198.5 / 4919.5 / 6156.1 MB). ed_pgp remains the right
    choice for the *timed* sweep, whose 4000-character slices have to be
    contiguous real sequence and so need PGP's ~16.5k records.

``GC`` / ``SS`` (SecurED)
    Read out of SecurED's own result files rather than re-run. run_secured.py
    already parses MP-SPDZ's `Global data sent = ... MB (all parties)` into
    every run record, so the bytes for the exact runs this figure plots are
    already on disk -- see --secured-semihonest / --secured-malicious. Only the
    threshold-10 records are used, which is what the plotted runtimes come from
    (their `mpspdz.time_seconds` match securED-<security>.json cell for cell).

Usage
-----
From the build directory, with the SecurED result files reachable:

    python3 ../scripts/edit-distance/vector-comparison/estimate.py \
        --secured-semihonest ~/secure-mpc/secure_edit_distance_results.json \
        --secured-malicious  ~/securED/secure_edit_distance_malicious_results.json

Either SecurED path may be omitted, in which case that security model's figure
keeps whatever SecurED bandwidth is already in the output file and only ``ours``
is refreshed.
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
SIZES = [1000, 2000, 3000, 4000]
# SPDZ2k aborts intermittently on its `assert(alpha_i != 0)` at these sizes, so
# a malicious-security cell can need many attempts before one runs clean; the
# largest here took thirteen. See measure_mb.
ATTEMPTS = 25
# (security-model key, -p value).
SECURITIES = [("semihonest", 2), ("malicious", 5)]
# Matched to run_common.py: the GC batch flag and thread count both feed the
# kernel's batch sizing, so they have to be the ones the timed runs used.
GC_ARGS = "-G -16"
COMPUTE_THREADS = 16

# SecurED sweeps two loose thresholds; the figure plots the 10% one.
SECURED_THRESHOLD_PCT = 10
# SecurED's mode string -> the category name this figure uses.
SECURED_CATEGORIES = {"gc": "GC", "ss": "SS"}

DATA_DIR = Path(os.environ.get("ED_DATA_ROOT") or REPO_ROOT / "scripts" / "edit-distance" / "data") / "vector-comparison"


def secured_bandwidth(path, security):
    """{(category, size): megabytes} from a SecurED results file.

    MP-SPDZ reports `Global data sent` across all parties, which is the same
    total-on-the-wire convention measure_mb uses for ``ours``. A run's records
    repeat per network with identical bytes, so the first one seen wins.
    """
    data = json.loads(Path(path).expanduser().read_text(encoding="utf-8"))
    out = {}
    for rec in data.get("results", []):
        if rec.get("threshold_pct") != SECURED_THRESHOLD_PCT:
            continue
        category = SECURED_CATEGORIES.get(rec.get("mode"))
        if category is None:
            continue
        for run in rec.get("runs", []):
            megabytes = (run.get("mpspdz") or {}).get("global_data_sent_mb")
            if megabytes is not None:
                out.setdefault((category, rec["n"]), float(megabytes))
                break
    if not out:
        print(f"  ! no threshold-{SECURED_THRESHOLD_PCT} bandwidth in {path}",
              file=sys.stderr)
    return out


def load_existing(path):
    """Records already on disk, keyed for merge, so a partial run keeps the rest."""
    if not path.exists():
        return {}
    try:
        data = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {}
    return {(r["category"], r["m"]): r for r in data.get("results", [])}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--secured-semihonest", default=None,
                        help="SecurED semi-honest results JSON (run_secured.py)")
    parser.add_argument("--secured-malicious", default=None,
                        help="SecurED malicious results JSON (run_secured_malicious.py)")
    parser.add_argument("--security", action="append",
                        choices=[key for key, _ in SECURITIES],
                        help="Only measure this security model (repeatable).")
    parser.add_argument("--skip-ours", action="store_true",
                        help="Only refresh the SecurED numbers; run no benchmarks.")
    args = parser.parse_args()

    securities = [(k, p) for k, p in SECURITIES
                  if args.security is None or k in args.security]
    secured_paths = {"semihonest": args.secured_semihonest,
                     "malicious": args.secured_malicious}

    build_dir = Path.cwd()
    DATA_DIR.mkdir(parents=True, exist_ok=True)
    print(f"Build dir : {build_dir}")
    print(f"Output dir: {DATA_DIR}\n", flush=True)

    try:
        for security, protocol in securities:
            out_path = DATA_DIR / f"bandwidth-{security}.json"
            records = load_existing(out_path)

            if not args.skip_ours:
                configure_and_build(build_dir, protocol, EXP_NAME)
                for size in SIZES:
                    exp_args = f"-B 0 -M {size} -N {size} {GC_ARGS}"
                    megabytes = measure_mb(build_dir, EXP_NAME, exp_args,
                                           COMPUTE_THREADS, attempts=ATTEMPTS)
                    if megabytes is None:
                        continue
                    print(f"  [{security}/ours] m=n={size}: {megabytes:.1f} MB",
                          flush=True)
                    records[("ours", size)] = {"category": "ours", "m": size,
                                               "bandwidth_mb": round(megabytes, 3)}

            path = secured_paths.get(security)
            if path:
                for (category, size), megabytes in secured_bandwidth(path, security).items():
                    print(f"  [{security}/{category}] m=n={size}: {megabytes:.1f} MB "
                          f"(from SecurED results)", flush=True)
                    records[(category, size)] = {"category": category, "m": size,
                                                 "bandwidth_mb": round(megabytes, 3)}

            results = [records[k] for k in sorted(records, key=lambda k: (k[0], k[1]))]
            out_path.write_text(json.dumps({
                "system": "vector-comparison-bandwidth",
                "security": security,
                "note": "Total megabytes on the wire across both parties; "
                        "independent of the network.",
                "results": results,
            }, indent=2) + "\n", encoding="utf-8")
            print(f"  -> {out_path} ({len(results)} records)\n", flush=True)
    finally:
        if not args.skip_ours:
            clear_extra(build_dir)

    print("Done.", flush=True)


if __name__ == "__main__":
    main()
