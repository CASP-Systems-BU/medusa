#!/usr/bin/env python3
"""Shared sweep for the vector edit-distance comparison against SecurED.

The semi-honest (run_semihonest.py) and malicious (run_malicious.py) runs are
identical except for the protocol flag and the file they write to, so both are
thin wrappers around ``sweep`` below. Everything lands in
scripts/edit-distance/data/vector-comparison/, next to the corresponding
securED-<security>.json in the same schema.

For each (setting, size) this runs ed_idash with
``-B 0 -M <size> -N <size> -G -16`` and 16 compute threads, comparing two slices of real
genomic sequence rather than generated strings. See
../experiment_runner.py for the invocation and the output schema.
"""

import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from experiment_runner import (SETTINGS, env_list, output_json, run_case, time_stats,
                               write_results)

# iDASH, because that is what this figure compares against: SecurED's own sweep
# reads iDASH, and the evaluation describes both sides as slices of it. Sizes
# past a single record are still contiguous real sequence -- record_prefix reads
# from the concatenated pool (dataset_utils.h), so a 4000-character slice runs on
# into the next record rather than being padded.
#
# This replaced ed_pgp, which the sweep used when the timings already on disk
# were measured. Those timings were not re-collected, because the two benchmarks
# put byte-for-byte identical traffic on the wire at every size in this sweep
# (559.4 / 2198.5 / 4919.5 / 6156.1 MB, semi-honest, 16 threads): the protocol is
# oblivious, so the work depends on the input sizes and not on the sequences.
EXP_NAME = "ed_idash"

SIZES = env_list("ED_SIZES", [1000, 2000, 3000, 4000])
SYSTEM = "secure-edit-distance"


def sweep(protocol: int, security: str):
    """Run the full (setting, size) grid under ``protocol`` and write
    data/vector-comparison/secure-edit-distance-<security>.json."""
    out_path = output_json("vector-comparison",
                           f"secure-edit-distance-{security}")

    results = []
    for setting, comm_threads in SETTINGS:
        for size in SIZES:
            exp_args = f"-B 0 -M {size} -N {size} -G -16"
            for samples in run_case(setting, comm_threads, exp_args, exp_name=EXP_NAME,
                                    protocol=protocol, label=f"m=n={size}"):
                results.append({
                    "category": "ours",
                    "network": setting,
                    "m": size,
                    "n": size,
                    "n_runs": len(samples),
                    "time_seconds": time_stats(samples),
                })
            write_results(out_path, SYSTEM, results)

    write_results(out_path, SYSTEM, results)
    print(f"\nWrote {len(results)} results to {out_path}", flush=True)
