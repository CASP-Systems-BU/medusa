#!/usr/bin/env python3
"""Schema matching over a 32-column slice of the Valentine benchmark (ed_valentine),
for the stable-matching approaches this runtime implements, under both security
models and both networks.

The approaches are selected with the binary's -A flag:

    A=1  Chothia et al. (table operators)  -> chothia-table
    A=2  ours (vector operators)           -> chothia-vector

The arithmetic Gale-Shapley variant (A=0) is still in the binary but no longer
measured here: the figure compares against Mondal et al.'s RAM-model
construction, which is benchmarked on MP-SPDZ by competitors/run_oblivsm.py
rather than built on this runtime.

Both compute the pairwise distance matrix the same way, so the only thing that
differs between them is the stable matching that consumes it. Semi-honest, that
is the batched Yao kernel for either variant; the distances then leave Yao only
as far as each matching requires -- Boolean shares for A=1, and A=2 carries them
into its own conversion. Under SPDZ2k (-p 5, the malicious setting) the baselines run
through their edaBits variants because SPDZ2k implements no packed Boolean operators; see
include/core/operators/schema_matching.h.

Which edit-distance primitive computes that matrix is decided per (security, network) by the cost
model rather than assumed, and passed in as -P; the sweep logs the pick and what it was picked
over. Both builds can run both primitives: every kernel trims the name padding obliviously, and
under SPDZ2k the Yao result leaves Yao through the authenticated daBit conversion.

Each (security, network, approach) is one run_experiment.py invocation whose
build/output.json is copied to

    scripts/edit-distance/data/schema-matching/<stem>-<security>-<network>.json

The per-approach round counts and bandwidth the plot annotates come from
estimate.py, which measures them from local two-party runs of this same binary.

Run this from the build directory (same as run_experiment.py).
"""

import argparse
import os
import shutil
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from experiment_runner import DATA_ROOT, EDIT_DISTANCE_DIR, SETTINGS, run_raw
from primitive_select import describe, primitive_flag

EXP_NAME = "ed_valentine"
# Two schemas of N columns each, taken from the Valentine pair's first N
# ground-truth correspondences, every name capped at L characters. The pair has
# 51 columns, but the RAM-model baseline's circuit admits only power-of-two set
# sizes and costs at least the cube of one, so the comparison runs at the
# largest power of two the pair holds outright rather than padding 51 up to 64
# and measuring that baseline on a quarter more participants than the rest. L is
# the longest column name in the slice, so no name is truncated.
N = 32
L = 45
# Five, matching every other sweep in here and the count the paper reports.
REPETITIONS = 5
# (algorithm flag, data-file stem).
ALGS = [(1, "chothia-table"), (2, "chothia-vector")]
# (security-model key, -p value). 2 => semi-honest, 5 => malicious (SPDZ2k).
SECURITIES = [("semihonest", 2), ("malicious", 5)]
COMPUTE_THREADS = 16

DATA_DIR = os.path.join(DATA_ROOT, "schema-matching")


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--security", action="append",
                        choices=[key for key, _ in SECURITIES],
                        help="Only run this security model (repeatable). Useful when a change "
                             "touches one of them: the other's data stays valid.")
    parser.add_argument("--prefix", default=None,
                        help="Node prefix passed to run_experiment.py as -x (default node0/node1)")
    parser.add_argument("--algorithm", action="append",
                        choices=[stem for _, stem in ALGS],
                        help="Only run this approach (repeatable). With --prefix, this is what "
                             "lets the two approaches be measured on two machine pairs at once; "
                             "they share no state, and each writes only its own data files.")
    args = parser.parse_args()
    securities = [(key, p) for key, p in SECURITIES
                  if args.security is None or key in args.security]
    algorithms = [(alg, stem) for alg, stem in ALGS
                  if args.algorithm is None or stem in args.algorithm]

    os.makedirs(DATA_DIR, exist_ok=True)
    for security, protocol in securities:
        for setting, comm_threads in SETTINGS:
            # Both approaches share the one distance computation, so the primitive is a
            # property of the (security, network) cell rather than of the matching. The matrix is
            # all-pairs, so it is N*N lanes wide however it is computed.
            flag = primitive_flag(security, setting, rows=N * N, cols=L)
            print(f"\n   primitive: {describe(security, setting, rows=N * N, cols=L)}", flush=True)
            # ED_SCHEMA_PRIMITIVE overrides the pick (0 = the binary's own cost-model call,
            # 1 = Hydra, 2 = Viper).
            if os.environ.get("ED_SCHEMA_PRIMITIVE") is not None:
                flag = int(os.environ["ED_SCHEMA_PRIMITIVE"])
                print(f"   primitive overridden: -P {flag}", flush=True)
            for alg, stem in algorithms:
                output_path = run_raw(
                    setting, comm_threads, f"-A {alg} -N {N} -L {L} -P {flag}",
                    COMPUTE_THREADS, protocol=protocol, exp_name=EXP_NAME,
                    rows=1, node_prefix=args.prefix, label=f"{security} {stem}",
                    repetitions=REPETITIONS)
                if output_path is None:
                    continue
                dest = os.path.join(DATA_DIR, f"{stem}-{security}-{setting}.json")
                shutil.copy(output_path, dest)
                print(f"   -> {dest}", flush=True)


if __name__ == "__main__":
    main()
