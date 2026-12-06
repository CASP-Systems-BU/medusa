#!/usr/bin/env python3
"""Nearest-neighbor imputation on the OpenML credit-g dataset (ed_openml), swept
over database size, under both security models and both networks.

The swept axis is the number of candidate records the query is matched against.
Thread count is deliberately not swept: the engine splits work into 256-element
chunks (MINIMUM_CHUNK_SIZE, see backend/common/task.h), so credit-g's 1,000
records is 3 chunks and threads past the fourth get no work at all. Threads are
pinned at 16 and the size axis carries the scalability story instead.

What the figure reads off this is throughput -- candidate records sifted per
second. Under WAN the protocol is round-bound and the round count does not
depend on the number of records, so runtime is nearly flat as the database grows
(measured: 8x the records for 1.35x the time under malicious security) and
throughput climbs. Under LAN, compute dominates and throughput flattens out.

The edit-distance primitive is not fixed either. Medusa-Hydra and Medusa-Viper answer the same
query and neither dominates, so each (security, network, size) runs whichever one the cost model
makes cheaper and says so in the log. Semi-honest that is Viper throughout -- by 1.2-2.8x on the
LAN and 3.8-26x on the WAN, where Hydra's round count is what hurts; malicious it is Hydra, which
is also the only one available there (Yao shares have no authenticated conversion back into
SPDZ2k). See primitive_select.py for the arithmetic and the ceiling.

One run_experiment.py invocation per (security, network, size). Each writes its
own build/output.json, and they are appended into one file per mode:

    scripts/edit-distance/data/imputation/imputation-<security>-<network>.json

so that file holds one record per size, indexed by its -M argument.

Run this from the build directory (same as run_experiment.py).
"""

import os
import sys

sys.path.insert(0, os.path.abspath(
    os.path.join(os.path.dirname(os.path.abspath(__file__)), "..")))
from experiment_runner import DATA_ROOT, EDIT_DISTANCE_DIR, SETTINGS, env_list, run_raw
from primitive_select import describe, primitive_flag

EXP_NAME = "ed_openml"
# Candidate records matched against. credit-g has 1,000, which is the ceiling:
# ed_openml clamps -M to the rows actually in the dataset.
RECORDS = env_list("ED_RECORDS", [125, 250, 500, 1000])
# Garbled-circuit args, as in the other real-dataset runs (see main/run.py). Read only when the
# configuration lands on Viper; Hydra never garbles anything.
GC_ARGS = "-G -16"
COMPUTE_THREADS = 16
# Per-field character cap, i.e. the query length the cost model is asked about. ed_openml's own
# default for -L; restated here because the choice of primitive depends on it.
FIELD_LEN = 32
# Compared fields per record: every semantic column but the imputed one (see ed_openml.cpp's
# kFields). impute() runs one edit-distance call per compared field, so this scales the estimate.
COMPARE_FIELDS = 12
# (security-model key, -p value). 2 => semi-honest, 5 => malicious.
SECURITIES = [("semihonest", 2), ("malicious", 5)]

DATA_DIR = os.path.join(DATA_ROOT, "imputation")


def main():
    os.makedirs(DATA_DIR, exist_ok=True)
    for security, protocol in SECURITIES:
        for setting, comm_threads in SETTINGS:
            dest = os.path.join(DATA_DIR, f"imputation-{security}-{setting}.json")
            # Start each mode from scratch; the sizes below append to it in turn.
            if os.path.exists(dest):
                os.remove(dest)

            for rows in RECORDS:
                # The binary's own -P 0 would consult the same model, but run_experiment.py never
                # tells the runtime what the link is, so it would cost every configuration against
                # a free network. Decide here, where the network is known, and pass the answer.
                flag = primitive_flag(security, setting, rows=rows, cols=FIELD_LEN,
                                      calls=COMPARE_FIELDS)
                print(f"   primitive: {describe(security, setting, rows=rows, cols=FIELD_LEN, calls=COMPARE_FIELDS)}",
                      flush=True)
                output_path = run_raw(setting, comm_threads,
                                      f"-M {rows} -P {flag} {GC_ARGS}",
                                      COMPUTE_THREADS, protocol=protocol,
                                      exp_name=EXP_NAME,
                                      label=f"{security} M={rows}")
                if output_path is None:
                    continue
                with open(output_path, "r", encoding="utf-8") as src, \
                        open(dest, "a", encoding="utf-8") as out:
                    out.write(src.read())
                print(f"   -> {dest} (M={rows})", flush=True)


if __name__ == "__main__":
    main()
