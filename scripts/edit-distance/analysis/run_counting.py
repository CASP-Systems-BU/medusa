#!/usr/bin/env python3
"""Counting pass: the correlated randomness every experiment consumes (offline-phase sizes).

Every configuration of the full workloads, the vector comparison, imputation and schema matching
runs once on the LAN in a build with -DCOUNT_CORRELATIONS, with the arguments the paper's WAN
sweeps use (imputation's kernel is the cost model's WAN choice). Each party appends its consumed
correlated randomness to build/corr-counts.jsonl on its own host, and party 0's line (this host)
is recorded in data/preprocessing/medusa-counts.json. The counts depend on the kernel
and the input sizes, not on the network the run uses; analysis/preprocessing.py prices them.

Run from the build directory:
    python3 ../scripts/edit-distance/analysis/run_counting.py
"""

import argparse
import datetime
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ED_DIR = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ED_DIR))
sys.path.insert(0, ED_DIR)
from primitive_select import primitive_flag  # noqa: E402

RUN_EXPERIMENT = os.path.join(REPO, "scripts", "run_experiment.py")
DATA_ROOT = os.environ.get("ED_DATA_ROOT") or os.path.join(ED_DIR, "data")
SEC = {"semihonest": 2, "malicious": 5}


def configs(network="wan"):
    """(label, binary, security, args) mirroring the paper's sweeps on `network`."""
    out = []
    for sec in SEC:
        for exp in ("ed_idash", "ed_pgp", "ed_openml", "ed_valentine"):
            out.append((f"main/{exp}", exp, sec, "-G -16"))
        for size in (1000, 2000, 3000, 4000):
            out.append((f"vector/{size}", "ed_idash", sec, f"-B 0 -M {size} -N {size} -G -16"))
        for rows in (125, 250, 500, 1000):
            flag = primitive_flag(sec, network, rows=rows, cols=32, calls=12)
            out.append((f"imputation/{rows}", "ed_openml", sec, f"-M {rows} -P {flag} -G -16"))
        # -P 0: the kernel ed_valentine's cost model picks.
        for alg, stem in ((1, "chothia-table"), (2, "chothia-vector")):
            out.append((f"schema/{stem}", "ed_valentine", sec, f"-A {alg} -N 32 -L 45 -P 0"))
    return out


def run(setting, comm, protocol, exp, args, extra, reps=1):
    build = os.getcwd()
    out_json = os.path.join(build, "output.json")
    if os.path.exists(out_json):
        os.remove(out_json)
    cmd = [sys.executable, RUN_EXPERIMENT, "-s", setting, "-p", str(protocol), "-b", "-1",
           "-o", "3", "-a", args, "-n", str(comm), "-e", str(reps), "-T", "16",
           f"-m=-DEXTRA={extra}"]
    cmd.append(exp)
    print("   " + " ".join(cmd), flush=True)
    rc = subprocess.run(cmd, cwd=build).returncode
    samples = []
    if os.path.exists(out_json):
        text, dec, i = open(out_json).read().strip(), json.JSONDecoder(), 0
        while i < len(text):
            while i < len(text) and text[i].isspace():
                i += 1
            if i >= len(text):
                break
            obj, i = dec.raw_decode(text, i)
            samples += [sw["Overall"] for sw in obj.get("raw_data", [])
                        if isinstance(sw, dict) and "Overall" in sw]
    return rc, samples


def save(path, results):
    os.makedirs(os.path.dirname(path), exist_ok=True)
    with open(path + ".tmp", "w") as f:
        json.dump({"generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                   "results": results}, f, indent=2)
    os.replace(path + ".tmp", path)


def phase_count():
    path = os.path.join(DATA_ROOT, "preprocessing", "medusa-counts.json")
    corr = os.path.join(os.getcwd(), "corr-counts.jsonl")
    results = []
    for label, exp, sec, args in configs():
        if os.path.exists(corr):
            os.remove(corr)
        rc, samples = run("lan", 4, SEC[sec], exp, args, "-DCOUNT_CORRELATIONS")
        lines = [json.loads(l) for l in open(corr)] if os.path.exists(corr) else []
        results.append({"label": label, "binary": exp, "security": sec, "args": args,
                        "returncode": rc, "lan_seconds": samples, "party0_counts": lines})
        save(path, results)
    print(f"Wrote {path}", flush=True)


if __name__ == "__main__":
    argparse.ArgumentParser(description=__doc__.splitlines()[0]).parse_args()
    phase_count()
