#!/usr/bin/env python3
"""Rounds and bytes for every row of the cumulative ablation (run_additive.py).

Network-independent and deterministic, so each row is measured once with a local two-party MPI
run of a build carrying -DPRINT_COMMUNICATOR_STATISTICS (plus the row's own macros), as
bandwidth_common.py does for the paper's figures. Records, per row:
  rounds_max  ROUNDS_MAX, max over parties (max over threads: the serialized depth)
  rounds      ROUNDS_TOTAL, max over parties (sum over threads: total round trips)
  mb          BYTES_TOTAL summed over both parties, in MB (1e6 bytes)

With --test (semi-honest Viper), first checks the new -A 4 kernel against the plaintext oracle for
every switch combination at several shapes; any mismatch aborts.

Run from a *separate* build directory of the ablation checkout (it reconfigures CMake):
    python3 ../scripts/edit-distance/ablation/measure_additive_comm.py --kernel viper --test
"""
import argparse
import json
import os
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.dirname(HERE))
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "size-comparison"))
from bandwidth_common import tail  # noqa: E402
from run_ablation import DATA_ROOT, PROTOCOL  # noqa: E402
from run_additive import chain  # noqa: E402
from run_comm import parse_totals  # noqa: E402

EXP = "ed_idash"


def build(protocol, extra):
    flags = " ".join(["-DPRINT_COMMUNICATOR_STATISTICS"] + extra.split())
    subprocess.run(["cmake", "..", f"-DPROTOCOL={protocol}", "-DCOMM=MPI", "-DOPT_LEVEL=3",
                    f"-DEXTRA={flags}"], check=True, stdout=subprocess.DEVNULL)
    subprocess.run(["make", "-j", "64", EXP], check=True, stdout=subprocess.DEVNULL)


def mpirun(args, threads):
    return subprocess.run(["mpirun", "-np", "2", f"./{EXP}", *args.split(), "-b", "-1",
                           "-t", str(threads)], capture_output=True, text=True)


def measure(args, threads):
    r = mpirun(args, threads)
    if r.returncode != 0:
        print("   run failed:", *tail(r.stderr), *tail(r.stdout), sep="\n    ", flush=True)
        return None
    tot = parse_totals(r.stdout)
    if tot is None:
        print("   no statistics in output", flush=True)
        return None
    rounds, deepest, written = tot
    return {"rounds": max(rounds), "rounds_max": max(deepest) if deepest else None,
            "mb": round(sum(written) / 1e6, 4)}


def oracle_test():
    """-A 4 against the plaintext oracle (mode 0 verifies alg 4 and throws on a mismatch)."""
    build(PROTOCOL["semihonest"], "")
    bad = 0
    for m, n in [(1, 1), (1, 6), (6, 1), (7, 7), (33, 20), (64, 64), (100, 100)]:
        for q in (0, 1, 2, 3, 4, 8, 12, 15, 31):
            r = mpirun(f"-A 4 -B 0 -M {m} -N {n} -Q {q}", 4)
            ok = r.returncode == 0 and "Edit distance =" in r.stdout
            bad += not ok
            if not ok:
                print(f"   FAIL m={m} n={n} Q={q}", *tail(r.stderr), *tail(r.stdout),
                      sep="\n    ", flush=True)
    print(f"oracle test: {63 - bad}/63 passed", flush=True)
    return bad == 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True, choices=["viper", "hydra"])
    ap.add_argument("--securities", default="semihonest,malicious")
    ap.add_argument("--test", action="store_true")
    a = ap.parse_args()
    if a.test and not oracle_test():
        sys.exit(1)
    out_path = os.path.join(DATA_ROOT, "ablation", f"additive-{a.kernel}-comm.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results = []
    for sec in a.securities.split(","):
        last_extra = None
        for r in sorted([r for r in chain(a.kernel, sec) if not r["na"]],
                        key=lambda r: r["extra"]):
            if r["extra"] != last_extra:
                print(f"== build {sec} EXTRA='{r['extra']}'", flush=True)
                build(PROTOCOL[sec], r["extra"])
                last_extra = r["extra"]
            m = measure(r["args"], r["threads"])
            print(f"   {sec} {r['id']} {r['name']}: {m}", flush=True)
            results.append({"security": sec, **r, **(m or {"error": True})})
            with open(out_path, "w") as f:
                json.dump({"kernel": a.kernel, "results": results}, f, indent=2)
    subprocess.run(["cmake", "..", "-DEXTRA="], stdout=subprocess.DEVNULL)
    print(f"Wrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
