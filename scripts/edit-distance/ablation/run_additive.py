#!/usr/bin/env python3
"""Cumulative (add-one-in) ablation of Medusa's optimizations, per kernel and security model.

Every chain has the same six steps, each adding to the previous one:
  R0  Boolean baseline     Myers with no optimizations, in bit shares
  R1  + O1                 batched equality
  R2  + O2                 lazy score (one batched B2A)
  R3  + O3                 stacked body (with the Hyyro carry form it is built around)
  R4  + Yao sharing        Viper only
  R5  + system optimizations
A step that does not exist in a setting is recorded as n/a with the reason, not run.

Workloads:
  viper  one pair, m = n = 1000 (iDASH, 2-bit characters)
  hydra  1000 records x 32 characters vs one 32-character query (8-bit characters, 32-bit
         elements)

R0-R4 run with the system optimizations off: 1 compute thread and
-DCDOUGH_NO_VIRTUAL_CONCAT, plus for Yao 1 shard, no GC batching, -DGC_SYNC_SHIP and (semi-honest)
-DGC_NO_HASH_BATCH. R5 turns all of them on (16 threads; Viper also -G -16 -S 16).

Kernels per row:
  semi-honest Viper  R0 -A 1 (levenshtein_distance_myers_baseline), R1-R3 -A 4 -Q (the same kernel
                     with O1-O3 switches; -Q 0 performs exactly R0's operations), R4-R5 -A 2
  malicious Viper    R0-R3 the SPDZ2k edaBit kernel on a 1-row table of length m (bit shares are
                     arithmetic shares of bits), R4-R5 -A 2 (authenticated garbling)
  semi-honest Hydra  R0 -A 1 -B 1 (table baseline), R1-R3 -A 2 -B 1 -Q, R5 -Q 31
  malicious Hydra    the edaBit kernel throughout

Run from the ablation checkout's build directory:
    python3 ../scripts/edit-distance/ablation/run_additive.py --kernel viper --prefix aux0-
Output: <ED_DATA_ROOT or data>/ablation/additive-<kernel>.json
"""
import argparse
import datetime
import json
import os
import sys

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from run_ablation import DATA_ROOT, PROTOCOL, SETTINGS, run, stats  # noqa: E402

NO_VIRT, SYNC, NO_HASH = "-DCDOUGH_NO_VIRTUAL_CONCAT", "-DGC_SYNC_SHIP", "-DGC_NO_HASH_BATCH"
VIPER_SIZE, HYDRA_ROWS, HYDRA_COLS = 1000, 1000, 32


def row(rid, name, args=None, threads=1, extra="", na=None, comm_only=False):
    return {"id": rid, "name": name, "args": args, "threads": threads, "extra": extra,
            "na": na, "comm_only": comm_only}


def chain(kernel, sec):
    sh = sec == "semihonest"
    out = []
    if kernel == "viper":
        v = f"-B 0 -M {VIPER_SIZE} -N {VIPER_SIZE}"
        yao_off = " ".join([NO_VIRT, SYNC] + ([NO_HASH] if sh else []))
        if sh:
            out += [
                row("R0", "Boolean baseline", f"-A 1 {v}", 1, NO_VIRT),
                row("C0", "check: -A 4 -Q 0 == R0", f"-A 4 {v} -Q 0", 1, NO_VIRT, comm_only=True),
                row("R1", "+ O1", f"-A 4 {v} -Q 1", 1, NO_VIRT),
                row("R2", "+ O2", f"-A 4 {v} -Q 3", 1, NO_VIRT),
                row("R3", "+ O3", f"-A 4 {v} -Q 31", 1, NO_VIRT),
            ]
        else:
            t = f"-B 1 -R 1 -C {VIPER_SIZE} -E 2"
            out += [
                row("R0", "Boolean baseline (SPDZ2k bit shares)", f"{t} -Q 0", 1, NO_VIRT),
                row("R1", "+ O1", f"{t} -Q 1", 1, NO_VIRT),
                row("R2", "+ O2", na="inherent: the edaBit kernel's score bits are already "
                                     "arithmetic shares, so every update is local"),
                row("R3", "+ O3 (Hyyro carry only)", f"{t} -Q 31", 1, NO_VIRT),
            ]
        out += [
            row("R4", "+ Yao sharing", f"-A 2 {v} -Q 31", 1, yao_off),
            row("R5", "+ system optimizations", f"-A 2 {v} -Q 31 -G -16 -S 16", 16, ""),
        ]
    else:
        t = f"-B 1 -R {HYDRA_ROWS} -C {HYDRA_COLS} -E 8 -W 32"
        if sh:
            out += [
                row("R0", "Boolean baseline", f"-A 1 {t}", 1, NO_VIRT),
                row("C0", "check: -A 2 -Q 0", f"-A 2 {t} -Q 0", 1, NO_VIRT, comm_only=True),
                row("R1", "+ O1", f"-A 2 {t} -Q 1", 1, NO_VIRT),
                row("R2", "+ O2 (with batched B2A)", f"-A 2 {t} -Q 19", 1, NO_VIRT),
                row("R3", "+ O3", f"-A 2 {t} -Q 31", 1, NO_VIRT),
            ]
        else:
            out += [
                row("R0", "Boolean baseline (SPDZ2k bit shares)", f"{t} -Q 0", 1, NO_VIRT),
                row("R1", "+ O1", f"{t} -Q 1", 1, NO_VIRT),
                row("R2", "+ O2", na="inherent: the edaBit kernel's score bits are already "
                                     "arithmetic shares, so every update is local"),
                row("R3", "+ O3 (Hyyro carry only)", f"{t} -Q 31", 1, NO_VIRT),
            ]
        out += [
            row("R4", "+ Yao sharing", na="Hydra is the secret-sharing primitive"),
            row("R5", "+ system optimizations",
                f"-A 2 {t} -Q 31" if sh else f"{t} -Q 31", 16, ""),
        ]
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--kernel", required=True, choices=["viper", "hydra"])
    ap.add_argument("--prefix", default=None)
    ap.add_argument("--reps", type=int, default=3)
    ap.add_argument("--securities", default="semihonest,malicious")
    ap.add_argument("--only", default=None, help="comma-separated row ids (may name comm-only rows)")
    ap.add_argument("--networks", default="lan,wan")
    ap.add_argument("--out-suffix", default="")
    a = ap.parse_args()
    out_path = os.path.join(DATA_ROOT, "ablation", f"additive-{a.kernel}{a.out_suffix}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results = []
    for sec in a.securities.split(","):
        rows = chain(a.kernel, sec)
        for r in rows:
            if r["na"] and not a.only:
                results.append({"security": sec, "network": None, **r})
        only = a.only.split(",") if a.only else None
        todo = sorted([r for r in rows if not r["na"]
                       and (r["id"] in only if only else not r["comm_only"])],
                      key=lambda r: r["extra"])
        for setting, comm in [s for s in SETTINGS if s[0] in a.networks.split(",")]:
            for r in todo:
                print(f"\n==== {a.kernel} {sec} {setting}: {r['id']} {r['name']} ====", flush=True)
                rc, samples = run(setting, comm, PROTOCOL[sec], r["args"], r["threads"],
                                  r["extra"], a.reps, a.prefix)
                results.append({"security": sec, "network": setting, **r, "returncode": rc,
                                "samples": samples, "time_seconds": stats(samples)})
                with open(out_path + ".tmp", "w") as f:
                    json.dump({"generated_at": datetime.datetime.now(
                        datetime.timezone.utc).isoformat(), "kernel": a.kernel,
                        "results": results}, f, indent=2)
                os.replace(out_path + ".tmp", out_path)
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
