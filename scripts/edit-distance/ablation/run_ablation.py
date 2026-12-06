#!/usr/bin/env python3
"""Leave-one-out ablation of Medusa's optimizations.

Every arm is one run_experiment.py invocation of ed_idash with a runtime ablation mask
(--ed-opts, see include/core/math/distance.h) and/or compile-time macros passed through
CMake's EXTRA variable. EXTRA is always passed explicitly (empty for none), because CMake
caches it and an arm must never inherit the previous arm's macros.

Run from the build directory of the checkout that holds the ablation code, e.g.

    python3 ../scripts/edit-distance/ablation/run_ablation.py --security semihonest
    python3 ../scripts/edit-distance/ablation/run_ablation.py --security malicious --prefix aux0-

Results go to <ED_DATA_ROOT or data>/ablation/ablation-<security>.json, written
after every arm.
"""

import argparse
import datetime
import glob
import json
import os
import shlex
import statistics
import subprocess
import sys

HERE = os.path.dirname(os.path.abspath(__file__))
ED_DIR = os.path.dirname(HERE)
REPO = os.path.dirname(os.path.dirname(ED_DIR))
RUN_EXPERIMENT = os.path.join(REPO, "scripts", "run_experiment.py")
DATA_ROOT = os.environ.get("ED_DATA_ROOT") or os.path.join(ED_DIR, "data")

ALL, O1, O2, O3, HYYRO, B2A = 31, 1, 2, 4, 8, 16
SETTINGS = [("lan", 4), ("wan", -1)]
PROTOCOL = {"semihonest": 2, "malicious": 5}

# Workloads. Viper: one iDASH pair, m = n = 1000 (16-bit words, 2-bit alphabet); Hydra: a
# 10^4-row table of 32-character records against a 32-character query.
VIPER = "-B 0 -M 1000 -N 1000 -E 2 -W 16"
HYDRA = "-B 1 -R 10000 -C 32 -E 2 -W 32"
HYDRA_ONE_ROW = "-B 1 -R 1 -C 32 -E 2 -W 32"   # per-record execution, scaled by 10^4 later
PIN = "-G -16 -S 16"                              # GC batch / shards pinned unless ablated
NO_VIRT, SYNC, NO_HASH = "-DCDOUGH_NO_VIRTUAL_CONCAT", "-DGC_SYNC_SHIP", "-DGC_NO_HASH_BATCH"


def arms(security):
    """(arm, category, kernel, exp args, threads, EXTRA macros)."""
    sh = security == "semihonest"
    out = []
    # ---- Viper (Yao) ----
    v = lambda name, cat, args, threads=16, extra="": out.append(
        (name, cat, "viper", args, threads, extra))
    v("full", "-", f"{VIPER} {PIN} -Q {ALL}")
    v("-O1 batched equality", "B", f"{VIPER} {PIN} -Q {ALL & ~O1}")
    v("-O2 lazy score", "B", f"{VIPER} {PIN} -Q {ALL & ~O2}")
    v("-O3 stacking", "B", f"{VIPER} {PIN} -Q {ALL & ~O3}")
    v("-O3 -Hyyro", "B", f"{VIPER} {PIN} -Q {ALL & ~O3 & ~HYYRO}")
    v("-reduced-width equality", "B", f"{VIPER.replace('-E 2', '-E 16')} {PIN} -Q {ALL}")
    v("-virtual concat", "D", f"{VIPER} {PIN} -Q {ALL}", extra=NO_VIRT)
    v("-async table shipping", "D", f"{VIPER} {PIN} -Q {ALL}", extra=SYNC)
    if sh:
        v("-hash batching", "D", f"{VIPER} {PIN} -Q {ALL}", extra=NO_HASH)
    v("-sharding (1 connection)", "D", f"{VIPER} -G -16 -S 1 -Q {ALL}")
    v("-multithreading (1 thread)", "D", f"{VIPER} -G -16 -S 1 -Q {ALL}", threads=1)
    all_off_macros = " ".join([NO_VIRT, SYNC] + ([NO_HASH] if sh else []))
    v("all-off (Yao)", "C", f"{VIPER.replace('-E 2', '-E 16')} -G -16 -S 1 -Q 0", threads=1,
      extra=all_off_macros)
    if sh:
        v("Boolean instead of Yao (all on)", "C", f"{VIPER} -A 3 -Q {ALL}")
        v("Boolean instead of Yao (all off)", "C", f"{VIPER} -A 1", threads=1, extra=NO_VIRT)
    # ---- Hydra (Boolean / SPDZ2k) ----
    h = lambda name, cat, args, threads=16, extra="": out.append(
        (name, cat, "hydra", args, threads, extra))
    h("full", "-", f"{HYDRA} -Q {ALL}")
    h("-O1 batched equality", "B", f"{HYDRA} -Q {ALL & ~O1}")
    if sh:
        h("-O2 lazy score", "B", f"{HYDRA} -Q {ALL & ~O2}")
        h("-B2A batching", "B", f"{HYDRA} -Q {ALL & ~B2A}")
        h("-O3 stacking", "B", f"{HYDRA} -Q {ALL & ~O3}")
        h("-O3 -Hyyro", "B", f"{HYDRA} -Q {ALL & ~O3 & ~HYYRO}")
    else:
        h("-Hyyro", "B", f"{HYDRA} -Q {ALL & ~HYYRO}")
    h("-virtual concat", "D", f"{HYDRA} -Q {ALL}", extra=NO_VIRT)
    h("-multithreading (1 thread)", "D", f"{HYDRA} -Q {ALL}", threads=1)
    h("-SIMD across records (1 row; x10^4)", "C", f"{HYDRA_ONE_ROW} -Q {ALL}")
    h("all-off", "C", f"{HYDRA} -Q 0", threads=1, extra=NO_VIRT)
    return out


def parse_output(path):
    text = open(path).read().strip()
    dec, i, samples = json.JSONDecoder(), 0, []
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            break
        obj, i = dec.raw_decode(text, i)
        for sw in obj.get("raw_data", []):
            if isinstance(sw, dict) and "Overall" in sw:
                samples.append(sw["Overall"])
    return samples


def run(setting, comm, protocol, args, threads, extra, reps, prefix, env_extra=None):
    build = os.getcwd()
    out_json = os.path.join(build, "output.json")
    if os.path.exists(out_json):
        os.remove(out_json)
    cmd = [sys.executable, RUN_EXPERIMENT, "-s", setting, "-p", str(protocol), "-b", "-1",
           "-o", "3", "-a", args, "-n", str(comm), "-e", str(reps), "-T", str(threads),
           # Quoted, so several macros stay one -DEXTRA value through run_experiment.py's
           # shlex split (unquoted, the second macro became a stray CMake argument).
           f"-m=-DEXTRA={shlex.quote(extra)}"]
    if prefix:
        cmd += ["-x", prefix]
    cmd.append("ed_idash")
    print("   " + " ".join(cmd), flush=True)
    env = dict(os.environ, **(env_extra or {}))
    rc = subprocess.run(cmd, cwd=build, env=env).returncode
    return rc, (parse_output(out_json) if os.path.exists(out_json) else [])


def stats(xs):
    if not xs:
        return None
    return {"mean": statistics.mean(xs), "median": statistics.median(xs), "min": min(xs),
            "max": max(xs), "count": len(xs)}


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--security", required=True, choices=list(PROTOCOL))
    ap.add_argument("--prefix", default=None, help="node prefix (-x), e.g. aux0-")
    ap.add_argument("--networks", default="lan,wan")
    ap.add_argument("--short-reps", type=int, default=3)
    ap.add_argument("--only", default=None,
                    help="comma-separated arm names to run (default: all)")
    ap.add_argument("--out-suffix", default="",
                    help="suffix for the output file, e.g. -rerun")
    ap.add_argument("--long-seconds", type=float, default=300.0,
                    help="arms whose first sample exceeds this run only once")
    args = ap.parse_args()
    protocol = PROTOCOL[args.security]
    out_path = os.path.join(DATA_ROOT, "ablation",
                            f"ablation-{args.security}{args.out_suffix}.json")
    os.makedirs(os.path.dirname(out_path), exist_ok=True)
    results = []

    arm_list = arms(args.security)
    only = set(args.only.split(",")) if args.only else None
    if only is not None:
        arm_list = [a for a in arm_list if a[0] in only]

    # Order by macro set so each EXTRA value is compiled once per network.
    arm_list.sort(key=lambda a: a[5])
    for setting, comm in [s for s in SETTINGS if s[0] in args.networks.split(",")]:
        for name, cat, kernel, exp_args, threads, extra in arm_list:
            print(f"\n==== {args.security} {setting} {kernel}: {name} ====", flush=True)
            rc, samples = run(setting, comm, protocol, exp_args, threads, extra, 1, args.prefix)
            if samples and samples[0] < args.long_seconds and args.short_reps > 1:
                rc2, more = run(setting, comm, protocol, exp_args, threads, extra,
                                args.short_reps - 1, args.prefix)
                samples += more
            results.append({"security": args.security, "network": setting, "kernel": kernel,
                            "arm": name, "category": cat, "exp_args": exp_args,
                            "threads": threads, "extra": extra, "returncode": rc,
                            "samples": samples, "time_seconds": stats(samples)})
            with open(out_path + ".tmp", "w") as f:
                json.dump({"generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
                           "results": results}, f, indent=2)
            os.replace(out_path + ".tmp", out_path)
    # Leave the build without ablation macros.
    print(f"\nWrote {out_path}", flush=True)


if __name__ == "__main__":
    main()
