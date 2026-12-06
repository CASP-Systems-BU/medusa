#!/usr/bin/env python3
"""
Round and bandwidth measurements for the schema-matching ablation.

Builds ed_valentine once per security model and runs each of the algorithm
variants this runtime implements (-A 1, 2) locally over MPI, reading the round
and byte counts the communicator reports:

    semi-honest -> PROTOCOL=2   (Yao distance kernel, packed-Boolean baselines)
    malicious   -> PROTOCOL=5   (SPDZ2k, edaBits baselines)

Both are measured the same way, at the same layer, on the same code the cluster
experiments run, so the two panels of the figure are directly comparable. The
counts come from Communicator::rounds / ::bytes_sent, surfaced as the
`ROUNDS_TOTAL:` / `ROUNDS_MAX:` / `BYTES_TOTAL:` lines that
RunTime::print_communicator_statistics emits under
-DPRINT_COMMUNICATOR_STATISTICS (off by default, so ordinary experiment runs stay
quiet; this script turns it on through the CMake EXTRA hook).

Neither quantity depends on the network, so one measurement per (security,
variant) covers both the LAN and WAN points of the figure.

A round is one network round trip a party initiates -- see the comment on
Communicator::rounds for the exact rule. Each party prints its own totals; both
round counts are taken as the max over parties (they agree to within a handful of
end-of-run MAC checks) and bytes as the sum, i.e. total data on the wire, which
matters because Yao is heavily asymmetric between garbler and evaluator.

Rounds: depth, not work
-----------------------
There is one communicator per compute thread, so ROUNDS_TOTAL is a sum over
threads: it measures how much round-trip work the protocol does, not how long
that work takes, because threads run concurrently. ROUNDS_MAX is the max over
threads, and rounds *within* a thread are serialized, so it is the depth a
latency term multiplies. The figure plots rounds against measured runtime, and
its whole claim is that rounds are what the runtime is made of, so `rounds` here
is ROUNDS_MAX; ROUNDS_TOTAL is recorded alongside it as `rounds_total` for
reference. Multiplying ROUNDS_TOTAL by the RTT exceeds the measured WAN runtimes,
which is impossible for a depth -- see scripts/edit-distance/cost-model/.

What one counted round costs is not the same in the two security models, so do
not multiply either file by an RTT without checking against the runtimes. Wall
time per unit of ROUNDS_MAX, over the 12Gbit/6.5ms-per-link WAN of wan-sim.py,
measured against the run.py timings for this same binary:

    semi-honest   4.3-7.2 ms/round  ~ one one-way delay or less
    malicious    14.6-25.9 ms/round ~ one full round trip or more

The semi-honest kernels' rounds are simultaneous exchanges -- both parties send
at once and each counts a round -- so a step costs one one-way delay, and
depth * RTT overshoots the measured runtime by about 2x. SPDZ2k's rounds are
genuine round trips. This is a property of the protocol stacks, not of the
measurement; the counts below are the depth either way.

Both counts depend on the thread count, which sets the kernels' batch sizing
(`gc-batch`/`gc-shards` default to the thread count in ed_valentine), so this
runs at the same -t COMPUTE_THREADS the cluster sweeps pass via run.py's -T.
Measuring at the default -t 1 describes a configuration nobody ran.

Writes four files per variant into scripts/edit-distance/data/schema-matching/:
one pair for the whole run and one for the stable matching alone, which
ed_valentine reports as a delta across the phase (see
RunTime::print_communicator_statistics_since). The figure plots the matching
pair, because one of the three approaches computes no distances at all and only
the matching is common to all three.

    <stem>-<security>-rounds.json               {"rounds": {avg, min, max, num_runs},
                                                 "rounds_total": {...}, "threads": T}
    <stem>-<security>-bandwidth.json            {"2pc": {avg_total_mb, ...}}
    <stem>-<security>-matching-rounds.json      the same, for the matching phase
    <stem>-<security>-matching-bandwidth.json

which is what data_loader.rounds_count and data_loader.bandwidth_mb expect.

Usage
-----
From the repo root:

    python3 scripts/edit-distance/schema-matching/estimate.py [--n N] [--L L] [--runs R]

Defaults: N=32, L=45, runs=1 (the parameters run.py measures -- the pair's
32-column slice, at the longest column name in it; the counts are
deterministic, so one run is enough). The statistics flag is cleared from the
CMake cache on the way out, so later experiment builds are unaffected.
"""

import os
import argparse
import json
import re
import subprocess
from pathlib import Path
from statistics import mean

# (algorithm flag, data-file stem)
VARIANTS = [
    (1, "chothia-table"),
    (2, "chothia-vector"),
]

# (security-model key, cmake PROTOCOL value)
SECURITIES = [
    ("semihonest", 2),
    ("malicious", 5),
]

BYTES_PER_MB = 1e6

# Compute threads. Matched to the -T 16 run.py passes, because the thread count
# feeds the kernels' batch sizing (ed_valentine's `gc-batch`/`gc-shards` default
# to it) and therefore both the round counts and the bytes. The binary's own
# default is -t 1, which is a configuration none of the runs in the figure used.
COMPUTE_THREADS = 16


def run(cmd, cwd, capture=False, **kwargs):
    """Run a command, failing with its output rather than just its exit code.

    Under `capture`, a CalledProcessError carries the binary's message on its
    .stderr and prints none of it, so an abort -- a missing dataset, an
    unsupported width -- surfaces as a bare exit code.
    """
    try:
        return subprocess.run(cmd, cwd=cwd, check=True, text=True,
                              capture_output=capture, **kwargs)
    except subprocess.CalledProcessError as e:
        for stream in (e.stderr, e.stdout):
            for line in (stream or "").splitlines()[-6:]:
                if line.strip():
                    print(f"    | {line.rstrip()}")
        raise


def parse_totals(text, prefix=""):
    """Per-party (rounds_total, rounds_max, bytes) from a run's output.

    Each is one entry per party. ROUNDS_MAX postdates the first measurements, so
    a build without it still parses and the caller falls back to the total.

    ``prefix`` selects the phase: "" is the whole run, "MATCHING_" the stable
    matching alone, which ed_valentine reports as a delta across the phase (see
    RunTime::print_communicator_statistics_since).
    """
    rounds = [int(m) for m in re.findall(r"^%sROUNDS_TOTAL:\s*(\d+)" % prefix, text, re.M)]
    deepest = [int(m) for m in re.findall(r"^%sROUNDS_MAX:\s*(\d+)" % prefix, text, re.M)]
    written = [int(m) for m in re.findall(r"^%sBYTES_TOTAL:\s*(\d+)" % prefix, text, re.M)]
    if not rounds or not written:
        return None
    return rounds, deepest, written


def summary(values):
    return {
        "avg": mean(values),
        "min": min(values),
        "max": max(values),
        "num_runs": len(values),
    }


def clear_extra(build_dir):
    """Drop EXTRA from the CMake cache.

    CMake caches it, and run_experiment.py never passes -DEXTRA, so a leftover
    value would keep the statistics output switched on for every later build --
    including the actual experiment runs.
    """
    print("Clearing EXTRA from the CMake cache…")
    subprocess.run(["cmake", "..", "-DEXTRA="], cwd=build_dir, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def main():
    parser = argparse.ArgumentParser(description="Schema-matching round/bandwidth measurement")
    parser.add_argument("--n", type=int, default=32, help="Schema size (default 32)")
    parser.add_argument("--L", type=int, default=45, help="String length (default 45)")
    parser.add_argument("--runs", type=int, default=1, help="Repetitions per variant (default 1)")
    parser.add_argument("--threads", type=int, default=COMPUTE_THREADS,
                        help=f"Compute threads, -t (default {COMPUTE_THREADS}, "
                             f"matching the -T run.py passes)")
    args = parser.parse_args()

    script_path = Path(__file__).resolve()
    repo_root = script_path.parents[3]
    build_dir = repo_root / "build"
    out_dir = Path(os.environ.get("ED_DATA_ROOT") or repo_root / "scripts" / "edit-distance" / "data") / "schema-matching"
    out_dir.mkdir(parents=True, exist_ok=True)

    print(f"Repo root : {repo_root}")
    print(f"Build dir : {build_dir}")
    print(f"Output dir: {out_dir}")
    print(f"Params    : N={args.n}, L={args.L}, runs={args.runs}, "
          f"threads={args.threads}\n")

    build_dir.mkdir(exist_ok=True)

    try:
        measure(args, build_dir, out_dir)
    finally:
        clear_extra(build_dir)

    print("Done.")


def measure(args, build_dir, out_dir):
    for security, protocol in SECURITIES:
        print(f"Configuring CMake ({security}, PROTOCOL={protocol}, MPI)…")
        run(["cmake", "..", f"-DPROTOCOL={protocol}", "-DCOMM=MPI", "-DOPT_LEVEL=3",
             "-DEXTRA=-DPRINT_COMMUNICATOR_STATISTICS"], cwd=build_dir)
        print("Building ed_valentine…")
        run(["make", "-j", "ed_valentine"], cwd=build_dir)
        print()

        for alg_id, stem in VARIANTS:
            # phase key -> (depth, work, MB) samples. "" is the whole run and
            # "MATCHING_" the stable matching alone; the figure plots the latter,
            # and the former is what the run as a whole cost.
            samples = {"": ([], [], []), "MATCHING_": ([], [], [])}
            print(f"[{security}/{stem}] running {args.runs} repetition(s) with -A {alg_id}…")
            for i in range(1, args.runs + 1):
                result = run(
                    ["mpirun", "-np", "2", "./ed_valentine",
                     "-N", str(args.n), "-L", str(args.L), "-A", str(alg_id),
                     "-b", "-1", "-t", str(args.threads)],
                    cwd=build_dir, capture=True,
                )
                totals = parse_totals(result.stdout)
                if totals is None:
                    print(f"  WARNING: no totals in run {i}; is the build missing "
                          f"-DPRINT_COMMUNICATOR_STATISTICS? skipping")
                    continue
                for phase in samples:
                    parsed = parse_totals(result.stdout, phase)
                    if parsed is None:
                        if phase:
                            print(f"  WARNING: run {i} reported no {phase}* lines; the "
                                  f"build predates the phase instrumentation in "
                                  f"RunTime::print_communicator_statistics_since")
                        continue
                    rounds, deepest, written = parsed
                    if not deepest:
                        print(f"  WARNING: run {i} reported no ROUNDS_MAX; the build "
                              f"predates it. Falling back to ROUNDS_TOTAL, which is a "
                              f"sum over threads and overstates the depth.")
                        deepest = rounds
                    depth, work, mb = samples[phase]
                    depth.append(max(deepest))
                    work.append(max(rounds))
                    mb.append(sum(written) / BYTES_PER_MB)
                whole, matching = samples[""], samples["MATCHING_"]
                print(f"  run {i}/{args.runs}: {whole[0][-1]} rounds deep "
                      f"({whole[1][-1]} total over {args.threads} threads), "
                      f"{whole[2][-1]:.2f} MB"
                      + (f"  |  matching: {matching[0][-1]} deep, {matching[2][-1]:.2f} MB"
                         if matching[0] else ""))

            if not samples[""][0]:
                print(f"  ERROR: no valid samples for {security}/{stem}, skipping\n")
                continue

            written_files = []
            for phase, (depth_samples, work_samples, mb_samples) in samples.items():
                if not depth_samples:
                    continue
                # The matching-phase files carry the infix the plotting script
                # reads; the whole-run ones keep the original names.
                infix = "-matching" if phase else ""
                rounds_path = out_dir / f"{stem}-{security}{infix}-rounds.json"
                payload = {
                    # `rounds` is the depth (ROUNDS_MAX): the count a latency term
                    # multiplies, and what the figure plots against runtime.
                    "rounds": summary(depth_samples),
                    "rounds_total": summary(work_samples),
                    "threads": args.threads,
                }
                if phase:
                    payload["phase"] = ("stable matching only (excludes the distance "
                                        "kernel), measured as a delta across the phase")
                rounds_path.write_text(json.dumps(payload, indent=2) + "\n")

                bw = summary(mb_samples)
                bandwidth_path = out_dir / f"{stem}-{security}{infix}-bandwidth.json"
                bandwidth_path.write_text(json.dumps({"2pc": {
                    "avg_total_mb": round(bw["avg"], 3),
                    "min_total_mb": round(bw["min"], 3),
                    "max_total_mb": round(bw["max"], 3),
                    "num_runs": bw["num_runs"],
                }}, indent=2) + "\n")
                written_files += [rounds_path.name, bandwidth_path.name]
                label = "matching" if phase else "whole run"
                print(f"  {label}: avg={mean(depth_samples):.0f} rounds deep, "
                      f"{mean(work_samples):.0f} total, {mean(mb_samples):.2f} MB")
            print(f"  → wrote {', '.join(written_files)}\n")


if __name__ == "__main__":
    main()
