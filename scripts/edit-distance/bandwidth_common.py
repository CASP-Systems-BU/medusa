#!/usr/bin/env python3
"""Local bandwidth measurement for the evaluation figures.

Every figure in the evaluation section annotates its points with the bytes the
protocol puts on the wire. Those bytes do not depend on the network and are
deterministic, so none of them need the cluster or a rerun of the timed
experiment: one local two-party MPI run per configuration produces the same
number the timed run.

Thread count matters and is not optional. The thread count feeds the kernels'
batch sizing (`gc-batch`/`gc-shards` default to it), so a measurement taken at
the binary's default -t 1 describes a configuration the timed runs never used.
Every caller here passes the same thread count its run script passes.

Datasets: ed_openml (credit-g) and ed_pgp ship with the repo, and so does the
iDASH 2016 file ed_idash reads, so all of them measure locally.
"""

import re
import subprocess
from pathlib import Path

BYTES_PER_MB = 1e6

REPO_ROOT = Path(__file__).resolve().parents[2]

# Where MPI's stack trace starts; everything the binary itself said comes before.
_TRACE_MARKERS = ("*** Process received signal ***", "prterun noticed that process")


def tail(text, lines=4):
    """The last few useful lines of a stream, for reporting a failed run."""
    kept = []
    for line in (text or "").splitlines():
        if any(m in line for m in _TRACE_MARKERS):
            break
        if line.strip():
            kept.append(line.rstrip())
    return kept[-lines:]


def configure_and_build(build_dir, protocol, exp_name, quiet=True):
    """Configure with the statistics flag on and build one benchmark."""
    print(f"Configuring CMake (PROTOCOL={protocol}, MPI) and building {exp_name}...",
          flush=True)
    subprocess.run(
        ["cmake", "..", f"-DPROTOCOL={protocol}", "-DCOMM=MPI", "-DOPT_LEVEL=3",
         "-DEXTRA=-DPRINT_COMMUNICATOR_STATISTICS"],
        cwd=build_dir, check=True, text=True,
        stdout=subprocess.DEVNULL if quiet else None)
    subprocess.run(["make", "-j", exp_name], cwd=build_dir, check=True, text=True,
                   stdout=subprocess.DEVNULL if quiet else None)


def clear_extra(build_dir):
    """Drop EXTRA from the CMake cache.

    CMake caches it and run_experiment.py never passes -DEXTRA, so a leftover
    value would keep the statistics output switched on for every later build,
    including the actual timed runs.
    """
    print("Clearing EXTRA from the CMake cache...", flush=True)
    subprocess.run(["cmake", "..", "-DEXTRA="], cwd=build_dir, check=False,
                   stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)


def parse_bytes(text):
    """Per-party byte counts from a run's output, one entry per party."""
    return [int(m) for m in re.findall(r"^BYTES_TOTAL:\s*(\d+)", text, re.M)]


def measure_mb(build_dir, exp_name, exp_args, threads, attempts=3):
    """Megabytes on the wire for one configuration, or None if the run failed.

    ``exp_args`` is the benchmark's own flag string, exactly as the timed run
    script passes it to run_experiment.py's -a.

    A failed run is retried rather than skipped. SPDZ2k asserts that its MAC key
    share is non-zero (spdz2k_npc.h, `assert(alpha_i != 0)`, marked optional
    there) and that draw is random, so a malicious-security run aborts on it
    intermittently -- the same configuration succeeds on a later attempt.

    Only a clean exit counts. The statistics print before teardown, so an aborted
    run can leave a `BYTES_TOTAL:` line behind that reflects however far it got;
    accepting that would silently record a short count as if it were the real
    one. A partial measurement is worse than a missing one, because nothing
    downstream can tell it apart.
    """
    cmd = ["mpirun", "-np", "2", f"./{exp_name}", *exp_args.split(),
           "-b", "-1", "-t", str(threads)]
    for attempt in range(1, attempts + 1):
        result = subprocess.run(cmd, cwd=build_dir, capture_output=True, text=True)
        written = parse_bytes(result.stdout)
        if result.returncode == 0 and len(written) >= 2:
            return sum(written) / BYTES_PER_MB

        if result.returncode == 0:
            print("    WARNING: clean exit but no BYTES_TOTAL; is the build "
                  "missing -DPRINT_COMMUNICATOR_STATISTICS? skipping", flush=True)
            return None

        if attempt < attempts:
            print(f"    run exited {result.returncode}; retrying "
                  f"({attempt}/{attempts - 1})", flush=True)
            continue

        print(f"    WARNING: run exited {result.returncode} after {attempts} "
              f"attempts; skipping", flush=True)
        for line in tail(result.stderr) + tail(result.stdout):
            print(f"      | {line}", flush=True)
    return None


def format_mb(megabytes):
    """Compact label for a byte count, in the unit that keeps it short.

    Figures carry one of these per point, so the string has to stay narrow: two
    significant figures, and the unit that avoids a leading "0." or a fourth
    digit. Two figures rather than one because neighbouring points in these
    sweeps are often within 20% of each other, and rounding both to "1 MB" would
    make them look equal when they are not.
    """
    if megabytes >= 1000:
        gb = megabytes / 1000.0
        return f"{gb:.0f} GB" if gb >= 100 else f"{gb:.2g} GB"
    if megabytes >= 10:
        return f"{megabytes:.0f} MB"
    if megabytes >= 1:
        return f"{megabytes:.2g} MB"
    kilobytes = megabytes * 1000.0
    return f"{kilobytes:.0f} KB" if kilobytes >= 100 else f"{kilobytes:.2g} KB"
