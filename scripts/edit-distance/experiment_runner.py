#!/usr/bin/env python3
"""Shared driver for the edit-distance experiment sweeps.

Every run script in here does the same thing: for each network setting and each
point of a swept parameter, invoke

    ../scripts/run_experiment.py -s <setting> -p <protocol> -b -1 -o 3 \
        -a "<experiment args>" -T <threads> -n <comm> -e 5 <benchmark>

read the "Overall" stopwatch timings that run_experiment.py leaves in
build/output.json, and append them to a joint JSON in the common comparison
schema:

    {
      "system": "<name>",
      "generated_at": "<iso8601>",
      "results": [
        {
          "category": "<series name>",
          "network": "lan" | "wan",
          <swept parameters>,
          "n_runs": <int>,
          "time_seconds": {mean, median, min, max, stdev, count}
        },
        ...
      ]
    }

``time_seconds`` is the primary comparison metric, and the plotting scripts read
every file through this one schema. Run scripts are executed from the build
directory (same as run_experiment.py).
"""

import datetime
import json
import os
import statistics
import subprocess
import sys
from typing import List, Optional

EDIT_DISTANCE_DIR = os.path.dirname(os.path.abspath(__file__))
REPO_ROOT = os.path.abspath(os.path.join(EDIT_DISTANCE_DIR, "..", ".."))
RUN_EXPERIMENT = os.path.join(REPO_ROOT, "scripts", "run_experiment.py")

# (setting, communicator-threads). LAN: -n 4, WAN: -n -1.
SETTINGS = [("lan", 4), ("wan", -1)]
# ED_NETWORKS="lan" (or "wan") restricts every sweep to that network (reproduce.sh quick).
if os.environ.get("ED_NETWORKS"):
    SETTINGS = [s for s in SETTINGS if s[0] in os.environ["ED_NETWORKS"].split(",")]


def env_list(name, default, cast=int):
    """A sweep axis that the environment variable ``name`` (comma-separated) may replace,
    e.g. ED_SIZES=1000 for a quick run; ``default`` is the paper's grid."""
    value = os.environ.get(name)
    return [cast(v) for v in value.split(",") if v.strip()] if value else list(default)
REPETITIONS = 5
# Every sweep names its own binary; these all read real datasets (see bench/queries/
# edit-distance). The default is only a fallback for callers that do not.
EXP_NAME = "ed_idash"
# Semi-honest 2PC; the malicious sweep passes -p 5 instead.
PROTOCOL = 2

# The stopwatch label that holds the end-to-end protocol time (set by
# stopwatch::done()).
TIME_LABEL = "Overall"

# Environment overrides, so a whole sweep can be retargeted without editing each runner:
#   ED_NODE_PREFIX  -x prefix for run_experiment.py (e.g. "aux0-" for inky/clyde)
#   ED_REPS         repetitions for every configuration
#   ED_DATA_ROOT    directory that replaces scripts/edit-distance/data for outputs
#   ED_NETWORKS     comma-separated subset of lan,wan
#   ED_SIZES, ED_COLS, ED_RECORDS   replace a sweep's grid (see env_list and each runner)
NODE_PREFIX = os.environ.get("ED_NODE_PREFIX") or None
REPS_OVERRIDE = int(os.environ["ED_REPS"]) if os.environ.get("ED_REPS") else None
DATA_ROOT = os.environ.get("ED_DATA_ROOT") or os.path.join(EDIT_DISTANCE_DIR, "data")


def output_json(dataset: str, name: str) -> str:
    """Absolute path of <data root>/<dataset>/<name>.json."""
    return os.path.join(DATA_ROOT, dataset, f"{name}.json")


def time_stats(values: List[float]) -> Optional[dict]:
    """Compute summary statistics for a list of timing samples (seconds)."""
    vals = [float(v) for v in values if v is not None]
    if not vals:
        return None
    return {
        "mean": round(statistics.mean(vals), 6),
        "median": round(statistics.median(vals), 6),
        "min": round(min(vals), 6),
        "max": round(max(vals), 6),
        "stdev": round(statistics.stdev(vals), 6) if len(vals) >= 2 else None,
        "count": len(vals),
    }


def parse_output_json(path):
    """Parse build/output.json: a sequence of pretty-printed JSON objects
    concatenated with newlines (no enclosing array)."""
    with open(path, "r", encoding="utf-8") as f:
        text = f.read().strip()
    decoder = json.JSONDecoder()
    records = []
    i = 0
    while i < len(text):
        while i < len(text) and text[i].isspace():
            i += 1
        if i >= len(text):
            break
        obj, end = decoder.raw_decode(text, i)
        records.append(obj)
        i = end
    return records


def time_samples_from_record(record):
    """Extract per-repetition "Overall" timings (seconds) from a grouped
    output.json record's raw_data list."""
    samples = []
    for sw in record.get("raw_data", []):
        if isinstance(sw, dict) and TIME_LABEL in sw:
            samples.append(sw[TIME_LABEL])
    return samples


def run_raw(setting, comm_threads, exp_args, compute_threads=16, protocol=PROTOCOL,
            exp_name=EXP_NAME, thread_sweep=None, rows=None, node_prefix=None,
            label="", repetitions=REPETITIONS, wan_rate=None, wan_delay=None,
            sleep=None) -> Optional[str]:
    """Run one experiment configuration and return the path to the output.json
    it produced, or None if the run left none behind.

    ``repetitions`` overrides the module default for one sweep. It is a
    parameter rather than a knob on REPETITIONS because that constant is shared
    by every sweep in here, and the data already collected under it was measured
    at five; a sweep that wants fewer says so locally instead of retroactively
    changing what the others claim to have run.

    ``thread_sweep`` ("MIN-MAX") sweeps thread counts as powers of two (-t)
    instead of pinning one count (-T); ``rows`` sets -r; ``node_prefix`` sets -x,
    which picks which machines of the cluster to run on (default node0/node1).

    ``wan_rate`` / ``wan_delay`` reshape the emulated network under ``setting
    == "wan"`` (see wan-sim.py); left None, the WAN is the 12Gbit/6.5ms one every
    sweep so far has measured. ``sleep`` overrides the settle time between
    repetitions, which dominates the wall clock of a sweep whose configurations
    are individually short.
    """
    build_dir = os.getcwd()
    if node_prefix is None:
        node_prefix = NODE_PREFIX
    if REPS_OVERRIDE is not None:
        repetitions = REPS_OVERRIDE
    cmd = [
        sys.executable, RUN_EXPERIMENT,
        "-s", setting,
        "-p", str(protocol),
        "-b", "-1",
        "-o", "3",
        "-a", exp_args,
        "-n", str(comm_threads),
        "-e", str(repetitions),
    ]
    if thread_sweep is not None:
        cmd += ["-t", str(thread_sweep)]
    else:
        cmd += ["-T", str(compute_threads)]
    if rows is not None:
        cmd += ["-r", str(rows)]
    if node_prefix is not None:
        cmd += ["-x", node_prefix]
    if wan_rate is not None:
        cmd += ["--wan-rate", str(wan_rate)]
    if wan_delay is not None:
        cmd += ["--wan-delay", str(wan_delay)]
    if sleep is not None:
        cmd += ["--sleep", str(sleep)]
    cmd.append(exp_name)

    threads_note = (f"-t {thread_sweep}" if thread_sweep is not None
                    else f"-T {compute_threads}")
    print(f"\n==== {exp_name} {setting} {label} (-p {protocol}, -n {comm_threads}, "
          f"{threads_note}) ====", flush=True)
    print("   " + " ".join(cmd), flush=True)

    # Drop any output.json left by the previous configuration, so a run that
    # dies before writing one cannot be credited with stale timings.
    output_path = os.path.join(build_dir, "output.json")
    if os.path.exists(output_path):
        os.remove(output_path)

    subprocess.run(cmd, cwd=build_dir)

    if not os.path.exists(output_path):
        print(f"   WARNING: no {output_path} produced; skipping", flush=True)
        return None
    return output_path


def run_case(setting, comm_threads, exp_args, compute_threads=16,
             protocol=PROTOCOL, exp_name=EXP_NAME, label="",
             repetitions=REPETITIONS, wan_rate=None, wan_delay=None,
             sleep=None, node_prefix=None) -> List[List[float]]:
    """Run one experiment configuration and return its "Overall" timing samples,
    one list per record run_experiment.py grouped into build/output.json."""
    output_path = run_raw(setting, comm_threads, exp_args, compute_threads,
                          protocol=protocol, exp_name=exp_name, label=label,
                          repetitions=repetitions, wan_rate=wan_rate,
                          wan_delay=wan_delay, sleep=sleep, node_prefix=node_prefix)
    if output_path is None:
        return []

    runs = []
    for record in parse_output_json(output_path):
        samples = time_samples_from_record(record)
        if not samples:
            print("   WARNING: no Overall timings found in record", flush=True)
        runs.append(samples)
    return runs


def write_results(path, system, results):
    """Write the joint JSON. Called after every configuration so that a partial
    run still leaves usable data behind."""
    os.makedirs(os.path.dirname(path), exist_ok=True)
    out = {
        "system": system,
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "results": results,
    }
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    os.replace(tmp, path)
