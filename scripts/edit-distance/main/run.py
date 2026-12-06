#!/usr/bin/env python3
"""Run the four real-world secure edit-distance experiments (iDASH, PGP, OpenML,
Valentine) under both security models and both network settings, and collect
everything into a single JSON:
scripts/edit-distance/data/main/main.json.

run_experiment.py writes its aggregated results to build/output.json after each
invocation; this script reads that file after every run and records the
"Overall" stopwatch timing. It is nested dataset -> security -> network.
"""

import argparse
import datetime
import json
import os
import statistics
import subprocess
import sys
from typing import List, Optional

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
EDIT_DISTANCE_DIR = os.path.abspath(os.path.join(SCRIPT_DIR, ".."))
REPO_ROOT = os.path.abspath(os.path.join(SCRIPT_DIR, "..", "..", ".."))
RUN_EXPERIMENT = os.path.join(REPO_ROOT, "scripts", "run_experiment.py")
sys.path.insert(0, EDIT_DISTANCE_DIR)
import experiment_runner  # noqa: E402  (ED_NODE_PREFIX / ED_REPS / ED_DATA_ROOT overrides)

DATA_DIR = os.path.join(experiment_runner.DATA_ROOT, "main")
OUTPUT_JSON = os.path.join(DATA_DIR, "main.json")

# (dataset key used in the JSON, run_experiment.py experiment name).
DATASETS = [
    ("idash", "ed_idash"),
    ("pgp", "ed_pgp"),
    ("openml", "ed_openml"),
    ("valentine", "ed_valentine"),
]
# (security-model key, -p value). 2 parties => semi-honest, 5 => malicious.
SECURITIES = [("semi-honest", 2), ("malicious", 5)]
# (setting, communicator-threads). LAN: -n 4, WAN: -n -1.
NETWORKS = list(experiment_runner.SETTINGS)
REPETITIONS = experiment_runner.REPS_OVERRIDE or 5
# Garbled-circuit args shared by every run.
EXP_ARGS = "-G -16"
COMPUTE_THREADS = "16"

# The stopwatch label that holds the end-to-end protocol time (set by
# stopwatch::done()).
TIME_LABEL = "Overall"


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


def run_one(build_dir, setting, comm_threads, parties, exp_name):
    cmd = [
        sys.executable, RUN_EXPERIMENT,
        "-s", setting,
        "-p", str(parties),
        "-b", "-1",
        "-o", "3",
        "-a", EXP_ARGS,
        "-T", COMPUTE_THREADS,
        "-n", str(comm_threads),
        "-e", str(REPETITIONS),
    ]
    if experiment_runner.NODE_PREFIX:
        cmd += ["-x", experiment_runner.NODE_PREFIX]
    cmd.append(exp_name)
    print(f"\n==== {exp_name} {setting} -p {parties} (-n {comm_threads}) ====",
          flush=True)
    print("   " + " ".join(cmd), flush=True)
    return subprocess.run(cmd, cwd=build_dir).returncode


def load_existing():
    """Results already on disk, so a partial rerun keeps the rest of the table.

    Without this, rerunning one dataset writes a main.json containing only that
    dataset and silently drops the other three -- each row here is hours of
    cluster time, and the table in the paper needs all four.
    """
    if not os.path.exists(OUTPUT_JSON):
        return {}
    try:
        with open(OUTPUT_JSON, "r", encoding="utf-8") as f:
            return json.load(f).get("results", {})
    except (OSError, ValueError) as e:
        print(f"WARNING: could not read {OUTPUT_JSON} ({e}); starting empty. "
              f"Any dataset not rerun now will be missing from the output.",
              flush=True)
        return {}


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dataset", action="append",
                        choices=[key for key, _ in DATASETS],
                        help="Only run this dataset (repeatable). Rows not named "
                             "keep the timings already in main.json.")
    parser.add_argument("--skip", action="append", default=[],
                        help="Skip one dataset:security cell, e.g. pgp:malicious "
                             "(repeatable).")
    args = parser.parse_args()
    skip = set(args.skip)
    datasets = [(key, exp) for key, exp in DATASETS
                if args.dataset is None or key in args.dataset]

    build_dir = os.getcwd()
    output_path = os.path.join(build_dir, "output.json")

    results = load_existing()
    kept = [k for k in results if k not in {key for key, _ in datasets}]
    if kept:
        print(f"Keeping existing results for: {', '.join(sorted(kept))}", flush=True)

    for dataset, exp_name in datasets:
        results[dataset] = {}
        for security, parties in SECURITIES:
            if f"{dataset}:{security}" in skip:
                print(f"Skipping {dataset}:{security}", flush=True)
                continue
            results[dataset][security] = {}
            for setting, comm_threads in NETWORKS:
                # Remove any output.json left by the previous configuration, so a
                # run that dies before writing one cannot be credited with stale
                # timings from whatever ran before it.
                if os.path.exists(output_path):
                    os.remove(output_path)

                rc = run_one(build_dir, setting, comm_threads, parties, exp_name)

                error = None
                samples = []
                if rc != 0:
                    error = f"run_experiment.py exited {rc}"
                    print(f"   WARNING: {error}", flush=True)
                if not os.path.exists(output_path):
                    error = error or "no output.json produced"
                    print(f"   WARNING: no {output_path} produced; skipping",
                          flush=True)
                else:
                    for record in parse_output_json(output_path):
                        samples.extend(time_samples_from_record(record))
                    if not samples:
                        error = error or "no Overall timings found in record"
                        print("   WARNING: no Overall timings found in record",
                              flush=True)

                results[dataset][security][setting] = {
                    "parties": parties,
                    "experiment": exp_name,
                    "n_runs": len(samples),
                    "time_seconds": time_stats(samples),
                    "samples": samples,
                    "error": error,
                }

                # Persist incrementally so a partial run still yields usable data.
                write_output(results)

    write_output(results)
    print(f"\nWrote results to {OUTPUT_JSON}", flush=True)


def write_output(results):
    os.makedirs(DATA_DIR, exist_ok=True)
    out = {
        "system": "secure-edit-distance-main",
        "generated_at": datetime.datetime.now(datetime.timezone.utc).isoformat(),
        "results": results,
    }
    tmp = OUTPUT_JSON + ".tmp"
    with open(tmp, "w", encoding="utf-8") as f:
        json.dump(out, f, indent=2)
        f.write("\n")
    os.replace(tmp, OUTPUT_JSON)


if __name__ == "__main__":
    main()
