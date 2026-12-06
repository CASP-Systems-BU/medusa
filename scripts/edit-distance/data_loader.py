"""
Helpers for reading the result JSON files produced by run_experiment.py.

Each build/output.json holds one or more pretty-printed records concatenated
back to back, where every record has a config, raw_data, and an aggregated_data
map of stopwatch label -> {mean, min, max}. The application plots read numbers
through these helpers so nothing is hardcoded.
"""

import json
from pathlib import Path
from typing import Dict, List


def load_records(path) -> List[dict]:
    """Parse a file of concatenated JSON objects into a list of records."""
    text = Path(path).read_text(encoding="utf-8")
    decoder = json.JSONDecoder()
    records = []
    idx, n = 0, len(text)
    while idx < n:
        while idx < n and text[idx].isspace():
            idx += 1
        if idx >= n:
            break
        obj, idx = decoder.raw_decode(text, idx)
        records.append(obj)
    return records


def label_mean(record: dict, label: str, default: float = 0.0) -> float:
    """Return aggregated_data[label]['mean'] for a single record."""
    entry = record.get("aggregated_data", {}).get(label)
    return default if entry is None else float(entry.get("mean", default))


def overall_stats(record: dict) -> Dict[str, float]:
    """Return {'mean','min','max'} for the Overall timepoint of a record."""
    o = record.get("aggregated_data", {}).get("Overall", {})
    mean = float(o.get("mean", 0.0))
    return {"mean": mean, "min": float(o.get("min", mean)), "max": float(o.get("max", mean))}


def index_by_threads(path) -> Dict[int, dict]:
    """Load a thread-sweep output.json and index its records by thread count."""
    return {int(rec.get("config", {}).get("threads", 0)): rec for rec in load_records(path)}


def index_by_exp_arg(path, flag: str) -> Dict[int, dict]:
    """Index records by the integer value a benchmark flag was given.

    For sweeps where each point is its own run_experiment.py invocation, the
    swept value lives in the experiment arguments rather than the config's own
    fields -- e.g. index_by_exp_arg(path, "-M") for a record-count sweep.
    """
    out = {}
    for rec in load_records(path):
        args = rec.get("config", {}).get("exp_args", [])
        for i, arg in enumerate(args[:-1]):
            if arg == flag:
                out[int(args[i + 1])] = rec
                break
    return out


def single_record(path) -> dict:
    """Load a file expected to contain exactly one record (returns the first)."""
    records = load_records(path)
    if not records:
        raise ValueError(f"No JSON records found in {path}")
    return records[0]


_BW_KEYS = ("avg", "avg_total_mb", "avg_per_party_mb", "mean", "total_mb")


def bandwidth_mb(path, proto: str = "2pc") -> float:
    """Read a *-bandwidth.json file and return the chosen protocol's MB value."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    if isinstance(data, (int, float)):
        return float(data)
    node = data.get(proto, data)
    if isinstance(node, (int, float)):
        return float(node)
    if isinstance(node, dict):
        for k in _BW_KEYS:
            if k in node:
                return float(node[k])
    raise ValueError(f"Could not find a bandwidth value in {path}")


def rounds_count(path) -> float:
    """Read a *-rounds.json file and return the average round count."""
    data = json.loads(Path(path).read_text(encoding="utf-8"))
    node = data.get("rounds", data)
    if isinstance(node, (int, float)):
        return float(node)
    if isinstance(node, dict):
        for k in ("avg", "mean", "avg_rounds"):
            if k in node:
                return float(node[k])
    raise ValueError(f"Could not find a rounds value in {path}")
