#!/usr/bin/env python3
"""Ablation table of Medusa's optimizations (paper Section 7.2), from the committed data.

Reads the cumulative (add-one-in) ablation written by run_additive.py and its communication
counts from measure_additive_comm.py:

    <data>/ablation/additive-<kernel>.json          timings (samples per row)
    <data>/ablation/additive-<kernel>-extra*.json   reruns of single rows (pooled with the above)
    <data>/ablation/additive-<kernel>-comm.json     rounds and MB per row (network-independent)

and prints, for Medusa-Viper and Medusa-Hydra under semi-honest and malicious security, the
median runtime of each step on LAN and WAN, with the factor it gains over the previous step that
exists and over the Boolean baseline (R0):

    R0 Boolean baseline -> R1 +O1 -> R2 +O2 -> R3 +O3 -> R4 +Yao sharing -> R5 +system

A step that does not exist in a setting (e.g. +Yao for Hydra) prints as n/a. Samples of a row
are pooled across the main file and its -extra reruns before taking the median, since the WAN
rows are noisy and some were rerun.

Usage:
    python3 table.py                 # Markdown, to stdout
    python3 table.py --latex         # LaTeX tabular body for the paper
    python3 table.py --data DIR      # another data root (default: data)
"""

import argparse
import glob
import json
import os
import statistics

HERE = os.path.dirname(os.path.abspath(__file__))
ED_DIR = os.path.dirname(HERE)
DEFAULT_DATA = os.environ.get("ED_DATA_ROOT") or os.path.join(ED_DIR, "data")

STEPS = ["R0", "R1", "R2", "R3", "R4", "R5"]
STEP_LABEL = {
    "R0": "Boolean baseline",
    "R1": "+ O1 batched equality",
    "R2": "+ O2 lazy score",
    "R3": "+ O3 stacking",
    "R4": "+ Yao sharing",
    "R5": "+ system optimizations",
}
KERNELS = [("viper", "Medusa-Viper"), ("hydra", "Medusa-Hydra")]
SECURITY = [("semihonest", "SH"), ("malicious", "Mal")]
NETWORKS = ["lan", "wan"]


def load(data_root, kernel):
    """{(security, network, row id): [samples]}, {(security, row id): reason} and comm."""
    base = os.path.join(data_root, "ablation", f"additive-{kernel}")
    timing_files = [base + ".json"] + sorted(glob.glob(base + "-extra*.json"))
    samples, na, names = {}, {}, {}
    for path in timing_files:
        if not os.path.exists(path):
            continue
        for r in json.load(open(path))["results"]:
            rid = r.get("id")
            if rid not in STEPS:
                continue
            names.setdefault((r["security"], rid), r.get("name"))
            if r.get("na"):
                na[(r["security"], rid)] = r["na"]
                continue
            if r.get("network") is None or not r.get("samples"):
                continue
            samples.setdefault((r["security"], r["network"], rid), []).extend(r["samples"])
    comm = {}
    if os.path.exists(base + "-comm.json"):
        for r in json.load(open(base + "-comm.json"))["results"]:
            if r.get("id") in STEPS and r.get("mb") is not None:
                comm[(r["security"], r["id"])] = (r.get("rounds"), r["mb"])
    return samples, na, names, comm


def median(xs):
    return statistics.median(xs) if xs else None


def fmt_time(t):
    if t is None:
        return "--"
    if t >= 100:
        return f"{t:.0f}"
    if t >= 1:
        return f"{t:.2f}"
    return f"{t:.3f}"


def fmt_factor(f):
    if f is None:
        return ""
    return f"{f:.1f}x" if f < 100 else f"{f:.0f}x"


def rows_for(data_root, kernel, security):
    samples, na, names, comm = load(data_root, kernel)
    out = []
    prev = {n: None for n in NETWORKS}
    base = {n: median(samples.get((security, n, "R0"), [])) for n in NETWORKS}
    for rid in STEPS:
        reason = na.get((security, rid))
        row = {"id": rid, "label": STEP_LABEL[rid], "name": names.get((security, rid)),
               "na": reason, "comm": comm.get((security, rid)), "cells": {}}
        for n in NETWORKS:
            t = None if reason else median(samples.get((security, n, rid), []))
            step = prev[n] / t if (t and prev[n]) else None
            total = base[n] / t if (t and base[n]) else None
            row["cells"][n] = (t, step, total)
            if t:
                prev[n] = t
        out.append(row)
    return out


def markdown(data_root):
    lines = []
    for kernel, kname in KERNELS:
        for sec, sname in SECURITY:
            rows = rows_for(data_root, kernel, sec)
            lines.append(f"\n### {kname}, {sname}\n")
            lines.append("| Step | LAN (s) | vs prev | vs R0 | WAN (s) | vs prev | vs R0 "
                         "| rounds | MB |")
            lines.append("|---|---:|---:|---:|---:|---:|---:|---:|---:|")
            for r in rows:
                label = r["label"]
                if r["name"] and r["name"] != r["label"] and "(" in r["name"]:
                    label += " " + r["name"][r["name"].index("("):]
                if r["na"]:
                    lines.append(f"| {label} | n/a | | | n/a | | | | |")
                    continue
                cells = []
                for n in NETWORKS:
                    t, step, total = r["cells"][n]
                    cells += [fmt_time(t), fmt_factor(step), fmt_factor(total)]
                rounds, mb = r["comm"] or (None, None)
                cells += [str(rounds) if rounds is not None else "--",
                          f"{mb:.2f}" if mb is not None else "--"]
                lines.append(f"| {label} | " + " | ".join(cells) + " |")
            na_notes = [f"{r['id']}: {r['na']}" for r in rows if r["na"]]
            if na_notes:
                lines.append("\n" + "; ".join(na_notes))
    return "\n".join(lines).lstrip()


SHORT_STEP = {"R0": "Base", "R1": "+O1", "R2": "+O2", "R3": "+O3", "R4": "+Yao",
              "R5": "+Sys"}
NET_LABEL = {"lan": "LAN", "wan": "WAN"}


def latex(data_root):
    """Rows: {Viper, Hydra} x {SH, Mal} x {LAN, WAN}. Columns: the steps' median runtimes
    (s), then the total speedup R0 / R5. A step that does not exist prints as --."""
    out = ["% Generated by scripts/edit-distance/ablation/table.py --latex; median runtime (s).",
           "% Columns: kernel & security & network & " + " & ".join(SHORT_STEP[r] for r in STEPS)
           + " & total speedup"]
    for k, kname in KERNELS:
        first_kernel_row = True
        for s, sname in SECURITY:
            rows = rows_for(data_root, k, s)
            for n in NETWORKS:
                cells = ["--" if r["na"] else fmt_time(r["cells"][n][0]) for r in rows]
                f = rows[-1]["cells"][n][2]
                total = fmt_factor(f).replace("x", r"$\times$") if f else "--"
                lead = (r"\multirow{4}{*}{\rotatebox{90}{\textsc{%s}}}"
                        % kname.split("-")[1]) if first_kernel_row else ""
                first_kernel_row = False
                out.append(f"{lead} & {sname} & {NET_LABEL[n]} & " + " & ".join(cells)
                           + f" & {total} \\\\")
        if k != KERNELS[-1][0]:
            out.append(r"\midrule")
    return "\n".join(out)


def main():
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--data", default=DEFAULT_DATA, help="data root holding ablation/")
    ap.add_argument("--latex", action="store_true", help="print a LaTeX tabular body")
    args = ap.parse_args()
    print(latex(args.data) if args.latex else markdown(args.data))


if __name__ == "__main__":
    main()
