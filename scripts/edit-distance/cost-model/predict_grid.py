#!/usr/bin/env python3
"""Evaluate the fitted cost model on every cell of the size-comparison figure.

fit.py reports the model's decision accuracy as two numbers -- one for the
held-out data, one for the fitted surface -- which says how often the selector
is right but not *where* it is wrong. This walks the same (security, network,
rows, cols) grid that size-comparison.pdf draws, asks the model which
implementation it would pick in each cell, and records that next to the measured
winner. plot.py then outlines each cell by whether the two agree, so the figure
that shows the crossover also shows where the closed form fails to find it.

Nothing here fits anything: the coefficients come from data/cost-model/
coefficients.json, so run fit.py first. Run this from anywhere.
"""

import argparse
import json
import math
import statistics
import sys
from datetime import datetime, timezone
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parent.parent / "size-comparison"))

from fit import (BASE_NETWORKS, CATEGORIES, MAX_COLS, OUT_DIR, SECURITIES,
                 TIE_BAND, load_comm, load_times)
from model import (Coefficients, Workload, estimate, hydra_feasible,
                   viper_batched_feasible)
from size_comparison_common import COLS, ROWS, element_bits

COEFFICIENTS_JSON = OUT_DIR / "coefficients.json"
OUT_JSON = OUT_DIR / "size-grid-predictions.json"

# Networks the runtime figure panels, and the nominal profiles fit.py ascribes
# to them. Imported rather than restated so the model is never evaluated against
# a network it was not fit against.
NETWORKS = ("lan", "wan")

# Which feasibility predicate guards each implementation. A cell the kernel
# cannot run is not a cell the model may recommend, however fast it believes it
# would be.
FEASIBILITY = {"sysed_t": hydra_feasible, "sysed_v": viper_batched_feasible}


def load_coefficients():
    """{(security, category): Coefficients} plus the fit's own metadata."""
    if not COEFFICIENTS_JSON.exists():
        raise SystemExit(f"{COEFFICIENTS_JSON} not found; run fit.py first")
    fit = json.loads(COEFFICIENTS_JSON.read_text(encoding="utf-8"))
    coefficients = {}
    for security in SECURITIES:
        for category, _ in CATEGORIES:
            raw = fit["coefficients"].get(f"{security}/{category}")
            if raw is None:
                continue
            # JSON has no infinity, so an unbounded ceiling arrives as null.
            fields = {k: (math.inf if v is None else v) for k, v in raw.items()}
            coefficients[(security, category)] = Coefficients(**fields)
    return fit, coefficients


def measured_grid(times):
    """{(security, network, rows, cols): {category: seconds}} for the four panels."""
    cells = {}
    for (security, network, category, rows, cols), (seconds, _) in times.items():
        if network not in NETWORKS:
            continue
        cells.setdefault((security, network, rows, cols), {})[category] = seconds
    return cells


def cost_dict(cost):
    """One Cost as JSON, terms kept separate so a decision can be explained."""
    return {"seconds": cost.seconds, "latency_s": cost.latency_s,
            "bandwidth_s": cost.bandwidth_s, "compute_s": cost.compute_s,
            "depth": cost.depth, "bytes_mb": cost.bytes_mb}


def predict_cell(coefficients, composition, security, network, rows, cols,
                 elt_bits, measured):
    """The model's estimate for one cell, and how it compares to the measurement.

    ``correct`` is set for every cell where both implementations were measured
    and both were predicted, and is None only where one of those is missing. It
    ignores the tie band on purpose: the figure outlines all 140 cells, so
    withholding a verdict would leave a hole rather than say anything. ``tie``
    carries the band separately, and the summary reports accuracy both ways --
    a cell whose two implementations landed within TIE_BAND of each other is a
    coin flip, and the number fit.py quotes excludes those for that reason.
    """
    workload = Workload(rows=rows, cols=cols, elt_bits=elt_bits)
    net = BASE_NETWORKS[network]

    predicted, feasible = {}, {}
    for category, _ in CATEGORIES:
        coef = coefficients.get((security, category))
        feasible[category] = FEASIBILITY[category](workload, security)
        if coef is not None:
            predicted[category] = estimate(coef, workload, net, composition)

    record = {
        "security": security,
        "network": network,
        "rtt_ms": net.rtt_ms,
        "bandwidth_gbps": net.bandwidth_gbps,
        "rows": rows,
        "cols": cols,
        "elt_bits": elt_bits,
        "feasible": feasible,
        "predicted": {cat: cost_dict(cost) for cat, cost in predicted.items()},
        "predicted_ratio": None,
        "predicted_faster": None,
        "measured_seconds": measured or None,
        "measured_ratio": None,
        "measured_faster": None,
        "tie": None,
        "correct": None,
        # Measured time of the implementation the model picks over that of the
        # faster one: 1 when it picks right, the price of the mistake otherwise.
        "selection_error": None,
    }

    if len(predicted) == 2:
        ratio = predicted["sysed_t"].seconds / predicted["sysed_v"].seconds
        record["predicted_ratio"] = ratio
        # The ratio is Hydra/Viper, so above 1 means Viper is the faster pick.
        record["predicted_faster"] = "sysed_v" if ratio > 1 else "sysed_t"

    if measured and len(measured) == 2 and min(measured.values()) > 0:
        ratio = measured["sysed_t"] / measured["sysed_v"]
        record["measured_ratio"] = ratio
        record["measured_faster"] = "sysed_v" if ratio > 1 else "sysed_t"
        record["tie"] = 1 / TIE_BAND <= ratio <= TIE_BAND
        if record["predicted_faster"]:
            record["correct"] = record["predicted_faster"] == record["measured_faster"]
            record["selection_error"] = (measured[record["predicted_faster"]]
                                         / min(measured.values()))

    return record


def build(coefficients, composition, times):
    """One record per cell of the figure, in panel then row then column order."""
    cells = measured_grid(times)
    records = []
    for security in SECURITIES:
        for network in NETWORKS:
            for rows in ROWS:
                for cols in COLS:
                    if cols > MAX_COLS:
                        continue
                    measured = cells.get((security, network, rows, cols), {})
                    records.append(predict_cell(
                        coefficients, composition, security, network, rows, cols,
                        element_bits(cols), measured))
    return records


def summarize(records):
    """Decision accuracy over the figure, whole and per panel.

    Reported twice. ``decision_accuracy`` covers every cell the figure outlines,
    which is what a reader counting outlines will arrive at.
    ``decision_accuracy_excluding_ties`` drops the cells whose two
    implementations were within TIE_BAND of each other and is the number
    comparable to fit.py's, which never scores a coin flip.
    """
    def tally(subset):
        scored = [r for r in subset if r["correct"] is not None]
        decisive = [r for r in scored if not r["tie"]]
        return {
            "n_cells": len(subset),
            "n_scored": len(scored),
            "n_ties": sum(1 for r in subset if r["tie"]),
            "n_unmeasured": sum(1 for r in subset if r["measured_ratio"] is None),
            "n_correct": sum(1 for r in scored if r["correct"]),
            "decision_accuracy": (sum(1 for r in scored if r["correct"]) / len(scored)
                                  if scored else None),
            "n_decisive": len(decisive),
            "n_correct_excluding_ties": sum(1 for r in decisive if r["correct"]),
            "decision_accuracy_excluding_ties": (
                sum(1 for r in decisive if r["correct"]) / len(decisive)
                if decisive else None),
        }

    errors = sorted(r["selection_error"] for r in records
                    if r["selection_error"] is not None)
    wrong = [r for r in records if r["correct"] is False]
    worst = max((r for r in records if r["selection_error"] is not None),
                key=lambda r: r["selection_error"], default=None)
    selection = None
    if errors:
        selection = {
            "worst": worst["selection_error"],
            "worst_cell": {k: worst[k] for k in ("security", "network", "rows", "cols")},
            # Nearest rank, so the value is one some cell actually has.
            "p90": errors[min(len(errors) - 1, math.ceil(0.9 * len(errors)) - 1)],
            "median_mispredicted": (statistics.median(r["selection_error"] for r in wrong)
                                    if wrong else None),
            "n_mispredicted_within_2x": sum(1 for r in wrong if r["selection_error"] < 2),
            "n_mispredicted_under_1s": sum(
                1 for r in wrong
                if r["measured_seconds"][r["predicted_faster"]]
                - min(r["measured_seconds"].values()) < 1),
        }

    panels = {}
    for security in SECURITIES:
        for network in NETWORKS:
            panels[f"{security}/{network}"] = tally(
                [r for r in records if r["security"] == security
                 and r["network"] == network])
    return {"overall": tally(records), "panels": panels, "selection_error": selection}


def _rate(correct, total):
    return f"{correct:3d}/{total:<3d}" + (f" = {correct / total * 100:5.1f}%"
                                          if total else "   (none)")


def report(records, summary):
    overall = summary["overall"]
    print(f"\n{overall['n_cells']} cells, {overall['n_scored']} scored "
          f"({overall['n_unmeasured']} unmeasured)")
    print(f"Decisions, every outlined cell:      "
          f"{_rate(overall['n_correct'], overall['n_scored'])}")
    print(f"Decisions, excluding {overall['n_ties']} ties within {TIE_BAND}x: "
          f"{_rate(overall['n_correct_excluding_ties'], overall['n_decisive'])}")

    print("\nPer panel (all cells, then excluding ties)")
    for name, panel in summary["panels"].items():
        print(f"  {name:22s} "
              f"{_rate(panel['n_correct'], panel['n_scored'])}   "
              f"{_rate(panel['n_correct_excluding_ties'], panel['n_decisive'])}")

    sel = summary.get("selection_error")
    if sel:
        w = sel["worst_cell"]
        print(f"\nSelection error (picked / faster): worst {sel['worst']:.2f}x "
              f"({w['security']} {w['network']} {w['rows']}x{w['cols']}), "
              f"p90 {sel['p90']:.2f}x; mispredictions: median "
              f"{sel['median_mispredicted']:.2f}x, {sel['n_mispredicted_within_2x']} within 2x, "
              f"{sel['n_mispredicted_under_1s']} cost under 1 s")

    wrong = [r for r in records if r["correct"] is False]
    if wrong:
        print("\nCells the model calls for the wrong implementation "
              "(measured ratio -> predicted; >1 means Viper wins; selection error):")
        for r in sorted(wrong, key=lambda r: -abs(math.log(r["measured_ratio"]))):
            print(f"  {r['security']:11s} {r['network']:4s} "
                  f"rows={r['rows']:<6d} cols={r['cols']:<3d} "
                  f"{r['measured_ratio']:9.3f} -> {r['predicted_ratio']:9.3f}   "
                  f"{r['selection_error']:5.2f}x"
                  + ("   (tie)" if r["tie"] else ""))


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", action="store_true",
                        help="Print the decision accuracy and the cells the "
                             "model calls wrong.")
    args = parser.parse_args()

    fit, coefficients = load_coefficients()
    if not coefficients:
        print("coefficients.json holds no kernels; refit.", file=sys.stderr)
        return 1
    composition = fit["composition"]

    comm = load_comm()
    times = load_times()
    if not times:
        print("No measured times to compare against; run run_time.py first.",
              file=sys.stderr)
    del comm  # element_bits is the grid's definition; the sweeps only echo it.

    records = build(coefficients, composition, times)
    summary = summarize(records)

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        # Provenance of the numbers, not of this run: a prediction file whose
        # fit no longer exists is worse than no prediction file.
        "fit_generated_at": fit["generated_at"],
        "composition": composition,
        "compute_basis": fit["compute_basis"],
        "tie_band": TIE_BAND,
        "networks": {name: {"rtt_ms": net.rtt_ms,
                            "bandwidth_gbps": net.bandwidth_gbps}
                     for name, net in BASE_NETWORKS.items()
                     if name in NETWORKS},
        "rows": list(ROWS),
        "cols": [c for c in COLS if c <= MAX_COLS],
        "summary": summary,
        "results": records,
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")

    if args.report:
        report(records, summary)
    return 0


if __name__ == "__main__":
    sys.exit(main())
