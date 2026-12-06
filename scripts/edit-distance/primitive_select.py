#!/usr/bin/env python3
"""Which edit-distance primitive a sweep configuration should run.

The applications take a `-P` flag -- 1 for Medusa-Hydra, 2 for Medusa-Viper -- and default to
asking the cost model compiled into the binary. That default is the wrong one for a sweep: the
compiled selector reads the link off the communicator, and `run_experiment.py` never tells the
runtime what the link is (`-l` / `-w` go unset, so the engine believes latency is zero and
bandwidth infinite). The sweep, on the other hand, knows exactly which network it is shaping,
because it is the thing shaping it. So the choice is made here, in the same closed form the
binary would use, and passed in.

Nothing here fits anything. The coefficients come from data/cost-model/coefficients.json and the
network profiles from data/cost-model/size-grid-predictions.json, both written by
cost-model/fit.py and cost-model/predict_grid.py; run those first if either is stale. The profiles
are read out of the artifact rather than restated so that a sweep can never pick a primitive for a
network the model was not fit against -- and rather than imported from fit.py, which pulls in
scipy that the measurement path has no other reason to need.

Usage
-----
    from primitive_select import select_primitive, primitive_flag

    flag = primitive_flag("semihonest", "wan", rows=1000, cols=32)   # -> 2 (Viper)
"""

import json
import math
import os
import sys

EDIT_DISTANCE_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(EDIT_DISTANCE_DIR, "cost-model"))

from model import Coefficients, Network, Workload, estimate, hydra_feasible, viper_batched_feasible

COST_MODEL_DIR = os.path.join(EDIT_DISTANCE_DIR, "data", "cost-model")
COEFFICIENTS_JSON = os.path.join(COST_MODEL_DIR, "coefficients.json")
PREDICTIONS_JSON = os.path.join(COST_MODEL_DIR, "size-grid-predictions.json")

# (data-file category, -P value). sysed_t is the table version (Hydra), sysed_v the batched
# vector one (Viper); the names match cost-model/fit.py's CATEGORIES.
HYDRA, VIPER = "hydra", "viper"
FLAGS = {HYDRA: 1, VIPER: 2}

# Both applications share their element width with the query binaries: T = int64_t. Passing 0 here
# would let the model use the narrowest element that holds the query instead, which is not what
# gets compiled and would understate both kernels' bytes by 2x.
DEFAULT_ELEMENT_BITS = 64

# Both primitives run under both security models: under -p 5 Viper's result leaves Yao through
# the authenticated daBit conversion (RunTime::y2a_dabit_), so the cost model alone decides.
VIPER_SECURITIES = ("semihonest", "malicious")


def _load_coefficients():
    """{(security, category): Coefficients}, plus the composition the fit chose."""
    if not os.path.exists(COEFFICIENTS_JSON):
        raise SystemExit(f"{COEFFICIENTS_JSON} not found; run cost-model/fit.py first")
    with open(COEFFICIENTS_JSON, "r", encoding="utf-8") as f:
        fit = json.load(f)
    coefficients = {}
    for key, raw in fit["coefficients"].items():
        # JSON has no infinity, so an unbounded ceiling arrives as null.
        fields = {k: (math.inf if v is None else v) for k, v in raw.items()}
        coefficients[key] = Coefficients(**fields)
    return coefficients, fit["composition"]


def _load_networks():
    """{name: Network} as predict_grid.py recorded them from fit.py's BASE_NETWORKS."""
    if not os.path.exists(PREDICTIONS_JSON):
        raise SystemExit(f"{PREDICTIONS_JSON} not found; run cost-model/predict_grid.py first")
    with open(PREDICTIONS_JSON, "r", encoding="utf-8") as f:
        nets = json.load(f)["networks"]
    return {name: Network(rtt_ms=n["rtt_ms"], bandwidth_gbps=n["bandwidth_gbps"])
            for name, n in nets.items()}


def estimate_both(security, setting, rows, cols, elt_bits=DEFAULT_ELEMENT_BITS, calls=1):
    """Predicted seconds for each primitive on one configuration, {name: seconds}.

    ``calls`` is how many times the sweep invokes the kernel per run -- twelve compared fields for
    imputation, one all-pairs pass for schema matching. It scales both estimates equally and so
    never changes the decision; it is here so the printed numbers are the run's, not one call's.
    """
    coefficients, composition = _load_coefficients()
    networks = _load_networks()
    if setting not in networks:
        raise SystemExit(f"no fitted profile for network {setting!r}; "
                         f"have {sorted(networks)}")
    net = networks[setting]
    workload = Workload(rows=rows, cols=cols, elt_bits=elt_bits)

    out = {}
    for name, category, feasible in ((HYDRA, "sysed_t", hydra_feasible),
                                     (VIPER, "sysed_v", viper_batched_feasible)):
        coef = coefficients.get(f"{security}/{category}")
        if coef is None or not feasible(workload, security):
            out[name] = math.inf
            continue
        if name == VIPER and security not in VIPER_SECURITIES:
            out[name] = math.inf
            continue
        out[name] = estimate(coef, workload, net, composition).seconds * calls
    return out


def select_primitive(security, setting, rows, cols, elt_bits=DEFAULT_ELEMENT_BITS, calls=1):
    """The cheaper primitive for one configuration: "hydra" or "viper".

    Ties go to Hydra, as `select_edit_distance_impl` in core/math/distance_cost.h does.
    """
    seconds = estimate_both(security, setting, rows, cols, elt_bits, calls)
    if math.isinf(seconds[HYDRA]) and math.isinf(seconds[VIPER]):
        raise SystemExit(f"neither primitive can run rows={rows} cols={cols} under {security}")
    return HYDRA if seconds[HYDRA] <= seconds[VIPER] else VIPER


def primitive_flag(security, setting, rows, cols, elt_bits=DEFAULT_ELEMENT_BITS, calls=1):
    """`-P` value for the cheaper primitive."""
    return FLAGS[select_primitive(security, setting, rows, cols, elt_bits, calls)]


def describe(security, setting, rows, cols, elt_bits=DEFAULT_ELEMENT_BITS, calls=1):
    """One line for the sweep log: the pick, and what it was picked over."""
    seconds = estimate_both(security, setting, rows, cols, elt_bits, calls)
    pick = select_primitive(security, setting, rows, cols, elt_bits, calls)
    other = VIPER if pick == HYDRA else HYDRA
    if math.isinf(seconds[other]):
        return f"{pick} (the only primitive this configuration can run)"
    return (f"{pick} (cost model: {seconds[pick]:.2f}s vs {seconds[other]:.2f}s for {other}, "
            f"{seconds[other] / seconds[pick]:.2f}x)")


if __name__ == "__main__":
    # A quick look at the grid both applications sweep.
    print("imputation (ed_openml, cols=32, 12 compared fields)")
    for security in ("semihonest", "malicious"):
        for setting in ("lan", "wan"):
            for rows in (125, 250, 500, 1000):
                print(f"  {security:<11}{setting:<5}M={rows:<6}"
                      f"{describe(security, setting, rows, 32, calls=12)}")
    print("\nschema matching (ed_valentine, n=8 -> 64 lanes, cols=32)")
    for security in ("semihonest", "malicious"):
        for setting in ("lan", "wan"):
            print(f"  {security:<11}{setting:<5}{describe(security, setting, 64, 32)}")
