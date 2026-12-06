#!/usr/bin/env python3
"""Fit the cost model in model.py against the size-comparison measurements.

Staged, so each coefficient is identified by the data that isolates it rather
than by wherever a joint optimiser lands: bytes come from the deterministic
communication sweep, depth from a pair of networks differing in RTT, and the
throughput ceiling and link efficiency from the time depth cannot explain. The
last two stages need each other's estimates, so they are iterated to a fixed
point. Each stage documents its own reasoning below. The compositions in
model.COMPOSITIONS are then scored against held-out data, on decision accuracy
rather than per-cell error: a model that misses a runtime by 40% but still picks
the right primitive has done its job.

Training and validation. The coefficients are fit on the input-size sweep of the
size-comparison figure measured on four network configurations: LAN and WAN
(time-grid.json) and the lat13 and bw5 ladder profiles (network-ladder.json).
A fifth network is never fit on and validates the model:

    wan40x5  40 ms RTT, 5 Gbps   (network-ladder.json)

wan40x5, together with the held-out row count, also arbitrates among the six
structural options (composition x compute basis). Besides decision accuracy,
every score reports the selection error of each cell: the measured time of the
implementation the model picks over the measured time of the faster one (1 when
it picks right).

Writes scripts/edit-distance/data/cost-model/coefficients.json. Run from anywhere.
"""

import os
import argparse
import json
import math
import statistics
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

import numpy as np
from scipy.optimize import least_squares, minimize_scalar, nnls

sys.path.insert(0, str(Path(__file__).resolve().parent))
from model import (COMPOSITIONS, DEFAULT_COMPOSITION, REFERENCE_ELEMENT_BITS,
                   Coefficients, Network, Workload, bytes_mb, compute_work,
                   depth, estimate)

# Compute bases model.py knows how to evaluate, tried in this order.
COMPUTE_BASES = ("bytes", "work", "none")

DATA_DIR = Path(os.environ.get("ED_DATA_ROOT") or Path(__file__).resolve().parent.parent / "data")
SIZE_DIR = DATA_DIR / "size-comparison"
OUT_DIR = DATA_DIR / "cost-model"
OUT_JSON = OUT_DIR / "coefficients.json"

SECURITIES = ("semihonest", "malicious")
# (data-file category, human name). sysed_t is the table version (Hydra),
# sysed_v the batched vector one (Viper).
CATEGORIES = (("sysed_t", "hydra"), ("sysed_v", "viper"))

# The two unshaped networks time-grid.json measures. The LAN RTT is the
# cluster's unshaped ping and the bandwidth its line rate; the WAN figures are
# the ones wan-sim.py imposes (12Gbit, 6.5 ms per link, so 13 ms RTT).
BASE_NETWORKS = {
    "lan": Network(rtt_ms=0.1, bandwidth_gbps=25.0),
    "wan": Network(rtt_ms=13.0, bandwidth_gbps=12.0),
}

# The ladder profile held out of the fit, which also chooses the model structure.
HELDOUT_NETWORK = "wan40x5"

# Networks no coefficient is fit on.
VALIDATION_NETWORKS = (HELDOUT_NETWORK,)

# The networks of the size-comparison figure, whose 140 cells the paper scores.
FIGURE_NETWORKS = ("lan", "wan")

# A workload shape held out of the fit as well. wan40x5 only tests extrapolation
# to an unseen *network*; every shape the model is asked about is one it was fit
# on, so nothing measures whether it interpolates across input size. rows=1000 is
# an interior point of the row sweep (1, 10, 100, 1000, 10000) and the ladder
# does not use it, so holding it out costs the fit little and buys a real
# interpolation test. None disables the holdout.
HELDOUT_ROWS = 1000

# Columns beyond this are not in the figures and, worse, are wrong: at 128
# columns in a 64-bit element the semi-honest packed kernel reads `num_cols % B`
# as 0, takes the word for perfectly aligned, and silently tracks half the bit
# positions. The committed data files still carry those records.
MAX_COLS = 64

# A cell whose two implementations are within this factor of each other is a
# coin flip, and neither the model nor anything else should be scored on it.
TIE_BAND = 1.2

# Records below this are dominated by fixed setup cost, where a rate is not
# meaningful; they are still scored, just not used to fit a throughput.
MIN_MB_FOR_RATE = 1.0
MIN_SECONDS_FOR_RATE = 0.05

FIXED_POINT_PASSES = 8


def load_comm():
    """{(security, category, rows, cols): record} from the communication sweeps."""
    out = {}
    for security in SECURITIES:
        path = SIZE_DIR / f"comm-{security}.json"
        if not path.exists():
            print(f"  ! {path.name} not found; skipping", file=sys.stderr)
            continue
        for rec in json.loads(path.read_text(encoding="utf-8"))["results"]:
            if rec["cols"] > MAX_COLS or rec.get("bandwidth_mb") is None:
                continue
            out[(security, rec["category"], rec["rows"], rec["cols"])] = rec
    return out


def load_times():
    """{(security, network, category, rows, cols): (seconds, Network)}.

    Merges the two unshaped networks of time-grid.json with whatever profiles
    network-ladder.json holds; ladder records carry their own nominal RTT and
    bandwidth, so a profile added later needs no change here.
    """
    out = {}
    grid = SIZE_DIR / "time-grid.json"
    if grid.exists():
        for rec in json.loads(grid.read_text(encoding="utf-8"))["results"]:
            if rec["cols"] > MAX_COLS or rec.get("time_seconds") is None:
                continue
            net = BASE_NETWORKS.get(rec["network"])
            if net is None:
                continue
            key = (rec["security"], rec["network"], rec["category"],
                   rec["rows"], rec["cols"])
            out[key] = (rec["time_seconds"]["mean"], net)

    def read_ladder(path):
        for rec in json.loads(path.read_text(encoding="utf-8"))["results"]:
            if rec["cols"] > MAX_COLS or rec.get("time_seconds") is None:
                continue
            net = Network(rtt_ms=rec["rtt_ms"], bandwidth_gbps=rec["bandwidth_gbps"])
            key = (rec["security"], rec["network"], rec["category"],
                   rec["rows"], rec["cols"])
            out[key] = (rec["time_seconds"]["mean"], net)

    ladder = SIZE_DIR / "network-ladder.json"
    if ladder.exists():
        read_ladder(ladder)
    else:
        print("  ! network-ladder.json not found: the depth fit falls back to "
              "(lan, wan), which differs in bandwidth as well as latency and is "
              "therefore confounded. Run run_network.py.", file=sys.stderr)
    return out


def workload_of(record_key, comm):
    """Workload for a (.., rows, cols) key, taking the element width the sweeps used."""
    *_, rows, cols = record_key
    rec = comm.get(record_key[:1] + record_key[1:2] + (rows, cols))
    width = rec["elt_bits"] if rec else 0
    return Workload(rows=rows, cols=cols, elt_bits=width)


# --------------------------------------------------------------------------
# Stage 1: bytes
# --------------------------------------------------------------------------

def fit_bytes(comm, security, category, quadratic_only):
    """Non-negative least squares on relative error against the measured bytes.

    ``quadratic_only`` drops the linear term, which is right for the malicious
    table kernel: SPDZ2k has no packed Boolean elements, so the per-iteration
    work that is one packed word under semi-honest security becomes cols
    single-bit operations, leaving nothing linear behind. Fitting a linear term
    there anyway lands it at zero, so this only removes a degree of freedom that
    the data has already refused to use.
    """
    rows, target = [], []
    for (sec, cat, r, c), rec in comm.items():
        if sec != security or cat != category or r == HELDOUT_ROWS:
            continue
        scale = rec["elt_bits"] / REFERENCE_ELEMENT_BITS
        basis = [1.0, r * c * scale, r * c * c * scale]
        if quadratic_only:
            basis = [1.0, 0.0, r * c * c * scale]
        rows.append(basis)
        target.append(rec["bandwidth_mb"])
    if not rows:
        return Coefficients(), None

    A = np.array(rows, dtype=float)
    y = np.array(target, dtype=float)
    weights = 1.0 / y  # relative error: every cell counts the same
    solution, _ = nnls(A * weights[:, None], y * weights)

    coef = Coefficients(bytes_setup=solution[0],
                        bytes_linear=solution[1],
                        bytes_quadratic=solution[2])
    residual = np.abs(A @ solution - y) / y
    return coef, {"median": float(np.median(residual)),
                  "p90": float(np.percentile(residual, 90)),
                  "max": float(residual.max()),
                  "n": len(y)}


# --------------------------------------------------------------------------
# Stage 2: the wall-clock floor
# --------------------------------------------------------------------------

def fit_setup(times, security, category):
    """Fixed per-run cost, seconds, from the cheapest cell measured.

    Taken as the fastest LAN observation for this kernel. LAN contributes almost
    no latency (0.1 ms RTT against depths in the hundreds), so on the smallest
    cell essentially all of the measured time is the floor: process start, input
    sharing, correlated randomness. That makes this a slight over-estimate --
    the smallest cell still does a little real work -- and deliberately so: the
    alternative is leaving the floor at zero and letting the depth term absorb
    it, which is exactly the failure this stage exists to prevent.

    Not fit jointly with the rest. It is identified by one corner of the grid and
    a joint optimiser would happily trade it against depth_setup, which is the
    same constant seen through an RTT and therefore not separately identifiable
    on a single network.
    """
    lan = [seconds for (sec, net, cat, r, c), (seconds, _) in times.items()
           if sec == security and cat == category and net == "lan"
           and r != HELDOUT_ROWS]
    if not lan:
        return 0.0, None
    return min(lan), {"seconds": min(lan), "n": len(lan)}


# --------------------------------------------------------------------------
# Stages 3 and 4: depth, throughput, link efficiency
# --------------------------------------------------------------------------

def rtt_pairs(times, security, category):
    """[(low, high, shares_bandwidth)] network pairs usable for a depth slope.

    Pairs sharing a bandwidth are listed first: between those two points the RTT
    is the only thing that moved, so the slope is the depth outright.
    """
    networks = {}
    for (sec, net, cat, _, _), (_, profile) in times.items():
        if sec == security and cat == category and net not in VALIDATION_NETWORKS:
            networks[net] = profile
    pairs = []
    for lo, lo_net in networks.items():
        for hi, hi_net in networks.items():
            if hi_net.rtt_ms <= lo_net.rtt_ms * 2:
                continue
            same_bw = math.isclose(lo_net.bandwidth_gbps, hi_net.bandwidth_gbps,
                                   rel_tol=0.05)
            pairs.append((lo, hi, same_bw))
    pairs.sort(key=lambda p: not p[2])  # clean pairs first
    return pairs


def cells_of(times, security, category, network):
    """Fitting cells for one (kernel, network); the held-out shape is excluded.

    Only fit_depth calls this. Scoring reads `times` directly, so the held-out
    rows are still measured against -- they are just never fit to.
    """
    return {(r, c): value for (sec, net, cat, r, c), value in times.items()
            if sec == security and cat == category and net == network
            and r != HELDOUT_ROWS}


def fit_depth(times, comm, security, category, coef):
    """Depth coefficients from the steepest available RTT contrast.

    For each cell measured on both networks of a pair, the extra time on the
    slower one is attributed to round trips once the modelled difference in
    throughput time is taken out. Those per-cell depths are then regressed on
    (1, cols, megabytes): flat-in-rows and linear-in-cols is what the table
    kernel does, and the bytes term carries the interactive checks that
    authenticated garbling adds to the vector one.
    """
    pairs = rtt_pairs(times, security, category)
    if not pairs:
        return coef, None

    lo, hi, same_bw = pairs[0]
    lo_cells, hi_cells = cells_of(times, security, category, lo), cells_of(times, security, category, hi)

    basis, observed = [], []
    for cell, (t_lo, net_lo) in lo_cells.items():
        if cell not in hi_cells:
            continue
        t_hi, net_hi = hi_cells[cell]
        rec = comm.get((security, category, *cell))
        w = Workload(rows=cell[0], cols=cell[1],
                     elt_bits=rec["elt_bits"] if rec else 0)
        megabytes = bytes_mb(coef, w)

        # Whatever the two networks differ by in throughput time is not depth.
        transfer_lo = megabytes / achieved_rate(coef, net_lo)
        transfer_hi = megabytes / achieved_rate(coef, net_hi)
        delta_rtt = net_hi.rtt_s() - net_lo.rtt_s()
        rounds = ((t_hi - t_lo) - (transfer_hi - transfer_lo)) / delta_rtt

        basis.append([1.0, cell[1], megabytes])
        observed.append(max(0.0, rounds))

    if not basis:
        return coef, None

    A = np.array(basis, dtype=float)
    y = np.array(observed, dtype=float)

    # Relative, like every other stage here. Depth spans 0 to ~186,000 rounds
    # across the grid, so an absolute objective is decided almost entirely by the
    # largest cell: fitting this stage absolutely put depth_per_col 84x too high
    # for malicious/sysed_v and left every rows=1 cell 20-66x over-predicted,
    # which is where the model's wrong decisions were. The model is scored on
    # log-ratio error and on decisions near the crossover, and both live in the
    # small cells, so the fit weights them equally.
    #
    # The floor on the weight is the reason the absolute objective was chosen
    # originally, and it is a real concern: a cell whose true depth is ~0 has an
    # unbounded relative error. Flooring at a thousandth of the largest observed
    # depth bounds any single cell's influence without restoring the tyranny of
    # the biggest one.
    weights = 1.0 / np.maximum(y, max(1.0, 1e-3 * y.max()))
    solution, _ = nnls(A * weights[:, None], y * weights)
    coef.depth_setup, coef.depth_per_col, coef.depth_per_mb = solution

    predicted = A @ solution
    error = np.abs(predicted - y)
    relative = np.abs(predicted - y) / np.maximum(y, 1.0)
    return coef, {"pair": f"{lo}->{hi}",
                  "confounded": not same_bw,
                  "n": len(y),
                  "median_abs_rounds": float(np.median(error)),
                  "median_rel": float(np.median(relative)),
                  "observed_range": [float(y.min()), float(y.max())]}


def achieved_rate(coef, net):
    """MB/s the link and the CPU together actually deliver."""
    return min(net.bandwidth_mbps() * coef.link_efficiency, coef.throughput_mbps)


def fit_throughput(times, comm, security, category, coef):
    """Link efficiency and throughput ceiling from the time depth cannot explain.

    Once the floor and `depth * RTT` are subtracted, the remainder is transfer
    time, so bytes / remainder is the rate the run achieved. The model for that
    rate is min(efficiency * nominal, ceiling): the shaped profiles constrain the
    efficiency, the unshaped ones the ceiling. Fit in log space, because these
    rates span two orders of magnitude and the error that matters is relative.
    """
    nominal, achieved = [], []
    for (sec, net, cat, r, c), (seconds, profile) in times.items():
        if (sec != security or cat != category or net in VALIDATION_NETWORKS
                or r == HELDOUT_ROWS):
            continue
        rec = comm.get((security, category, r, c))
        w = Workload(rows=r, cols=c, elt_bits=rec["elt_bits"] if rec else 0)
        megabytes = bytes_mb(coef, w)
        latency = depth(coef, w, megabytes) * (profile.rtt_s() + coef.round_overhead_s)
        remainder = seconds - coef.setup_s - latency
        if megabytes < MIN_MB_FOR_RATE or remainder < MIN_SECONDS_FOR_RATE:
            continue
        nominal.append(profile.bandwidth_mbps())
        achieved.append(megabytes / remainder)

    if len(nominal) < 3:
        return coef, None

    nominal = np.array(nominal, dtype=float)
    achieved = np.array(achieved, dtype=float)

    def residuals(params):
        efficiency, ceiling = math.exp(params[0]), math.exp(params[1])
        predicted = np.minimum(efficiency * nominal, ceiling)
        return np.log(predicted) - np.log(achieved)

    start = [math.log(0.5), math.log(float(np.median(achieved)))]
    solution = least_squares(residuals, start, bounds=([-6, -6], [math.log(1.5), 12]))
    coef.link_efficiency = math.exp(solution.x[0])
    coef.throughput_mbps = math.exp(solution.x[1])

    error = np.abs(np.exp(residuals(solution.x)) - 1.0)
    return coef, {"n": len(achieved),
                  "median_rel": float(np.median(error)),
                  "achieved_range": [float(achieved.min()), float(achieved.max())]}


def fit_round_overhead(times, comm, security, category, coef):
    """Local seconds per round trip, from the LAN cells.

    On the LAN the RTT is 0.1 ms, so a cell doing thousands of rounds spends far
    more time in them than the link explains; whatever is left after the floor
    and the transfer, divided by the depth, is what a round costs locally. Fit
    here rather than on the shaped profiles because there the RTT is 130-400x
    larger and swamps the quantity being measured.

    The depth fit is unaffected: it works from a difference of two networks, and
    this term is identical in both.
    """
    per_round = []
    for (sec, net, cat, r, c), (seconds, profile) in times.items():
        if (sec != security or cat != category or net != "lan"
                or r == HELDOUT_ROWS):
            continue
        rec = comm.get((security, category, r, c))
        w = Workload(rows=r, cols=c, elt_bits=rec["elt_bits"] if rec else 0)
        megabytes = bytes_mb(coef, w)
        d = depth(coef, w, megabytes)
        transfer = megabytes / achieved_rate(coef, profile)
        unexplained = seconds - coef.setup_s - transfer - d * profile.rtt_s()
        if d < 1.0 or unexplained <= 0:
            continue
        per_round.append(unexplained / d)
    if not per_round:
        return coef, None
    coef.round_overhead_s = float(statistics.median(per_round))
    return coef, {"n": len(per_round), "seconds_per_round": coef.round_overhead_s}


def fit_compute_work(times, comm, security, category, coef, composition):
    """Bit-operations per second, for the "work" compute basis.

    Fit by minimising the relative error of the *whole* predicted time, not by
    averaging per-cell `work / remainder` rates. The compute term only ever
    appears inside a max() against transfer time, so a cell where transfer
    dominates says nothing about the rate, and a per-cell rate taken there is
    noise: the two extremes of this grid disagree by three orders of magnitude
    (4.8e3 ops/s at 1x64, 7.3e6 at 10000x64), and any average over them lands
    somewhere that fits neither. Optimising the composed prediction lets the
    cells where compute actually binds set the rate and the rest stay silent.
    """
    cells = []
    for (sec, net, cat, r, c), (seconds, profile) in times.items():
        if (sec != security or cat != category or net in VALIDATION_NETWORKS
                or r == HELDOUT_ROWS or seconds <= 0):
            continue
        rec = comm.get((security, category, r, c))
        w = Workload(rows=r, cols=c, elt_bits=rec["elt_bits"] if rec else 0)
        if compute_work(w) > 0:
            cells.append((w, profile, seconds))
    if not cells:
        return coef, None

    trial = Coefficients(**{k: v for k, v in coef.to_dict().items() if k != "notes"})
    trial.compute_basis = "work"

    def loss(log_rate):
        trial.compute_ops_per_s = math.exp(log_rate)
        errors = [abs(math.log(estimate(trial, w, net, composition).seconds / t))
                  for w, net, t in cells]
        return statistics.median(errors)

    best = minimize_scalar(loss, bounds=(math.log(1e2), math.log(1e14)),
                           method="bounded", options={"xatol": 1e-3})
    coef.compute_ops_per_s = math.exp(best.x)
    return coef, {"n": len(cells), "ops_per_s": coef.compute_ops_per_s,
                  "median_rel": float(best.fun)}


def fit_one(times, comm, security, category):
    """All coefficients for one (security model, implementation)."""
    quadratic_only = (security == "malicious" and category == "sysed_t")
    coef, byte_stats = fit_bytes(comm, security, category, quadratic_only)
    coef.bytes_scales_with_width = True

    # The floor first: the later stages subtract it, and it depends on nothing.
    coef.setup_s, setup_stats = fit_setup(times, security, category)

    depth_stats = throughput_stats = overhead_stats = None
    for _ in range(FIXED_POINT_PASSES):
        coef, depth_stats = fit_depth(times, comm, security, category, coef)
        coef, overhead_stats = fit_round_overhead(times, comm, security, category, coef)
        coef, throughput_stats = fit_throughput(times, comm, security, category, coef)
    # Provisional: the compute rate depends on how the terms compose, and the
    # composition is not chosen until every kernel is fit. choose_model refits
    # this for whichever composition it settles on.
    coef, compute_stats = fit_compute_work(times, comm, security, category, coef,
                                           DEFAULT_COMPOSITION)

    if quadratic_only:
        coef.notes.append(
            "No linear byte term: the malicious table kernel stores the Myers "
            "state unpacked (SPDZ2k has no packed Boolean elements), so the "
            "per-iteration work is quadratic in the query length. Refit this "
            "one number if that kernel ever packs.")
    if depth_stats and depth_stats.get("confounded"):
        depth_stats["warning"] = (
            f"depth fit from {depth_stats['pair']}, which differ in bandwidth as "
            "well as RTT; run run_network.py for an unconfounded pair")
    return coef, {"bytes": byte_stats, "setup": setup_stats, "depth": depth_stats,
                  "round_overhead": overhead_stats,
                  "throughput": throughput_stats, "compute": compute_stats}


# --------------------------------------------------------------------------
# Scoring
# --------------------------------------------------------------------------

def score(times, comm, coefficients, composition, networks=None, select=None):
    """Per-cell error and decision accuracy for one composition.

    ``networks`` restricts to named networks; ``select`` is a predicate on
    (security, network, rows, cols) for anything finer, such as the held-out
    shape or the union of the two holdouts.
    """
    errors, decisions, missed, selection = [], [], [], []
    cells = defaultdict(dict)
    for (sec, net, cat, r, c), (seconds, profile) in times.items():
        if networks is not None and net not in networks:
            continue
        if select is not None and not select(sec, net, r, c):
            continue
        cells[(sec, net, r, c)][cat] = (seconds, profile)

    for (sec, net, r, c), measured in cells.items():
        predicted = {}
        for cat, (seconds, profile) in measured.items():
            coef = coefficients.get((sec, cat))
            if coef is None:
                continue
            rec = comm.get((sec, cat, r, c))
            w = Workload(rows=r, cols=c, elt_bits=rec["elt_bits"] if rec else 0)
            estimated = estimate(coef, w, profile, composition).seconds
            predicted[cat] = estimated
            if estimated > 0 and seconds > 0:
                errors.append(abs(math.log(estimated / seconds)))

        if len(predicted) < 2 or len(measured) < 2:
            continue
        # Selection error: what the pick costs against the faster implementation.
        # Scored on every cell, ties included, since a tie costs little either way.
        pick = "sysed_t" if predicted["sysed_t"] < predicted["sysed_v"] else "sysed_v"
        best = min(measured[k][0] for k in ("sysed_t", "sysed_v"))
        if best > 0:
            selection.append((measured[pick][0] / best, sec, net, r, c,
                              measured[pick][0], best))
        measured_ratio = measured["sysed_t"][0] / measured["sysed_v"][0]
        if 1 / TIE_BAND <= measured_ratio <= TIE_BAND:
            continue  # a tie; nothing to get right or wrong
        predicted_ratio = predicted["sysed_t"] / predicted["sysed_v"]
        agreed = (measured_ratio > 1) == (predicted_ratio > 1)
        decisions.append(agreed)
        if not agreed:
            missed.append((sec, net, r, c, measured_ratio, predicted_ratio))

    return {
        "n_cells": len(errors),
        "median_ratio_error": float(math.exp(statistics.median(errors))) if errors else None,
        "p90_ratio_error": (float(math.exp(np.percentile(errors, 90)))
                            if errors else None),
        "n_decisions": len(decisions),
        "decision_accuracy": (sum(decisions) / len(decisions)) if decisions else None,
        "missed": sorted(missed, key=lambda m: -abs(math.log(m[4]))),
        "selection_error": selection_summary(selection),
    }


def selection_summary(selection):
    """Worst, p90 (nearest rank) and median selection error, and the worst cell."""
    if not selection:
        return None
    ratios = sorted(e[0] for e in selection)
    worst = max(selection, key=lambda e: e[0])
    wrong = [e for e in selection if e[0] > 1]
    return {
        "n_cells": len(ratios),
        "worst": worst[0],
        "worst_cell": {"security": worst[1], "network": worst[2], "rows": worst[3],
                       "cols": worst[4], "picked_seconds": worst[5],
                       "best_seconds": worst[6]},
        "p90": float(np.percentile(ratios, 90, method="nearest")),
        "median": float(statistics.median(ratios)),
        "n_mispredicted": len(wrong),
        "median_mispredicted": (float(statistics.median(e[0] for e in wrong))
                                if wrong else None),
        "n_mispredicted_within_2x": sum(1 for e in wrong if e[0] < 2),
        "n_mispredicted_under_1s": sum(1 for e in wrong if e[5] - e[6] < 1),
    }


def heldout_selector(times):
    """Predicate for the data no stage was fit on, and whether it is honest.

    The union of the two holdouts: the wan40x5 profile, whose knobs both sit at
    values no fitted point uses, and the held-out shape, which no stage fit to on
    any network. Selecting on the union rather than on wan40x5 alone roughly
    doubles the decisions the choice rests on, which matters because a choice
    among six combinations made on seventeen decisions is mostly noise.
    """
    available = {net for (_, net, _, _, _) in times}
    has_network = HELDOUT_NETWORK in available
    has_rows = HELDOUT_ROWS is not None and any(
        r == HELDOUT_ROWS for (_, _, _, r, _) in times)
    if not (has_network or has_rows):
        return None, False

    def select(sec, net, r, c):
        return (has_network and net == HELDOUT_NETWORK) or (has_rows and r == HELDOUT_ROWS)

    return select, True


def choose_model(times, comm, coefficients):
    """The (composition, compute basis) with the best held-out decisions.

    Both are structural choices the data should make rather than this file
    asserting them. The compute basis is chosen once for all four kernels, not
    per kernel: four independent choices on a holdout this size would fit the
    holdout rather than the physics.
    """
    select, honest = heldout_selector(times)
    scores = {}
    for name in COMPOSITIONS:
        for basis in COMPUTE_BASES:
            for (sec, cat), coef in coefficients.items():
                coef.compute_basis = basis
                if basis == "work":
                    fit_compute_work(times, comm, sec, cat, coef, name)
            scores[(name, basis)] = score(times, comm, coefficients, name,
                                          select=select)
    ranked = sorted(
        scores.items(),
        key=lambda kv: (-(kv[1]["decision_accuracy"] or 0),
                        kv[1]["median_ratio_error"] or math.inf))
    composition, basis = ranked[0][0]
    for (sec, cat), coef in coefficients.items():
        coef.compute_basis = basis
        if basis == "work":
            fit_compute_work(times, comm, sec, cat, coef, composition)
    return composition, basis, scores, honest


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--report", action="store_true",
                        help="Print the coefficients, their residuals, and the "
                             "cells the model calls wrong.")
    parser.add_argument("--composition", choices=sorted(COMPOSITIONS),
                        help="Force a composition instead of choosing on "
                             "held-out data.")
    parser.add_argument("--compute-basis", choices=COMPUTE_BASES,
                        help="Force a compute basis instead of choosing on "
                             "held-out data.")
    args = parser.parse_args()

    comm = load_comm()
    times = load_times()
    if not comm or not times:
        print("No data to fit; run run_comm.py and run_time.py first.",
              file=sys.stderr)
        return 1

    coefficients, diagnostics = {}, {}
    for security in SECURITIES:
        for category, _ in CATEGORIES:
            coef, stats = fit_one(times, comm, security, category)
            coefficients[(security, category)] = coef
            diagnostics[(security, category)] = stats

    if args.composition or args.compute_basis:
        composition, basis, scores, honest = choose_model(times, comm, coefficients)
        composition = args.composition or composition
        basis = args.compute_basis or basis
        for coef in coefficients.values():
            coef.compute_basis = basis
        honest = False
    else:
        composition, basis, scores, honest = choose_model(times, comm, coefficients)

    overall = score(times, comm, coefficients, composition)
    select, _ = heldout_selector(times)
    breakdown = {
        "held_out": score(times, comm, coefficients, composition, select=select),
        "validation": score(times, comm, coefficients, composition,
                            networks=list(VALIDATION_NETWORKS)),
        **{f"validation_{net}": score(times, comm, coefficients, composition,
                                      networks=[net])
           for net in VALIDATION_NETWORKS},
        "figure": score(times, comm, coefficients, composition,
                        networks=list(FIGURE_NETWORKS)),
        "held_out_network": score(times, comm, coefficients, composition,
                                  networks=[HELDOUT_NETWORK]),
        "held_out_shape": score(times, comm, coefficients, composition,
                                select=lambda s, n, r, c: r == HELDOUT_ROWS),
        "fitted": score(times, comm, coefficients, composition,
                        select=lambda s, n, r, c: not (n in VALIDATION_NETWORKS
                                                       or r == HELDOUT_ROWS)),
    }

    OUT_DIR.mkdir(parents=True, exist_ok=True)
    OUT_JSON.write_text(json.dumps({
        "generated_at": datetime.now(timezone.utc).isoformat(),
        "composition": composition,
        "compute_basis": basis,
        "composition_chosen_on_holdout": honest,
        "heldout_network": HELDOUT_NETWORK,
        "heldout_rows": HELDOUT_ROWS,
        "training_networks": sorted({net for (_, net, _, _, _) in times}
                                    - set(VALIDATION_NETWORKS)),
        "validation_networks": [n for n in VALIDATION_NETWORKS
                                if any(net == n for (_, net, _, _, _) in times)],
        # Only what was actually read. col-comparison.json and row-comparison.json
        # also live in that directory, but they are the superseded 1-D sweeps and
        # naming them here would credit the fit with data it never saw.
        "sources": sorted(name for name in
                          (f"comm-{s}.json" for s in SECURITIES)
                          if (SIZE_DIR / name).exists())
                   + [name for name in ("time-grid.json", "network-ladder.json")
                      if (SIZE_DIR / name).exists()],
        "coefficients": {f"{sec}/{cat}": coef.to_dict()
                         for (sec, cat), coef in coefficients.items()},
        "diagnostics": {f"{sec}/{cat}": stats
                        for (sec, cat), stats in diagnostics.items()},
        "score": {k: v for k, v in overall.items() if k != "missed"},
        "score_breakdown": {name: {k: v for k, v in s.items() if k != "missed"}
                            for name, s in breakdown.items()},
    }, indent=2) + "\n", encoding="utf-8")
    print(f"Wrote {OUT_JSON}")

    if args.report:
        report(coefficients, diagnostics, composition, basis, scores, overall,
               breakdown, honest)
    return 0


def _line(label, s, width=30):
    if not s or s.get("decision_accuracy") is None:
        print(f"  {label:{width}} (no decisions)")
        return
    print(f"  {label:{width}} decisions {s['decision_accuracy']*100:5.1f}% of "
          f"{s['n_decisions']:3d}   p90 {s['p90_ratio_error']:6.2f}x   "
          f"median {s['median_ratio_error']:5.2f}x")


def _selection_line(label, s, width=30):
    e = s.get("selection_error") if s else None
    if not e:
        print(f"  {label:{width}} (no cells)")
        return
    w = e["worst_cell"]
    print(f"  {label:{width}} worst {e['worst']:5.2f}x ({w['picked_seconds']:.2f}s vs "
          f"{w['best_seconds']:.2f}s, {w['security']} {w['network']} "
          f"{w['rows']}x{w['cols']})   p90 {e['p90']:.2f}x   "
          f"{e['n_mispredicted']} of {e['n_cells']} mispredicted")


def report(coefficients, diagnostics, composition, basis, scores, overall,
           breakdown, honest):
    # Decision accuracy and p90 lead, median trails. The model exists to pick an
    # implementation, and the two disagree: moving the depth fit to a relative
    # objective cost ~0.1x of median error and bought ten points of decisions.
    # Ranking on the median would have rejected that change.
    print(f"\nStructure: composition={composition}, compute basis={basis}"
          + ("" if honest else "  (forced, or no held-out data)"))
    print("\nValidation networks (no coefficient was fit on them)")
    _line("both", breakdown["validation"])
    for net in VALIDATION_NETWORKS:
        _line(f"network {net}", breakdown[f"validation_{net}"])
    print("\nHeld-out data that chooses the structure")
    _line(f"both holdouts (the choice)", breakdown["held_out"])
    _line(f"network {HELDOUT_NETWORK}", breakdown["held_out_network"])
    _line(f"shape rows={HELDOUT_ROWS}", breakdown["held_out_shape"])
    print("\nFitted surface")
    _line("everything else", breakdown["fitted"])
    _line("size-comparison figure", breakdown["figure"])
    _line("all cells", overall)

    print("\nSelection error (picked / faster, measured; p90 by nearest rank)")
    for label, key in (("validation networks", "validation"),
                       ("size-comparison figure", "figure")):
        _selection_line(label, breakdown[key])
    _selection_line("all cells", overall)

    print("\nStructures considered, on the held-out data")
    for (name, cbasis), s in sorted(
            scores.items(),
            key=lambda kv: (-(kv[1]["decision_accuracy"] or 0),
                            kv[1]["median_ratio_error"] or math.inf)):
        _line(f"{name} + compute={cbasis}", s)

    print("\nCoefficients")
    for (security, category), coef in sorted(coefficients.items()):
        print(f"  {security}/{category}")
        print(f"    bytes MB   = {coef.bytes_setup:.4g} "
              f"+ {coef.bytes_linear:.4g}*r*c "
              f"+ {coef.bytes_quadratic:.4g}*r*c^2   (x elt/32)")
        print(f"    depth      = {coef.depth_setup:.4g} "
              f"+ {coef.depth_per_col:.4g}*c + {coef.depth_per_mb:.4g}*MB")
        print(f"    floor      = {coef.setup_s*1000:.1f} ms"
              f"  + {coef.round_overhead_s*1e6:.0f} us/round local")
        print(f"    throughput = {coef.throughput_mbps:.4g} MB/s, "
              f"link efficiency {coef.link_efficiency:.3f}")
        if coef.compute_basis == "work":
            print(f"    compute    = {coef.compute_ops_per_s:.4g} bit-ops/s")
        elif coef.compute_basis == "none":
            print(f"    compute    = (no term)")
        stats = diagnostics[(security, category)]
        if stats["bytes"]:
            print(f"    bytes residual: median {stats['bytes']['median']*100:.1f}%, "
                  f"p90 {stats['bytes']['p90']*100:.1f}% over {stats['bytes']['n']} cells")
        if stats["depth"]:
            note = "  [CONFOUNDED]" if stats["depth"].get("confounded") else ""
            rel = stats["depth"].get("median_rel")
            rel_s = f", median {rel*100:.0f}% off" if rel is not None else ""
            print(f"    depth from {stats['depth']['pair']}, "
                  f"{stats['depth']['n']} cells{rel_s}{note}")
        for note in coef.notes:
            print(f"    note: {note}")

    print(f"\nOverall over every measured cell: "
          f"median ratio error {overall['median_ratio_error']:.2f}x, "
          f"p90 {overall['p90_ratio_error']:.2f}x, "
          f"decisions {overall['decision_accuracy']*100:.1f}% of {overall['n_decisions']}")
    if overall["missed"]:
        print("\nCells the model calls for the wrong implementation "
              "(measured ratio -> predicted; >1 means Viper wins):")
        for sec, net, r, c, measured, predicted in overall["missed"][:12]:
            print(f"  {sec:11s} {net:8s} rows={r:<6d} cols={c:<3d} "
                  f"{measured:8.2f} -> {predicted:8.2f}")


if __name__ == "__main__":
    sys.exit(main())
