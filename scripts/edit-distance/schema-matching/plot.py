"""
Rounds vs. runtime for three stable-matching approaches, over the two 32-column
schema slices run.py measures: the first 32 ground-truth correspondences of the
Valentine pair, every column name capped at 45 characters -- the longest name in
the slice, so nothing is truncated.

Every quantity here is the *stable matching phase alone*. Two of the three
approaches run inside a larger query -- they derive a 32x32 distance matrix from
the column names and then match on it -- and that distance kernel dominates the
bytes without contributing many rounds. The third is handed the preference
matrices directly and computes no distances, so a whole-run comparison would be
measuring two distance kernels against nothing. Restricting all three to the
matching is what makes them comparable:

  runtime   the matching-owned stopwatch labels of {stem}-{security}-{setting}.json
            ("Initialization", "Stable Matching Loop", "Extract Matching",
            "Stable Matching"). stopwatch::timepoint records the interval since
            the previous timepoint, so these are disjoint segments; the
            "Iteration N" labels are the Levenshtein DP's L=32 steps and belong
            to the distance kernel, not the matching.

  rounds    {stem}-{security}-matching-rounds.json, and
  bandwidth {stem}-{security}-matching-bandwidth.json,
            from estimate.py run against a phase-instrumented build, which
            brackets the matching call with
            RunTime::snapshot_communicator_statistics and reports the delta.

x-axis = measured round depth (max over threads; see estimate.py on why depth and
         the sum over threads differ, and why only one can be multiplied by a
         latency). MP-SPDZ reports one communicator, so its count is already a
         depth. Logarithmic: at a 32-column schema the three approaches span
         three orders of magnitude -- a few hundred rounds against nearly two
         hundred thousand -- and on an absolute axis the two cheaper ones
         collapse onto the left spine and cannot be told apart. That costs the
         reading of a point's distance from zero and buys all three being
         legible at once, which is the comparison the panel exists to make.
y-axis = stable-matching runtime in seconds

Two panels in a row, one per security model, each carrying both links on one
grid. An approach's round count does not depend on the link, so its LAN and WAN
runs are two points in the same column: the filled marker is WAN and the hollow
one below it is LAN, and the two are joined through the label that gives their
shared bandwidth.

Runtime is logarithmic here, which is what lets one grid hold both links: they
are two orders of magnitude apart, and on the absolute axis the four panels of
the earlier layout used, LAN would flatten onto zero beneath WAN. Rounds are
logarithmic for the same reason, and both axes carry counts written out in full
so the decades read as measurements rather than as exponents.

Three points is few enough that every label sits between the two points of its
own pair, on the vertical line through them, so its two leaders run straight up
and down and the box reads as belonging to that column and nothing else. Out to
the right -- in the half of the panel the round counts leave empty -- the pair of
leaders bends around the box and draws a shape across the panel that the reader
has to discount before reading it as a label. The rounds axis is still left wider
than the data needs, so the outermost pairs keep their own column clear of the
spines.

The Mondal point is that paper's Algorithm 6, their random-access-model protocol,
measured on MP-SPDZ by the OblivSM repository; the circuit is programs/lookup.mpc,
which realizes Algorithm 6's extract with the lookup tables of the paper's
Section 5.2. It is measured here, on the same cluster and with the same
pre-generated preprocessing as the rest, so it reports the online phase only on
the same footing; its preference matrices are derived from the same column names
and the same distances the other two match on (see competitors/valentine_prefs). Their other construction, the arithmetic
Algorithm 4, is not shown: it is the slowest of the four by an order of magnitude
in rounds and does not change the comparison.

A security model whose data has not been collected yet is left out of the figure.
"""

import os
import sys
from pathlib import Path

import matplotlib.ticker as ticker
from matplotlib.ticker import FuncFormatter

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_loader as dl
from bandwidth_common import format_mb
from plotting_format import COLORS, PALETTE, SYSTEM
from plot_common import (NETWORK_STYLE, PAIR_FONTSIZE_SPARSE,
                         add_merged_legend, annotate_pair, merged_figure,
                         register_points, style_merged_axes, save_merged)

# ED_DATA_ROOT redirects the data a reproduction run wrote (see reproduce.sh).
DATA_DIR = Path(os.environ.get("ED_DATA_ROOT") or Path(__file__).resolve().parent.parent / "data") / "schema-matching"

# (data-file stem, legend label, marker, color). Baselines first, ours last;
# add_merged_legend follows this order.
CASES = [
    ("mondal-lookup",  "Mondal et al.",  "o", COLORS["mondal"]),
    ("chothia-table",  "Chothia et al.", "s", COLORS["chothia_table"]),
    ("chothia-vector", SYSTEM,           "^", COLORS["chothia_vector"]),
]

# (group header, security-model suffix of the data files)
GROUPS = [
    ("Semi-honest", "semihonest"),
    ("Malicious",   "malicious"),
]

# Stopwatch labels owned by the matching phase. A variant that emits only
# "Stable Matching" gets the whole phase in that one label, because the label
# before it is the distance kernel's.
MATCHING_LABELS = {"Initialization", "Stable Matching Loop",
                   "Extract Matching", "Stable Matching"}

# Hand offsets, in points, for a box the placement search cannot see its way
# around: (security, data-file stem) -> (dx, dy). The search treats markers and
# other boxes as obstacles, but the leaders are drawn after every box has a home,
# so a box can be placed cleanly and still land on a neighbour's leader -- and a
# leader that would cross a marker it does not belong to is dropped rather than
# drawn, which costs the box its tie to the pair.
#
# Both baselines need one under malicious security, where they land within a
# point of each other on the rounds axis: 120,694 against 130,307, two columns
# the panel cannot separate. Mondal's WAN point then sits inside the span of
# Chothia's pair, so Chothia's box has to lean far enough left that its upward
# leader passes outside that marker's clearance, and Mondal's far enough right
# that its downward leader passes outside Chothia's LAN square. Both are the
# smallest offset that clears -- a leader says which pair a box belongs to, and
# it says it best when it is nearly straight.
NUDGES = {("malicious", "chothia-table"): (-14.0, 0.0),
          ("malicious", "mondal-lookup"): (5.0, 0.0)}

# Room around the round counts, as a factor on the extreme measurements rather
# than a hand-set ceiling: a ceiling is an absolute count, and when the schema
# size changed, every point past the old one was silently dropped instead of
# drawn off-panel. A factor cannot fail that way. These are round *depth*
# (ROUNDS_MAX), not the sum over threads. The margin leaves each outermost pair
# room for half a label box, since boxes sit in their pair's own column.
X_MARGIN = (3.5, 3.5)


def full_number(x, _):
    """Round counts written out in full, with thousands separators."""
    return f"{int(round(x)):,}"


def matching_runtime(stem, security, setting):
    """Stable-matching seconds for one link."""
    record = dl.load_records(DATA_DIR / f"{stem}-{security}-{setting}.json")[0]
    aggregated = record["aggregated_data"]
    return sum(v["mean"] for k, v in aggregated.items() if k in MATCHING_LABELS)


def matching_rounds(stem, security):
    path = DATA_DIR / f"{stem}-{security}-matching-rounds.json"
    if not path.exists():
        raise SystemExit(
            f"{path} not found. See the module docstring: these come from "
            f"estimate.py run against a phase-instrumented build.")
    return dl.rounds_count(path)


def matching_bandwidth(stem, security):
    return dl.bandwidth_mb(DATA_DIR / f"{stem}-{security}-matching-bandwidth.json")


def draw_panel(ax, security, ylabel=False):
    """Both links for all three approaches, in one panel."""
    points, pairs = [], {}
    for stem, label, marker, color in CASES:
        rounds = matching_rounds(stem, security)
        lower = (rounds, matching_runtime(stem, security, "lan"))
        upper = (rounds, matching_runtime(stem, security, "wan"))
        pairs[stem] = (lower, upper)
        for point, net in ((upper, "wan"), (lower, "lan")):
            filled = NETWORK_STYLE[net]["filled"]
            # Markers last in z, so a label box can never hide the point it
            # belongs to. One legend entry per approach, hung off its WAN point.
            ax.plot(*point, marker, color=color, markersize=5, zorder=6,
                    markerfacecolor=color if filled else "white",
                    markeredgecolor=color, markeredgewidth=1.0,
                    label=label if filled else None)
        points.extend((lower, upper))
    register_points(ax, points)

    for stem, _, _, color in CASES:
        annotate_pair(ax, *pairs[stem],
                      format_mb(matching_bandwidth(stem, security)), color,
                      fontsize=PAIR_FONTSIZE_SPARSE, mode="pair",
                      nudge=NUDGES.get((security, stem), (0.0, 0.0)))

    # The reader is meant to place each point on the round scale, which needs
    # gradations to read against. Written out in full, round counts are too wide
    # to label every gradation in a panel this narrow, so the frequency comes
    # from minor ticks and only every fourth one is labelled.
    #
    # Three labelled gradations rather than two: two of them are the ends, which
    # is a range and not a scale -- there is nothing between them to read a point
    # against. The steps are restricted to the round numbers so that whichever of
    # them the ceiling admits, the labels come out evenly spaced.
    ax.set_xscale("log")
    ax.xaxis.set_major_locator(ticker.LogLocator(base=10.0))
    ax.xaxis.set_minor_locator(ticker.LogLocator(base=10.0, subs=tuple(range(2, 10)),
                                                 numticks=15))
    ax.xaxis.set_major_formatter(FuncFormatter(full_number))
    ax.xaxis.set_minor_formatter(ticker.NullFormatter())
    ax.tick_params(axis="x", which="major", direction="in", length=4, pad=5,
                   labelsize=6, top=False)
    ax.tick_params(axis="x", which="minor", direction="in", length=2, top=False)

    style_merged_axes(ax, "Rounds", ylabel=ylabel)
    # Sized to what was measured, so no point can fall outside the panel. The
    # runtime range is left to place_pair_labels, which sizes it around the boxes.
    counts = [x for x, _ in points]
    ax.set_xlim(min(counts) / X_MARGIN[0], max(counts) * X_MARGIN[1])


groups = [group for group in GROUPS
          if all((DATA_DIR / f"{stem}-{group[1]}-{setting}.json").exists()
                 for stem, *_ in CASES for setting in ("lan", "wan"))]
if not groups:
    raise SystemExit(f"No schema-matching data in {DATA_DIR}; run schema-matching/run.py first")

fig, axes = merged_figure([header for header, _ in groups], height=2.6)

for ax, (_, security) in zip(axes, groups):
    draw_panel(ax, security, ylabel=ax is axes[0])

add_merged_legend(fig, axes, CASES, lines=False)
save_merged(fig, __file__)
