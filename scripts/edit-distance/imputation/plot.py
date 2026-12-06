"""
Imputation cost per record vs. database size on the OpenML credit-g dataset.

x-axis = candidate records the query is matched against
y-axis = amortized latency, seconds per candidate record

Two panels in a row, one per security model, each carrying both links on one
grid: the marked line is the total per-record cost of the query, solid with
filled markers for WAN and dashed with hollow ones for LAN, and WAN always runs
above LAN because the same computation over a slower link cannot come out
faster. A security model whose data has not been collected yet is left out of
the figure.

Per-record cost rather than raw runtime, because it is what shows the protocol
amortizing. The kernel is vectorized -- one round per operation whatever the
vector length -- so the round count does not grow with the database, and each
additional record is nearly free. Falling curves are that effect: throughput is
1 / height, so a point half as high is twice the records per second.

The cost plotted is the whole pipeline -- the distance pass and the selection
that follows it, summed -- rather than either phase on its own. What the figure
is for is the amortization, and that is a property of the query a user waits on,
not of one kernel inside it.

The axis is logarithmic, which it has to be for one grid to hold both links:
they are more than an order of magnitude apart, and on an absolute axis LAN would
flatten onto zero beneath WAN.

Note the denominator is records *scanned* for one imputation query, not
imputations answered: each run answers a single query.

Each LAN/WAN pair is labelled once with the bytes that run puts on the wire, from
bandwidth-<security>.json (estimate.py). Bandwidth does not depend on the link,
so one label serves both points; it sits between them and carries a leader to
each. Those labels are the *total* for the run, not a per-record figure:
per-record bandwidth is flat by construction and says nothing, whereas the total
is what grows with the database and is the thing the falling per-record time is
bought against.
"""

import os
import json
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import data_loader as dl
from bandwidth_common import format_mb
from plotting_format import PALETTE
from plot_common import (LEGEND_STYLE, LEGEND_Y, NETWORK_STYLE,
                         PAIR_FONTSIZE_SPARSE, annotate_pair, merged_figure,
                         network_handles, register_points, save_merged,
                         style_merged_axes)

# ED_DATA_ROOT redirects the data a reproduction run wrote (see reproduce.sh).
DATA_DIR = Path(os.environ.get("ED_DATA_ROOT") or Path(__file__).resolve().parent.parent / "data") / "imputation"

RECORDS = [125, 250, 500, 1000]

# (group header, security-model suffix of the data files)
GROUPS = [
    ("Semi-honest", "semihonest"),
    ("Malicious",   "malicious"),
]

# Stopwatch labels of the two phases, in pipeline order.
PHASES = ["Edit Distance", "Selection"]

# The one curve in the panel, per link.
TOTAL_COLOR = PALETTE["teal_hydra"]


def data_file(security, setting):
    return DATA_DIR / f"imputation-{security}-{setting}.json"


def load_bandwidth(security):
    """{records: megabytes} for one security model, or {} if not measured."""
    path = DATA_DIR / f"bandwidth-{security}.json"
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding="utf-8"))
    return {int(r["records"]): r["bandwidth_mb"] for r in data.get("results", [])
            if r.get("bandwidth_mb") is not None}


def load_cost_per_record(security, setting):
    """(records, total seconds/record) over both pipeline phases."""
    data = dl.index_by_exp_arg(data_file(security, setting), "-M")
    sizes, total = [], []
    for records in RECORDS:
        if records not in data:
            continue
        aggregated = data[records].get("aggregated_data", {})
        sizes.append(records)
        total.append(sum(aggregated.get(phase, {}).get("mean", 0.0) / records
                         for phase in PHASES))
    return sizes, np.array(total)


def draw_panel(ax, security, ylabel=False):
    bandwidth = load_bandwidth(security)
    curves, sizes = {}, None
    for setting in ("wan", "lan"):
        sizes, total = load_cost_per_record(security, setting)
        curves[setting] = total
    x = np.arange(len(sizes), dtype=float)

    points = []
    for setting in ("wan", "lan"):
        total = curves[setting]
        style = NETWORK_STYLE[setting]
        ax.plot(x, total, marker="o", color=TOTAL_COLOR, markersize=4.0,
                linewidth=0.9, linestyle=style["linestyle"], zorder=4,
                markerfacecolor=TOTAL_COLOR if style["filled"] else "white",
                markeredgecolor=TOTAL_COLOR, markeredgewidth=0.9)
        points.extend(zip(x, total))
    register_points(ax, points)

    lan_total, wan_total = curves["lan"], curves["wan"]
    for xi, records in zip(x, sizes):
        if records not in bandwidth:
            continue
        annotate_pair(ax, (xi, lan_total[int(xi)]), (xi, wan_total[int(xi)]),
                      format_mb(bandwidth[records]), TOTAL_COLOR,
                      fontsize=PAIR_FONTSIZE_SPARSE)

    style_merged_axes(ax, "Records", ylabel=ylabel,
                      ylabel_text="Amortized latency (s / record)")
    # The runtime range is left to place_pair_labels, which sizes it around the
    # boxes once they have been laid out.
    ax.set_xlim(-0.5, len(sizes) - 0.5)
    ax.set_xticks(x)
    ax.set_xticklabels([str(s) for s in sizes])
    ax.tick_params(axis="x", which="both", bottom=False, top=False)


groups = [group for group in GROUPS
          if all(data_file(group[1], setting).exists() for setting in ("lan", "wan"))]
if not groups:
    raise SystemExit(f"No imputation data in {DATA_DIR}; run imputation/run.py first")

fig, axes = merged_figure([header for header, _ in groups], height=2.6)

for ax, (_, security) in zip(axes, groups):
    draw_panel(ax, security, ylabel=ax is axes[0])

# One curve, so the LAN/WAN key is the whole legend. It is anchored where the
# other figures in the section put the first row of their two-row block, so the
# panels sit the same distance above it and this figure is simply the shorter by
# the row it does not need.
keys = network_handles()
fig.legend(keys, [handle.get_label() for handle in keys], loc="lower center",
           bbox_to_anchor=(0.5, LEGEND_Y), ncol=len(keys), fontsize=6,
           **LEGEND_STYLE)
save_merged(fig, __file__)
