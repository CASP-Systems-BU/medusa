"""
Runtime vs. input size for the secure edit-distance baselines.

Two panels in a row, one per implementation: the vector-based one (runtime vs.
vector size) and the table-based one (runtime vs. number of table columns at a
fixed 100 rows), with the system name over each. Each panel carries both links on
one grid -- WAN is the solid line with filled markers and always runs above LAN,
the dashed line with open markers -- and compares the optimized implementation
against both baselines: naive DP (A=0), Myers (A=1) and ours (A=2).

Each LAN/WAN pair is labelled once with the bytes that configuration puts on the
wire, from bandwidth-{vector,table}.json (estimate.py). Bandwidth does not depend
on the link, so one label serves both points of a pair. It is also what separates
the two baselines from each other: the DP baseline's round count is what makes it
slow, not its bytes. Labels are skipped where bandwidth has not been measured.

Every box sits in its own point's column, directly over the WAN point of the two
baselines and directly under the LAN point of ours, with a leader in the series
color running back to that point. That costs the space between each series' two
curves -- which is where the *other* series run, in six curves across three
decades -- and buys the two empty bands at the top and the bottom of the panel,
which are the only places a row of four boxes fits at all. The column alone says
which point a box belongs to only while the box stays in it, and a box in a
crowded row does not, so the leader is what keeps the pairing readable once
placement has had to shift one sideways.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plotting_format import COLORS, SYSTEM, TABLE_SYSTEM, VECTOR_SYSTEM
from plot_common import (add_merged_legend, draw_merged_panel, load_bandwidth,
                         load_runtimes, merged_figure, save_merged)

# ED_DATA_ROOT redirects the data a reproduction run wrote (see reproduce.sh).
DATA_DIR = Path(os.environ.get("ED_DATA_ROOT") or Path(__file__).resolve().parent.parent / "data") / "baseline-comparison"

# (header, data file, swept field, x values, x-axis label, bandwidth file)
GROUPS = [
    (VECTOR_SYSTEM, "vector-baseline.json", "m",    [25, 50, 75, 100], "Size",
     "bandwidth-vector.json"),
    (TABLE_SYSTEM,  "table-baseline.json",  "cols", [1, 2, 4, 8],      "Columns",
     "bandwidth-table.json"),
]

# Where each series' bandwidth labels go. The two baselines send theirs up, ours
# sends them down, which sorts the twelve boxes of a panel into three rows that
# never meet: one over the DP curve at the top of the panel, one over the Myers
# curve in the band the DP baseline leaves empty above it, and one under our own
# LAN curve at the bottom. The alternative -- a box between each pair -- puts them
# all in the middle third, where the six curves are.
MODES = {"naive": "above", "myers": "above", "ours": "below"}

# (category in the data files, legend label, marker, color).
# A=0 naive DP, A=1 Myers baseline, A=2 ours.
SERIES = [
    ("naive", "DP baseline",    "o", COLORS["table_naive"]),
    ("myers", "Myers baseline", "s", COLORS["table_myers"]),
    ("ours",  SYSTEM,           "^", COLORS["table_ours"]),
]


fig, axes = merged_figure([header for header, *_ in GROUPS], height=2.6)

for ax, group in zip(axes, GROUPS):
    _, filename, x_key, xvalues, xlabel, bw_file = group
    runtimes = load_runtimes(DATA_DIR / filename, x_key)
    bandwidth = load_bandwidth(DATA_DIR / bw_file, x_key)
    draw_merged_panel(ax, runtimes, SERIES, xvalues, xlabel,
                      ylabel=ax is axes[0], bandwidth=bandwidth, modes=MODES)

add_merged_legend(fig, axes, SERIES)
save_merged(fig, __file__)
