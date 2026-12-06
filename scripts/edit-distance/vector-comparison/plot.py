"""
Runtime vs. input size (m = n) for the secure edit-distance vector comparison.

Two panels in a row, one per security model, each carrying both links on one
grid: WAN is the solid line with filled markers and always runs above LAN, the
dashed line with open markers, since the same computation over a slower link
cannot come out faster. SecurED (SS), SecurED (GC) and Ours each get their own
color and marker; series absent from a dataset (SecurED currently only reports
GC in the malicious setting) are skipped in that panel.

All inputs live in data/vector-comparison/ and share the common comparison
schema: {securED,secure-edit-distance}-{semihonest,malicious}.json.

Each LAN/WAN pair is labelled once with the bytes that configuration puts on the
wire, from bandwidth-{semihonest,malicious}.json (estimate.py). Bandwidth does
not depend on the link, so one label serves both points, and a leader in the
series color runs from the box to each of them. Reading it alongside the runtime
is what separates the two SecurED variants, whose secret-sharing version is
round-bound rather than byte-bound. Labels are skipped for any series whose
bandwidth has not been measured.
"""

import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plotting_format import COLORS, VECTOR_SYSTEM
from plot_common import (add_merged_legend, draw_merged_panel, load_bandwidth,
                         load_runtimes, merged_figure, save_merged)

# ED_DATA_ROOT redirects the data a reproduction run wrote (see reproduce.sh).
DATA_DIR = Path(os.environ.get("ED_DATA_ROOT") or Path(__file__).resolve().parent.parent / "data") / "vector-comparison"

SIZES = [1000, 2000, 3000, 4000]

# (group header, security-model suffix of the data files)
GROUPS = [
    ("Semi-honest", "semihonest"),
    ("Malicious",   "malicious"),
]

# Where each series' bandwidth labels go. SecurED's secret-sharing runs are two
# and a half decades slower over the WAN than over the LAN, so their labels have
# the whole gap between the two curves to themselves. The other two do not: their
# four curves interleave inside a decade and a half, and a box between any pair
# of them lands on another series. Those two take a row each instead -- the
# garbled-circuit labels above the topmost WAN curve, ours below the bottom LAN
# curve -- which is also the only place in a panel this size with room for four
# boxes in a row.
MODES = {"GC": "above", "ours": "below"}

# (category in the data files, legend label, marker, color)
SERIES = [
    ("SS",   "SecurED (SS)", "o", COLORS["securED_ss"]),
    ("GC",   "SecurED (GC)", "s", COLORS["securED_gc"]),
    ("ours", VECTOR_SYSTEM,  "^", COLORS["ours"]),
]


def load_group(security):
    """Merge the competitor's and our numbers for one security model."""
    runtimes = load_runtimes(DATA_DIR / f"securED-{security}.json")
    runtimes.update(load_runtimes(DATA_DIR / f"secure-edit-distance-{security}.json"))
    return runtimes


fig, axes = merged_figure([header for header, _ in GROUPS], height=2.6)

for ax, (_, security) in zip(axes, GROUPS):
    runtimes = load_group(security)
    bandwidth = load_bandwidth(DATA_DIR / f"bandwidth-{security}.json", "m")
    draw_merged_panel(ax, runtimes, SERIES, SIZES, "Size",
                      ylabel=ax is axes[0], bandwidth=bandwidth, modes=MODES)

add_merged_legend(fig, axes, SERIES)
save_merged(fig, __file__)
