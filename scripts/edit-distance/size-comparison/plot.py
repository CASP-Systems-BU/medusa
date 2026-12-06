"""
The secure edit-distance size trade-off: the same query answered by the
vector-based implementation (batched vector/vector, -B 2) and by the table-based
one (table/query, -B 1). Two figures.

size-comparison.pdf is a phase diagram. Four panels -- semi-honest and malicious,
LAN and WAN -- each a (rows x columns) grid whose cells carry the runtime ratio
between the two implementations, with the break-even contour drawn on top. This
replaces a pair of one-dimensional sweeps that each had to pin the other axis to
an arbitrary constant; because the crossover moves with whatever was pinned,
those figures reported a property of the constant as much as of the systems.

Each cell of that figure also carries the verdict on the analytic cost model in
cost-model/model.py: a green outline where the model picks the implementation
that actually won the cell and a red one where it picks the slower one, which
also prints the selection error in parentheses under the cell's ratio (the
slower implementation's runtime over the faster one's). So the
figure that measures the crossover also shows where the closed form finds it,
which is the claim a reader would otherwise have to take from a single accuracy
number in the text. Every measured cell is outlined, the near-ties included; the
band within which a cell is a coin flip is not visible here, so the accuracy the
text quotes and the outlines a reader counts will differ by those cells --
predict_grid.py reports the count both ways.

size-comparison-comm.pdf is the communication underneath it: round counts and
bytes on the wire, the two resources whose trade-off produces every crossing in
the runtime figure. Neither quantity depends on the network, so the four panels
split by security model and by metric instead.
"""

import os
import json
import sys
from pathlib import Path

import numpy as np
from matplotlib.colors import LinearSegmentedColormap, LogNorm
from matplotlib.patches import Rectangle

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from plotting_format import (COLORS, DIVERGING, TABLE_SYSTEM, VECTOR_SYSTEM,
                             power_label)
from plot_common import draw_heatmap, grouped_figure, save

# ED_DATA_ROOT redirects the data a reproduction run wrote (see reproduce.sh).
DATA_DIR = Path(os.environ.get("ED_DATA_ROOT") or Path(__file__).resolve().parent.parent / "data") / "size-comparison"
COST_MODEL_DIR = Path(os.environ.get("ED_DATA_ROOT") or Path(__file__).resolve().parent.parent / "data") / "cost-model"

ROWS = [1, 10, 100, 1000, 10000]
COLS = [1, 2, 4, 8, 16, 32, 64]

# (security key in the data files, header shown over its pair of panels).
SECURITIES = [("semihonest", "Semi-honest"), ("malicious", "Malicious")]

# (category in the data files, legend label, marker, color).
SERIES = [
    ("sysed_t", TABLE_SYSTEM,  "o", COLORS["sysed_t"]),
    ("sysed_v", VECTOR_SYSTEM, "^", COLORS["sysed_v"]),
]

# Widest ratio the color ramp resolves. Beyond this the cells saturate, which is
# the right behavior: past two orders of magnitude the exact factor stops
# mattering and only the winner does. Every cell carries its number anyway.
RATIO_LIMIT = 100.0

# Width, in points, of the fill-colored stroke that seals the seams inside the
# colorbar. Half of it lands outside the bar, so it has to stay well under the
# 0.8pt outline (0.4pt of which is inside the page) drawn over the boundary.
SEAM_SEAL = 0.3

# Visible width, in points, of one side of the cost-model verdict outline. A cell
# is about 12pt wide in the printed figure and already carries a four-digit label
# at 5pt, so a shared boundary carrying two of these is most of the room there is.
#
# The outline is drawn on the cell boundary rather than inset, so the four panels
# read as continuous grids of verdicts rather than 140 boxes floating inside their
# cells; each stroke is then clipped to its own cell, so what a reader sees on any
# side of any cell is that cell's own verdict. Neighbors that agree merge into one
# line of twice this width and neighbors that disagree meet along it, half green
# and half red. Drawing the full stroke and letting the later cell win instead
# would leave a disagreeing cell showing its neighbor's color on one side, which
# is exactly the reading this figure cannot afford to be ambiguous about.
#
# Equal to the panel frame width draw_heatmap sets, and it has to stay equal:
# mark_decisions doubles the frame so that half of it survives outside the
# boundary, and the half that does not survive is exactly what this covers. Make
# this narrower and a hairline of black reappears inboard of the verdict; wider,
# and the verdict spills over the outside of the frame.
DECISION_WIDTH = 0.8

# How far past its own boundary each stroke is allowed to reach, as a fraction of
# a cell (a cell is about 12pt, so this is about a tenth of a point). Two strokes
# that abut exactly are each antialiased against the boundary and the page shows
# through faintly between them, the same seam the colorbar has; overlapping them
# by a hair closes it. Small enough that the color it puts on the wrong side of
# the boundary is a fraction of a device pixel even in print.
#
# Applied only on the sides that have a neighbor. On the boundary of a panel there
# is no seam to close and nothing to overlap but the frame, and taking a tenth of
# a point off the frame is the one thing this must not do.
DECISION_OVERLAP = 0.008

# On/off lengths, in points, of the dash the "picked the slower system" outline
# carries. Green and red are the one red/green pairing in these figures and hue
# alone does not survive deuteranopia, so the wrong verdict is dashed and the
# right one solid: the channel a reader actually needs is the one that works
# without color. A cell side is about 12pt, so this puts four dashes along it --
# enough to read as dashed at a glance, long enough not to look like a stipple.
DECISION_DASH = (1.6, 1.2)

# Points of clearance under the x tick labels, replacing the rcParams pad. That
# pad was chosen against a frame half this one's width; doubling the frame moved
# the bottom of it down onto the superscript of a 2^k label.
XTICK_PAD = 3.5


def ratio_colormap():
    """Diverging ramp for the runtime ratio, purple (table) to warm (vector).

    Anchored on a neutral gray at the break-even ratio of 1, so the midpoint
    reads as "neither" rather than as a third category.
    """
    low, mid, high = DIVERGING
    cmap = LinearSegmentedColormap.from_list(
        "table_vector", [(0.0, low), (0.5, mid), (1.0, high)])
    cmap.set_bad(COLORS["missing"])
    return cmap


def format_ratio(value):
    """Cell label. The ratio is table/vector, so >1 means the vector version won."""
    if value >= 10:
        return f"{value:.0f}"
    if value >= 1:
        return f"{value:.1f}"
    return f"{value:.2f}"


def load_grid(path):
    """{security: {network: {(rows, cols): {category: seconds}}}} from run_time.py."""
    records = json.loads(Path(path).read_text(encoding="utf-8")).get("results", [])
    out = {}
    for rec in records:
        if rec.get("time_seconds") is None:
            continue
        (out.setdefault(rec["security"], {})
            .setdefault(rec["network"], {})
            .setdefault((int(rec["rows"]), int(rec["cols"])), {})
            [rec["category"]]) = rec["time_seconds"]["mean"]
    return out


def ratio_grid(cells):
    """Masked (rows x cols) array of the table/vector ratio of one quantity.

    A cell is masked unless both implementations were measured for it, so a
    partially finished sweep leaves holes rather than inventing a winner.
    """
    grid = np.ma.masked_all((len(ROWS), len(COLS)))
    for i, rows in enumerate(ROWS):
        for j, cols in enumerate(COLS):
            point = cells.get((rows, cols), {})
            table, vector = point.get("sysed_t"), point.get("sysed_v")
            if table and vector:
                grid[i, j] = table / vector
    return grid


def load_decisions(path):
    """{security: {network: {(rows, cols): (bool, selection error)}}} from predict_grid.py.

    The value is whether the cost model picked the implementation that actually
    won the cell. Cells the model could not be scored on -- one of the two
    measurements missing -- are absent rather than False, so they go unoutlined
    instead of being reported as a failure. Cells whose two implementations were
    within the tie band do carry a verdict: predict_grid.py scores those too, and
    keeps the tie band as a separate flag for the accuracy it also reports
    without them.
    """
    payload = json.loads(Path(path).read_text(encoding="utf-8"))
    out = {}
    for rec in payload.get("results", []):
        if rec.get("correct") is None:
            continue
        (out.setdefault(rec["security"], {})
            .setdefault(rec["network"], {})
            [(int(rec["rows"]), int(rec["cols"]))]) = (bool(rec["correct"]),
                                                       rec.get("selection_error"))
    return out


def format_selection_error(value):
    """Second label of a mispredicted cell: what the wrong pick costs."""
    return f"({value:.1f})" if value < 10 else f"({value:.0f})"


def label_selection_errors(ax, decisions):
    """Print the selection error under the ratio in every mispredicted cell.

    The outline already says the model picked the slower implementation; this
    says by how much (the slower one's runtime over the faster one's). The
    cell's ratio label stays centered, like every other cell's, and the error
    sits below it in parentheses, smaller and in the same ink, which
    draw_heatmap chose for that cell's fill.
    """
    texts = {(round(t.get_position()[0]), round(t.get_position()[1])): t
             for t in ax.texts}
    for i, rows in enumerate(ROWS):
        for j, cols in enumerate(COLS):
            correct, error = decisions.get((rows, cols), (True, None))
            if correct or error is None:
                continue
            label = texts.get((j, i))
            color = label.get_color() if label else "black"
            ax.text(j, i - SELECTION_ERROR_SHIFT, format_selection_error(error),
                    ha="center", va="center", fontsize=SELECTION_ERROR_SIZE,
                    zorder=5, color=color)


# A mispredicted cell carries two labels: its ratio, centered as in every cell,
# and the selection error this fraction of a cell below the center, at this size
# (points), between the ratio and the cell's bottom edge.
SELECTION_ERROR_SHIFT = 0.3
SELECTION_ERROR_SIZE = 3.2


def mark_decisions(ax, decisions):
    """Outline each cell by whether the cost model chose the faster system.

    Drawn between the heatmap and its labels: the outline must not sit under a
    cell's ratio, which is the number the reader checks the verdict against.

    Each cell's stroke is twice as wide as it should be and then clipped to the
    cell, so the visible half lies wholly inside that cell's own boundary. That
    is what keeps a verdict readable on all four sides of every cell: two
    neighbors abut along the boundary rather than one overdrawing the other, and
    a cell on the edge of a panel abuts the frame the same way. Half-inside
    clipping does the job with one patch per cell; insetting the rectangle
    instead would need the point-to-data scale of each axes, which differs
    between the x and y axes and is not settled until the figure is laid out.
    """
    for i, rows in enumerate(ROWS):
        for j, cols in enumerate(COLS):
            verdict = decisions.get((rows, cols))
            if verdict is None:
                continue
            correct = verdict[0]
            corner = (j - 0.5, i - 0.5)
            width = 2 * DECISION_WIDTH
            outline = Rectangle(
                corner, 1, 1, fill=False, zorder=4.1,
                edgecolor=COLORS["decision_right" if correct
                                 else "decision_wrong"],
                linewidth=width,
                # Matplotlib scales a dash pattern by the linewidth, and this
                # stroke is drawn at twice its visible width, so the pattern has
                # to be divided back out to come off the page at DECISION_DASH.
                linestyle=("solid" if correct else
                           (0, tuple(d / width for d in DECISION_DASH))))
            ax.add_patch(outline)
            # After add_patch, not before: an artist that reaches add_patch with
            # no clip gets clipped to the axes, and that assignment replaces
            # this one. Setting it afterwards is the order that survives. The
            # clip rectangle is never added to the axes -- it only has to carry
            # a data transform to be usable as a clip path.
            left = DECISION_OVERLAP if j > 0 else 0.0
            right = DECISION_OVERLAP if j < len(COLS) - 1 else 0.0
            below = DECISION_OVERLAP if i > 0 else 0.0
            above = DECISION_OVERLAP if i < len(ROWS) - 1 else 0.0
            outline.set_clip_path(Rectangle(
                (corner[0] - left, corner[1] - below),
                1 + left + right, 1 + below + above,
                transform=ax.transData))

    # The frame is centered on the panel boundary, so the verdicts of the outer
    # ring of cells cover its inner half and it would print at half the weight it
    # has in every other figure here. Doubling it puts a full frame's width back
    # outside the boundary, where nothing covers it, and spends the added width on
    # the half that was being covered anyway. Frame outside, verdict inside, both
    # at their intended weight.
    for spine in ax.spines.values():
        spine.set_linewidth(2 * spine.get_linewidth())
    ax.tick_params(axis="x", pad=XTICK_PAD)


def load_comm(path, field):
    """{(rows, cols): {category: value}} for one metric of a run_comm.py file."""
    records = json.loads(Path(path).read_text(encoding="utf-8")).get("results", [])
    out = {}
    for rec in records:
        if rec.get(field) is None:
            continue
        out.setdefault((int(rec["rows"]), int(rec["cols"])), {})[rec["category"]] = rec[field]
    return out


def phase_figure():
    """size-comparison.pdf: four runtime phase diagrams."""
    path = DATA_DIR / "time-grid.json"
    if not path.exists():
        print(f"Skipping the phase diagram: {path} not found (run run_time.py)")
        return
    grids = load_grid(path)

    # The cost-model verdicts are optional: the runtime figure stands on its own
    # if the model has not been evaluated, and refitting must not be a
    # prerequisite for redrawing a measurement.
    predictions = COST_MODEL_DIR / "size-grid-predictions.json"
    if predictions.exists():
        decisions = load_decisions(predictions)
    else:
        print(f"Drawing the phase diagram without the cost-model outlines: "
              f"{predictions} not found (run cost-model/predict_grid.py)")
        decisions = {}

    cmap = ratio_colormap()
    # Log-scaled and symmetric about 1: a 10x win for one implementation has to
    # sit as far from the midpoint as a 10x win for the other.
    norm = LogNorm(vmin=1 / RATIO_LIMIT, vmax=RATIO_LIMIT)

    # Taller than the line figures: eight discrete rows of cells need the height
    # to stay close to square and leave room for a label in each.
    fig, pairs = grouped_figure([header for _, header in SECURITIES], height=2.6)
    xticks = [power_label(2, v) for v in COLS]
    yticks = [power_label(10, v) for v in ROWS]

    mesh = None
    for (ax_lan, ax_wan), (security, _) in zip(pairs, SECURITIES):
        panels = grids.get(security, {})
        verdicts = decisions.get(security, {})
        for ax, network, first in ((ax_lan, "lan", True), (ax_wan, "wan", False)):
            mesh = draw_heatmap(
                ax, ratio_grid(panels.get(network, {})), COLS, ROWS, cmap, norm,
                xlabel="Columns", ylabel=first, ylabel_text="Rows",
                xticklabels=xticks, yticklabels=yticks, title=network.upper(),
                annotate=format_ratio)
            mark_decisions(ax, verdicts.get(network, {}))
            label_selection_errors(ax, verdicts.get(network, {}))

    ratio_colorbar(fig, mesh, "Runtime ratio", "faster")
    save(fig, __file__)


def seal_colorbar(colorbar):
    """Close the hairlines that show through the bar.

    Two of them. Matplotlib rasterizes the gradient by default, so a vector
    backend embeds it as an image snapped to whole device pixels: in this bar it
    lands 0.65pt short at the bottom and 0.14pt in from the left, which is the
    white line under the ramp and the one at the left junction. Drawing it as
    vector quads instead puts it exactly on the axes.

    That leaves the seams between abutting shapes -- triangle, gradient,
    triangle, and every quad of the gradient itself -- each filled up to a
    shared edge and antialiased against it, so the page shows through faintly
    where they meet. Stroking every piece in its own fill color widens it by
    half a linewidth and closes those; the overshoot at the outer boundary is a
    third of the outline drawn over it.
    """
    colorbar.solids.set_rasterized(False)
    colorbar.solids.set_edgecolor("face")
    colorbar.solids.set_linewidth(SEAM_SEAL)
    for patch in colorbar.ax.patches:
        patch.set_edgecolor(patch.get_facecolor())
        patch.set_linewidth(SEAM_SEAL)
        # The extension tips are acute; a miter join there would spike well past
        # the outline that is supposed to cover the stroke.
        patch.set_joinstyle("round")


def ratio_colorbar(fig, mesh, quantity, comparative):
    """The shared scale for both phase diagrams, under the panels.

    Sits in the band where the line figures put their legend: the bar with a
    caption at each end, then the bar's label. Which end means what sits beside
    the bar rather than in its label, so the label stays short enough to read at
    6pt.
    """
    bar = fig.add_axes([0.36, 0.125, 0.28, 0.035])
    colorbar = fig.colorbar(mesh, cax=bar, orientation="horizontal",
                            extend="both", ticks=[0.01, 0.1, 1, 10, 100])
    colorbar.ax.set_xticklabels(["0.01", "0.1", "1", "10", "100"])
    colorbar.ax.minorticks_off()
    colorbar.ax.tick_params(labelsize=6, length=2, pad=1)
    colorbar.outline.set_linewidth(0.8)
    seal_colorbar(colorbar)
    colorbar.set_label(rf"{quantity}, {TABLE_SYSTEM} $/$ {VECTOR_SYSTEM}",
                       fontsize=6, labelpad=2)
    for x, align, caption in ((0.345, "right", rf"$\leftarrow$ {TABLE_SYSTEM} {comparative}"),
                              (0.655, "left", rf"{VECTOR_SYSTEM} {comparative} $\rightarrow$")):
        fig.text(x, 0.142, caption, ha=align, va="center", fontsize=6)


# (metric field in the data files, panel title).
COMM_METRICS = [("rounds", "Rounds"), ("bandwidth_mb", "Bandwidth")]


def comm_figure():
    """size-comparison-comm.pdf: four communication phase diagrams.

    The panels split by security model and by metric rather than by network,
    because neither quantity depends on the network.
    """
    available = [(s, h) for s, h in SECURITIES if (DATA_DIR / f"comm-{s}.json").exists()]
    if not available:
        print(f"Skipping the communication figure: no comm-*.json in {DATA_DIR} "
              f"(run run_comm.py)")
        return

    cmap = ratio_colormap()
    norm = LogNorm(vmin=1 / RATIO_LIMIT, vmax=RATIO_LIMIT)
    fig, pairs = grouped_figure([h for _, h in SECURITIES], height=2.6)
    xticks = [power_label(2, v) for v in COLS]
    yticks = [power_label(10, v) for v in ROWS]

    mesh = None
    for (ax_rounds, ax_bytes), (security, _) in zip(pairs, SECURITIES):
        path = DATA_DIR / f"comm-{security}.json"
        for ax, (field, title), first in ((ax_rounds, COMM_METRICS[0], True),
                                          (ax_bytes, COMM_METRICS[1], False)):
            cells = load_comm(path, field) if path.exists() else {}
            mesh = draw_heatmap(
                ax, ratio_grid(cells), COLS, ROWS, cmap, norm,
                xlabel="Columns", ylabel=first, ylabel_text="Rows",
                xticklabels=xticks, yticklabels=yticks, title=title,
                annotate=format_ratio)

    ratio_colorbar(fig, mesh, "Communication ratio", "cheaper")
    save(fig, __file__, name="size-comparison-comm")


phase_figure()
comm_figure()
