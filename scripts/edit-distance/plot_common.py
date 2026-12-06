"""
Shared building blocks for the edit-distance application plots.

Every one of these figures is the same thing: LAN and WAN runtime vs. a swept
parameter, on a log y-axis, with one color+marker per series and a single legend
under the whole figure.

Two layouts share that machinery. The double-column one gives each link its own
panel and groups the panels in pairs, each pair under a bold header;
grouped_figure and draw_panel build it. The single-column one puts both links on
one grid per group, told apart by line style, and gives each LAN/WAN pair a
single bandwidth label between its two points; merged_figure and
draw_merged_panel build that, and the section at the foot of this file says why.
"""

import os
import json
import math
from math import cos, radians, sin
from collections import defaultdict
from pathlib import Path

import matplotlib
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import (AutoMinorLocator, FuncFormatter, LogLocator,
                               NullFormatter)

from bandwidth_common import format_mb
from matplotlib.lines import Line2D
from matplotlib.transforms import Bbox
from matplotlib.text import Text

from plotting_format import (GRID_STYLE, PLOT_PARAMS, DOUBLE_COL_WIDTH,
                             FIG_HEIGHT, SINGLE_COL_WIDTH, SURFACE,
                             replace_minus)

# A level-set line drawn over a heatmap runs across cells that carry their own
# value labels. Partly transparent, it stays the most contrasty thing in the
# panel while the digits underneath remain readable.
CONTOUR_ALPHA = 0.65

# Horizontal extent of the panels inside a group, in subfigure coordinates.
# Together with the vertical margins this leaves each panel roughly square.
PANEL_LEFT, PANEL_RIGHT = 0.14, 0.99
PANEL_BOTTOM = 0.30
# Top of the panels, with and without a group header above them.
PANEL_TOP, PANEL_TOP_HEADERED = 0.88, 0.80
HEADER_Y = 0.94


def load_runtimes(path, x_key="m"):
    """{category: {network: {x: mean_seconds}}} from a common-schema file.

    ``x_key`` names the swept field of a result record ("m", "cols", "rows").
    Records without a timing (a configuration that was not run) are skipped.
    """
    records = json.loads(Path(path).read_text(encoding="utf-8")).get("results", [])
    out = {}
    for rec in records:
        if rec.get("time_seconds") is None:
            continue
        out.setdefault(rec["category"], {}).setdefault(rec["network"], {})[
            int(rec[x_key])] = rec["time_seconds"]["mean"]
    return out


# Bandwidth labels, in two sizes. Sparse panels -- one label per bar, or the
# three points of the schema-matching figure -- carry the larger one, which is
# what those figures were designed around and reads comfortably.
BANDWIDTH_FONTSIZE = 5.5
BANDWIDTH_BBOX = dict(boxstyle="round,pad=0.2", facecolor="white",
                      edgecolor="0.6", linewidth=0.3, alpha=0.9)

# Dense line panels carry a label per point per series -- a dozen in a panel an
# inch wide -- where the larger size reads as a wall of boxes rather than as
# annotations on a runtime plot.
BANDWIDTH_FONTSIZE_DENSE = 4.0
BANDWIDTH_BBOX_DENSE = dict(boxstyle="round,pad=0.12", facecolor="white",
                            edgecolor="0.6", linewidth=0.25, alpha=0.9)

# Gap left between two labels once they have been pushed apart, in points.
LABEL_GAP_PT = 0.8
# Clearance kept between a label and the marker it sits above.
MARKER_CLEARANCE_PT = 3.5


def load_bandwidth(path, x_key="m"):
    """{category: {x: megabytes}} from a bandwidth-*.json file.

    Returns {} for a missing file, so a figure whose bandwidth has not been
    measured yet simply draws without labels rather than failing.
    """
    path = Path(path)
    if not path.exists():
        return {}
    records = json.loads(path.read_text(encoding="utf-8")).get("results", [])
    out = {}
    for rec in records:
        if rec.get("bandwidth_mb") is None or x_key not in rec:
            continue
        out.setdefault(rec["category"], {})[int(rec[x_key])] = rec["bandwidth_mb"]
    return out


def annotate_bandwidth(ax, xs, ys, labels, offsets, n_positions=None):
    """Label each point of one series with its bytes on the wire.

    ``offsets`` is a (dx, dy) in points applied to every label of the series;
    callers stagger it per series so that series whose runtimes nearly coincide
    do not stack their labels on top of each other.

    Labels stay centred over their point and are only ever moved vertically, so
    which point a label belongs to is never in doubt. At this type size a label
    is narrow enough to sit inside the axis margin even on the first and last
    point, which is why no horizontal anchoring is needed.

    The *sign* of the offset is what survives: it says which side of the line
    this series' labels belong on, and save() packs them on that side. The
    magnitude is only a starting point.
    """
    dx, dy = offsets
    side = -1 if dy < 0 else 1
    for x, y, label in zip(xs, ys, labels):
        if label is None:
            continue
        annotation = ax.annotate(
            label, (x, y), textcoords="offset points", xytext=(dx, dy),
            ha="center", va="center", fontsize=BANDWIDTH_FONTSIZE_DENSE,
            zorder=6, bbox=BANDWIDTH_BBOX_DENSE)
        # Registered on the axes so save() can pack the whole panel's labels once
        # everything has been drawn.
        ax._bandwidth_labels = getattr(ax, "_bandwidth_labels", []) + [annotation]
        ax._bandwidth_points = getattr(ax, "_bandwidth_points", []) + [(x, y)]
        ax._bandwidth_sides = getattr(ax, "_bandwidth_sides", []) + [side]


def series_present(runtimes, series, network, xvalues):
    """The series with data in this panel; the rest are left out entirely (e.g.
    SecurED reports no secret-sharing numbers in the malicious setting)."""
    return [s for s in series
            if any(x in runtimes.get(s[0], {}).get(network, {}) for x in xvalues)]


def draw_panel(ax, runtimes, network, series, xvalues, xlabel,
               xticklabels=None, ylabel=False, ylabel_text="Runtime (s)", log_y=True,
               title=None, bandwidth=None, bandwidth_offsets=None,
               stack_labels=False):
    """Draw one LAN or WAN panel. x values no series has data for are dropped
    from the axis, so a sweep that is not finished yet simply ends early.

    ``network`` is only a key into ``runtimes``; a panel whose series are split
    by something other than the network (the communication figure splits them by
    swept axis) passes that key instead and its own ``title``.

    ``bandwidth`` is {category: {x: megabytes}} from load_bandwidth; when given,
    each point is labelled with the bytes that configuration put on the wire.
    ``bandwidth_offsets`` maps a category to its (dx, dy) label offset in points,
    letting a caller pull apart series whose runtimes nearly coincide."""
    drawn = series_present(runtimes, series, network, xvalues)
    keep = [i for i, v in enumerate(xvalues)
            if any(v in runtimes[s[0]][network] for s in drawn)]
    if xticklabels:
        xticklabels = [xticklabels[i] for i in keep]
    xvalues = [xvalues[i] for i in keep]

    x = np.arange(len(xvalues), dtype=float)
    for category, label, marker, color in drawn:
        points = runtimes[category][network]
        xs = [xi for xi, v in zip(x, xvalues) if v in points]
        ys = [points[v] for v in xvalues if v in points]
        ax.plot(xs, ys, marker=marker, color=color, markersize=5,
                linewidth=1.0, zorder=3, label=label)

        if bandwidth:
            per_x = bandwidth.get(category, {})
            labels = [format_mb(per_x[v]) if v in per_x else None
                      for v in xvalues if v in points]
            offsets = (bandwidth_offsets or {}).get(category, (0, 9))
            annotate_bandwidth(ax, xs, ys, labels, offsets, len(xvalues))
            ax._bandwidth_stack = stack_labels

    if log_y:
        ax.set_yscale("log")
        # Pin the log locators so all panels look identical regardless of how many
        # decades they span. Without this, matplotlib decimates decade labels and
        # drops minor ticks on the wider-range (WAN) panels. The large numticks
        # forces a major tick (and label) on every decade plus minor ticks at 2-9.
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
        ax.yaxis.set_minor_locator(
            LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=15))
        ax.yaxis.set_major_formatter(FuncFormatter(replace_minus))
        ax.yaxis.set_minor_formatter(NullFormatter())
        if bandwidth and not stack_labels:
            # Labels sit just off their points, so the axis needs a little room
            # or they run into the spines and the tick labels.
            low, high = ax.get_ylim()
            ax.set_ylim(low / 3.0, high * 3.0)
        # Under stack_labels the headroom is not guessed at all: save() packs the
        # columns and then grows the axis by exactly what they overflowed, which
        # is the only way to be tight and still fit a dozen labels.
    else:
        # Absolute axis: the distance from zero is the quantity being read.
        ax.set_ylim(bottom=0)
        ax.yaxis.set_minor_locator(AutoMinorLocator(2))

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")

    ax.tick_params(axis="x", which="both", bottom=False, top=False)
    ax.tick_params(axis="y", which="major", direction="in", length=4, right=False)
    ax.tick_params(axis="y", which="minor", direction="in", length=2, right=False)

    ax.set_axisbelow(True)
    ax.grid(True, which="major", **GRID_STYLE)

    # Wider margins when labels are drawn: a label is centred on its point, so
    # the outermost ones need half a box of room beyond it or they overhang the
    # spines.
    margin = 0.62 if bandwidth else 0.4
    ax.set_xlim(-margin, len(xvalues) - 1 + margin)
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels or [str(v) for v in xvalues])
    ax.set_xlabel(xlabel)
    ax.set_title(network.upper() if title is None else title)
    if ylabel:
        ax.set_ylabel(ylabel_text)


def grouped_figure(headers, panels=2, top=None, header_y=None, height=None):
    """A row of panel groups, one group per entry of ``headers``.

    Each group holds ``panels`` axes -- LAN and WAN separately by default, or a
    single panel when both are drawn together. A header may be None for a group
    that needs no label. Returns the figure and one tuple of axes per group.

    ``top`` and ``header_y`` override the vertical layout. The defaults leave
    room for a per-axes title under the header; a figure whose panels set no
    title should raise ``top`` and lower ``header_y`` to close the gap.
    ``height`` overrides the figure height, which a panel of many discrete cells
    needs so its rows stay far enough apart to label."""
    plt.rcParams.update(PLOT_PARAMS)
    # Width scales with the number of groups, so a figure keeps its proportions
    # whether or not every security model has been measured yet.
    fig = plt.figure(figsize=(DOUBLE_COL_WIDTH / 2 * len(headers),
                              height or FIG_HEIGHT))
    subfigs = np.atleast_1d(fig.subfigures(1, len(headers), wspace=0.06))

    pairs = []
    for subfig, header in zip(subfigs, headers):
        axes = np.atleast_1d(subfig.subplots(1, panels))
        subfig.subplots_adjust(
            left=PANEL_LEFT, right=PANEL_RIGHT, bottom=PANEL_BOTTOM,
            top=top or (PANEL_TOP_HEADERED if header else PANEL_TOP), wspace=0.4)
        if header:
            # Centered over the two panels themselves, not over the subfigure
            # (whose left margin carries the y-label). LaTeX rendering ignores
            # fontweight, so the bold has to be markup.
            if matplotlib.rcParams["text.usetex"]:
                header = r"\textbf{" + header + "}"
            subfig.text((PANEL_LEFT + PANEL_RIGHT) / 2, header_y or HEADER_Y, header,
                        ha="center", va="top", fontweight="bold", fontsize=9)
        pairs.append(tuple(axes))
    return fig, pairs


def legend_below(fig, handles, labels, ncol=None, y=0.04, fontsize=6,
                 frame=True):
    """Legend entries under the whole figure, one row unless ``ncol`` says
    otherwise -- a single-column figure is rarely wide enough for one row."""
    fig.legend(handles, labels, loc="lower center", bbox_to_anchor=(0.5, y),
               ncol=ncol or len(labels), fontsize=fontsize, frameon=frame)


def add_legend(fig, pairs, series):
    """One legend under the whole figure, in SERIES order, with an entry per
    label that some panel actually drew."""
    handles = {}
    for pair in pairs:
        for ax in pair:
            for handle, label in zip(*ax.get_legend_handles_labels()):
                handles.setdefault(label, handle)

    labels = [label for _, label, _, _ in series if label in handles]
    legend_below(fig, [handles[label] for label in labels], labels)


def draw_heatmap(ax, grid, xvalues, yvalues, cmap, norm, xlabel, ylabel=False,
                 xticklabels=None, yticklabels=None, title=None,
                 annotate=None, annotate_size=5, contour_at=None,
                 contour_log=False, ylabel_text=""):
    """One phase-diagram panel: a cell per (y, x), colored by ``grid[y][x]``.

    ``grid`` is a masked array indexed [row of yvalues][column of xvalues];
    masked cells are configurations that were not measured and are left in the
    colormap's "bad" color rather than being interpolated over. ``annotate`` is
    a value -> string formatter applied to every unmasked cell, so the reading
    never depends on color alone.

    ``contour_at`` draws a level set at that value, interpolated across cell
    centers -- for a ratio grid, the break-even line between the two systems.
    Set ``contour_log`` when the quantity is multiplicative: a ratio halfway
    between 0.5 and 2 is 1, not 1.25, so interpolating a ratio grid linearly
    puts the break-even line in the wrong place between cells.

    Returns the QuadMesh, so the caller can hang one shared colorbar off it.
    """
    x = np.arange(len(xvalues), dtype=float)
    y = np.arange(len(yvalues), dtype=float)
    mesh = ax.pcolormesh(x, y, grid, cmap=cmap, norm=norm, shading="nearest",
                         edgecolors=SURFACE, linewidth=0.5, zorder=2)

    # Strike out unmeasured cells. Their fill is close in lightness to the
    # midpoint of a diverging ramp, and "not measured" must not be mistakable
    # for "the two systems tied here".
    for i, j in zip(*np.where(np.ma.getmaskarray(grid))):
        ax.plot([j - 0.5, j + 0.5], [i - 0.5, i + 0.5], color="#B8B5B0",
                linewidth=0.5, zorder=3)

    if contour_at is not None and grid.count() > 1:
        # contour() only draws where the level is bracketed by data, so a
        # partially measured grid simply gets a shorter line rather than an
        # extrapolation it cannot support.
        field, level = grid, contour_at
        if contour_log:
            with np.errstate(divide="ignore", invalid="ignore"):
                field, level = np.ma.log10(grid), np.log10(contour_at)
        with np.errstate(invalid="ignore"):
            ax.contour(x, y, field, levels=[level], colors="black",
                       linewidths=1.4, alpha=CONTOUR_ALPHA, zorder=4)

    if annotate is not None:
        for i in range(len(yvalues)):
            for j in range(len(xvalues)):
                value = grid[i, j]
                if value is np.ma.masked:
                    continue
                rgba = cmap(norm(value))
                # Relative luminance of the cell decides the ink, so the label
                # stays legible at both ends of the diverging ramp.
                luminance = 0.2126 * rgba[0] + 0.7152 * rgba[1] + 0.0722 * rgba[2]
                ax.text(j, i, annotate(value), ha="center", va="center",
                        fontsize=annotate_size, zorder=5,
                        color="white" if luminance < 0.5 else "black")

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")

    ax.tick_params(axis="both", which="both", length=0)
    ax.set_xticks(x)
    ax.set_xticklabels(xticklabels or [str(v) for v in xvalues])
    ax.set_yticks(y)
    ax.set_yticklabels(yticklabels or [str(v) for v in yvalues])
    ax.set_xlabel(xlabel)
    if title:
        ax.set_title(title)
    if ylabel:
        ax.set_ylabel(ylabel_text)
    return mesh


def _nudge(annotation, dy_points):
    """Shift one label vertically by a number of points."""
    x, y = annotation.xyann
    annotation.xyann = (x, y + dy_points)




def _separate_pairwise(fig, panels, passes=80):
    """Push overlapping labels apart along y, half the overlap each.

    The original placement, and the default. Each label keeps the side of its
    point its series asked for, and only moves when it actually collides with
    another label, so a panel whose series are well separated is left alone.
    Fine where a panel carries a handful of labels; see _stack_labels for what
    to do when a panel carries a dozen.
    """
    scale = 72.0 / fig.dpi  # display pixels -> points
    remaining = 0
    for _ in range(passes):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        remaining = 0
        for _ax, labels in panels:
            boxes = [a.get_window_extent(renderer) for a in labels]
            for i in range(len(labels)):
                for j in range(i + 1, len(labels)):
                    bi, bj = boxes[i], boxes[j]
                    if not bi.overlaps(bj):
                        continue
                    overlap = (min(bi.y1, bj.y1) - max(bi.y0, bj.y0)) * scale
                    shift = overlap / 2.0 + LABEL_GAP_PT
                    # The higher of the two goes up, the lower goes down, so a
                    # label keeps the side of its point it started on.
                    if (bi.y0 + bi.y1) >= (bj.y0 + bj.y1):
                        _nudge(labels[i], shift)
                        _nudge(labels[j], -shift)
                    else:
                        _nudge(labels[i], -shift)
                        _nudge(labels[j], shift)
                    remaining += 1
        if remaining == 0:
            break
    return remaining


def _stack_labels(fig, panels):
    """Place each label next to its own point, clear of everything. Returns spill.

    For panels too crowded for _separate_pairwise: a dozen labels in an inch,
    with series that nearly coincide at one end of the axis.

    Each label starts beside the point it describes and moves only as far as it
    has to -- past any marker in its column it would cover, and past the label
    already placed on that side. That is the difference from packing the whole
    column as a block from the outermost point, which reads wrong: the middle
    series' label ends up below the bottom series' point, and nothing tells the
    reader which label goes with which line. A label that can sit on its own
    point stays on it.

    A series whose offset was negative is placed below its point, so each series
    keeps its own side of the line.
    """
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    scale = 72.0 / fig.dpi  # display pixels -> points
    clearance = MARKER_CLEARANCE_PT / scale
    gap = LABEL_GAP_PT / scale
    spill = {}

    for ax, labels in panels:
        points = getattr(ax, "_bandwidth_points", [])
        if not points:
            continue
        display = ax.transData.transform(points)
        sides = getattr(ax, "_bandwidth_sides", [1] * len(labels))
        heights = [a.get_window_extent(renderer).height for a in labels]

        columns = defaultdict(list)
        for i, (px, _py) in enumerate(display):
            columns[round(px, 3)].append(i)

        high, low = ax.bbox.y0, ax.bbox.y1
        for indices in columns.values():
            markers = [display[i][1] for i in indices]
            for side in (1, -1):
                members = [i for i in indices if sides[i] == side]
                if not members:
                    continue
                # Outward from the line, so each label only ever has to clear the
                # one placed before it.
                members.sort(key=lambda i: display[i][1], reverse=(side < 0))
                frontier = None
                for i in members:
                    py = display[i][1]
                    half = heights[i] / 2.0
                    # Beside its own point...
                    centre = py + side * (clearance + half)
                    # ...past the previous label on this side...
                    if frontier is not None:
                        centre = (max(centre, frontier + side * half) if side > 0
                                  else min(centre, frontier - half))
                    # ...and past any marker it would still cover.
                    for _ in range(len(markers)):
                        blocking = [m for m in markers
                                    if abs(centre - m) < half + clearance]
                        if not blocking:
                            break
                        m = max(blocking) if side > 0 else min(blocking)
                        centre = m + side * (clearance + half)
                    labels[i].xyann = (0, (centre - py) * scale)
                    frontier = centre + side * (half + gap)
                    high = max(high, centre + half)
                    low = min(low, centre - half)
        spill[ax] = (high - ax.bbox.y1, ax.bbox.y0 - low)
    return spill


def place_bandwidth_labels(fig, passes=4):
    """Lay out every panel's bandwidth labels, by whichever rule it asked for.

    Panels default to _separate_pairwise, which leaves a well-spaced figure
    essentially as drawn. A panel that opted into stacking gets _stack_labels
    instead, and then has its y-limits grown by exactly what the stacks
    overflowed: guessing the headroom before the strings are laid out is either
    too tight and clips them or too generous and leaves the data squashed into a
    band in the middle of the panel.
    """
    panels = [(ax, labels) for ax in fig.get_axes()
              if (labels := getattr(ax, "_bandwidth_labels", None))]
    if not panels:
        return 0

    stacked = [(ax, labels) for ax, labels in panels
               if getattr(ax, "_bandwidth_stack", False)]
    loose = [(ax, labels) for ax, labels in panels
             if not getattr(ax, "_bandwidth_stack", False)]

    unresolved = _separate_pairwise(fig, loose) if loose else 0

    if stacked:
        spill = {}
        for _ in range(passes):
            spill = _stack_labels(fig, stacked)
            grew = False
            for ax, (over_top, over_bottom) in spill.items():
                low, high = ax.get_ylim()
                frame = ax.bbox
                log = ax.get_yscale() == "log"
                if log:
                    decades = math.log10(high / low)
                    per_px = decades / (frame.y1 - frame.y0) if decades else 0.0
                else:
                    per_px = (high - low) / (frame.y1 - frame.y0)
                if over_top > 0.5:
                    high = high * 10.0 ** (over_top * per_px) if log else high + over_top * per_px
                    grew = True
                if over_bottom > 0.5:
                    low = low / 10.0 ** (over_bottom * per_px) if log else low - over_bottom * per_px
                    grew = True
                ax.set_ylim(low, high)
            if not grew:
                break
        unresolved += sum(1 for over_top, over_bottom in spill.values()
                          if over_top > 0.5 or over_bottom > 0.5)

    return unresolved


# Canonical page sizes, in points, one per figure width class. Every figure of a
# class is written at exactly its size, so two of them set side by side in the
# paper share a baseline and scale identically under \includegraphics: a page
# cropped to its own content is a different size in every figure, and the
# difference shows up as figures that do not line up.
#
# Each is a little larger than the widest content its class currently produces
# (230 x 189 single, 492 x 169 double). Raise one if a figure outgrows it --
# _canonical_bbox says so rather than clipping.
PAGE_SIZE_PT = {"single": (232, 192), "double": (494, 172)}

# Where that page sits, as the offset in points of its lower-left corner from
# the figure's own lower-left corner.
#
# Fixed per class, rather than centred on each figure's ink. Centring puts the
# page wherever the ink happens to end, and the ink ends in a different place in
# every figure: one carrying a single legend row instead of a stacked pair has
# nothing hanging as far below its panels, and one whose y-axis labels are
# narrower has nothing reaching as far to their left. Both differences move the
# panels on the page -- the second by about two points, the first by five -- so
# two figures set one above the other in the same column have grids that are
# visibly not on the same lines. A fixed offset puts every figure of a class
# that shares merged_figure's size and margins on exactly the same part of the
# page, whatever it hangs around its panels.
#
# Each offset centres the class's *widest* content, so the figure with the least
# room to spare is the one with an even margin and none is clipped; a figure with
# less ink than that spends the difference as margin on the side it does not
# reach. Both are the same size and margins for the whole class, so the panels
# land in the same place regardless.
PAGE_ORIGIN_PT = {"single": (5.5, -9.0), "double": (8.8, 5.5)}

# Above this width in inches a figure is a double-column one.
WIDTH_CLASS_SPLIT_IN = 5.0


def _canonical_bbox(fig, out_path):
    """The save bbox that puts this figure on its class's canonical page.

    Anchored to the figure's own box rather than to its ink, so every figure of
    the class lands its panels on the same part of the page. Returns None if the
    content does not fit within that page, in which case the caller falls back to
    a tight save and the figure keeps its own size -- a clipped axis is worse
    than a figure that fails to line up.
    """
    klass = "double" if fig.get_size_inches()[0] > WIDTH_CLASS_SPLIT_IN else "single"
    width, height = (pt / 72.0 for pt in PAGE_SIZE_PT[klass])
    origin_x, origin_y = (pt / 72.0 for pt in PAGE_ORIGIN_PT[klass])
    page = Bbox.from_extents(origin_x, origin_y,
                             origin_x + width, origin_y + height)

    tight = fig.get_tightbbox(fig.canvas.get_renderer())
    overflow = {"left": page.x0 - tight.x0, "right": tight.x1 - page.x1,
                "bottom": page.y0 - tight.y0, "top": tight.y1 - page.y1}
    over = {side: amount * 72 for side, amount in overflow.items()
            if amount > 1e-6}
    if over:
        print(f"  ! {Path(out_path).name} content runs past the {klass} page of "
              f"{PAGE_SIZE_PT[klass][0]} x {PAGE_SIZE_PT[klass][1]} pts by "
              + ", ".join(f"{amount:.1f} pts on the {side}"
                          for side, amount in sorted(over.items()))
              + "; saving at its own size. Widen PAGE_SIZE_PT, or move "
                "PAGE_ORIGIN_PT, to bring it back into line.")
        return None
    return page


def _save_canonical(fig, out_path):
    """Write the figure at its class's page size, or tight if it will not fit."""
    fig.canvas.draw()
    bbox = _canonical_bbox(fig, out_path)
    fig.savefig(out_path, bbox_inches=bbox if bbox is not None else "tight")
    print(f"Saved to {out_path}")


def save(fig, script_file, name=None):
    """Write the figure next to the script that built it.

    Defaults to the directory name, which is what plot_master.py looks for; a
    directory that produces more than one figure passes ``name`` for the rest.
    """
    unresolved = place_bandwidth_labels(fig)
    if unresolved:
        print(f"  ! {unresolved} bandwidth label(s) could not be placed cleanly; "
              f"the panel may be too crowded to label every point")

    # ED_FIGURE_DIR collects a reproduction run's figures in one place (see reproduce.sh)
    # instead of overwriting the committed PDFs next to each plot.py.
    directory = Path(os.environ.get("ED_FIGURE_DIR") or Path(script_file).resolve().parent)
    directory.mkdir(parents=True, exist_ok=True)
    out_path = directory / f"{name or Path(script_file).resolve().parent.name}.pdf"
    _save_canonical(fig, out_path)


# ---------------------------------------------------------------------------
# Single-column figures: LAN and WAN in one panel
# ---------------------------------------------------------------------------
#
# The layout above spends a full page width on four panels that share everything
# except their link. Drawing both links on one grid gets the same figure into one
# column: a series' LAN and WAN curves take the same color and marker and are
# told apart by line style, and WAN always runs above LAN, because the same
# computation over a slower link cannot come out faster. Which style is which
# link is a second row of the legend rather than anything inside the panel,
# where the space is worth more to the data.
#
# Halving the panels also halves the bandwidth labels, which is what keeps the
# denser panel readable. Bytes on the wire do not depend on the link, so the two
# panels used to carry identical label sets; here one label serves both points of
# a pair.
#
# Where that one label goes is per series, because packing every panel the same
# way is what makes these figures look cluttered. A series with room between its
# two curves takes the space between them ("pair"); a series whose curves run
# close together, or which shares that space with another series, sends its whole
# set to one side instead -- "above", a row over the series' WAN curve, or
# "below", a row under its LAN curve -- and a panel with empty space beside the
# data sends them there ("right"). A side is chosen per series rather than per
# label, so a reader learns one rule per color instead of hunting for each box.

# One panel per group. Tighter than the grouped layout: one y-axis per group
# rather than two, and the group header is the panel's own title.
MERGED_LEFT, MERGED_RIGHT = 0.145, 0.985
MERGED_TOP = 0.905
MERGED_BOTTOM = 0.24
MERGED_WSPACE = 0.30
MERGED_HEIGHT = 2.6

# Line style per link. The heavier of the two -- solid, filled marker -- goes to
# WAN, which is the upper curve of every pair.
NETWORK_STYLE = {
    "wan": dict(linestyle="-", filled=True),
    "lan": dict(linestyle=(0, (3.2, 1.6)), filled=False),
}

# Dense line panels carry a label per series per x -- a dozen in a panel an inch
# wide -- where anything larger reads as a wall of boxes rather than as
# annotations on a runtime plot. Panels with a handful of labels pass the larger
# size, which is what those figures were designed around.
PAIR_FONTSIZE = 4.6
PAIR_FONTSIZE_SPARSE = 5.5
PAIR_BBOX = dict(boxstyle="round,pad=0.14", facecolor="white", edgecolor="0.6",
                 linewidth=0.25, alpha=0.95)

# Ring search for a "pair" label's spot, measured from the midpoint of its pair.
# Radius 0 -- dead centre between the two points -- is tried first and is where
# most of them land; the rest step outward, finely at first.
PAIR_RADII = (0, 5, 7, 9, 12, 15, 19, 24, 30, 37, 45)
# Sideways before up or down: the vertical line through a pair's midpoint is
# occupied by that pair's own two points and by its two leaders.
PAIR_ANGLES = (0, 180, 25, 155, 335, 205, 55, 125, 305, 235, 90, 270)

# Ring search for a "right" label, which starts clear of its own marker and walks
# out into the empty half of the panel, tilting only if the straight line out is
# blocked.
RIGHT_RADII = (11, 14, 17, 21, 25, 30, 36, 43, 51, 60, 70)
RIGHT_ANGLES = (0, 14, -14, 28, -28, 42, -42, 58, -58, 75, -75)
# Vertical clearance between two "right" labels. Larger than the gap elsewhere,
# and larger than the horizontal one: the boxes down the side of a panel are read
# as a column, so two of them at nearly the same height read as one block however
# far apart they are sideways. Made to clear each other along the row instead.
RIGHT_GAP_PT = 7.0

# Clear space kept around each box and around each marker, in points.
PAIR_GAP_PT = 1.8
PAIR_MARKER_CLEARANCE_PT = 3.0
PAIR_PANEL_MARGIN_PT = 1.0

# Gap left between a stacked box and the point it belongs to, in points, when
# that box carries a leader. A row placed flush against its anchor leaves the
# leader entirely under the marker and the box edge, so the line that says which
# point the box belongs to is the one thing the figure does not show. This is the
# length of leader that stays visible: the marker's own radius and the leader's
# shrink account for the first two or three points of it, so the gap has to be
# bigger than either to leave a stroke on the page. Applied only where a leader
# is drawn -- a panel whose boxes sit in their own point's column and say so by
# position alone is tighter without it.
PAIR_LEADER_CLEARANCE_PT = 6.0

# How far short of its point a leader stops, in points. Enough to clear the
# marker's own edge, so the line reads as pointing at the marker rather than into
# it.
LEADER_SHRINK_PT = 2.5

# Frame shared by every legend under these figures. Square corners and an opaque
# face, so two rows stacked into one block read as a single box.
LEGEND_STYLE = dict(fancybox=False, edgecolor="0.8", framealpha=1.0,
                    facecolor="white", borderaxespad=0.0)

# Bottom edge of the legend block, in figure coordinates. A figure needing only
# one row anchors that row here as well rather than where a two-row block would
# start, so the gap between the panels and the first line of the legend is the
# same in every figure of the section and only the block below it is shorter.
LEGEND_Y = 0.015

def merged_figure(headers, height=None, bottom=MERGED_BOTTOM, top=None,
                  width=None):
    """A row of single panels, one per entry of ``headers``, one column wide.

    Each panel carries both links, so the group header is its title and there is
    no second line of LAN/WAN titles to leave room for."""
    plt.rcParams.update(PLOT_PARAMS)
    fig, axes = plt.subplots(1, len(headers),
                             figsize=(width or SINGLE_COL_WIDTH,
                                      height or MERGED_HEIGHT))
    axes = np.atleast_1d(axes)
    fig.subplots_adjust(left=MERGED_LEFT, right=MERGED_RIGHT, bottom=bottom,
                        top=top or MERGED_TOP, wspace=MERGED_WSPACE)
    for ax, header in zip(axes, headers):
        if not header:
            continue
        # LaTeX rendering ignores fontweight, so the bold has to be markup.
        if matplotlib.rcParams["text.usetex"]:
            header = r"\textbf{" + header + "}"
        ax.set_title(header, fontsize=8.5)
    return fig, axes


def network_handles(color="0.25", lines=True):
    """Legend key for the styles: which half of a pair is which link.

    Drawn in neutral gray, so the two entries read as a key to the styles rather
    than as two more series. ``lines`` is False for a panel of loose points,
    where the filled and hollow markers are the whole distinction."""
    def handle(net, face, label):
        return Line2D([], [], color=color, linewidth=1.0 if lines else 0,
                      marker="o", markersize=3.4, markerfacecolor=face,
                      markeredgecolor=color, label=label,
                      linestyle=NETWORK_STYLE[net]["linestyle"] if lines else "none")
    # LAN first: it is the left-hand entry of the pair the way it is the lower
    # curve of one, and the eye reads the key in the order it reads the panel.
    return [handle("lan", "white", "LAN"), handle("wan", color, "WAN")]


def annotate_pair(ax, lower, upper, text, color, fontsize=PAIR_FONTSIZE,
                  mode="pair", leaders=True, nudge=(0.0, 0.0)):
    """Label one series' LAN/WAN pair once, with a single box for both points.

    ``mode`` is where that box wants to go: "pair" between the two points,
    "above" in a row over the WAN point, "below" in a row under the LAN point,
    or "right" out into empty space beside them.

    ``nudge`` is a (dx, dy) in points added to wherever placement puts the box.
    The search sees markers and other boxes; it does not see the leaders, which
    are drawn after every box has a home, so a box can land on a *neighbour's*
    leader with nothing in the layout to say so. That is a single panel's problem
    when it happens, and a hand offset on the one box is the honest fix.

    ``leaders`` draws a hairline from the box to the point it belongs to, so the
    box stays tied to the pair however far placement has to push it. A box
    between the two points gets one to each; a box stacked above or below the
    pair gets one only to the point on its own side, because the far one would
    have to be drawn straight through the near marker and across every curve in
    between to say something the near leader has already said. A panel whose
    labels all sit in their own point's column needs neither, and passes False.

    Placement is deferred to ``place_pair_labels``, which needs every panel drawn
    before a box has a measurable size."""
    leader = dict(arrowstyle="-", linewidth=0.45, color=color, alpha=0.85,
                  shrinkA=0.0, shrinkB=LEADER_SHRINK_PT)
    to_low = dict(leader) if leaders and mode != "above" else None
    to_high = dict(leader) if leaders and mode != "below" else None
    # Text-less twin whose only job is the leader down to the lower point. Drawn
    # under the box, so it emerges from the box's edge and not from its centre.
    low = ax.annotate("", lower, textcoords="offset points", xytext=(0, 0),
                      ha="center", va="center", zorder=4, arrowprops=to_low)
    label = ax.annotate(text, upper, textcoords="offset points", xytext=(0, 0),
                        ha="center", va="center", fontsize=fontsize, zorder=7,
                        arrowprops=to_high, bbox=PAIR_BBOX)
    ax._pair_labels = getattr(ax, "_pair_labels", []) + [
        (label, low, lower, upper, mode, leaders, nudge)]


def register_points(ax, points):
    """Markers the label search must not cover."""
    ax._pair_points = getattr(ax, "_pair_points", []) + list(points)


def _label_extent(annotation, renderer):
    """The box a label occupies, without the leader hanging off it.

    Annotation.get_window_extent unions the text with its arrow, so a label with
    a long leader measures as tall as that leader. Fed back into placement, that
    pushes the label further from its point, which lengthens the leader, which
    measures taller again -- the layout never settles. The white box the reader
    actually sees is the patch, so measure that."""
    patch = annotation.get_bbox_patch()
    if patch is not None:
        return patch.get_window_extent(renderer)
    return Text.get_window_extent(annotation, renderer)


def _rect_overlap(a, b):
    """Area shared by two (x0, y0, x1, y1) rectangles."""
    dx = min(a[2], b[2]) - max(a[0], b[0])
    dy = min(a[3], b[3]) - max(a[1], b[1])
    return max(0.0, dx) * max(0.0, dy)


def _rect_outside(box, frame):
    """Area of ``box`` falling outside ``frame``."""
    area = (box[2] - box[0]) * (box[3] - box[1])
    return area - _rect_overlap(box, frame)


def _marker_rects(ax, px):
    """Keep-out squares around every plotted point."""
    points = getattr(ax, "_pair_points", None)
    if not points:
        return []
    clearance = PAIR_MARKER_CLEARANCE_PT * px
    return [(mx - clearance, my - clearance, mx + clearance, my + clearance)
            for mx, my in ax.transData.transform(points)]


def _stack_outward(box, side, obstacles):
    """Slide ``box`` along ``side`` until it clears every obstacle.

    Each step jumps straight past the furthest edge still in the way rather than
    creeping, so a label that has to clear a marker and two boxes settles in
    three steps. Only ever moves outward, so a label never crosses back over the
    point it belongs to."""
    x0, y0, x1, y1 = box
    half = (y1 - y0) / 2.0
    for _ in range(4 * len(obstacles) + 4):
        blocking = [r for r in obstacles if _rect_overlap((x0, y0, x1, y1), r) > 0.5]
        if not blocking:
            break
        edge = (max(r[3] for r in blocking) if side > 0
                else min(r[1] for r in blocking))
        centre = edge + side * half
        y0, y1 = centre - half, centre + half
    return (x0, y0, x1, y1)


def _place_axes_labels(ax, renderer, px):
    """Position every bandwidth box in one panel. Returns the unclean count.

    The stacked modes go first and unconditionally: they own a row above or below
    the data and only ever move further out, so nothing they might collide with
    is negotiable. The searching modes come after and treat what has been placed
    as one more obstacle."""
    entries = ax._pair_labels
    lows = ax.transData.transform([e[2] for e in entries])
    highs = ax.transData.transform([e[3] for e in entries])
    mids = (lows + highs) / 2.0
    sizes = []
    for annotation, *_ in entries:
        extent = _label_extent(annotation, renderer)
        sizes.append((extent.width, extent.height))

    gap = PAIR_GAP_PT * px
    obstacles = _marker_rects(ax, px)
    frame = ax.bbox
    frame_rect = (frame.x0 + PAIR_PANEL_MARGIN_PT * px,
                  frame.y0 + PAIR_PANEL_MARGIN_PT * px,
                  frame.x1 - PAIR_PANEL_MARGIN_PT * px,
                  frame.y1 - PAIR_PANEL_MARGIN_PT * px)

    placed = {}

    # --- stacked rows -----------------------------------------------------
    # Innermost anchor first, so each box only has to clear the one before it
    # rather than being packed as a block from the outside in -- which reads
    # wrong, because then the middle series' label ends up beyond the outer
    # series' point and nothing says which is whose.
    for mode, side in (("above", 1), ("below", -1)):
        members = [i for i, e in enumerate(entries) if e[4] == mode]
        anchors = highs if side > 0 else lows
        members.sort(key=lambda i: anchors[i][1], reverse=(side < 0))
        for i in members:
            w, h = sizes[i]
            ax_, ay = anchors[i]
            clearance = PAIR_LEADER_CLEARANCE_PT * px if entries[i][5] else 0.0
            centre = ay + side * (h / 2.0 + clearance)
            box = _stack_outward((ax_ - w / 2, centre - h / 2,
                                  ax_ + w / 2, centre + h / 2), side,
                                 obstacles + [(r[0] - gap, r[1] - gap,
                                               r[2] + gap, r[3] + gap)
                                              for r in placed.values()])
            placed[i] = box

    # --- searched positions ----------------------------------------------
    searched = [i for i, e in enumerate(entries) if e[4] in ("pair", "right")]
    span = frame.x1 - frame.x0
    searched.sort(key=lambda i: (-sum(1 for j in searched
                                      if j != i and
                                      abs(mids[j][0] - mids[i][0]) < 0.25 * span),
                                 mids[i][0]))
    unresolved = 0
    for i in searched:
        w, h = sizes[i]
        mx, my = mids[i]
        right = entries[i][4] == "right"
        clear = RIGHT_GAP_PT * px if right else gap
        if right:
            # Straight out to the side at any distance beats a tilted near miss:
            # every box then sits at its own pair's mid-height and only how far
            # out varies, which is one rule for the reader instead of none. The
            # tilts are a fallback for a panel with no room left along the row.
            candidates = ([(r, 0) for r in RIGHT_RADII] +
                          [(r, a) for r in RIGHT_RADII for a in RIGHT_ANGLES[1:]])
        else:
            # Dead centre between the two points first, then outward, sideways
            # before up or down.
            candidates = ([(0, 0)] +
                          [(r, a) for r in PAIR_RADII[1:] for a in PAIR_ANGLES])

        best, best_penalty = None, None
        for r_pt, angle in candidates:
            cx = mx + r_pt * cos(radians(angle)) * px
            cy = my + r_pt * sin(radians(angle)) * px
            box = (cx - w / 2, cy - h / 2, cx + w / 2, cy + h / 2)

            penalty = _rect_outside(box, frame_rect)
            for rect in obstacles:
                penalty += _rect_overlap(box, rect)
            for rect in placed.values():
                grown = (rect[0] - gap, rect[1] - clear,
                         rect[2] + gap, rect[3] + clear)
                penalty += _rect_overlap(box, grown)

            if best_penalty is None or penalty < best_penalty:
                best, best_penalty = box, penalty
            if penalty <= 0.5:
                break       # first clean spot in preference order wins
        if best_penalty > 0.5:
            unresolved += 1
        placed[i] = best

    for i, box in placed.items():
        nudge_x, nudge_y = entries[i][6]
        cx = (box[0] + box[2]) / 2.0 + nudge_x * px
        cy = (box[1] + box[3]) / 2.0 + nudge_y * px
        placed[i] = (box[0] + nudge_x * px, box[1] + nudge_y * px,
                     box[2] + nudge_x * px, box[3] + nudge_y * px)
        label, low = entries[i][0], entries[i][1]
        label.xyann = ((cx - highs[i][0]) / px, (cy - highs[i][1]) / px)
        low.xyann = ((cx - lows[i][0]) / px, (cy - lows[i][1]) / px)
    # In entry order, not the order placement happened to visit them: the
    # leader check pairs these back up with _pair_labels.
    ax._pair_boxes = [placed[i] for i in range(len(entries))]
    return unresolved


def _segment_hits_rect(p0, p1, rect):
    """Whether the segment p0 -> p1 touches the rectangle (Liang-Barsky)."""
    x0, y0 = p0
    dx, dy = p1[0] - x0, p1[1] - y0
    lo, hi = 0.0, 1.0
    for delta, room in ((-dx, x0 - rect[0]), (dx, rect[2] - x0),
                        (-dy, y0 - rect[1]), (dy, rect[3] - y0)):
        if delta == 0:
            if room < 0:
                return False        # parallel to this edge and outside it
            continue
        t = room / delta
        if delta < 0:
            lo = max(lo, t)
        else:
            hi = min(hi, t)
        if lo > hi:
            return False
    return True


def _leader_segment(box, point, px):
    """The part of a box-to-point leader that is actually drawn, or None.

    The arrow runs from the box's own boundary (matplotlib clips it against the
    label's patch) and stops the leader's shrink short of the marker, so the
    stroke on the page is the middle of the centre-to-point line. Testing the
    whole line instead would report the marker the box is sitting on and the one
    the leader ends at, neither of which is a crossing.
    """
    cx, cy = (box[0] + box[2]) / 2.0, (box[1] + box[3]) / 2.0
    dx, dy = point[0] - cx, point[1] - cy
    length = math.hypot(dx, dy)
    if length <= 0:
        return None
    # Where the line leaves the box, and where the shrink ends it.
    half_w, half_h = (box[2] - box[0]) / 2.0, (box[3] - box[1]) / 2.0
    scales = [half_w / abs(dx) if dx else math.inf,
              half_h / abs(dy) if dy else math.inf]
    start = min(scales)
    end = 1.0 - (LEADER_SHRINK_PT * px) / length
    if not start < end:
        return None
    return ((cx + dx * start, cy + dy * start), (cx + dx * end, cy + dy * end))


def _hide_leaders_over_markers(ax, px):
    """Drop any leader that runs across a marker other than its own.

    A hairline through a plotted point reads as passing behind it, which is the
    one thing a leader must not say: the reader is being told which point the box
    belongs to, and a line that touches two of them says nothing. Where the
    figure would have to lie, it says nothing at all instead -- the box keeps its
    column, which is what identified it in the first place.
    """
    points = getattr(ax, "_pair_points", None)
    if not points:
        return
    display = [tuple(p) for p in ax.transData.transform(points)]
    clearance = PAIR_MARKER_CLEARANCE_PT * px
    for (label, low, lower, upper, _mode, leaders, _nudge), box in zip(
            ax._pair_labels, ax._pair_boxes):
        if not leaders:
            continue
        own = ax.transData.transform([lower, upper])
        for annotation, anchor in ((label, own[1]), (low, own[0])):
            if annotation.arrow_patch is None:
                continue
            segment = _leader_segment(box, anchor, px)
            blocked = segment is not None and any(
                _segment_hits_rect(*segment, (mx - clearance, my - clearance,
                                              mx + clearance, my + clearance))
                for mx, my in display
                if not any(abs(mx - ox) < 0.5 and abs(my - oy) < 0.5
                           for ox, oy in own))
            annotation.arrow_patch.set_visible(not blocked)


def _fit_axis(ax, renderer, px):
    """Set the y-range so the data and its labels both fit.

    Solved rather than iterated towards. A label is a fixed number of pixels tall
    whatever the axis shows, while the data occupies a fixed number of decades;
    growing one end of the axis slides everything
    towards the other, so nudging the two ends in turn chases its own tail and
    never lands. Writing that down instead:

        T = D + (S / H) * T      =>      T = D / (1 - S / H)

    where D is the span the data needs, S the pixels the label rows take at the
    two ends together, H the height of the panel and T the span the axis must
    show. The two ends then follow from their own share of S.

    Returns True when the range moved enough to be worth placing again.
    """
    points = getattr(ax, "_pair_points", None)
    if not points:
        return False
    log = ax.get_yscale() == "log"
    values = [y for _, y in points]
    data_low, data_high = min(values), max(values)
    span = math.log10(data_high / data_low) if log else (data_high - data_low)
    if span <= 0:
        return False

    frame = ax.bbox
    height = frame.y1 - frame.y0
    margin = PAIR_PANEL_MARGIN_PT * px

    marker_rects = _marker_rects(ax, px)
    rects = getattr(ax, "_pair_boxes", []) + marker_rects
    display = ax.transData.transform([(0.0, data_low), (0.0, data_high)])
    # What the boxes and the marker clearance add beyond the data itself. Both
    # are fixed in pixels, so they are what the equation above calls S.
    pad_low = max(0.0, display[0][1] - min(r[1] for r in rects))
    pad_high = max(0.0, max(r[3] for r in rects) - display[1][1])

    below = margin + pad_low
    above = margin + pad_high
    if below + above >= 0.85 * height:
        return False        # nothing would be left for the data; leave it alone

    total = span / (1.0 - (below + above) / height)
    per_px = total / height
    if log:
        target = (data_low / 10.0 ** (below * per_px),
                  data_high * 10.0 ** (above * per_px))
    else:
        target = (data_low - below * per_px, data_high + above * per_px)

    low, high = ax.get_ylim()
    moved = (abs(math.log10(target[0] / low)) > 0.01 or
             abs(math.log10(target[1] / high)) > 0.01) if log else (
        abs(target[0] - low) > 1e-9 or abs(target[1] - high) > 1e-9)
    ax.set_ylim(*target)
    return moved


def place_pair_labels(fig, passes=6):
    """Lay out every panel's bandwidth boxes and size the axes around them.

    Placement and the y-range are circular -- a box needs to know where the panel
    ends, and the panel ends where the boxes do -- so this alternates the two.
    _fit_axis solves the range outright, so a couple of passes settle it; the cap
    is there so a panel that genuinely cannot be labelled ends the loop instead of
    the figure.
    """
    unresolved = 0
    for _ in range(passes):
        fig.canvas.draw()
        renderer = fig.canvas.get_renderer()
        px = fig.dpi / 72.0
        unresolved, moved = 0, False
        for ax in fig.get_axes():
            if not getattr(ax, "_pair_labels", None):
                continue
            unresolved += _place_axes_labels(ax, renderer, px)
            moved |= _fit_axis(ax, renderer, px)
        if not moved:
            break
    # Only now: a leader crosses whatever it crosses once both ends have stopped
    # moving, and _fit_axis moves one of them on every pass.
    for ax in fig.get_axes():
        if getattr(ax, "_pair_labels", None):
            _hide_leaders_over_markers(ax, fig.dpi / 72.0)
    return unresolved


def style_merged_axes(ax, xlabel, ylabel=False, ylabel_text="Runtime (s)",
                      log_y=True):
    """Spines, ticks and grid shared by every single-column panel."""
    if log_y:
        ax.set_yscale("log")
        # Pinned locators, so panels spanning different numbers of decades still
        # look alike. See draw_panel.
        ax.yaxis.set_major_locator(LogLocator(base=10.0, numticks=15))
        ax.yaxis.set_minor_locator(
            LogLocator(base=10.0, subs=np.arange(2, 10) * 0.1, numticks=15))
        ax.yaxis.set_major_formatter(FuncFormatter(replace_minus))
        ax.yaxis.set_minor_formatter(NullFormatter())

    for spine in ax.spines.values():
        spine.set_visible(True)
        spine.set_linewidth(0.8)
        spine.set_color("black")

    ax.tick_params(axis="y", which="major", direction="in", length=4, right=False)
    ax.tick_params(axis="y", which="minor", direction="in", length=2, right=False)
    ax.set_axisbelow(True)
    ax.grid(True, which="major", **GRID_STYLE)
    ax.set_xlabel(xlabel)
    if ylabel:
        ax.set_ylabel(ylabel_text)


def draw_merged_panel(ax, runtimes, series, xvalues, xlabel, ylabel=False,
                      ylabel_text="Runtime (s)", bandwidth=None,
                      networks=("lan", "wan"), modes=None, leaders=True,
                      fontsize=PAIR_FONTSIZE):
    """One panel carrying both links for every series.

    ``runtimes`` and ``bandwidth`` are what load_runtimes and load_bandwidth
    return. A series is drawn once per link in the same color and marker; a
    series missing from a link -- SecurED reports no secret-sharing numbers under
    malicious security -- simply contributes no curve there.

    ``modes`` maps a category to where its bandwidth labels go; see
    annotate_pair. The y-axis is left tight here, because place_pair_labels grows
    it by exactly what the labels and the WAN/LAN names turn out to need."""
    lan, wan = networks
    drawn = [s for s in series
             if any(x in runtimes.get(s[0], {}).get(net, {})
                    for net in networks for x in xvalues)]
    keep = [i for i, v in enumerate(xvalues)
            if any(v in runtimes.get(s[0], {}).get(net, {})
                   for s in drawn for net in networks)]
    xvalues = [xvalues[i] for i in keep]
    x = np.arange(len(xvalues), dtype=float)

    points = []
    for category, label, marker, color in drawn:
        for net in (wan, lan):
            per_x = runtimes.get(category, {}).get(net, {})
            xs = [xi for xi, v in zip(x, xvalues) if v in per_x]
            ys = [per_x[v] for v in xvalues if v in per_x]
            if not xs:
                continue
            style = NETWORK_STYLE[net]
            # One legend entry per series, hung off its WAN curve.
            ax.plot(xs, ys, marker=marker, color=color, markersize=4.2,
                    linewidth=0.9, linestyle=style["linestyle"], zorder=5,
                    markerfacecolor=color if style["filled"] else "white",
                    markeredgecolor=color, markeredgewidth=0.9,
                    label=label if net == wan else None)
            points.extend(zip(xs, ys))
    register_points(ax, points)

    if bandwidth:
        for category, _, _, color in drawn:
            per_x = bandwidth.get(category, {})
            lan_x = runtimes.get(category, {}).get(lan, {})
            wan_x = runtimes.get(category, {}).get(wan, {})
            mode = (modes or {}).get(category, "pair")
            for xi, v in zip(x, xvalues):
                if v not in per_x or v not in lan_x or v not in wan_x:
                    continue
                annotate_pair(ax, (xi, lan_x[v]), (xi, wan_x[v]),
                              format_mb(per_x[v]), color, fontsize=fontsize,
                              mode=mode, leaders=leaders)

    style_merged_axes(ax, xlabel, ylabel=ylabel, ylabel_text=ylabel_text)
    margin = 0.55 if bandwidth else 0.4
    ax.set_xlim(-margin, len(xvalues) - 1 + margin)
    ax.set_xticks(x)
    ax.set_xticklabels([str(v) for v in xvalues])
    ax.tick_params(axis="x", which="both", bottom=False, top=False)


def stacked_legends(fig, handles, labels, keys, key_labels, y=LEGEND_Y,
                    fontsize=6):
    """Two legend rows in one block: the series, then the LAN/WAN key centred.

    Two legends rather than one, because matplotlib fills a wrapped legend column
    by column and cannot centre a short last row. They are given square corners
    and the key row is hung off the measured bottom edge of the series row, so
    the two frames meet on one line and the pair reads as a single box."""
    style = dict(fontsize=fontsize, **LEGEND_STYLE)
    series = fig.legend(handles, labels, loc="lower center",
                        bbox_to_anchor=(0.5, y), ncol=len(labels), **style)
    # The key's top edge is the series row's bottom edge, which is only known
    # once that row has been laid out.
    fig.canvas.draw()
    box = series.get_window_extent(fig.canvas.get_renderer()).transformed(
        fig.transFigure.inverted())
    fig.legend(keys, key_labels, loc="upper center",
               bbox_to_anchor=(0.5, box.y0), ncol=len(key_labels), **style)


def add_merged_legend(fig, axes, series, y=LEGEND_Y, lines=True):
    """One legend block under the figure: the series, then the LAN/WAN key."""
    handles = {}
    for ax in np.atleast_1d(axes):
        for handle, label in zip(*ax.get_legend_handles_labels()):
            handles.setdefault(label, handle)
    labels = [label for _, label, _, _ in series if label in handles]
    keys = network_handles(lines=lines)
    stacked_legends(fig, [handles[label] for label in labels], labels,
                    keys, [handle.get_label() for handle in keys], y=y)


def save_merged(fig, script_file, name=None):
    """save(), for the single-column figures: their labels are placed by
    place_pair_labels rather than by the column packer."""
    unresolved = place_pair_labels(fig)
    if unresolved:
        print(f"  ! {unresolved} bandwidth label(s) could not be placed cleanly; "
              f"the panel may be too crowded to label every point")
    # ED_FIGURE_DIR collects a reproduction run's figures in one place (see reproduce.sh)
    # instead of overwriting the committed PDFs next to each plot.py.
    directory = Path(os.environ.get("ED_FIGURE_DIR") or Path(script_file).resolve().parent)
    directory.mkdir(parents=True, exist_ok=True)
    out_path = directory / f"{name or Path(script_file).resolve().parent.name}.pdf"
    _save_canonical(fig, out_path)
