"""
Shared style / color choices for the edit-distance application plots.
"""

# Tableau 10 hues. Our edit distance is always teal; comparisons against prior
# work run cool, the application figures run warm. Colors sharing a panel are
# separated in lightness too, so the figures survive a grayscale print and
# common colorblindness.
PALETTE = {
    'teal_hydra':  '#0D5450',   # Medusa-Hydra (table)
    'teal_medusa': '#35837E',   # Medusa, generically
    'teal_viper':  '#76B7B2',   # Medusa-Viper (vector)

    'cool_dark':   '#1F3A57',
    'purple_deep': '#542788',   # one pole of the phase-diagram ramp
    'cool_mid':    '#7B5EA7',
    'cool_light':  '#9CB8DE',

    'warm_dark':   '#7A2F28',
    'warm_mid':    '#C77417',   # the other pole of that ramp
    'warm_light':  '#F0B24A',

    'neutral':     '#E9E7E3',
}

COLORS = {
    # Imputation plot: edit-distance bottom + selection top segment.
    'edit_distance': PALETTE['teal_medusa'],
    'selection':     PALETTE['warm_light'],

    # Schema-matching plot: one color + marker per algorithm.
    'mondal':         PALETTE['warm_dark'],
    'chothia_table':  PALETTE['warm_light'],
    'chothia_vector': PALETTE['teal_medusa'],

    # Vector comparison: competitors + ours (vector).
    'securED_ss':  PALETTE['cool_dark'],
    'securED_gc':  PALETTE['cool_mid'],
    'ours':        PALETTE['teal_viper'],

    # Baseline plot: baselines + ours. One legend entry spans the vector and
    # table panels, so ours is the generic teal.
    'table_naive': PALETTE['cool_dark'],
    'table_myers': PALETTE['cool_light'],
    'table_ours':  PALETTE['teal_medusa'],

    # Size-comparison plots: table-based vs vector-based edit distance. These
    # are the poles of the diverging ramp below, so a cell and a line that mean
    # the same implementation carry the same color.
    'sysed_t':     PALETTE['purple_deep'],
    'sysed_v':     PALETTE['warm_mid'],

    'gridline': '#000000',

    # Grid cells of the phase diagram that were never measured.
    'missing': '#F2F1EE',

    # Whether the analytic cost model picks the implementation that actually won
    # a cell of the phase diagram. Deliberately outside the palette above: these
    # never encode a system or a quantity, only a verdict on the model, and the
    # green/red convention for right and wrong is worth more here than hue
    # consistency with the rest of the figure. They are drawn as a thin outline
    # over a purple or orange fill, so both are vivid rather than tinted: a
    # tinted green would disappear into the neutral midpoint of the ramp and a
    # dark red into the Hydra pole.
    'decision_right': '#12A150',
    'decision_wrong': '#DC2626',
}

# Diverging ramp for the runtime phase diagram, which colors a cell by which of
# the two systems won it. Its ends have to be separable hues, so neither pole
# can be the teal both implementations share as line colors: the Hydra pole is
# purple, the Viper pole warm, the purple/orange pairing that survives red-green
# deficiency best. The pair clears the CVD separation check (dE2000 57 normal,
# 67 protan, 70 deutan, 34 tritan; 10.4:1 and 3.5:1 on white; L* 27 vs 57, so a
# grayscale print still tells them apart), and every cell is also labeled with
# its ratio, so the color is never the only channel.
#
# The midpoint is a neutral gray, never a hue: it marks the break-even ratio of
# 1, and a colored midpoint would read as a third category.
DIVERGING = (PALETTE['purple_deep'], PALETTE['neutral'], PALETTE['warm_mid'])

# Page background. Heatmap cells are separated by a hairline in this color
# rather than by a stroke, so adjacent cells stay distinct without adding a
# visual grid the reader has to look past.
SURFACE = '#FFFFFF'

SINGLE_COL_WIDTH = 3.333
DOUBLE_COL_WIDTH = 7.0
FIG_HEIGHT = 2.25

PLOT_PARAMS = {
    # Render through LaTeX so figure text matches the paper (Times via
    # mathptmx) and small caps (\textsc) are available for system names.
    "text.usetex": True,
    "text.latex.preamble": r"\usepackage{mathptmx}",
    "figure.figsize": (SINGLE_COL_WIDTH, FIG_HEIGHT),
    "axes.titlesize": 9,
    "axes.labelsize": 8,
    "font.size": 8,
    "font.family": "serif",
    "font.serif": ["Times New Roman", "Nimbus Roman", "Times", "STIXGeneral"],
    "mathtext.fontset": "stix",
    "hatch.linewidth": 1,
    "hatch.color": "white",
    "xtick.major.pad": 2,
    "xtick.labelsize": 7,
    "ytick.labelsize": 7,
    "lines.markersize": 4,
    "legend.fontsize": 7,
    "legend.columnspacing": 1.5,
}

import math

import matplotlib


# Display names of the two implementations, in the small caps the paper
# uses: VECTOR_SYSTEM is the vector-based edit distance, TABLE_SYSTEM the
# table-based one.
VECTOR_SYSTEM = r"\textsc{Medusa-Viper}"
TABLE_SYSTEM = r"\textsc{Medusa-Hydra}"
# Used where only one of the two appears in a panel, so the variant is clear
# from the panel itself.
SYSTEM = r"\textsc{Medusa}"

# Gridlines: light enough to read behind the data. Apply with
# ``ax.grid(True, **GRID_STYLE)`` after ``ax.set_axisbelow(True)``.
GRID_STYLE = {
    "color": COLORS["gridline"],
    "alpha": 0.15,
    "linewidth": 0.5,
    "linestyle": "-",
}


def power_label(base, value):
    """Tick label for `value` written as a power of `base` (e.g. $10^{3}$)."""
    e = int(round(math.log(value, base)))
    if matplotlib.rcParams["text.usetex"]:
        return f"${base}^{{{e}}}$"
    return f"$\\mathdefault{{{base}^{{{e}}}}}$"


def replace_minus(y, _):
    """Log-axis tick formatter that renders 10^k with a proper minus sign."""
    if matplotlib.rcParams["text.usetex"]:
        return f"$10^{{{int(math.log10(y))}}}$"
    e = int(math.log10(y))
    if e < 0:
        e = f'–{-e}'
    else:
        e = str(e)
    return f"$\\mathdefault{{10^{{{e}}}}}$"
