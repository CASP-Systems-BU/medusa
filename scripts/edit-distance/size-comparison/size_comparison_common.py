#!/usr/bin/env python3
"""Grid definition shared by the two size-comparison sweeps.

run_time.py measures wall-clock runtime on the cluster over the whole grid;
run_comm.py measures the round and byte counts underneath it, locally. They have
to agree on what a grid point *is* -- same benchmark flags, same element width,
same character width -- or the cost model in one figure will not explain the
runtimes in the other. That agreement lives here.
"""

import json
import os

# Row counts (table rows for the table version, batched vectors for the vector
# version), and column counts (table width / query length).

ROWS = [1, 10, 100, 1000, 10000]
COLS = [1, 2, 4, 8, 16, 32, 64]

# Largest row count each security model sweeps by default.
#
# Both models sweep the same rectangle, so every panel of both figures is a full
# grid.
#
# Pass --rows/--cols to override; these are defaults, not limits.
DEFAULT_MAX_ROWS = {
    "semihonest": 10000,
    "malicious": 10000,
}

# Repetitions per configuration in the runtime sweep, overriding the five that
# experiment_runner.py uses elsewhere. The grid is 320 configurations rather than
# the handful a one-dimensional sweep runs, so the repetition count is multiplied
# across all of them; three keeps the whole grid inside a day.
#
# The cost is in the tails, not the centre: three samples still place the mean
# well enough for a ratio that the figure bins into colour, but they make a
# genuinely bimodal configuration much harder to notice -- and some WAN points in
# the old col-comparison data were bimodal, spanning 0.74-4.30 s across five runs.
# The per-configuration min/max in the output JSON is worth checking against the
# mean for any cell that lands near the break-even contour.
REPETITIONS = 3

# Memory budget for one configuration, in bytes. The binding constraint is the
# vector version's input labels: one 128-bit label per bit of every batched
# vector, i.e. rows * cols * element_bits * 16 bytes before any working state.
MEMORY_BUDGET = 128e9

# (security-model key, -p value). 2 => semi-honest, 5 => malicious (SPDZ2k).
# Same keys schema-matching uses, so the data files read the same way.
SECURITIES = [("semihonest", 2), ("malicious", 5)]

# Width of the DNA alphabet the iDASH sequences are encoded over (-E). Only the
# vector version reads it: its per-character equality is an AND-reduce over -E
# bits (broadcast_equality in core/containers/y_shared_vector.h). The table
# kernel takes no character width. Passing the element width here instead, as
# the old run_col.py did, bought the vector version 127 AND gates per character
# pair in place of 1.
CHAR_BITS = 2

# Element widths the engine dispatches on (-W), narrowest first; see
# run_levenshtein_bench_sized in bench/queries/edit-distance/levenshtein_bench.h.
ELEMENT_WIDTHS = (32, 64, 128)

# Widest element SPDZ2k can carry. It authenticates a k-bit value inside a
# strictly wider share type (ShareTypeSelector in core/protocols/spdz2k_npc.h
# maps int32_t and int64_t alike to __int128_t), so __int128_t data has nothing
# left to be widened into
SPDZ2K_MAX_ELEMENT_BITS = 64

# Garbled-circuit batch flag for the vector version, as everywhere else in these
# sweeps: a negative value sets the batch to (work / 16), i.e. a fixed number of
# flushes rather than a fixed batch size.
GC_BATCH = -16


def element_bits(cols: int) -> int:
    """Narrowest element width (-W) that can hold a `cols`-bit Myers word.

    One width per cell, the same for both implementations, which is what the
    column axis stopping at 64 buys. Every packing kernel needs an element wide
    enough for the query -- the semi-honest table version keeps a row's whole
    state in one element and indexes it with `num_cols % B`, and the batched Yao
    version asserts `max_m <= B_bits` (both in include/core/math/distance.h).

    128 columns would break that uniformity in two different ways at once, which
    is why the axis stops short of it. The malicious table version routes to
    levenshtein_distance_edabits and would want 64 -- SPDZ2k authenticates inside
    a strictly wider share type, has nothing wider than __int128_t, and exits on
    that type outright -- while its vector counterpart still needs 128. Worse,
    the semi-honest packed kernel has no guard at all: at 128 columns in a 64-bit
    element, `num_cols % B` is 0, so it reads as a perfectly aligned word and
    silently tracks half the bit positions. See assert_supported.
    """
    for width in ELEMENT_WIDTHS:
        if cols <= width:
            return width
    raise ValueError(
        f"cols={cols} exceeds the widest element the engine has "
        f"({ELEMENT_WIDTHS[-1]} bits); the packing kernels cap the query "
        f"length at the element width")


def assert_supported(cols: int, security: str) -> None:
    """Raise if this (columns, security) pair cannot be measured uniformly.

    Keeps the reason the column axis stops at 64 enforced rather than merely
    commented, so widening COLS fails loudly here instead of exiting from inside
    the protocol thirty configurations into a sweep.
    """
    if security == "malicious" and element_bits(cols) > SPDZ2K_MAX_ELEMENT_BITS:
        raise ValueError(
            f"cols={cols} needs a {element_bits(cols)}-bit element, but SPDZ2k "
            f"supports at most {SPDZ2K_MAX_ELEMENT_BITS}: it authenticates "
            f"inside a strictly wider share type and exits on __int128_t "
            f"(secret_share_a_internal in core/protocols/spdz2k_npc.h). The "
            f"malicious table kernel does not actually need the width -- it "
            f"stores bits unpacked -- but its vector counterpart does, so the "
            f"cell cannot be measured at one width for both.")


def max_rows(cols: int, budget: float = MEMORY_BUDGET) -> int:
    """Most rows that fit in ``budget`` at this column count.

    The vector version secret-shares every batched vector into Yao labels, one
    128-bit label per bit, so its inputs alone occupy
    ``rows * cols * element_bits * 16`` bytes -- and the working state is a
    multiple of that. At 64 columns a 128 GB budget reaches about two million
    rows and at 8 columns about thirty million, so nothing on the default grid
    comes close; it bites only if the axes are widened.
    """
    return int(budget / (cols * element_bits(cols) * 16))


def planned_grid(rows, cols, security, budget: float = MEMORY_BUDGET):
    """[(cols, [rows...])] for one security model, and the cells it dropped.

    Cells over the memory budget are dropped rather than attempted, so a sweep
    does not spend hours reaching a configuration that will abort; they go
    unmeasured and the figure renders them as holes. At the default grid nothing
    is dropped -- the budget allows two million rows even at 64 columns -- so
    the argument only bites if the axes are widened with --rows/--cols.
    """
    plan, skipped = [], []
    for c in sorted(cols):
        ceiling = max_rows(c, budget)
        keep = [r for r in sorted(rows) if r <= ceiling]
        skipped += [(r, c) for r in sorted(rows) if r > ceiling]
        if keep:
            plan.append((c, keep))
    return plan, skipped


def exp_args_for(mode: int, rows: int, cols: int) -> str:
    """ed_idash flags for one grid point under `-B mode` (1 = table, 2 = vector)."""
    elt_bits = element_bits(cols)
    if mode == 2:
        return (f"-B 2 -M {cols} -N {cols} -R {rows} "
                f"-E {CHAR_BITS} -W {elt_bits} -G {GC_BATCH}")
    return f"-B 1 -R {rows} -C {cols} -E {CHAR_BITS} -W {elt_bits}"


def merge_results(path: str, new_results: list, key_fields: tuple) -> list:
    """Existing records in `path` with `new_results` layered over them.

    Both sweeps can be run a slice at a time (--security, --network), so a run
    must not discard the slices it was not asked to measure. A new record
    replaces an old one when they agree on every field in `key_fields`;
    everything else is kept in its original order.
    """
    merged = []
    if os.path.exists(path):
        with open(path, "r", encoding="utf-8") as f:
            merged = json.load(f).get("results", [])

    def key(record) -> tuple:
        return tuple(record.get(field) for field in key_fields)

    replaced = {key(record) for record in new_results}
    kept = [record for record in merged if key(record) not in replaced]
    return kept + new_results
