#!/usr/bin/env python3
"""Emit the C++ artifacts of the fit: the coefficient header and the test's cells.

The selector in include/core/math/distance_cost.h is compiled into every
benchmark, so it cannot read a JSON file at runtime; the fitted numbers arrive
as a generated, checked-in header instead. The same run also writes the measured
grid the golden test scores the selector against, so the two can never disagree
about which fit they describe.

Run fit.py first. Run this from anywhere.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from fit import CATEGORIES, MAX_COLS, SECURITIES, SIZE_DIR, TIE_BAND

REPO_ROOT = Path(__file__).resolve().parents[3]
COEFFICIENTS_JSON = REPO_ROOT / "scripts" / "edit-distance" / "data" / "cost-model" / "coefficients.json"
HEADER_OUT = REPO_ROOT / "include" / "core" / "math" / "distance_cost_coefficients.h"
CELLS_OUT = REPO_ROOT / "tests" / "data" / "distance_cost_cells.inc"

BANNER = """// GENERATED FILE -- DO NOT EDIT.
//
// Written by scripts/edit-distance/cost-model/generate_header.py from the fit in
// scripts/edit-distance/cost-model/fit.py. To change these numbers, measure more
// and refit; editing them here means the header and the data it claims to come
// from disagree, and nothing will tell you.
//
// Fit generated at : {generated_at}
// Composition      : {composition}{holdout}
// Sources          : {sources}
{accuracy}"""

# Fields carried into C++, in declaration order. Kept explicit rather than
# derived from the dataclass so that adding a Python-side field does not
# silently change a struct the C++ has to match.
FIELDS = [
    "bytes_setup",
    "bytes_linear",
    "bytes_quadratic",
    "depth_setup",
    "depth_per_col",
    "depth_per_mb",
    "setup_s",
    "round_overhead_s",
    "throughput_mbps",
    "link_efficiency",
    "compute_basis",
    "compute_ops_per_s",
]

# compute_basis crosses as an int; CostComputeBasis in distance_cost.h has to
# agree with these values.
COMPUTE_BASIS_VALUE = {"bytes": 0, "work": 1, "none": 2}

# Enum spellings on the C++ side, keyed by the data files' category names.
IMPL_NAME = {"sysed_t": "Hydra", "sysed_v": "Viper"}
SECURITY_NAME = {"semihonest": "SemiHonest", "malicious": "Malicious"}


def literal(field, value):
    """A C++ literal, with infinity spelled as something that compiles."""
    if field == "compute_basis":
        if value not in COMPUTE_BASIS_VALUE:
            raise ValueError(
                f"unknown compute_basis {value!r}; add it to COMPUTE_BASIS_VALUE "
                f"here and to CostComputeBasis in distance_cost.h")
        return f"static_cast<int>(CostComputeBasis::{value.capitalize()})"
    if value in (float("inf"), None):
        return "std::numeric_limits<double>::infinity()"
    return f"{value:.10g}"


def accuracy_lines(fit):
    """The banner's accuracy summary: the figure's cells, then the validation networks."""
    score, parts = fit["score"], fit.get("score_breakdown", {})
    out = []
    if fit.get("training_networks"):
        out.append(f"// Trained on       : {', '.join(fit['training_networks'])}")
    if fit.get("validation_networks"):
        out.append(f"// Validated on     : {', '.join(fit['validation_networks'])} (never fit on)")

    def selection(name, s):
        e = s.get("selection_error") if s else None
        if not e:
            return
        right = e["n_cells"] - e["n_mispredicted"]
        out.append(f"// {name:<17}: {right}/{e['n_cells']} cells picked right; selection error "
                   f"worst {e['worst']:.2f}x, p90 {e['p90']:.2f}x")

    selection("Figure (lan, wan)", parts.get("figure"))
    selection("Validation", parts.get("validation"))
    if score.get("median_ratio_error"):
        out.append(f"// Median error     : {score['median_ratio_error']:.2f}x "
                   f"(ratio of predicted to measured runtime, all cells)")
    return "\n".join(out) + "\n"


def wrap_fields(banner, width=80):
    """Wrap the banner's "// Name : value" lines at `width` columns (clang-format's limit),
    continuing each value under its first word."""
    out = []
    for line in banner.split("\n"):
        if len(line) <= width or ": " not in line:
            out.append(line)
            continue
        cut = line.index(": ") + 2
        head, indent = line[:cut], "//" + " " * (cut - 2)
        cur = head
        for word in line[cut:].split():
            if cur not in (head, indent) and len(cur) + 1 + len(word) > width:
                out.append(cur)
                cur = indent
            cur += word if cur in (head, indent) else " " + word
        out.append(cur)
    return "\n".join(out)

def emit_header(fit):
    banner = BANNER.format(
        generated_at=fit["generated_at"],
        composition=fit["composition"],
        holdout="" if fit["composition_chosen_on_holdout"]
                else "  (chosen without a held-out network)",
        sources=", ".join(fit["sources"]),
        accuracy=accuracy_lines(fit),
    )
    banner = wrap_fields(banner)

    lines = [banner, "#pragma once", "", "#include <limits>", "",
             "namespace cdough::math::distance {", ""]
    lines.append("// The composition fit.py selected; see Composition in distance_cost.h.")
    lines.append(f'inline constexpr CostComposition FITTED_COMPOSITION = '
                 f'CostComposition::{fit["composition"].capitalize()};')
    lines.append("")

    for security in SECURITIES:
        for category, _ in CATEGORIES:
            coef = fit["coefficients"].get(f"{security}/{category}")
            if coef is None:
                continue
            name = f"{SECURITY_NAME[security].upper()}_{IMPL_NAME[category].upper()}"
            for note in coef.get("notes", []):
                for line in wrap_comment(note):
                    lines.append(line)
            lines.append(f"inline constexpr CostCoefficients {name} = {{")
            for field in FIELDS:
                lines.append(f"    /* {field} */ {literal(field, coef[field])},")
            lines.append("};")
            lines.append("")

    lines.append("}  // namespace cdough::math::distance")
    return "\n".join(lines) + "\n"


def wrap_comment(text, width=96):
    """`text` as // comment lines, wrapped."""
    words, line, out = text.split(), "//", []
    for word in words:
        if len(line) + len(word) + 1 > width:
            out.append(line)
            line = "//"
        line += " " + word
    out.append(line)
    return out


def measured_cells():
    """Every (security, network, rows, cols) cell with both implementations timed.

    The golden table the selector is scored against. Cells where the two are
    within TIE_BAND of each other are written with a `tie` flag rather than
    dropped, so the test can report how many it skipped instead of quietly
    shrinking.
    """
    grid = SIZE_DIR / "time-grid.json"
    if not grid.exists():
        return []
    cells = {}
    for rec in json.loads(grid.read_text(encoding="utf-8"))["results"]:
        if rec["cols"] > MAX_COLS or rec.get("time_seconds") is None:
            continue
        key = (rec["security"], rec["network"], rec["rows"], rec["cols"])
        cells.setdefault(key, {})[rec["category"]] = rec["time_seconds"]["mean"]

    out = []
    for (security, network, rows, cols), measured in sorted(cells.items()):
        if len(measured) < 2:
            continue
        ratio = measured["sysed_t"] / measured["sysed_v"]
        out.append((security, network, rows, cols, ratio,
                    1 / TIE_BAND <= ratio <= TIE_BAND))
    return out


def emit_cells(cells, fit):
    """The measured grid as a C++ initialiser list, for tests/test_distance_cost.cpp."""
    lines = [wrap_fields(BANNER.format(
        generated_at=fit["generated_at"], composition=fit["composition"],
        holdout="", sources="time-grid.json",
        accuracy=f"// Cells            : {len(cells)}\n")),
        "// One row per measured cell: {security, rtt_ms, bandwidth_gbps, rows, cols,",
        "// measured Hydra/Viper runtime ratio, is_tie}. A ratio above 1 means Viper",
        f"// was faster. Ties are cells within {TIE_BAND}x, which nothing should be scored on.",
        ""]
    from fit import BASE_NETWORKS
    for security, network, rows, cols, ratio, tie in cells:
        net = BASE_NETWORKS.get(network)
        if net is None:
            continue
        lines.append(
            f"{{SecurityModel::{SECURITY_NAME[security]}, {net.rtt_ms:g}, "
            f"{net.bandwidth_gbps:g}, {rows}, {cols}, {ratio:.6g}, "
            f"{'true' if tie else 'false'}}},")
    return "\n".join(lines) + "\n"


def main():
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--check", action="store_true",
                        help="Exit non-zero if the generated files are stale, "
                             "without writing them.")
    args = parser.parse_args()

    if not COEFFICIENTS_JSON.exists():
        print(f"{COEFFICIENTS_JSON} not found; run fit.py first", file=sys.stderr)
        return 1
    fit = json.loads(COEFFICIENTS_JSON.read_text(encoding="utf-8"))

    outputs = {HEADER_OUT: emit_header(fit),
               CELLS_OUT: emit_cells(measured_cells(), fit)}

    stale = False
    for path, content in outputs.items():
        current = path.read_text(encoding="utf-8") if path.exists() else None
        if current == content:
            continue
        stale = True
        if args.check:
            print(f"stale: {path.relative_to(REPO_ROOT)}", file=sys.stderr)
        else:
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_text(content, encoding="utf-8")
            print(f"Wrote {path.relative_to(REPO_ROOT)}")

    if args.check:
        return 1 if stale else 0
    if not stale:
        print("Already up to date.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
