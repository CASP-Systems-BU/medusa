#!/usr/bin/env python3
"""Run every edit-distance application plot. Each script writes its PDF into
its own directory."""

import os
import re
import subprocess
from pathlib import Path

SCRIPTS_DIR = Path(__file__).resolve().parent

# Every figure is written next to its own plot.py, named after its directory.
FIGURES = [
    "imputation",
    "schema-matching",
    "vector-comparison",
    "baseline-comparison",
    "size-comparison",
]


def page_size(path):
    """The PDF's page size as "W x H pts", read from its own MediaBox."""
    data = Path(path).read_bytes()
    boxes = re.findall(rb"/MediaBox\s*\[\s*([\d.+-]+)\s+([\d.+-]+)\s+"
                       rb"([\d.+-]+)\s+([\d.+-]+)", data)
    if not boxes:
        return "size unknown"
    x0, y0, x1, y1 = (float(v) for v in boxes[0])
    return f"{x1 - x0:.0f} x {y1 - y0:.0f} pts"


def main():
    env = os.environ.copy()
    env["MPLBACKEND"] = "Agg"

    failed = []
    for figure in FIGURES:
        script_path = SCRIPTS_DIR / figure / "plot.py"
        print(f"Running {figure}/plot.py ...")
        result = subprocess.run(["python3", str(script_path)],
                                cwd=str(script_path.parent), env=env)
        if result.returncode != 0:
            print(f"  FAILED (exit code {result.returncode})")
            failed.append(figure)
            continue

        # Most directories produce one PDF named after themselves;
        # size-comparison produces a second one alongside it, so report whatever
        # the script actually wrote.
        #
        # Nothing is cropped here any more. Cropping each figure to its own
        # content is what made them different sizes, and two of those set side
        # by side in the paper do not line up; plot_common._save_canonical now
        # writes every figure on its class's canonical page instead, and a
        # pdfcrop pass over the result would trim exactly the padding that puts
        # them on a common size. The sizes are printed so a figure that has
        # outgrown its page is visible here rather than in the typeset paper.
        figure_dir = os.environ.get("ED_FIGURE_DIR")
        outputs = (sorted(Path(figure_dir).glob(f"{figure}*.pdf")) if figure_dir
                   else sorted(script_path.parent.glob("*.pdf")))
        if outputs:
            for output_path in outputs:
                shown = (output_path.relative_to(SCRIPTS_DIR)
                         if output_path.is_relative_to(SCRIPTS_DIR) else output_path)
                print(f"  -> {shown}"
                      f"  ({page_size(output_path)})")
        else:
            print(f"  WARNING: no PDF found in {figure}/")

    print()
    if failed:
        print(f"Done. {len(failed)} script(s) failed: {', '.join(failed)}")
    else:
        print("Done. All figures written to their own directories.")


if __name__ == "__main__":
    main()
