#!/usr/bin/env python3
"""Remove environment-specific metadata from the committed measurement data.

The experiment drivers record, alongside every measurement, the git state of
the checkout they ran from and some details of the lab cluster. None of it is
needed to redraw the figures, and none of it means anything outside our lab, so
this script strips it before release:

  * the ``git_commit``, ``git_branch`` and ``git_status_porcelain`` keys, which
    name private branches and unrelated work in progress;
  * lab host names (``*.bu.edu``) and absolute scratch paths of the machines
    the baselines were built on.

Measurements and experiment configuration are left untouched. The rewrite is
textual, so files keep their formatting, and every file that parsed as JSON
before (including files holding several concatenated JSON documents) is
checked to still parse afterwards.

Usage:
    scripts/release/scrub_data.py [--check] [DATA_DIR]

DATA_DIR defaults to scripts/edit-distance/data. With --check, nothing is
written and the exit status is 1 if any file would change.
"""

import argparse
import json
import re
import sys
from pathlib import Path

GIT_KEY_LINE = re.compile(
    r'^[ \t]*"git_(?:commit|branch|status_porcelain)"[ \t]*:[ \t]*(?:"(?:[^"\\]|\\.)*"|null)[ \t]*(,?)[ \t]*\n',
    re.M,
)

TEXT_REPLACEMENTS = [
    # Absolute paths on the lab machines -> the environment variables the
    # competitor scripts use to locate their checkouts.
    (re.compile(r"/scratch/[A-Za-z0-9_.-]+/securED[A-Za-z0-9_.-]*/MP-SPDZ"), "$SECURED_ROOT/MP-SPDZ"),
    (re.compile(r"/scratch/[A-Za-z0-9_.-]+/securED"), "$SECURED_ROOT"),
    (re.compile(r"/scratch/[A-Za-z0-9_.-]+"), "$WORKDIR"),
    # Lab host names -> generic names.
    (re.compile(r"\b[a-z0-9-]+\.bu\.edu\b"), "control-host"),
    (re.compile(r"\b(?:blinky|inky|pinky|clyde)(?=[:\s,\"+])"), "node"),
]

SUFFIXES = {".json", ".jsonl", ".txt", ".csv"}


def drop_git_keys(text: str) -> str:
    """Delete runs of git_* key lines, keeping the surrounding JSON valid."""
    out = []
    pos = 0
    for run in _runs(text):
        start, end, last_had_comma = run
        chunk = text[pos:start]
        if not last_had_comma:
            # The run closed its object, so the line before it must lose its
            # trailing comma.
            chunk = re.sub(r",([ \t]*\n?)$", r"\1", chunk, count=1)
        out.append(chunk)
        pos = end
    out.append(text[pos:])
    return "".join(out)


def _runs(text: str):
    """Yield (start, end, last_line_had_comma) for maximal runs of git_* lines."""
    matches = list(GIT_KEY_LINE.finditer(text))
    i = 0
    while i < len(matches):
        start = matches[i].start()
        j = i
        while j + 1 < len(matches) and matches[j + 1].start() == matches[j].end():
            j += 1
        yield start, matches[j].end(), matches[j].group(1) == ","
        i = j + 1


def parses(text: str, jsonl: bool) -> bool:
    """True if text is JSON, JSON lines, or several concatenated JSON documents."""
    try:
        if jsonl:
            for line in text.splitlines():
                if line.strip():
                    json.loads(line)
            return True
        dec = json.JSONDecoder()
        idx, n = 0, len(text)
        while True:
            while idx < n and text[idx].isspace():
                idx += 1
            if idx >= n:
                return True
            _, idx = dec.raw_decode(text, idx)
    except ValueError:
        return False


def scrub(text: str) -> str:
    text = drop_git_keys(text)
    for pattern, repl in TEXT_REPLACEMENTS:
        text = pattern.sub(repl, text)
    return text


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("data_dir", nargs="?", default="scripts/edit-distance/data")
    ap.add_argument("--check", action="store_true", help="report files that would change; write nothing")
    args = ap.parse_args()

    root = Path(args.data_dir)
    if not root.is_dir():
        print(f"error: {root} is not a directory", file=sys.stderr)
        return 2

    changed, broken = [], []
    for path in sorted(p for p in root.rglob("*") if p.is_file() and p.suffix in SUFFIXES):
        before = path.read_text(errors="surrogateescape")
        after = scrub(before)
        if after == before:
            continue
        is_json = path.suffix in {".json", ".jsonl"}
        jsonl = path.suffix == ".jsonl"
        if is_json and parses(before, jsonl) and not parses(after, jsonl):
            broken.append(path)
            continue
        changed.append(path)
        if not args.check:
            path.write_text(after, errors="surrogateescape")

    verb = "would change" if args.check else "scrubbed"
    for p in changed:
        print(f"{verb}: {p}")
    for p in broken:
        print(f"SKIPPED (scrub would break JSON): {p}", file=sys.stderr)
    print(f"{len(changed)} file(s) {verb}, {len(broken)} skipped")
    if broken:
        return 3
    return 1 if (args.check and changed) else 0


if __name__ == "__main__":
    sys.exit(main())
