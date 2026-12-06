#!/usr/bin/env bash
#
# Export a clean, history-free snapshot of a commit for the public Medusa
# repository and its Zenodo archive.
#
# The snapshot is the commit's tree as produced by `git archive`, so paths
# marked `export-ignore` in .gitattributes (internal notes, raw logs) are left
# out and uncommitted changes are never included. Before exporting, the script
# refuses to continue if the committed measurement data still carries
# environment metadata (see scrub_data.py).
#
# Usage:
#   scripts/release/make_snapshot.sh <output-dir> [<commit>=HEAD]
#
# The output directory must not exist. Nothing in this repository is modified,
# and no git repository is created in the output: initialise, commit, and push
# the public repository yourself.

set -euo pipefail

if [[ $# -lt 1 || $# -gt 2 ]]; then
    echo "usage: $0 <output-dir> [<commit>=HEAD]" >&2
    exit 2
fi

out=$1
rev=${2:-HEAD}
repo=$(git rev-parse --show-toplevel)
cd "$repo"

if [[ -e "$out" ]]; then
    echo "error: $out already exists" >&2
    exit 1
fi

commit=$(git rev-parse --verify "$rev^{commit}")

if [[ -n "$(git status --porcelain)" ]]; then
    echo "warning: the working tree has uncommitted changes; they are NOT part of the snapshot of $commit" >&2
fi

# Release metadata must be filled in.
for f in CITATION.cff .zenodo.json; do
    if git show "$commit:$f" 2>/dev/null | grep -q 'TODO'; then
        echo "error: $f in $commit still contains TODO placeholders (authors, repository URL)." >&2
        exit 1
    fi
done

# Check the committed data, not the working tree.
tmp=$(mktemp -d)
trap 'rm -rf "$tmp"' EXIT
git archive "$commit" scripts/edit-distance/data | tar -x -C "$tmp"
if ! python3 -I scripts/release/scrub_data.py --check "$tmp/scripts/edit-distance/data" >/dev/null; then
    echo "error: committed data in $commit still contains environment metadata." >&2
    echo "       Run scripts/release/scrub_data.py, commit the result, and retry." >&2
    exit 1
fi

mkdir -p "$out"
git archive --format=tar "$commit" | tar -x -C "$out"

echo "Snapshot of $commit written to $out ($(find "$out" -type f | wc -l | tr -d ' ') files)."
echo "Excluded by export-ignore:"
git check-attr export-ignore -- $(git ls-tree -r --name-only "$commit") 2>/dev/null \
    | awk -F': ' '$3 == "set" {print "  " $1}' | sed -E 's#(/logs/).*#\1...#' | sort -u
