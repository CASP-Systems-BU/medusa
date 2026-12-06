#!/usr/bin/env python3
"""Preference matrices derived from the Valentine pair, for the OblivSM circuits.

OblivSM's stable-matching circuits are handed preference matrices and compute no
distances, so tools/gen_inputs.py feeds them independent random permutations.
That is fine for comparing MP-SPDZ protocols against each other, and wrong for
the schema-matching figure: every one of the three matching loops there is
data-dependent -- Mondal's `while i < n**2` reveals a break condition each
iteration, and ours and Chothia's reveal an iteration count -- so the round
count the figure plots is a property of the *input* as much as of the protocol.
Ranking random permutations is not the same workload as ranking Valentine's
columns, whose preferences are strongly correlated (edit distance is symmetric,
so both sides rank on the same key and most columns have one obvious
counterpart). This module builds the baseline's inputs from the same names and
the same distances ed_valentine gives ours.

The derivation mirrors ed_valentine.cpp exactly:

  * the ground-truth (source_column, target_column) pairs are read from the
    pair's *_mapping.json in file order, and the first n are taken;
  * each name is upper-cased and truncated to min(L, len) characters, which is
    what encode_string_fixed does, so distances match the plaintext oracle the
    query checks itself against;
  * dist[j][k] is the Levenshtein distance between source j and target k.

Scores, not distances, are what the circuits read: every row is a permutation of
0..N-1 and higher is better (the circuits start at -1 and improve with `<`), so
each row is ranked by ascending distance, ties broken by index, and the best
counterparty scores N-1.

Padding
-------
lookup.mpc's masked-index reveal admits only power-of-two set sizes. The
comparison avoids padding by running at 32, the largest power of two the pair
holds outright, but a run at some other size can pad: give ``real`` and the
remaining participants are handed each other as a mutual first choice -- padding
suitor p ranks padding reviewer p top, and vice versa -- so they pair off in the
first round and add no proposals to the loop, while every real participant ranks
all padding last. The real block is then exactly Valentine's, which is the part
the comparison is about.
"""

import json
import os

# Anything involving a padding participant sorts after every real pair. The
# additive term keeps each row strictly ordered, which a permutation needs.
PAD_DISTANCE = 10_000


def read_matches(mapping_path):
    """Ground-truth (source_column, target_column) pairs, in file order."""
    with open(mapping_path, "r", encoding="utf-8") as f:
        doc = json.load(f)
    return [(m["source_column"], m["target_column"]) for m in doc["matches"]]


def encode(name, cap):
    """Upper-cased and truncated, as encode_string_fixed leaves it."""
    return name[:cap].upper()


def levenshtein(a, b):
    if a == b:
        return 0
    if not a:
        return len(b)
    if not b:
        return len(a)
    previous = list(range(len(b) + 1))
    for i, ca in enumerate(a, 1):
        current = [i]
        for j, cb in enumerate(b, 1):
            current.append(min(previous[j] + 1,        # deletion
                               current[j - 1] + 1,     # insertion
                               previous[j - 1] + (ca != cb)))
        previous = current
    return previous[-1]


def distance_matrix(mapping_path, n, cap):
    """dist[j][k] = Lev(source j, target k) over the first n correspondences."""
    matches = read_matches(mapping_path)
    if len(matches) < n:
        raise ValueError("requested n=%d but the pair has only %d correspondences"
                         % (n, len(matches)))
    sources = [encode(s, cap) for s, _ in matches[:n]]
    targets = [encode(t, cap) for _, t in matches[:n]]
    return [[levenshtein(s, t) for t in targets] for s in sources]


def _padded(dist, real, total):
    """Grow a real x real distance matrix to total x total.

    Padding pairs with itself on the diagonal and is worse than anything else
    off it, so the padding matches itself immediately and never proposes into
    the real block.
    """
    out = [[0] * total for _ in range(total)]
    for j in range(total):
        for k in range(total):
            if j < real and k < real:
                out[j][k] = dist[j][k]
            elif j >= real and k >= real:
                out[j][k] = 0 if j == k else PAD_DISTANCE + abs(j - k)
            else:
                out[j][k] = PAD_DISTANCE + max(j, k)
    return out


def _scores(row):
    """Rank one row of distances into a permutation of 0..len-1, higher better."""
    order = sorted(range(len(row)), key=lambda i: (row[i], i))
    scores = [0] * len(row)
    for rank, index in enumerate(order):
        scores[index] = len(row) - 1 - rank
    return scores


def preference_matrices(mapping_path, n, cap, real=None):
    """(suitor_prefs, reviewer_prefs) for n participants a side.

    ``real`` is how many of them are Valentine columns; the rest are padding
    (default: all of them are real). Row j of the suitor matrix is source j's
    scores over the targets, and row k of the reviewer matrix is target k's
    scores over the sources -- which is the orientation the circuits read, since
    they extract row m of the suitor matrix and column m of the reviewer one.
    """
    real = n if real is None else real
    dist = distance_matrix(mapping_path, real, cap)
    if real != n:
        dist = _padded(dist, real, n)
    suitors = [_scores(row) for row in dist]
    reviewers = [_scores([dist[j][k] for j in range(n)]) for k in range(n)]
    return suitors, reviewers


def write_inputs(mapping_path, n, out_dir, cap, real=None, parties=2):
    """Write Input-P<i>-0 for both parties; returns the paths, as gen_inputs does.

    Party 0 supplies the suitors' preferences and party 1 the reviewers'.
    """
    matrices = preference_matrices(mapping_path, n, cap, real)
    os.makedirs(out_dir, exist_ok=True)
    paths = []
    for party in range(parties):
        path = os.path.join(out_dir, "Input-P%d-0" % party)
        with open(path, "w", encoding="utf-8") as f:
            for row in matrices[min(party, 1)]:
                f.write(" ".join(map(str, row)))
                f.write("\n")
        paths.append(path)
    return paths


if __name__ == "__main__":
    import argparse

    p = argparse.ArgumentParser(description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("mapping", help="path to the pair's *_mapping.json")
    p.add_argument("--n", type=int, default=32, help="set size, padding included")
    p.add_argument("--real", type=int, default=32, help="Valentine columns a side")
    p.add_argument("--cap", type=int, default=45, help="name length cap (-L)")
    p.add_argument("--out-dir", default=".")
    args = p.parse_args()
    for written in write_inputs(args.mapping, args.n, args.out_dir, args.cap,
                                real=args.real):
        print("wrote", written)
