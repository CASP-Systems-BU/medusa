#!/usr/bin/env bash
# Set up the Mondal et al. stable-matching baseline (Figure 7) at a pinned commit, next to
# this repository:
#
#   <parent>/
#     <this-repo>/
#     OblivSM/      https://github.com/StableMatch/OblivSM  @ 31523230
#
# OblivSM packages Mondal et al.'s stable-matching circuits (the RAM-model construction the
# figure compares against is programs/oram.mpc) with a vendored MP-SPDZ 0.4.3 and a
# two-node driver. This is the layout run_oblivsm.py expects (override the location with
# $OBLIVSM_ROOT). Unlike SecurED it runs distributed: run it on node0, with node1 reachable
# by ssh and passwordless sudo on both nodes for the tc/netem WAN emulation.
#
# The script installs the build dependencies on this node, clones OblivSM, and runs its
# own preflight and build, which deploys the tree to node1 and builds MP-SPDZ on both nodes.
#
# Usage: scripts/edit-distance/competitors/setup_oblivsm.sh [--no-build]
set -euo pipefail

REPO=https://github.com/StableMatch/OblivSM.git
COMMIT=31523230ef543ca63c2cea64dda2e858026aa9be

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
ROOT="${OBLIVSM_ROOT:-$(dirname "$REPO_ROOT")/OblivSM}"
BUILD=1
[[ "${1:-}" == "--no-build" ]] && BUILD=0

echo "==== OblivSM baseline in $ROOT"

DEPS="automake build-essential clang cmake git libboost-dev libboost-filesystem-dev \
libboost-iostreams-dev libboost-thread-dev libgmp-dev libntl-dev libsodium-dev libssl-dev \
libtool python3 iproute2"
if command -v apt-get >/dev/null; then
    sudo apt-get update
    # shellcheck disable=SC2086
    sudo apt-get install -y $DEPS
fi

if [[ ! -d "$ROOT/.git" ]]; then
    git clone "$REPO" "$ROOT"
fi
git -C "$ROOT" fetch --quiet origin
git -C "$ROOT" checkout --quiet "$COMMIT"
echo "  $ROOT @ $(git -C "$ROOT" rev-parse --short HEAD)"

if [[ $BUILD == 1 ]]; then
    cd "$ROOT"
    if ssh -o BatchMode=yes node1 true 2>/dev/null && command -v apt-get >/dev/null; then
        # shellcheck disable=SC2029
        ssh node1 "sudo apt-get update && sudo apt-get install -y $DEPS"
    fi
    ./run.py --check
    ./run.py --setup-only
fi

echo "==== OblivSM ready. Run (from this repository's build/ directory):"
echo "  python3 ../scripts/edit-distance/competitors/run_oblivsm.py"
