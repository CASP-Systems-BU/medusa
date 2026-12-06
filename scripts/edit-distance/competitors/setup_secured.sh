#!/usr/bin/env bash
# Set up the SecurED baseline (Figure 5) at pinned commits, next to this repository:
#
#   <parent>/
#     <this-repo>/
#     SecurED/
#       secure-edit-distance/   https://github.com/asu-crypto/secureED  @ 89257149
#       MP-SPDZ/                https://github.com/data61/MP-SPDZ       @ 3a0a7b1d (v0.4.2-16)
#
# This is the layout run_secured.py expects (override the location with $SECURED_ROOT).
# The script installs MP-SPDZ's build dependencies, clones both repositories at the
# commits we measured, and builds the MP-SPDZ virtual machines the comparison uses:
# yao-party.x and semi2k-party.x (semi-honest), real-bmr-party.x and Fake-Offline.x
# (malicious). run_secured.py would build them on first use as well; doing it here keeps
# the hour-long build out of the timed sweep.
#
# SecurED does not support distributed execution, so, following its own evaluation,
# run_secured.py runs both parties as two processes on ONE machine and emulates LAN and
# WAN with tc/netem on the loopback interface. It needs passwordless sudo for tc.
#
# Usage: scripts/edit-distance/competitors/setup_secured.sh [--no-build]
set -euo pipefail

SED_REPO=https://github.com/asu-crypto/secureED.git
SED_COMMIT=892571493029695ba9f83136478cc6d784c12beb
MPSPDZ_REPO=https://github.com/data61/MP-SPDZ.git
MPSPDZ_COMMIT=3a0a7b1d5e80e9f7e1b1ce76ae8b8a43931e80f4

HERE="$(cd "$(dirname "$0")" && pwd)"
REPO_ROOT="$(cd "$HERE/../../.." && pwd)"
ROOT="${SECURED_ROOT:-$(dirname "$REPO_ROOT")/SecurED}"
BUILD=1
[[ "${1:-}" == "--no-build" ]] && BUILD=0

echo "==== SecurED baseline in $ROOT"

if command -v apt-get >/dev/null; then
    sudo apt-get update
    sudo apt-get install -y automake build-essential clang cmake git libboost-dev \
        libboost-filesystem-dev libboost-iostreams-dev libboost-thread-dev libgmp-dev \
        libntl-dev libsodium-dev libssl-dev libtool python3 iproute2
fi

mkdir -p "$ROOT"
clone_at() {  # repo commit dir
    if [[ ! -d "$3/.git" ]]; then
        git clone "$1" "$3"
    fi
    git -C "$3" fetch --quiet origin
    git -C "$3" checkout --quiet "$2"
    echo "  $3 @ $(git -C "$3" rev-parse --short HEAD)"
}
clone_at "$SED_REPO" "$SED_COMMIT" "$ROOT/secure-edit-distance"
clone_at "$MPSPDZ_REPO" "$MPSPDZ_COMMIT" "$ROOT/MP-SPDZ"

if [[ $BUILD == 1 ]]; then
    cd "$ROOT/MP-SPDZ"
    # tldr.sh fetches and builds MP-SPDZ's own dependencies (mpir, libOTe, ...).
    bash Scripts/tldr.sh
    make -j"$(nproc)" yao-party.x semi2k-party.x real-bmr-party.x Fake-Offline.x
    [[ -f Player-Data/P0.pem ]] || bash Scripts/setup-ssl.sh 2
fi

echo "==== SecurED ready. Run (from this repository's build/ directory):"
echo "  python3 ../scripts/edit-distance/competitors/run_secured.py --security semihonest"
echo "  python3 ../scripts/edit-distance/competitors/run_secured.py --security malicious"
