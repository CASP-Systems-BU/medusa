#!/usr/bin/env bash
#
# Every measurement behind the two size-comparison figures, in one unattended
# run.
#
# Set LADDER=1 to also run the network ladder that the cost model is fit against
# (run_network.py). It is off by default because it measures something else: the
# figures need the full grid on the two real networks, the cost model needs a few
# cells on several emulated ones.

set -u -o pipefail
# Every `cd` here is load-bearing and several are inside $(...). A CDPATH
# inherited from the environment would both resolve them somewhere else and
# print the destination into the substitution.
unset CDPATH

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../../.." && pwd)"
BUILD_DIR="$REPO_ROOT/build"
SWEEP_DIR="$REPO_ROOT/scripts/edit-distance/size-comparison"
NODES="${NODES:-node0 node1}"
LADDER="${LADDER:-0}"

started_at=$(date +%s)

log() { echo "[$(date '+%F %T')] $*"; }

phase() {
    local name="$1"; shift
    local t0
    t0=$(date +%s)
    log "=== BEGIN $name ==="
    # A failing phase must not take the rest of the run down with it: the later
    # phases are independent measurements, and a partial grid still plots.
    local status=0
    "$@" || status=$?
    local mins=$(( ($(date +%s) - t0) / 60 ))
    if [ "$status" -eq 0 ]; then
        log "=== END $name (ok, ${mins} min) ==="
    else
        log "=== END $name (FAILED, exit ${status}, ${mins} min) ==="
    fi
}

cleanup() {
    log "Cleaning up"
    # run_comm.py builds with -DPRINT_COMMUNICATOR_STATISTICS and clears it in a
    # finally block, but a hard kill skips that, and run_experiment.py never
    # passes -DEXTRA -- so a stale value would silently stay on for every later
    # build. Clear it unconditionally.
    (cd "$BUILD_DIR" && cmake .. -DEXTRA= >/dev/null 2>&1) || true
    # Likewise the WAN simulation: run_experiment.py disables it in its own
    # finally, which a kill during a WAN sweep would skip, leaving 6.5 ms of
    # netem latency on the cluster interfaces for whoever logs in next.
    (cd "$REPO_ROOT/scripts/profiling/comm" && ./cluster-wan-sim.sh off $NODES >/dev/null 2>&1) || true
    log "Total elapsed: $(( ($(date +%s) - started_at) / 3600 )) h"
}

trap cleanup EXIT
trap 'log "Interrupted; shutting down"; exit 143' INT TERM

log "Repo root : $REPO_ROOT"
log "Build dir : $BUILD_DIR"
log "Nodes     : $NODES"
echo

# 1. Communication. Local MPI, one repetition per configuration (both counts are
#    deterministic), and it reconfigures CMake itself.
phase "run_comm.py (rounds + bandwidth, both security models)" \
    python3 -u "$SWEEP_DIR/run_comm.py"

# 2 & 3. Runtime grid. run_experiment.py resolves its build directory relative to
#    the working directory, so these run from build/. Semi-honest first: it is
#    the cheap half, so an interrupted run still leaves two finished panels.
mkdir -p "$BUILD_DIR"
cd "$BUILD_DIR" || exit 1

# Both security models sweep the same grid now; the wide-column row cap in
# size_comparison_common.py is what keeps the malicious half affordable, so
# neither phase needs an extra hand-written slice.
phase "run_time.py (semi-honest, LAN + WAN)" \
    python3 -u "$SWEEP_DIR/run_time.py" --security semihonest

phase "run_time.py (malicious, LAN + WAN)" \
    python3 -u "$SWEEP_DIR/run_time.py" --security malicious

# 4 & 5. Network ladder for the cost model, opt-in. Semi-honest first for the
#    same reason as above. Each phase reshapes the cluster's netem per profile
#    and run_experiment.py turns it off again after each configuration; the
#    cleanup trap is the backstop if one is killed mid-profile.
if [ "$LADDER" != "0" ]; then
    phase "run_network.py (semi-honest, network ladder)" \
        python3 -u "$SWEEP_DIR/run_network.py" --security semihonest

    phase "run_network.py (malicious, network ladder)" \
        python3 -u "$SWEEP_DIR/run_network.py" --security malicious
fi

# 6. Figures. Skips whichever figure has no data, so this is safe even if a
#    phase above failed.
cd "$REPO_ROOT" || exit 1
phase "plot.py (both figures)" \
    env MPLBACKEND=Agg python3 -u "$SWEEP_DIR/plot.py"

log "All phases finished."
