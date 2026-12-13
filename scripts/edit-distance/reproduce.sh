#!/usr/bin/env bash
# One command per claim of the Medusa paper (USENIX Security '27).
#
#   scripts/edit-distance/reproduce.sh <quick|full> [C1|C2|C3|all|S1..S4|optional|plots]
#
# Without a claim, the paper's three main claims (C1-C3, same as "all") run, in order.
# The optional experiments S1-S4 (microbenchmarks and appendix results) run only when
# named, or all four with "optional".
#
# Run it on node0 of a two-node cluster (e.g. the CloudLab profile in cloudlab/), with
# node1 reachable over ssh; it creates and uses build/ itself. Each claim runs its
# measurement drivers, then redraws its figure (or prints its table) from what it measured.
#
# Nothing committed is overwritten. A run works on a copy of the committed data,
#   results/<tier>/data/       seeded from scripts/edit-distance/data, then overwritten by
#                              whatever the claim re-measures
#   results/<tier>/figures/    the regenerated figures
#   results/<tier>/logs/       one log per claim
# so the paper's figures can be compared side by side with the new ones
# (scripts/edit-distance/<dir>/<dir>.pdf are the committed versions).
#
# Tiers:
#   full   the paper's grids and repetitions (5 per configuration; 3 for the ablation;
#          1 for SecurED, whose runs are deterministic).
#   quick  a reduced grid with one repetition per configuration, a few hours in total,
#          which still shows every trend the claim states (see ARTIFACT.md for the grids).
#
# Main claims (see ARTIFACT.md for expected runtimes and tolerances):
#   C1  Fig. 5   Medusa-Viper vs. SecurED (GC and SS), semi-honest and malicious, LAN/WAN
#   C2  Fig. 7   schema matching vs. Chothia et al. and Mondal et al.
#   C3  Fig. 8   imputation: amortized cost falls as the candidate set grows
# Optional experiments:
#   S1  Fig. 6   Medusa vs. the DP and Myers baselines
#   S2  Table 2  ablation (Appendix C): each optimization's contribution
#   S3  Fig. 9   Medusa-Viper/Medusa-Hydra trade-off and cost-model accuracy
#   S4  Table 3  end-to-end workloads
#   plots        only redraw every figure from results/<tier>/data
#
# Environment: NODES (default "node0 node1"); SECURED_ROOT and OBLIVSM_ROOT locate the
# baselines (default: siblings of this repository, set up by competitors/setup_*.sh). A
# claim whose baseline is not set up runs Medusa's half and says what it skipped.
set -uo pipefail
unset CDPATH

usage() { sed -n '2,/^set -uo/p' "$0" | sed '$d' | sed 's/^# \{0,1\}//'; exit 1; }
[[ $# -eq 1 || $# -eq 2 ]] || usage
TIER=$1; CLAIM=${2:-all}
[[ $TIER == quick || $TIER == full ]] || usage

REPO_ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)"
ED="$REPO_ROOT/scripts/edit-distance"
OUT="$REPO_ROOT/results/$TIER"
BUILD="$REPO_ROOT/build"
BUILD_COMM="$REPO_ROOT/build-comm"   # communication counters reconfigure CMake; keep apart
NODES="${NODES:-node0 node1}"
SECURED_ROOT="${SECURED_ROOT:-$(dirname "$REPO_ROOT")/SecurED}"
OBLIVSM_ROOT="${OBLIVSM_ROOT:-$(dirname "$REPO_ROOT")/OblivSM}"

mkdir -p "$OUT/logs" "$OUT/figures" "$BUILD" "$BUILD_COMM"
if [[ ! -d "$OUT/data" ]]; then
    cp -r "$ED/data" "$OUT/data"
fi
export ED_DATA_ROOT="$OUT/data" ED_FIGURE_DIR="$OUT/figures" MPLBACKEND=Agg
if [[ $TIER == quick ]]; then
    export ED_REPS=1
fi

log() { echo "[$(date '+%F %T')] $*"; }
step() {  # step <dir> <command...>: run in <dir>, report and keep going on failure
    local dir=$1; shift
    log ">> (in ${dir#"$REPO_ROOT"/}) $*"
    (cd "$dir" && "$@") || log "!! failed (exit $?): $*"
}
py() { python3 -u "$@"; }

# Every sweep turns its own WAN emulation on and off; this is the backstop if one is killed.
cleanup() {
    (cd "$REPO_ROOT/scripts/profiling/comm" && ./cluster-wan-sim.sh off ${NODES#node0} \
        >/dev/null 2>&1) || true
}
trap cleanup EXIT

claim_C1() {
    if [[ $TIER == quick ]]; then export ED_SIZES=1000; fi
    step "$BUILD" py "$ED/vector-comparison/run_semihonest.py"
    step "$BUILD" py "$ED/vector-comparison/run_malicious.py"
    step "$BUILD_COMM" py "$ED/vector-comparison/estimate.py"
    if [[ -d "$SECURED_ROOT/MP-SPDZ" ]]; then
        # One run per configuration in both tiers: SecurED's runs are deterministic to
        # within 0.1%, and its secret-sharing WAN runs take 35 min to 2.4 h each.
        local ns=(); [[ $TIER == quick ]] && ns=(--ns 1000)
        step "$BUILD" env SECURED_ROOT="$SECURED_ROOT" SED_REPEATS=1 \
            py "$ED/competitors/run_secured.py" --security semihonest "${ns[@]}"
        step "$BUILD" env SECURED_ROOT="$SECURED_ROOT" SED_REPEATS=1 \
            py "$ED/competitors/run_secured.py" --security malicious "${ns[@]}"
    else
        log "SecurED not set up at $SECURED_ROOT (competitors/setup_secured.sh);" \
            "plotting against the committed SecurED numbers"
    fi
    unset ED_SIZES
    step "$REPO_ROOT" py "$ED/vector-comparison/plot.py"
}

claim_C2() {
    step "$BUILD" py "$ED/schema-matching/run.py"
    step "$BUILD_COMM" py "$ED/schema-matching/estimate.py"
    if [[ -d "$OBLIVSM_ROOT" ]]; then
        local args=(); [[ $TIER == quick ]] && args=(--programs oram --repeat 1)
        step "$BUILD" env OBLIVSM_ROOT="$OBLIVSM_ROOT" \
            py "$ED/competitors/run_oblivsm.py" "${args[@]}"
    else
        log "OblivSM not set up at $OBLIVSM_ROOT (competitors/setup_oblivsm.sh);" \
            "plotting against the committed Mondal et al. numbers"
    fi
    step "$REPO_ROOT" py "$ED/schema-matching/plot.py"
}

claim_C3() {
    if [[ $TIER == quick ]]; then export ED_RECORDS=125,1000; fi
    step "$BUILD" py "$ED/imputation/run.py"
    step "$BUILD_COMM" py "$ED/imputation/estimate.py"
    unset ED_RECORDS
    step "$REPO_ROOT" py "$ED/imputation/plot.py"
}

claim_S1() {
    if [[ $TIER == quick ]]; then export ED_SIZES=25,50 ED_COLS=1,2; fi
    step "$BUILD" py "$ED/baseline-comparison/run_vector.py"
    step "$BUILD" py "$ED/baseline-comparison/run_table.py"
    step "$BUILD_COMM" py "$ED/baseline-comparison/estimate.py"
    unset ED_SIZES ED_COLS
    step "$REPO_ROOT" py "$ED/baseline-comparison/plot.py"
}

claim_S2() {
    # The WAN rows of the Boolean baselines take hours each (one 13 ms round trip per
    # round, 10^5 rounds); the quick tier measures LAN, plus every row's round count.
    local args=(); [[ $TIER == quick ]] && args=(--networks lan --reps 1)
    for kernel in viper hydra; do
        step "$BUILD_COMM" py "$ED/ablation/measure_additive_comm.py" --kernel "$kernel"
        step "$BUILD" py "$ED/ablation/run_additive.py" --kernel "$kernel" "${args[@]}"
    done
    step "$REPO_ROOT" py "$ED/ablation/table.py"
}

claim_S3() {
    local grid=()
    if [[ $TIER == quick ]]; then grid=(--rows 1 100 10000 --cols 8 64); fi
    step "$BUILD_COMM" py "$ED/size-comparison/run_comm.py" "${grid[@]}"
    for security in semihonest malicious; do
        step "$BUILD" py "$ED/size-comparison/run_time.py" --security "$security" "${grid[@]}"
    done
    if [[ $TIER == full ]]; then
        # The cost model's training profiles (13 ms at 25 Gbps, 0.1 ms at 5 Gbps) and the
        # held-out validation network (40 ms at 5 Gbps).
        for security in semihonest malicious; do
            step "$BUILD" py "$ED/size-comparison/run_network.py" --security "$security"
        done
    fi
    step "$REPO_ROOT" py "$ED/cost-model/fit.py" --report
    step "$REPO_ROOT" py "$ED/size-comparison/plot.py"
}

claim_S4() {
    local args=()
    [[ $TIER == quick ]] && args=(--dataset idash --dataset valentine)
    step "$BUILD" py "$ED/main/run.py" "${args[@]}"
    log "Table 3 numbers: $ED_DATA_ROOT/main/main.json"
}

claim_plots() {
    step "$REPO_ROOT" py "$ED/plot_master.py"
    step "$REPO_ROOT" py "$ED/ablation/table.py"
}

run_claim() {
    local c=$1
    declare -F "claim_$c" >/dev/null || { echo "unknown claim: $c"; usage; }
    log "==== $c ($TIER) -> $OUT/logs/$c.log"
    "claim_$c" 2>&1 | tee "$OUT/logs/$c.log"
}

if [[ $CLAIM == all ]]; then
    for c in C1 C2 C3; do run_claim "$c"; done
elif [[ $CLAIM == optional ]]; then
    for c in S1 S2 S3 S4; do run_claim "$c"; done
else
    run_claim "$CLAIM"
fi
log "Done. Figures: $OUT/figures   Data: $OUT/data   Logs: $OUT/logs"
