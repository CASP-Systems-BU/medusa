/**
 * @file test_distance_cost.cpp
 * @brief The Viper/Hydra selector: preconditions, monotonicity, and the measured grid.
 *
 * The selector is pure arithmetic over fitted coefficients -- it shares nothing
 * and talks to no one -- so this runs under any protocol and needs no engine.
 *
 * The last check is the interesting one. tests/data/distance_cost_cells.inc is
 * the measured (rows x columns x network x security) grid behind the paper's
 * phase diagram, emitted by the same script that emits the coefficients, so the
 * two can never disagree about which fit they describe. Scoring the selector
 * against it is the only test here that can catch a model that is
 * self-consistent and wrong.
 */

#include <cmath>
#include <cstdio>
#include <limits>
#include <vector>

#include "core/math/distance_cost.h"

using namespace cdough::math::distance;

// A cell whose two implementations landed within this factor of each other is a
// coin flip. Scoring anything on those would be measuring noise, so they are
// counted and skipped. Must match TIE_BAND in scripts/edit-distance/cost-model/fit.py.
static constexpr double TIE_BAND = 1.2;

// Fraction of non-tied measured cells the selector has to call correctly.
//
// Not 100%: the model is a handful of coefficients per implementation fit against
// a grid spanning four orders of magnitude in rows and two in columns, and it is
// meant to pick the right primitive, not to reproduce a runtime. This threshold is
// a regression guard -- it is set below the accuracy the current fit achieves so
// that an unrelated change cannot silently degrade it, and it should be raised
// whenever a better fit clears it by a comfortable margin.
//
// Raised from 0.75 when the floor and per-round local cost went into the model
// and the depth fit moved to a relative objective: the selector went from 79% to
// 90.4% on this grid, and 0.75 no longer guarded anything.
static constexpr double MIN_DECISION_ACCURACY = 0.85;

namespace {

struct MeasuredCell {
    SecurityModel security;
    double rtt_ms;
    double bandwidth_gbps;
    size_t rows;
    size_t cols;
    /** Measured Hydra/Viper runtime ratio; above 1 means Viper was faster. */
    double ratio;
    bool tie;
};

const std::vector<MeasuredCell>& measured_cells() {
    static const std::vector<MeasuredCell> cells = {
#include "../tests/data/distance_cost_cells.inc"
    };
    return cells;
}

int failures = 0;

void check(bool condition, const char* what) {
    if (!condition) {
        std::printf("  FAIL: %s\n", what);
        ++failures;
    }
}

EditDistanceImpl pick(size_t rows, size_t cols, double rtt_ms, double bandwidth_gbps,
                      SecurityModel security, size_t elt_bits = 0) {
    return select_edit_distance_impl({rows, cols, elt_bits}, {rtt_ms, bandwidth_gbps}, security);
}

/**
 * Preconditions of the kernels, which are checked before cost and are not
 * negotiable however fast a candidate looks.
 */
void test_feasibility() {
    std::printf("feasibility\n");

    // A query longer than the element it has to pack into rules out both packed
    // kernels, whatever the network says.
    check(pick(1, 128, 0.1, 25.0, SecurityModel::SemiHonest, 64) ==
              EditDistanceImpl::ViperSinglePair,
          "128 columns in a 64-bit element must fall through to the single-pair kernel");
    check(pick(1000, 200, 13.0, 12.0, SecurityModel::SemiHonest, 128) != EditDistanceImpl::Hydra,
          "Hydra cannot take a query wider than the element");

    // SPDZ2k authenticates inside a strictly wider share type and has nothing
    // past __int128_t, so 128-bit elements are out under malicious security.
    check(pick(10000, 128, 0.1, 25.0, SecurityModel::Malicious, 128) ==
              EditDistanceImpl::ViperSinglePair,
          "malicious security cannot carry a 128-bit element in either packed kernel");
    check(hydra_feasible({1, 64, 64}, SecurityModel::Malicious),
          "64 columns in a 64-bit element is the widest malicious cell, and is fine");

    // Memory: Viper spends one 128-bit label per input bit, so a batch that
    // cannot be shared out must not be recommended however fast it looks.
    const EditDistanceWorkload huge{100000000, 64, 64};
    check(estimate_viper(huge, {13.0, 12.0}, SecurityModel::SemiHonest, /*budget=*/128e9)
                  .feasible == false,
          "Viper over the memory budget must be reported infeasible");
    check(estimate_viper(huge, {13.0, 12.0}, SecurityModel::SemiHonest, /*budget=*/0).feasible,
          "a budget of 0 means unbounded");

    // An infeasible estimate has to be unusable, not merely expensive, or a
    // comparison against it would still pick it.
    check(std::isinf(estimate_hydra({1, 128, 64}, {13.0, 12.0}, SecurityModel::SemiHonest).seconds),
          "an infeasible estimate must cost infinity");
}

/**
 * The qualitative claims the appendix makes. These hold by construction if the
 * coefficients have the signs the structure says they should, which is exactly
 * why they are worth asserting: a refit that inverts one would break them.
 */
void test_monotonicity() {
    std::printf("monotonicity\n");

    // Hydra's round count is set by the query length, not the database, so more
    // rows can only ever help it. Once it wins, it keeps winning.
    for (size_t cols : {1, 8, 32, 64}) {
        bool hydra_seen = false;
        for (size_t rows : {1, 10, 100, 1000, 10000, 100000}) {
            const auto choice = pick(rows, cols, 13.0, 12.0, SecurityModel::SemiHonest);
            if (choice == EditDistanceImpl::Hydra) {
                hydra_seen = true;
            } else {
                check(!hydra_seen, "adding rows must never flip Hydra back to Viper");
            }
        }
    }

    // Latency is what Hydra pays and Viper does not, so a slower link can only
    // move the decision toward Viper.
    for (size_t rows : {1, 100, 10000}) {
        bool viper_seen = false;
        for (double rtt : {0.1, 1.0, 13.0, 40.0, 200.0}) {
            const auto choice = pick(rows, 8, rtt, 12.0, SecurityModel::SemiHonest);
            if (choice == EditDistanceImpl::Viper) {
                viper_seen = true;
            } else {
                check(!viper_seen, "raising the RTT must never flip Viper back to Hydra");
            }
        }
    }

    // Bandwidth is what Viper spends most of, so widening the link can only move
    // the decision toward Viper -- and squeezing it, toward Hydra.
    for (size_t rows : {1, 100, 10000}) {
        bool viper_seen = false;
        for (double gbps : {0.1, 1.0, 5.0, 12.0, 25.0}) {
            const auto choice = pick(rows, 8, 13.0, gbps, SecurityModel::SemiHonest);
            if (choice == EditDistanceImpl::Viper) {
                viper_seen = true;
            } else {
                check(!viper_seen, "widening the link must never flip Viper back to Hydra");
            }
        }
    }
}

/** The terms have to add up to the total, or `--explain` output is a fiction. */
void test_components() {
    std::printf("components\n");
    const auto cost = estimate_hydra({1000, 32, 32}, {13.0, 12.0}, SecurityModel::SemiHonest,
                                     CostComposition::Additive);
    const auto& hydra_coef = coefficients_for(EditDistanceImpl::Hydra, SecurityModel::SemiHonest);
    const double expected =
        hydra_coef.setup_s + cost.latency_s + std::max(cost.bandwidth_s, cost.compute_s);
    check(std::fabs(cost.seconds - expected) < 1e-9,
          "the additive composition must be the floor plus the sum of its reported terms");
    check(cost.bytes_mb > 0 && cost.depth > 0, "a feasible estimate must report its work");

    // A free network still costs the local work of issuing each round: the RTT
    // is only half of what a round trip costs, and on an unshaped link it is the
    // smaller half. Only the transfer term actually vanishes.
    const auto free_net =
        estimate_hydra({1000, 32, 32},
                       {0.0, std::numeric_limits<double>::infinity()}, SecurityModel::SemiHonest);
    check(free_net.bandwidth_s == 0.0,
          "an unshaped link must contribute no transfer time");
    check(free_net.latency_s > 0.0,
          "a zero-RTT link still pays the per-round local cost");
    check(std::fabs(free_net.latency_s - free_net.depth * hydra_coef.round_overhead_s) < 1e-9,
          "with no RTT the latency term must be exactly the per-round local cost");
}

/** Score the selector against every cell the cluster actually measured. */
void test_against_measured_grid() {
    std::printf("measured grid\n");
    size_t scored = 0, agreed = 0, ties = 0;

    for (const auto& cell : measured_cells()) {
        if (cell.tie) {
            ++ties;
            continue;
        }
        const auto choice =
            pick(cell.rows, cell.cols, cell.rtt_ms, cell.bandwidth_gbps, cell.security);
        // ratio > 1 means Viper was measured faster.
        const bool viper_won = cell.ratio > 1.0;
        const bool viper_picked = (choice != EditDistanceImpl::Hydra);
        ++scored;
        if (viper_won == viper_picked) {
            ++agreed;
        }
    }

    check(scored > 0, "the measured grid must not be empty; run generate_header.py");
    if (scored == 0) {
        return;
    }

    const double accuracy = static_cast<double>(agreed) / scored;
    std::printf("  %zu/%zu correct (%.1f%%), %zu ties skipped\n", agreed, scored, accuracy * 100,
                ties);
    check(accuracy >= MIN_DECISION_ACCURACY,
          "decision accuracy against the measured grid regressed below the threshold");
}

}  // namespace

int main() {
    test_feasibility();
    test_monotonicity();
    test_components();
    test_against_measured_grid();

    if (failures > 0) {
        std::printf("\n%d check(s) failed\n", failures);
        return 1;
    }
    std::printf("\nAll checks passed.\n");
    return 0;
}
