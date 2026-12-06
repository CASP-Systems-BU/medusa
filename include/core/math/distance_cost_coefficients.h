// GENERATED FILE -- DO NOT EDIT.
//
// Written by scripts/edit-distance/cost-model/generate_header.py from the fit in
// scripts/edit-distance/cost-model/fit.py. To change these numbers, measure more
// and refit; editing them here means the header and the data it claims to come
// from disagree, and nothing will tell you.
//
// Fit generated at : 2026-12-06T03:13:05.598545+00:00
// Composition      : additive
// Sources          : comm-malicious.json, comm-semihonest.json, time-grid.json,
//                    network-ladder.json
// Trained on       : bw5, lan, lat13, wan
// Validated on     : wan40x5 (never fit on)
// Figure (lan, wan): 125/140 cells picked right; selection error worst 8.50x,
//                    p90 1.03x
// Validation       : 14/18 cells picked right; selection error worst 3.80x, p90
//                    1.32x
// Median error     : 1.53x (ratio of predicted to measured runtime, all cells)

#pragma once

#include <limits>

namespace cdough::math::distance {

// The composition fit.py selected; see Composition in distance_cost.h.
inline constexpr CostComposition FITTED_COMPOSITION = CostComposition::Additive;

inline constexpr CostCoefficients SEMIHONEST_HYDRA = {
    /* bytes_setup */ 0.001921445125,
    /* bytes_linear */ 0.0005213146711,
    /* bytes_quadratic */ 8.48452717e-05,
    /* depth_setup */ 90.04961927,
    /* depth_per_col */ 29.351108,
    /* depth_per_mb */ 0.01582123109,
    /* setup_s */ 0.05117,
    /* round_overhead_s */ 0.0003056308674,
    /* throughput_mbps */ 104.5463288,
    /* link_efficiency */ 0.5,
    /* compute_basis */ static_cast<int>(CostComputeBasis::Bytes),
    /* compute_ops_per_s */ 13725241.18,
};

inline constexpr CostCoefficients SEMIHONEST_VIPER = {
    /* bytes_setup */ 0.02722414435,
    /* bytes_linear */ 0.03549865611,
    /* bytes_quadratic */ 0,
    /* depth_setup */ 0.1345866218,
    /* depth_per_col */ 0.02676701504,
    /* depth_per_mb */ 0.002276207928,
    /* setup_s */ 0.001707,
    /* round_overhead_s */ 0.004906239201,
    /* throughput_mbps */ 1177.057599,
    /* link_efficiency */ 0.3738282882,
    /* compute_basis */ static_cast<int>(CostComputeBasis::Bytes),
    /* compute_ops_per_s */ 9.996361775e+13,
};

// No linear byte term: the malicious table kernel stores the Myers state unpacked (SPDZ2k has
// no packed Boolean elements), so the per-iteration work is quadratic in the query length.
// Refit this one number if that kernel ever packs.
inline constexpr CostCoefficients MALICIOUS_HYDRA = {
    /* bytes_setup */ 0.2682234938,
    /* bytes_linear */ 0,
    /* bytes_quadratic */ 0.00527283266,
    /* depth_setup */ 123.2662547,
    /* depth_per_col */ 40.62128577,
    /* depth_per_mb */ 0.04985428891,
    /* setup_s */ 0.016554,
    /* round_overhead_s */ 0.0001577539364,
    /* throughput_mbps */ 260.8713697,
    /* link_efficiency */ 0.7068975598,
    /* compute_basis */ static_cast<int>(CostComputeBasis::Bytes),
    /* compute_ops_per_s */ 3835261.984,
};

inline constexpr CostCoefficients MALICIOUS_VIPER = {
    /* bytes_setup */ 1.013596418,
    /* bytes_linear */ 0.2463080712,
    /* bytes_quadratic */ 0.0001936168676,
    /* depth_setup */ 36.34525223,
    /* depth_per_col */ 0.6718581138,
    /* depth_per_mb */ 0.5249483372,
    /* setup_s */ 0.019633,
    /* round_overhead_s */ 0.002425938239,
    /* throughput_mbps */ 219.2382777,
    /* link_efficiency */ 0.5,
    /* compute_basis */ static_cast<int>(CostComputeBasis::Bytes),
    /* compute_ops_per_s */ 9.996361775e+13,
};

}  // namespace cdough::math::distance
