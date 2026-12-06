#pragma once

/**
 * @file distance_cost.h
 * @brief Which edit-distance primitive to use, from the input shape and the network.
 *
 * Medusa-Hydra (levenshtein_distance over a table) and Medusa-Viper
 * (levenshtein_distance_batched over Yao-shared vectors) answer the same query
 * and neither dominates. Hydra's round count is set by the query length and not
 * by the database, so it is nearly flat in the number of rows and wins on many
 * short records; Viper streams garbled tables and barely notices latency, so it
 * wins on few long sequences and on slow networks. Where they cross depends on
 * the shape, the security model, and the link -- see the appendix of the paper,
 * and scripts/edit-distance/size-comparison/ for the measurements.
 *
 * This header estimates both and picks. It follows the pattern
 * BSharedVector::binary_adder already uses to choose between the ripple-carry
 * and parallel-prefix adders: read the latency and bandwidth off the
 * communicator, model each candidate, take the cheaper. The coefficients come
 * from scripts/edit-distance/cost-model/, fit against measured runtimes and
 * emitted into distance_cost_coefficients.h.
 *
 * Feasibility is checked before cost. The kernels have hard preconditions -- a
 * query has to fit inside one element, and SPDZ2k cannot carry an element wider
 * than 64 bits -- and a cost comparison between two candidates is meaningless
 * when one of them cannot run.
 */

#include <algorithm>
#include <cstddef>
#include <limits>

namespace cdough::math::distance {

/** @brief Which primitive answers the query. */
enum class EditDistanceImpl {
    /** Table/query: levenshtein_distance(table, query). Round-cheap, byte-cheap,
     *  flat in the number of rows. */
    Hydra,
    /** Batched vector/vector: levenshtein_distance_batched(A, B). Latency-blind,
     *  byte-heavy, linear in the number of rows. */
    Viper,
    /** One pair at a time: levenshtein_distance(x, y). The only kernel with no
     *  ceiling on the sequence length, since it spreads the Myers state over
     *  ceil(m / elt_bits) words instead of packing it into one. */
    ViperSinglePair,
};

enum class SecurityModel { SemiHonest, Malicious };

/** @brief How the latency, bandwidth and compute terms combine. Fit, not assumed. */
enum class CostComposition {
    /** Round trips serialize against the transfer; the transfer runs at
     *  whichever of the link and the CPU is slower. */
    Additive,
    /** Everything overlaps and the slowest resource sets the pace. */
    Max,
};

/**
 * @brief Fitted description of one implementation under one security model.
 *
 * Mirrors model.Coefficients on the Python side field for field, in the order
 * generate_header.py emits them. See scripts/edit-distance/cost-model/model.py
 * for what each term corresponds to in the kernels.
 */
struct CostCoefficients {
    double bytes_setup;         // MB, constant
    double bytes_linear;        // MB per rows*cols, at 32-bit elements
    double bytes_quadratic;     // MB per rows*cols^2, at 32-bit elements
    double depth_setup;         // round trips, constant
    double depth_per_col;       // round trips per column
    double depth_per_mb;        // round trips per MB, for interactive checks
    double setup_s;             // seconds, fixed per-run floor
    double round_overhead_s;    // seconds of local work per round, on top of the RTT
    double throughput_mbps;     // ceiling on how fast bytes become time
    double link_efficiency;     // fraction of nominal bandwidth actually achieved
    int compute_basis;          // CostComputeBasis; how compute time is charged
    double compute_ops_per_s;   // bit-ops/s, used when compute_basis is Work
};

/** @brief How compute time is charged; mirrors model.Coefficients.compute_basis. */
enum class CostComputeBasis : int {
    /** Per megabyte, via `throughput_mbps`. */
    Bytes = 0,
    /** Per rows*cols*width bit-operation, via `compute_ops_per_s`. */
    Work = 1,
    /** No compute term. */
    None = 2,
};

/** @brief The link, as the model sees it. */
struct NetworkProfile {
    /**
     * Per-round latency in milliseconds -- the same quantity `-l` supplies and
     * BSharedVector::model_rca multiplies its round count by. Note that
     * scripts/profiling/comm/wan-sim.py's LATENCY is per *link*, so a 6.5 ms setting there
     * is 13 ms here.
     */
    double rtt_ms = 0.0;

    /** Bandwidth cap in Gbps; infinite means an unshaped link. */
    double bandwidth_gbps = std::numeric_limits<double>::infinity();

    /**
     * @brief Read the profile the runtime was told about.
     *
     * `-l` and `-w` default to 0 and infinity, i.e. a free network. That is the
     * right default for a selector: with no latency and no bandwidth limit the
     * decision falls through to the compute term, which is what actually
     * separates the two implementations on an unloaded machine.
     */
    template <typename Eng>
    static NetworkProfile from(Eng& engine) {
        return {engine.comm0()->getLatency(), engine.comm0()->getBandwidth()};
    }
};

/** @brief The query being costed. */
struct EditDistanceWorkload {
    size_t rows = 1;
    size_t cols = 1;
    /** Share element width in bits; 0 means "narrowest that holds the query". */
    size_t elt_bits = 0;

    size_t width() const {
        if (elt_bits != 0) {
            return elt_bits;
        }
        if (cols <= 32) return 32;
        if (cols <= 64) return 64;
        return 128;
    }
};

/** @brief An estimate, with its terms kept apart so a decision can be explained. */
struct CostEstimate {
    double seconds = 0;
    double latency_s = 0;
    double bandwidth_s = 0;
    double compute_s = 0;
    double depth = 0;
    double bytes_mb = 0;
    /** False when the kernel cannot run this workload at all; `seconds` is then
     *  infinite and the estimate carries no information beyond that. */
    bool feasible = true;
};

/** Element width beyond which SPDZ2k has nothing to authenticate inside: it
 *  wraps a k-bit value in a strictly wider share type, and __int128_t is the
 *  widest type there is. */
inline constexpr size_t SPDZ2K_MAX_ELEMENT_BITS = 64;

/** Bytes of Yao label material per input bit: one 128-bit label. */
inline constexpr size_t YAO_BYTES_PER_INPUT_BIT = 16;

/** Element width the byte coefficients are expressed at. */
inline constexpr double REFERENCE_ELEMENT_BITS = 32.0;

}  // namespace cdough::math::distance

#include "core/math/distance_cost_coefficients.h"

namespace cdough::math::distance {

/** @brief The security model this binary was compiled for. */
inline constexpr SecurityModel compiled_security_model() {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    return SecurityModel::Malicious;
#else
    return SecurityModel::SemiHonest;
#endif
}

/** @brief Megabytes both parties put on the wire for this workload. */
inline double cost_bytes_mb(const CostCoefficients& c, const EditDistanceWorkload& w) {
    const double scale = w.width() / REFERENCE_ELEMENT_BITS;
    const double rc = static_cast<double>(w.rows) * static_cast<double>(w.cols);
    return c.bytes_setup + (c.bytes_linear * rc + c.bytes_quadratic * rc * w.cols) * scale;
}

/**
 * @brief Round trips on the critical path.
 *
 * Not the `rounds` RunTime::print_communicator_statistics sums over threads:
 * that counts round-trip work, and multiplying it by an RTT overpredicts
 * measured runtimes by orders of magnitude. This is the serialized depth.
 */
inline double cost_depth(const CostCoefficients& c, const EditDistanceWorkload& w,
                         double megabytes) {
    return c.depth_setup + c.depth_per_col * w.cols + c.depth_per_mb * megabytes;
}

/** @brief Cost one implementation, given its coefficients. */
inline CostEstimate estimate_cost(const CostCoefficients& c, const EditDistanceWorkload& w,
                                  const NetworkProfile& net,
                                  CostComposition composition = FITTED_COMPOSITION) {
    CostEstimate out;
    out.bytes_mb = cost_bytes_mb(c, w);
    out.depth = cost_depth(c, w, out.bytes_mb);

    // Each round costs the round trip plus the local work it takes to issue;
    // on an unshaped link the second term is the whole of it.
    out.latency_s = out.depth * (net.rtt_ms / 1000.0 + c.round_overhead_s);

    // Gbps to MB/s, then the share of it the protocol actually achieves.
    const double capacity = net.bandwidth_gbps * (1e9 / 8.0 / 1e6) * c.link_efficiency;
    out.bandwidth_s = capacity > 0 ? out.bytes_mb / capacity : std::numeric_limits<double>::infinity();

    switch (static_cast<CostComputeBasis>(c.compute_basis)) {
        case CostComputeBasis::None:
            out.compute_s = 0.0;
            break;
        case CostComputeBasis::Work: {
            const double work = static_cast<double>(w.rows) * static_cast<double>(w.cols) *
                                static_cast<double>(w.width());
            out.compute_s = c.compute_ops_per_s > 0
                                ? work / c.compute_ops_per_s
                                : std::numeric_limits<double>::infinity();
            break;
        }
        default:
            out.compute_s = c.throughput_mbps > 0 ? out.bytes_mb / c.throughput_mbps
                                                  : std::numeric_limits<double>::infinity();
            break;
    }

    // The floor sits outside the composition: process start and input sharing
    // overlap with neither the round trips nor the transfer.
    out.seconds = c.setup_s + (composition == CostComposition::Additive
                                   ? out.latency_s + std::max(out.bandwidth_s, out.compute_s)
                                   : std::max(out.latency_s,
                                              std::max(out.bandwidth_s, out.compute_s)));
    return out;
}

inline const CostCoefficients& coefficients_for(EditDistanceImpl impl, SecurityModel security) {
    const bool malicious = (security == SecurityModel::Malicious);
    if (impl == EditDistanceImpl::Hydra) {
        return malicious ? MALICIOUS_HYDRA : SEMIHONEST_HYDRA;
    }
    return malicious ? MALICIOUS_VIPER : SEMIHONEST_VIPER;
}

/**
 * @brief Can Hydra run this workload?
 *
 * The packed kernel keeps a row's whole Myers state in one element and indexes
 * it with `num_cols % B`, so the query has to fit the element width. Under
 * malicious security the element cannot exceed 64 bits.
 */
inline bool hydra_feasible(const EditDistanceWorkload& w, SecurityModel security) {
    if (w.cols > w.width()) {
        return false;
    }
    return !(security == SecurityModel::Malicious && w.width() > SPDZ2K_MAX_ELEMENT_BITS);
}

/**
 * @brief Can the batched Yao kernel run this workload?
 *
 * It asserts `max_m <= B_bits`: one word per lane, so the same ceiling applies.
 */
inline bool viper_batched_feasible(const EditDistanceWorkload& w, SecurityModel security) {
    return hydra_feasible(w, security);
}

/**
 * @brief Bytes of Yao input labels alone, one 128-bit label per bit.
 *
 * The same expression as max_rows() in size_comparison_common.py. Working state
 * is a multiple of this, so it is a floor on what the configuration needs, and a
 * workload that cannot fit should not be recommended however fast it looks.
 */
inline double viper_input_bytes(const EditDistanceWorkload& w) {
    return static_cast<double>(w.rows) * w.cols * w.width() * YAO_BYTES_PER_INPUT_BIT;
}

inline CostEstimate estimate_hydra(const EditDistanceWorkload& w, const NetworkProfile& net,
                                   SecurityModel security = compiled_security_model(),
                                   CostComposition composition = FITTED_COMPOSITION) {
    if (!hydra_feasible(w, security)) {
        return {std::numeric_limits<double>::infinity(), 0, 0, 0, 0, 0, false};
    }
    return estimate_cost(coefficients_for(EditDistanceImpl::Hydra, security), w, net, composition);
}

inline CostEstimate estimate_viper(const EditDistanceWorkload& w, const NetworkProfile& net,
                                   SecurityModel security = compiled_security_model(),
                                   double memory_budget_bytes = 0,
                                   CostComposition composition = FITTED_COMPOSITION) {
    if (!viper_batched_feasible(w, security) ||
        (memory_budget_bytes > 0 && viper_input_bytes(w) > memory_budget_bytes)) {
        return {std::numeric_limits<double>::infinity(), 0, 0, 0, 0, 0, false};
    }
    return estimate_cost(coefficients_for(EditDistanceImpl::Viper, security), w, net, composition);
}

/**
 * @brief Which primitive to use for this workload on this network.
 *
 * When neither packed kernel can take the query -- it is longer than the widest
 * element, or wider than SPDZ2k can authenticate -- the answer is
 * ViperSinglePair, which spreads the Myers state over as many words as it needs
 * and is the only kernel without a length ceiling. Otherwise the two estimates
 * are compared and the cheaper wins.
 *
 * `memory_budget_bytes` of 0 means unbounded; pass one to keep a configuration
 * whose Yao input labels will not fit from being recommended.
 */
inline EditDistanceImpl select_edit_distance_impl(
    const EditDistanceWorkload& w, const NetworkProfile& net,
    SecurityModel security = compiled_security_model(), double memory_budget_bytes = 0,
    CostComposition composition = FITTED_COMPOSITION) {
    const auto hydra = estimate_hydra(w, net, security, composition);
    const auto viper = estimate_viper(w, net, security, memory_budget_bytes, composition);

    if (!hydra.feasible && !viper.feasible) {
        return EditDistanceImpl::ViperSinglePair;
    }
    if (!viper.feasible) {
        return EditDistanceImpl::Hydra;
    }
    if (!hydra.feasible) {
        return EditDistanceImpl::Viper;
    }
    return hydra.seconds <= viper.seconds ? EditDistanceImpl::Hydra : EditDistanceImpl::Viper;
}

inline const char* to_string(EditDistanceImpl impl) {
    switch (impl) {
        case EditDistanceImpl::Hydra:
            return "Medusa-Hydra (table/query)";
        case EditDistanceImpl::Viper:
            return "Medusa-Viper (batched vector/vector)";
        default:
            return "Medusa-Viper (single pair)";
    }
}

}  // namespace cdough::math::distance
