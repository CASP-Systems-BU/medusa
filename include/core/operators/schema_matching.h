#pragma once

/**
 * @file schema_matching.h
 * @brief Oblivious schema matching via MPC Levenshtein distance and tabular stable matching.
 */

#include <cassert>
#include <stdexcept>
#include <string>
#include <utility>
#include <vector>

#include "core/containers/a_shared_vector.h"
#include "core/containers/b_shared_vector.h"
#include "core/containers/tabular/encoded_table.h"
#include "core/math/distance.h"
#include "core/operators/common.h"
#include "core/operators/sorting.h"

// Garbled circuits exist only in the two-party protocols (semi-honest Beaver, and SPDZ2k with
// authenticated garbling). Under the plaintext builds the round/bandwidth estimators compile, the
// distance matrix has to come from the table/query Boolean kernel instead. (Under SPDZ2k the two
// baselines also run through their edaBits variants below, whichever kernel computed it.)
#if defined(MPC_PROTOCOL_PLAINTEXT_ONE) || defined(MPC_PROTOCOL_DUMMY_ZERO)
#define SCHEMA_MATCHING_NO_YAO
#endif

namespace cdough::operators {

/**
 * @brief When the vector stable-matching protocol opens its termination bit (Protocol 4, step 5f).
 *
 * The number of rounds t until no proposal is rejected depends on the preferences, so opening the
 * termination bit after every round reveals t. The schedule bounds that leakage L_sched(t):
 *
 *   EveryRound   open after every round: reveals t (at most log2(n(n-1)/2 + 1) bits)
 *   PowersOfTwo  open only after rounds 1, 2, 4, 8, ...: reveals only ceil(log2 t)
 *   Fixed        never open; run the worst case n(n-1)/2 + 1 rounds: reveals nothing
 *
 * Rounds after convergence are no-ops (no proposal is rejected, so the state does not change),
 * so every schedule returns the same matching; they trade rounds for leakage.
 */
enum class TerminationSchedule : int { EveryRound = 0, PowersOfTwo = 1, Fixed = 2 };

inline const char* to_string(TerminationSchedule s) {
    switch (s) {
        case TerminationSchedule::EveryRound:
            return "every-round";
        case TerminationSchedule::PowersOfTwo:
            return "powers-of-two";
        case TerminationSchedule::Fixed:
            return "fixed";
    }
    return "?";
}

/** @brief The schedule for a command-line value 0 / 1 / 2 (see `TerminationSchedule`). */
inline TerminationSchedule termination_schedule_from_int(int v) {
    if (v < 0 || v > 2) {
        throw std::invalid_argument(
            "termination schedule must be 0 (every round), "
            "1 (powers of two) or 2 (fixed), got " +
            std::to_string(v));
    }
    return static_cast<TerminationSchedule>(v);
}

/** @brief Whether to compute and open the termination bit after `rounds_done` rounds. */
inline bool sm_check_after(TerminationSchedule s, size_t rounds_done) {
    switch (s) {
        case TerminationSchedule::EveryRound:
            return true;
        case TerminationSchedule::PowersOfTwo:
            return (rounds_done & (rounds_done - 1)) == 0;
        case TerminationSchedule::Fixed:
            return false;
    }
    return true;
}

/** @brief Worst-case rounds of the vector protocol on symmetric preferences: n(n-1)/2 + 1. */
inline size_t sm_round_cap(size_t n) { return n * (n - 1) / 2 + 1; }

/**
 * @brief Mondal et al. oblivious Gale-Shapley over arithmetic shares.
 *
 * Algorithm 4 from "Fast and Secure Oblivious Stable Matching over Arithmetic Circuits".
 *
 * @param p_s Flattened n×n suitor preference matrix. p_s[j*n+k] is suitor j's preference for
 *            reviewer k. Higher value = more preferred.
 * @param p_r Flattened n×n reviewer preference matrix. p_r[k*n+j] is reviewer k's preference for
 *            suitor j. Higher value = more preferred.
 * @param n   Number of suitors / reviewers.
 *
 * @return Pair (s_m, r_m). s_m[j] is the 1-indexed reviewer matched to suitor j;
 *         r_m[k] is the 1-indexed suitor matched to reviewer k.
 */
template <typename S, typename E, typename Eng>
std::pair<ASharedVector<S, E, Eng>, ASharedVector<S, E, Eng>> stable_matching_mondal_baseline(
    ASharedVector<S, E, Eng>& p_s, ASharedVector<S, E, Eng>& p_r, size_t n) {
    auto& engine = p_s.engine;
    using A = ASharedVector<S, E, Eng>;

    // Every step of this algorithm is arithmetic except the two comparisons below. SPDZ2k has no
    // packed Boolean operators, so there they come from the edaBits layer -- `compare_b` /
    // `equal_b` over arithmetic shares, which already return a clean single-bit result.
    auto LT = [&engine](const auto& a, const auto& b) {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        A eq(a.size(), engine), gt(a.size(), engine);
        // compare_b gives (x > y); flipping the arguments gives (a < b).
        engine.compare_b(b.vector, a.vector, eq.vector, gt.vector);
        return gt;
#else
        return *(a < b);
#endif
    };
    auto EQ = [&engine](const auto& a, const auto& b) {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        A res(a.size(), engine);
        engine.equal_b(a.vector, b.vector, res.vector);
        return res;
#else
        return *(a == b);
#endif
    };

    ASharedVector<S, E, Eng> s_p(n, engine), s_m(n, engine);
    ASharedVector<S, E, Eng> r_p(n, engine), r_m(n, engine);
    ASharedVector<S, E, Eng> u_s(n, engine);
    u_s += S(1);
    ASharedVector<S, E, Eng> t_p(1, engine), t_m(1, engine);

    auto one_1 = engine.public_share_a(Vector<S>(1, S(1)));
    auto zero_1 = engine.public_share_a(Vector<S>(1, S(0)));

    std::vector<ASharedVector<S, E, Eng>> idx_const;
    idx_const.reserve(n);
    for (size_t j = 0; j < n; j++) {
        idx_const.push_back(engine.public_share_a(Vector<S>(1, S(j + 1))));
    }

    while (true) {
        ASharedVector<S, E, Eng> v(1, engine);
        ASharedVector<S, E, Eng> m(1, engine);
        for (size_t j = 0; j < n; j++) {
            auto u_s_j = u_s.slice(j, j + 1);
            auto one_minus_v = *(one_1 - v);
            v = *(one_minus_v * u_s_j);
            auto diff = *(idx_const[j] - m);
            auto delta = *(v * diff);
            m = *(m + delta);
        }

        // open only the termination bit (m == 0), not the index of the next unproposed suitor
        auto done = EQ(m, zero_1);
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        // The loop condition is a public branch, so the MACs behind it must be checked first.
        engine.malicious_check();
#endif
        auto done_open = done.open();
        if (done_open[0] != S(0)) break;

        for (size_t j = 0; j < n; j++) {
            ASharedVector<S, E, Eng> us_scalar(1, engine);
            ASharedVector<S, E, Eng> rr(1, engine);
            ASharedVector<S, E, Eng> um(1, engine);
            {
                auto u_s_j = u_s.slice(j, j + 1);
                um = *(um + u_s_j);
            }

            for (size_t k = 0; k < n; k++) {
                auto p_s_jk = p_s.slice(j * n + k, j * n + k + 1);
                auto p_r_kj = p_r.slice(k * n + j, k * n + j + 1);
                auto s_p_j = s_p.slice(j, j + 1);
                auto r_p_k = r_p.slice(k, k + 1);
                auto r_m_k = r_m.slice(k, k + 1);

                auto lt1 = LT(s_p_j, p_s_jk);
                auto lt2 = LT(r_p_k, p_r_kj);
                auto lt_prod = *(lt1 * lt2);
                auto c = *(lt_prod * um);

                {
                    auto diff = *(r_m_k - us_scalar);
                    auto delta = *(c * diff);
                    us_scalar = *(us_scalar + delta);
                }
                {
                    auto s_m_j = s_m.slice(j, j + 1);
                    auto diff = *(idx_const[k] - s_m_j);
                    auto delta = *(c * diff);
                    s_m_j = *(s_m_j + delta);
                }
                {
                    auto s_p_j_ref = s_p.slice(j, j + 1);
                    auto diff = *(p_s_jk - s_p_j_ref);
                    auto delta = *(c * diff);
                    s_p_j_ref = *(s_p_j_ref + delta);
                }
                {
                    auto u_s_j_ref = u_s.slice(j, j + 1);
                    auto diff = *(zero_1 - u_s_j_ref);
                    auto delta = *(c * diff);
                    u_s_j_ref = *(u_s_j_ref + delta);
                }
                {
                    auto diff = *(idx_const[k] - rr);
                    auto delta = *(c * diff);
                    rr = *(rr + delta);
                }
                {
                    auto diff = *(idx_const[j] - t_m);
                    auto delta = *(c * diff);
                    t_m = *(t_m + delta);
                }
                {
                    auto diff = *(p_r_kj - t_p);
                    auto delta = *(c * diff);
                    t_p = *(t_p + delta);
                }
            }

            for (size_t z = 0; z < n; z++) {
                auto eq = EQ(idx_const[z], us_scalar);
                {
                    auto u_s_z = u_s.slice(z, z + 1);
                    auto diff = *(one_1 - u_s_z);
                    auto delta = *(eq * diff);
                    u_s_z = *(u_s_z + delta);
                }
                {
                    auto s_m_z = s_m.slice(z, z + 1);
                    auto diff = *(zero_1 - s_m_z);
                    auto delta = *(eq * diff);
                    s_m_z = *(s_m_z + delta);
                }
                {
                    auto s_p_z = s_p.slice(z, z + 1);
                    auto diff = *(zero_1 - s_p_z);
                    auto delta = *(eq * diff);
                    s_p_z = *(s_p_z + delta);
                }
            }

            for (size_t z = 0; z < n; z++) {
                auto eq = EQ(idx_const[z], rr);
                {
                    auto r_m_z = r_m.slice(z, z + 1);
                    auto diff = *(t_m - r_m_z);
                    auto delta = *(eq * diff);
                    r_m_z = *(r_m_z + delta);
                }
                {
                    auto r_p_z = r_p.slice(z, z + 1);
                    auto diff = *(t_p - r_p_z);
                    auto delta = *(eq * diff);
                    r_p_z = *(r_p_z + delta);
                }
            }
        }
    }

    return {std::move(s_m), std::move(r_m)};
}

/**
 * @brief Chothia et al. oblivious Gale-Shapley via EncodedTable operators.
 *
 * @param active n²-row table with B-shared columns [a], [b] (1-indexed suitor/reviewer ids),
 *               [pa] (suitor's distance to reviewer, smaller = preferred),
 *               [pb] (reviewer's distance to suitor, smaller = preferred).
 *               All rows start valid.
 * @param n      Number of suitors / reviewers.
 *
 * @return Pair (s_m, r_m). s_m[j] is the reviewer matched to suitor j+1; r_m[k] is the suitor
 *         matched to reviewer k+1.
 */
template <typename S, typename E, typename Eng, typename Table>
std::pair<BSharedVector<S, E, Eng>, BSharedVector<S, E, Eng>> stable_matching_table_baseline(
    Table& active, size_t n) {
    auto& engine = active.engine;
    const size_t total_size = n * n;

    size_t iter = 0;
    while (true) {
        // props: best reviewer per suitor (min distance)
        auto props = active.deepcopy();
        props.sort(std::vector<std::pair<std::string, SortOrder>>{
            {ENC_TABLE_VALID, SortOrder::DESC},
            {"[a]", SortOrder::ASC},
            {"[pa]", SortOrder::DESC},
            {"[b]", SortOrder::DESC},
        });
        props.aggregate(
            {ENC_TABLE_VALID, "[a]"},
            {
                {"[b]", "[b]", cdough::aggregators::copy<BSharedVector<S, E, Eng>>},
                {"[pa]", "[pa]", cdough::aggregators::min<BSharedVector<S, E, Eng>>},
                {"[pb]", "[pb]", cdough::aggregators::copy<BSharedVector<S, E, Eng>>},
            },
            {.reverse = true, .do_sort = false, .mark_valid = true});

        // accpt: best suitor per reviewer (min distance) among proposals
        auto accpt = props.deepcopy();
        accpt.sort(std::vector<std::pair<std::string, SortOrder>>{
            {ENC_TABLE_VALID, SortOrder::DESC},
            {"[b]", SortOrder::ASC},
            {"[pb]", SortOrder::DESC},
            {"[a]", SortOrder::DESC},
        });
        accpt.aggregate(
            {ENC_TABLE_VALID, "[b]"},
            {
                {"[a]", "[a]", cdough::aggregators::copy<BSharedVector<S, E, Eng>>},
                {"[pa]", "[pa]", cdough::aggregators::copy<BSharedVector<S, E, Eng>>},
                {"[pb]", "[pb]", cdough::aggregators::min<BSharedVector<S, E, Eng>>},
            },
            {.reverse = true, .do_sort = false, .mark_valid = true});

        auto rejected = props.anti_join(accpt, {"[a]", "[b]"});

        // open only the termination bit (count == 0), not the rejection count itself
        auto rejected_valid = rejected.asBSharedVector(ENC_TABLE_VALID);
        auto rejected_valid_a = rejected_valid.b2a_bit();
        rejected_valid_a->prefix_sum();
        const size_t last = rejected_valid_a->size() - 1;
        auto count = rejected_valid_a->slice(last, last + 1);
        BSharedVector<S, E, Eng> zero_b(1, engine);
        auto none_rejected_open = (*count.a2b() == zero_b)->open();

        if (none_rejected_open[0] != 0) {
            auto sentinel_b =
                engine.public_share_b(Vector<S>(total_size, static_cast<S>(n + 1)));

            auto sm_table = accpt.deepcopy();
            auto sm_valid = sm_table.asBSharedVector(ENC_TABLE_VALID);
            auto sm_a = sm_table.asBSharedVector("[a]");
            sm_table.asBSharedVector("[a]") = multiplex(sm_valid, sentinel_b, sm_a);
            sm_table.sort({"[a]"}, SortOrder::ASC);
            auto s_m = sm_table.asBSharedVector("[b]").slice(0, n);

            auto rm_table = accpt.deepcopy();
            auto rm_valid = rm_table.asBSharedVector(ENC_TABLE_VALID);
            auto rm_b = rm_table.asBSharedVector("[b]");
            rm_table.asBSharedVector("[b]") = multiplex(rm_valid, sentinel_b, rm_b);
            rm_table.sort({"[b]"}, SortOrder::ASC);
            auto r_m = rm_table.asBSharedVector("[a]").slice(0, n);

            return {std::move(s_m), std::move(r_m)};
        }

        active = active.anti_join(rejected, {"[a]", "[b]"});
        active.sort(std::vector<std::pair<std::string, SortOrder>>{
            {ENC_TABLE_VALID, SortOrder::DESC}});
        active.resize(total_size);

        iter++;
    }
}

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
/**
 * @brief Chothia et al. oblivious Gale-Shapley via sort + segment aggregation, for SPDZ2k.
 *
 * Same algorithm as `stable_matching_table_baseline` above -- each round every suitor proposes to
 * its best remaining reviewer, each reviewer keeps its best proposer, and the rejected pairs are
 * dropped -- and, crucially, obtained the same way: by *sorting* the (suitor, reviewer) pairs and
 * reading each group's best off the sorted order. That is what distinguishes this baseline from
 * `stable_matching_edabits` below, which finds the same minima with a tree argmin and no sort.
 *
 * The EncodedTable operators it normally runs on (`sort`, `aggregate`, `anti_join`) are built on
 * packed Boolean shares, which SPDZ2k does not implement, so the pair grid is held in arithmetic
 * shares instead and each table operator is replaced by its arithmetic equivalent:
 *
 *   sort       -> `bitonic_sort_edabits` on a composite arithmetic key that encodes the same
 *                 multi-column ordering (mask, group, preference desc, tie-break desc)
 *   aggregate  -> a group's best is the last row of its run in that order, so the group minima are
 *                 marked by comparing each row's group key with its successor's
 *   anti_join  -> both sides are brought back to the canonical grid order (by sorting on a carried
 *                 row index), where the set difference is `props AND NOT accepted` per row
 *
 * @param dist Levenshtein distances for every (j, k) pair, length n*n. dist[j*n + k] is suitor j's
 *             distance from reviewer k. Preferences are symmetric.
 * @param n    Number of suitors / reviewers.
 * @param max_dist Public upper bound on any distance (the string-length cap), used to size the
 *             composite sort key.
 *
 * @return Pair (s_m, r_m). s_m[j] is the reviewer matched to suitor j+1; r_m[k] is the suitor
 *         matched to reviewer k+1.
 */
template <typename S, typename E, typename Eng>
std::pair<BSharedVector<S, E, Eng>, BSharedVector<S, E, Eng>>
stable_matching_table_baseline_edabits(BSharedVector<S, E, Eng>& dist, size_t n, S max_dist) {
    using A = ASharedVector<S, E, Eng>;
    auto& engine = dist.engine;
    engine.setBatchSize(-1 * engine.get_num_threads());

    size_t P = 1;
    while (P < n) {
        P *= 2;
    }
    const size_t P2 = P * P;

    auto AND = [&](const A& a, const A& b) {
        A o(a.size(), engine);
        engine.and_b_1(a.vector, b.vector, o.vector);
        return o;
    };
    auto NOT = [&](const A& a) {
        A o(a.size(), engine);
        engine.not_b_1(a.vector, o.vector);
        return o;
    };
    auto EQ = [&](const auto& a, const auto& b) {
        A o(a.size(), engine);
        engine.equal_b(a.vector, b.vector, o.vector);
        return o;
    };

    stopwatch::timepoint("Initialization");

    A dist_a(dist.vector, engine);

    // The pair grid, padded to P x P and kept in canonical order: cell j*P + k is the pair
    // (suitor j+1, reviewer k+1). Padding cells are never valid.
    A valid(P2, engine);
    A pref(P2, engine);
    pref += max_dist;
    auto ones = engine.public_share_a(Vector<S>(n, S(1)));
    for (size_t j = 0; j < n; ++j) {
        valid.slice(j * P, j * P + n) = ones;
        pref.slice(j * P, j * P + n) = dist_a.slice(j * n, (j + 1) * n);
    }

    // Public column values: the suitor and reviewer ids of each cell, 1-indexed (0 for padding).
    Vector<S> a_data(P2, S(0)), b_data(P2, S(0)), idx_data(P2, S(0));
    for (size_t j = 0; j < P; ++j) {
        for (size_t k = 0; k < P; ++k) {
            const size_t i = j * P + k;
            a_data[i] = (j < n && k < n) ? static_cast<S>(j + 1) : S(0);
            b_data[i] = (j < n && k < n) ? static_cast<S>(k + 1) : S(0);
            idx_data[i] = static_cast<S>(i);
        }
    }
    auto a_col = engine.public_share_a(a_data);
    auto b_col = engine.public_share_a(b_data);
    auto idx_col = engine.public_share_a(idx_data);

    // Weights of the composite sort key, ordered by significance: the mask dominates the group,
    // which dominates the preference, which dominates the tie-break. Every term is a small public
    // multiple of the column below it, so the key stays far inside the share width.
    const S w_tie = S(1);
    const S w_pref = static_cast<S>(P + 1) * w_tie;
    const S w_group = static_cast<S>(max_dist + 1) * w_pref;
    const S w_mask = static_cast<S>(P + 1) * w_group;
    auto tie_base = engine.public_share_a(Vector<S>(P2, static_cast<S>(P)));
    auto pref_base = engine.public_share_a(Vector<S>(P2, max_dist));

    /**
     * Mark, for every group, the masked-in cell with the smallest preference (ties going to the
     * larger tie-break column) -- the sort-and-take-the-last-of-each-run that the table
     * `aggregate` performs. Returns the marks in canonical grid order.
     */
    auto mark_group_min = [&](const A& mask, const A& group, const A& tie) {
        // Ascending composite key. Masked-out cells sort after every masked-in one; within a
        // group, preference descends, so the group's best is the last cell of its run.
        A group_key(P2, engine);
        group_key += *(NOT(mask) * w_mask);
        group_key += *(group * w_group);

        A sort_key(P2, engine);
        sort_key += group_key;
        sort_key += *(*(pref_base - pref) * w_pref);
        sort_key += *(*(tie_base - tie) * w_tie);

        A group_key_sorted(P2, engine), mask_sorted(P2, engine), idx_sorted(P2, engine);
        group_key_sorted += group_key;
        mask_sorted += mask;
        idx_sorted += idx_col;
        std::vector<A*> payload = {&group_key_sorted, &mask_sorted, &idx_sorted};
        bitonic_sort_edabits(sort_key, payload);

        // Last cell of a run = the one whose successor belongs to a different group. Comparing the
        // whole group key (not just the group column) also separates masked-in from masked-out.
        A marks(P2, engine);
        auto head = group_key_sorted.slice(0, P2 - 1);
        auto tail = group_key_sorted.slice(1, P2);
        marks.slice(0, P2 - 1) = AND(mask_sorted.slice(0, P2 - 1), NOT(EQ(head, tail)));
        marks.slice(P2 - 1, P2) = mask_sorted.slice(P2 - 1, P2);

        // Back to canonical order so the marks line up with the grid again.
        std::vector<A*> back = {&marks};
        bitonic_sort_edabits(idx_sorted, back);
        return marks;
    };

    A accept_mask(P2, engine);

    size_t iter = 0;
    while (true) {
        stopwatch::timepoint("Iteration " + std::to_string(iter));

        // Each suitor proposes to its best remaining reviewer.
        auto prop_mask = mark_group_min(valid, a_col, b_col);
        // Each reviewer keeps its best proposer; everyone else it proposed to is rejected.
        accept_mask = mark_group_min(prop_mask, b_col, a_col);
        auto reject_mask = AND(prop_mask, NOT(accept_mask));
        valid = AND(valid, NOT(reject_mask));

        // open only the termination bit (count == 0), not the rejection count itself
        A reject_count(P2, engine);
        reject_count += reject_mask;
        reject_count.prefix_sum();
        const size_t last = P2 - 1;
        auto count = reject_count.slice(last, last + 1);
        A zero_1(1, engine);
        auto none_rejected = EQ(count, zero_1);
        // The termination bit is a public branch, so the MACs behind it must be checked first.
        engine.malicious_check();
        auto none_rejected_open = none_rejected.open();

        iter++;
        if (none_rejected_open[0] != 0) {
            break;
        }
    }

    stopwatch::timepoint("Stable Matching Loop");

    // extract matchings: accept_mask is one-hot per matched (j, k) in the n*n block
    auto s_weighted = *(accept_mask * b_col);
    auto j_weighted = *(accept_mask * a_col);

    auto s_all = s_weighted.chunkedSum(P);
    A s_m_a(n, engine);
    s_m_a += s_all.slice(0, n);

    A r_all(P, engine);
    for (size_t j = 0; j < P; ++j) {
        r_all += j_weighted.slice(j * P, (j + 1) * P);
    }
    A r_m_a(n, engine);
    r_m_a += r_all.slice(0, n);

    stopwatch::timepoint("Extract Matching");

    engine.setBatchSize(-1);
    // A and B shares are the same representation under SPDZ2k, so this is a relabel, not a
    // conversion.
    BSharedVector<S, E, Eng> s_m_b(s_m_a.vector, engine);
    BSharedVector<S, E, Eng> r_m_b(r_m_a.vector, engine);
    return {std::move(s_m_b), std::move(r_m_b)};
}

/**
 * @brief Oblivious Gale-Shapley on an arithmetic grid, for SPDZ2k.
 *
 * Same algorithm as `stable_matching` below -- a grid of (suitor, reviewer) cells, a tree argmin
 * along rows to find each suitor's best remaining proposal, a tree argmin along columns to find
 * each reviewer's best proposer, then invalidate the rejected cells -- but expressed with only
 * arithmetic and single-bit operations, since SPDZ2k implements no packed Boolean ops.
 *
 * @param dist Levenshtein distances for every (j, k) pair, length n*n. dist[j*n + k] is suitor j's
 *             distance from reviewer k. Preferences are symmetric.
 * @param n    Number of suitors / reviewers.
 * @param schedule When the termination bit is opened (see `TerminationSchedule`).
 *
 * @return Pair (s_m, r_m). s_m[j] is the reviewer matched to suitor j+1; r_m[k] is the suitor
 * matched to reviewer k+1.
 */
template <typename S, typename E, typename Eng>
std::pair<BSharedVector<S, E, Eng>, BSharedVector<S, E, Eng>> stable_matching_edabits(
    BSharedVector<S, E, Eng>& dist, size_t n,
    TerminationSchedule schedule = TerminationSchedule::EveryRound) {
    using A = ASharedVector<S, E, Eng>;
    auto& engine = dist.engine;
    engine.setBatchSize(-1 * engine.get_num_threads());

    size_t P = 1;
    while (P < n) {
        P *= 2;
    }
    const size_t P2 = P * P;

    // single-bit / comparison helpers over arithmetic shares
    auto AND = [&](const A& a, const A& b) {
        A o(a.size(), engine);
        engine.and_b_1(a.vector, b.vector, o.vector);
        return o;
    };
    auto NOT = [&](const A& a) {
        A o(a.size(), engine);
        engine.not_b_1(a.vector, o.vector);
        return o;
    };
    auto EQ = [&](const A& a, const A& b) {
        A o(a.size(), engine);
        engine.equal_b(a.vector, b.vector, o.vector);
        return o;
    };
    // a < b, via compare_b's (x > y) output with the arguments flipped
    auto LT = [&](const A& a, const A& b) {
        A eq(a.size(), engine), gt(a.size(), engine);
        engine.compare_b(b.vector, a.vector, eq.vector, gt.vector);
        return gt;
    };

    stopwatch::timepoint("Initialization");

    A dist_a(dist.vector, engine);

    // +inf sentinel. Unlike the packed kernel we cannot use the largest representable value,
    // because the key multiplies the preference by P; stay a factor of P below the maximum so the
    // composite key cannot overflow. Real distances are bounded by the string length, far below.
    const S inf_pref = std::numeric_limits<S>::max() / static_cast<S>(P) - 1;
    const S inf_key = inf_pref * static_cast<S>(P);
    auto inf_full = engine.public_share_a(Vector<S>(P2, inf_key));

    A valid(P2, engine);
    A pref(P2, engine);
    pref += inf_pref;
    auto ones = engine.public_share_a(Vector<S>(n, S(1)));
    for (size_t j = 0; j < n; ++j) {
        valid.slice(j * P, j * P + n) = ones;
        pref.slice(j * P, j * P + n) = dist_a.slice(j * n, (j + 1) * n);
    }

    // composite argmin keys: pref * P + index
    Vector<S> k_const_data(P2, S(0)), j_const_data(P2, S(0));
    for (size_t j = 0; j < P; ++j) {
        for (size_t k = 0; k < P; ++k) {
            k_const_data[j * P + k] = static_cast<S>(k);
            j_const_data[j * P + k] = static_cast<S>(j);
        }
    }
    auto k_const = engine.public_share_a(k_const_data);
    auto j_const = engine.public_share_a(j_const_data);
    A pref_scaled(P2, engine);
    pref_scaled += pref;
    pref_scaled *= static_cast<S>(P);
    auto row_key = *(pref_scaled + k_const);
    auto col_key = *(pref_scaled + j_const);

    A accept_mask(P2, engine);

    size_t iter = 0;
    while (true) {
        stopwatch::timepoint("Iteration " + std::to_string(iter));

        // mask invalid cells with +inf so they lose every comparison
        auto row_key_masked = multiplex(valid, inf_full, row_key);

        // suitor argmin
        auto work_row = std::make_unique<A>(P2, engine);
        *work_row = row_key_masked;
        for (size_t cur = P; cur > 1; cur /= 2) {
            auto evens = work_row->simple_subset_reference(0, 2);
            auto odds = work_row->simple_subset_reference(1, 2);
            auto cmp = LT(evens, odds);
            auto next = multiplex(cmp, odds, evens);
            work_row = std::make_unique<A>(std::move(next));
        }
        auto row_min_full = work_row->repeated_subset_reference(P);
        auto prop_mask = AND(EQ(row_key_masked, row_min_full), valid);

        // reviewer argmin restricted to proposers
        auto col_key_masked = multiplex(prop_mask, inf_full, col_key);

        auto work_col = std::make_unique<A>(P2, engine);
        *work_col = col_key_masked;
        for (size_t cur_rows = P; cur_rows > 1; cur_rows /= 2) {
            auto evens = work_col->alternating_subset_reference(P, P);
            auto odds = work_col->slice(P, work_col->size()).alternating_subset_reference(P, P);
            auto cmp = LT(evens, odds);
            auto next = multiplex(cmp, odds, evens);
            work_col = std::make_unique<A>(std::move(next));
        }
        auto col_min_full = work_col->cyclic_subset_reference(P);

        auto col_eq = EQ(col_key_masked, col_min_full);
        accept_mask = AND(col_eq, prop_mask);
        auto reject_mask = AND(prop_mask, NOT(accept_mask));
        valid = AND(valid, NOT(reject_mask));

        iter++;
        if (schedule == TerminationSchedule::Fixed) {
            if (iter >= sm_round_cap(n)) {
                break;
            }
            continue;
        }
        if (!sm_check_after(schedule, iter)) {
            continue;
        }

        // open only the termination bit (count == 0), not the rejection count itself
        A reject_count(P2, engine);
        reject_count += reject_mask;
        reject_count.prefix_sum();
        const size_t last = P2 - 1;
        auto count = reject_count.slice(last, last + 1);
        A zero_1(1, engine);
        auto none_rejected = EQ(count, zero_1);
        // The termination bit is a public branch, so the MACs behind it must be checked first.
        engine.malicious_check();
        auto none_rejected_open = none_rejected.open();

        if (none_rejected_open[0] != 0) {
            break;
        }
    }

    stopwatch::timepoint("Stable Matching Loop");
    if (engine.getPartyID() == 0) {
        std::cout << "# Stable matching rounds = " << iter << " (schedule " << to_string(schedule)
                  << ")" << std::endl;
    }

    // extract matchings: accept_mask is one-hot per matched (j, k) in the n*n block
    Vector<S> k_weights(P2, S(0)), j_weights(P2, S(0));
    for (size_t j = 0; j < n; ++j) {
        for (size_t k = 0; k < n; ++k) {
            k_weights[j * P + k] = static_cast<S>(k + 1);
            j_weights[j * P + k] = static_cast<S>(j + 1);
        }
    }
    auto k_pub = engine.public_share_a(k_weights);
    auto j_pub = engine.public_share_a(j_weights);
    auto s_weighted = *(accept_mask * k_pub);
    auto j_weighted = *(accept_mask * j_pub);

    auto s_all = s_weighted.chunkedSum(P);
    A s_m_a(n, engine);
    s_m_a += s_all.slice(0, n);

    A r_all(P, engine);
    for (size_t j = 0; j < P; ++j) {
        r_all += j_weighted.slice(j * P, (j + 1) * P);
    }
    A r_m_a(n, engine);
    r_m_a += r_all.slice(0, n);

    stopwatch::timepoint("Extract Matching");

    engine.setBatchSize(-1);
    // A and B shares are the same representation under SPDZ2k, so this is a relabel, not a
    // conversion.
    BSharedVector<S, E, Eng> s_m_b(s_m_a.vector, engine);
    BSharedVector<S, E, Eng> r_m_b(r_m_a.vector, engine);
    return {std::move(s_m_b), std::move(r_m_b)};
}
#endif  // MPC_PROTOCOL_SPDZ_2K_NPC

/**
 * @brief Oblivious Gale-Shapley on a bit-vector grid.
 *
 * @param dist BShared Levenshtein distances for every (j, k) pair, length n*n.
 *             dist[j*n + k] is suitor j's distance from reviewer k. Preferences are symmetric.
 * @param n    Number of suitors / reviewers.
 * @param schedule When the termination bit is opened (see `TerminationSchedule`).
 *
 * @return Pair (s_m, r_m). s_m[j] is the reviewer matched to suitor j+1; r_m[k] is the suitor
 * matched to reviewer k+1.
 */
template <typename S, typename E, typename Eng>
std::pair<BSharedVector<S, E, Eng>, BSharedVector<S, E, Eng>> stable_matching(
    BSharedVector<S, E, Eng>& dist, size_t n,
    TerminationSchedule schedule = TerminationSchedule::EveryRound) {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    return stable_matching_edabits(dist, n, schedule);
#else
    auto& engine = dist.engine;
    engine.setBatchSize(-1 * engine.get_num_threads());

    size_t P = 1;
    while (P < n) {
        P *= 2;
    }
    const size_t P2 = P * P;

    stopwatch::timepoint("Initialization");

    // use the largest signed positive value as +inf
    S inf_val = std::numeric_limits<S>::max();
    auto inf_full = engine.public_share_b(Vector<S>(P2, inf_val));

    BSharedVector<S, E, Eng> valid(P2, engine);
    BSharedVector<S, E, Eng> pref(P2, engine);
    pref = inf_full;
    auto ones = engine.public_share_b(Vector<S>(n, S(1)));
    for (size_t j = 0; j < n; ++j) {
        valid.slice(j * P, j * P + n) = ones;
        pref.slice(j * P, j * P + n) = dist.slice(j * n, (j + 1) * n);
    }

    // composite argmin keys: (pref << shift) | index
    size_t shift = 0;
    while ((static_cast<size_t>(1) << shift) < P) {
        ++shift;
    }
    Vector<S> k_const_data(P2, S(0)), j_const_data(P2, S(0));
    for (size_t j = 0; j < P; ++j) {
        for (size_t k = 0; k < P; ++k) {
            k_const_data[j * P + k] = static_cast<S>(k);
            j_const_data[j * P + k] = static_cast<S>(j);
        }
    }
    auto k_const_b = engine.public_share_b(k_const_data);
    auto j_const_b = engine.public_share_b(j_const_data);
    auto pref_shifted = *(pref << shift);
    auto row_key = *(pref_shifted | k_const_b);
    auto col_key = *(pref_shifted | j_const_b);

    BSharedVector<S, E, Eng> accept_mask(P2, engine);

    size_t iter = 0;
    while (true) {
        stopwatch::timepoint("Iteration " + std::to_string(iter));

        // mask invalid cells with +inf so they lose every comparison
        auto row_key_masked = multiplex(valid, inf_full, row_key);

        // suitor argmin
        auto work_row = std::make_unique<BSharedVector<S, E, Eng>>(P2, engine);
        *work_row = row_key_masked;
        for (size_t cur = P; cur > 1; cur /= 2) {
            auto evens = work_row->simple_subset_reference(0, 2);
            auto odds = work_row->simple_subset_reference(1, 2);
            auto cmp = evens < odds;
            auto next = multiplex(*cmp, odds, evens);
            work_row = std::make_unique<BSharedVector<S, E, Eng>>(std::move(next));
        }
        auto row_min_full = work_row->repeated_subset_reference(P);
        auto prop_mask = *(*(row_key_masked == row_min_full) & valid);

        // reviewer argmin restricted to proposers
        auto col_key_masked = multiplex(prop_mask, inf_full, col_key);

        auto work_col = std::make_unique<BSharedVector<S, E, Eng>>(P2, engine);
        *work_col = col_key_masked;
        for (size_t cur_rows = P; cur_rows > 1; cur_rows /= 2) {
            auto evens = work_col->alternating_subset_reference(P, P);
            auto odds = work_col->slice(P, work_col->size()).alternating_subset_reference(P, P);
            auto cmp = evens < odds;
            auto next = multiplex(*cmp, odds, evens);
            work_col = std::make_unique<BSharedVector<S, E, Eng>>(std::move(next));
        }
        auto col_min_full = work_col->cyclic_subset_reference(P);

        auto col_eq = *(col_key_masked == col_min_full);
        accept_mask = *(col_eq & prop_mask);
        auto reject_mask = *(prop_mask & *~accept_mask);
        valid &= *~reject_mask;

        iter++;
        if (schedule == TerminationSchedule::Fixed) {
            if (iter >= sm_round_cap(n)) {
                break;
            }
            continue;
        }
        if (!sm_check_after(schedule, iter)) {
            continue;
        }

        // open only the termination bit (count == 0), not the rejection count itself
        auto reject_a = reject_mask.b2a_bit();
        reject_a->prefix_sum();
        const size_t last = reject_a->size() - 1;
        auto count = reject_a->slice(last, last + 1);
        BSharedVector<S, E, Eng> zero_b(1, engine);
        auto none_rejected_open = (*count.a2b() == zero_b)->open();

        if (none_rejected_open[0] != 0) {
            break;
        }
    }

    stopwatch::timepoint("Stable Matching Loop");
    if (engine.getPartyID() == 0) {
        std::cout << "# Stable matching rounds = " << iter << " (schedule " << to_string(schedule)
                  << ")" << std::endl;
    }

    // extract matchings: accept_mask is one-hot per matched (j, k) in the n*n block
    auto accept_a = accept_mask.b2a_bit();
    Vector<S> k_weights(P2, S(0)), j_weights(P2, S(0));
    for (size_t j = 0; j < n; ++j) {
        for (size_t k = 0; k < n; ++k) {
            k_weights[j * P + k] = static_cast<S>(k + 1);
            j_weights[j * P + k] = static_cast<S>(j + 1);
        }
    }
    auto k_pub = engine.public_share_a(k_weights);
    auto j_pub = engine.public_share_a(j_weights);
    auto s_weighted = *(*accept_a * k_pub);
    auto j_weighted = *(*accept_a * j_pub);

    auto s_all = s_weighted.chunkedSum(P);
    auto s_m_a = s_all.slice(0, n);

    ASharedVector<S, E, Eng> r_all(P, engine);
    for (size_t j = 0; j < P; ++j) {
        r_all += j_weighted.slice(j * P, (j + 1) * P);
    }
    auto r_m_a = r_all.slice(0, n);

    auto s_m_b = s_m_a.a2b();
    auto r_m_b = r_m_a.a2b();

    stopwatch::timepoint("Extract Matching");

    engine.setBatchSize(-1);
    return {std::move(*s_m_b), std::move(*r_m_b)};
#endif
}

/**
 * @brief Schema matching: pairwise Levenshtein distances + stable matching.
 *
 * @param schema_a Encoded table whose n rows are length-L strings (one character per column).
 * @param schema_b Length-n vector of length-L ASharedVector strings.
 *
 * @param schedule When the termination bit is opened, and so what the round count leaks.
 *
 * @return Pair (s_m, r_m): 1-indexed matches for schema_b suitors and schema_a reviewers.
 */
template <typename S, typename E, typename Eng, typename Table>
std::pair<BSharedVector<S, E, Eng>, BSharedVector<S, E, Eng>> match(
    Table& schema_a, std::vector<BSharedVector<S, E, Eng>>& schema_b,
    TerminationSchedule schedule = TerminationSchedule::EveryRound) {
    size_t n = schema_b.size();
    assert(schema_a.size() == n && "schema_a size must equal schema_b size for stable matching");

    auto dist_all = math::distance::levenshtein_distance_batched(schema_a, schema_b);
    auto dist_b = dist_all.a2b();

    stopwatch::timepoint("Levenshtein Distances");

    auto result = stable_matching<S, E, Eng>(*dist_b, n, schedule);

    stopwatch::timepoint("Stable Matching");

    return result;
}

}  // namespace cdough::operators
