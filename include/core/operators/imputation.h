#pragma once

/**
 * @file imputation.h
 * @brief Nearest-neighbor imputation of a missing string field via MPC Levenshtein distance.
 *
 * Each record is a set of fixed-length string fields (one EncodedTable per field, columns =
 * character positions). Each field string must be at most sizeof(S)*8 characters.
 */

#include <bit>
#include <cassert>
#include <cstdint>
#include <limits>
#include <optional>
#include <string>
#include <vector>

#include "core/math/distance.h"
#include "core/math/distance_cost.h"
#include "core/operators/common.h"
#include "core/operators/shuffle.h"
#include "core/operators/sorting.h"

/**
 * Selection-phase detail timepoints ("Null Checking", "Bitonic Sort", ...). Silenced together with
 * the distance kernel's under CDOUGH_PHASE_TIMEPOINTS_ONLY (see core/math/distance.h), leaving impute()
 * with exactly two intervals: "Edit Distance" for the comparison pass over every field, and
 * "Selection" for everything after it.
 */
#ifdef CDOUGH_PHASE_TIMEPOINTS_ONLY
#define CDOUGH_SELECTION_TIMEPOINT(label) ((void)0)
#else
#define CDOUGH_SELECTION_TIMEPOINT(label) stopwatch::timepoint(label)
#endif

namespace cdough::operators {

// Sentinel value for missing/empty entries.
static constexpr int IMPUTE_NULL = 0;

/**
 * @brief In-place inclusive prefix product of v via a log-depth Hillis-Steele tree. 
*/
template <typename S, typename E, typename Eng>
static void tree_prefix_product(ASharedVector<S, E, Eng> v) {
    const size_t n = v.size();
    if (n <= 1) {
        return;
    }
    const int log_n = std::bit_width(n - 1);
    for (int i = 1; i <= log_n; i++) {
        const size_t stride = size_t(1) << (i - 1);
        ASharedVector<S, E, Eng> a(v.slice(0, n - stride));
        ASharedVector<S, E, Eng> b(v.slice(stride));
        b = b * a;
    }
}

/** 
 * @brief Non-reserved columns (character positions) of a field table as arithmetic vectors. 
*/
template <typename S, typename E, typename Eng, typename Table>
static std::vector<ASharedVector<S, E, Eng>> field_columns(Table& field) {
    std::vector<ASharedVector<S, E, Eng>> cols;
    for (auto& [col_name, _] : field.getSchema()) {
        if (!Table::isReserved(col_name)) {
            cols.push_back(field.asASharedVector(col_name));
        }
    }
    return cols;
}

/** 
 * @brief present[j] = 1 if record j's string is non-null. Codes are >= 0, so null iff sum 0. 
*/
template <typename S, typename E, typename Eng>
static ASharedVector<S, E, Eng> string_present(std::vector<ASharedVector<S, E, Eng>>& cols,
                                               Eng& engine) {
    const size_t m = cols.empty() ? 0 : cols[0].size();
    ASharedVector<S, E, Eng> sum(m, engine);
    for (auto& c : cols) sum += c;

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    // SPDZ2k has no packed boolean ops, so `a2b` / `operator==` / `b2a_bit` are unavailable.
    // `equal_b` is implemented arithmetically by the edaBits layer and already yields a
    // single-bit arithmetic share, and `not_b_1` negates it in place of `1 - x`.
    ASharedVector<S, E, Eng> zero_a(m, engine);
    ASharedVector<S, E, Eng> is_null(m, engine), present(m, engine);
    engine.equal_b(sum.vector, zero_a.vector, is_null.vector);
    engine.not_b_1(is_null.vector, present.vector);
    return present;
#else
    BSharedVector<S, E, Eng> zero_b(m, engine);
    auto is_null = (*sum.a2b() == zero_b)->b2a_bit();
    auto one_m = engine.public_share_a(Vector<S>(m, S(1)));
    return *(one_m - *is_null);
#endif
}

/**
 * @brief Lev(alpha's string, row j's string) for every row of one field, over Yao shares.
 *
 * The Medusa-Viper counterpart of the `levenshtein_distance(field, query)` call below: one SIMD
 * lane per row of a single bit-parallel Myers pass, instead of one table/query pass. Both answer
 * the same question and neither dominates -- see core/math/distance_cost.h for which one wins
 * where.
 *
 * The kernel wants one Yao vector per record, and the field holds the opposite layout: `cols` is
 * L character columns of n rows each. Concatenating them gives a column-major vector, in which
 * record j is the stride-n walk that starts at j, so the transpose costs views rather than
 * copies. The whole field then crosses into Yao in a single `a2y` -- one conversion per field,
 * not one per record -- and the distances come back arithmetic, so the caller's threshold
 * comparison is the same either way.
 *
 * Under SPDZ2k both conversions are the authenticated ones (an edaBit into Yao, one daBit per
 * bit back out; see RunTime::a2y_edabit_ / y2a_dabit_), so this runs under either threat model
 * and the cost model chooses.
 *
 * `char_bits` is the number of low bits that distinguish two characters; the per-character
 * equality is an AND-reduce over that many bits, so passing the share width instead of the
 * alphabet width would cost gates and buy nothing.
 */
template <typename S, typename E, typename Eng>
static ASharedVector<S, E, Eng> field_distance_viper(std::vector<ASharedVector<S, E, Eng>>& cols,
                                                     size_t alpha, size_t char_bits, Eng& engine) {
    const size_t field_len = cols.size();
    const size_t n = cols.empty() ? 0 : cols[0].size();
    assert(field_len > 0 && n > 0);

    // Column-major: flat[c * n + j] is character c of record j.
    ASharedVector<S, E, Eng> flat(0, engine);
    for (auto& c : cols) {
        flat.concatenate(c);
    }

    // Row-major: records[j * field_len + c]. Record j is the stride-n walk starting at j.
    ASharedVector<S, E, Eng> records(0, engine);
    for (size_t j = 0; j < n; ++j) {
        records.concatenate(flat.simple_subset_reference(j, n));
    }

    auto records_y = records.a2y();

    // out[i * |B| + j] = Lev(A[i], B[j]); with a single pattern that is out[j], the same layout
    // levenshtein_distance(table, query) returns.
    std::vector<cdough::yao::YSharedVector<S, Eng>> A, B;
    A.push_back(records_y.slice(alpha * field_len, (alpha + 1) * field_len));
    B.reserve(n);
    for (size_t j = 0; j < n; ++j) {
        B.push_back(records_y.slice(j * field_len, (j + 1) * field_len));
    }

    auto dist_y = math::distance::levenshtein_distance_batched(A, B, char_bits);
    return dist_y.template y2a<E>();
}

/**
 * @brief Impute record `alpha`'s `impute_field` string from a qualifying neighbor.
 *
 * For each compared field, the Levenshtein distance from alpha to record j is checked against that
 * field's own entry in the per-field `threshold` vector (sized to `fields`); fields where alpha is
 * null are skipped. A neighbor qualifies if it is not alpha, has a non-null `impute_field`, and is
 * within threshold on every non-null compared field (the per-field checks are AND-reduced).
 * `compare_fields` defaults to every field but `impute_field`. Candidates are put into a random
 * order -- by an oblivious shuffle, or under SPDZ2k (which has no oblivious permutation) by a
 * bitonic sort on a secret random key -- and the first qualifier (uniformly random) supplies the
 * value. Alpha's own value is returned unchanged when already present. Each field string must fit
 * in sizeof(S)*8.
 *
 * `impl` picks the edit-distance primitive: Hydra for the table/query kernel, Viper for the
 * batched Yao one. Left unset it is read off the cost model in core/math/distance_cost.h, which
 * only sees the network the runtime was told about (`-l` / `-w`) -- so a caller that knows the
 * link it is running on, as the sweep scripts do, should pass the choice rather than leave it to
 * be inferred from a link the engine believes is free. Viper is semi-honest only (see
 * `field_distance_viper`).
 *
 * `char_bits` is how many low bits of a character Viper compares over; Hydra ignores it and always
 * compares whole elements. It defaults to the full share width since a narrower default
 * silently equates characters that differ only above it. Callers that know their alphabet
 * should pass its width; ed_openml holds upper-cased ASCII and passes 8, which is most of the AND
 * gates in the kernel.
 */
template <typename S, typename E, typename Eng, typename Table>
ASharedVector<S, E, Eng> impute(std::vector<Table>& fields, size_t alpha, size_t impute_field,
                                ASharedVector<S, E, Eng> threshold,
                                std::vector<size_t> compare_fields = {},
                                std::optional<math::distance::EditDistanceImpl> impl = std::nullopt,
                                size_t char_bits = 8 * sizeof(S)) {
    auto& engine = fields[impute_field].engine;
    const size_t n = fields[impute_field].size();

    // One threshold per attribute, indexed by field.
    assert(threshold.size() == fields.size());

    if (compare_fields.empty()) {
        for (size_t k = 0; k < fields.size(); ++k) {
            if (k != impute_field) compare_fields.push_back(k);
        }
    }
    assert(!compare_fields.empty());

    // Every field is the same L characters wide, so one choice covers the whole comparison pass.
    namespace md = math::distance;
    const size_t query_len = field_columns<S, E, Eng>(fields[compare_fields.front()]).size();
    const md::EditDistanceWorkload workload{n, query_len, 8 * sizeof(S)};
    md::EditDistanceImpl chosen =
        impl.value_or(md::select_edit_distance_impl(workload, md::NetworkProfile::from(engine)));

    // alpha's string for one field, sliced out of its columns into a length-L vector.
    auto row_alpha = [&](std::vector<ASharedVector<S, E, Eng>>& cols) {
        ASharedVector<S, E, Eng> q(0, engine);
        for (auto& c : cols) q.concatenate(c.slice(alpha, alpha + 1));
        return q;
    };

    // within[j] = 1 iff record j is within threshold on every non-null compared field of alpha.
    auto one_n = engine.public_share_a(Vector<S>(n, S(1)));
    auto within = engine.public_share_a(Vector<S>(n, S(1)));
    for (size_t k : compare_fields) {
        auto cols = field_columns<S, E, Eng>(fields[k]);
        auto query_k = row_alpha(cols);
        auto dist_k = (chosen == md::EditDistanceImpl::Viper)
                          ? field_distance_viper<S, E, Eng>(cols, alpha, char_bits, engine)
                          : math::distance::levenshtein_distance(fields[k], query_k);
        auto present_k = string_present<S, E, Eng>(cols, engine);
        auto present_alpha = present_k.slice(alpha, alpha + 1).repeated_subset_reference(n);
        auto tau_k = threshold.slice(k, k + 1).repeated_subset_reference(n);
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        // `<=` on shares routes through the packed boolean compare circuit, which SPDZ2k cannot
        // run. `compare_b` is the edaBits arithmetic comparison; (dist <= tau) is !(dist > tau).
        ASharedVector<S, E, Eng> eq_k(n, engine), gt_k(n, engine), in_threshold_k(n, engine);
        engine.compare_b(dist_k.vector, tau_k.vector, eq_k.vector, gt_k.vector);
        engine.not_b_1(gt_k.vector, in_threshold_k.vector);
        auto eff_k = *(one_n - *(present_alpha * *(one_n - in_threshold_k)));
#else
        auto in_threshold_k = *(dist_k <= tau_k);
        auto eff_k = *(one_n - *(present_alpha * *(one_n - in_threshold_k)));
#endif
        within = *(within * eff_k);
    }
    stopwatch::timepoint("Edit Distance");

    auto fcols = field_columns<S, E, Eng>(fields[impute_field]);
    const size_t field_len = fcols.size();
    auto own = row_alpha(fcols);
    auto present_j = string_present<S, E, Eng>(fcols, engine);

    // 1 - present(alpha's impute_field), broadcast over the L output characters (pre-shuffle).
    auto one_L = engine.public_share_a(Vector<S>(field_len, S(1)));
    auto is_null_alpha =
        *(one_L - present_j.slice(alpha, alpha + 1).repeated_subset_reference(field_len));
    CDOUGH_SELECTION_TIMEPOINT("Null Checking");

    Vector<S> alpha_mask_plain(n, S(1));
    alpha_mask_plain[alpha] = S(0);
    auto alpha_mask = engine.public_share_a(alpha_mask_plain);

    ASharedVector<S, E, Eng> imputed(0, engine);

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    // The shuffle is replaced by an oblivious sort under a secret random key. Only the eligibility
    // flag and a row label ride along in the sort; the donor characters are gathered afterwards by
    // a one-hot mask, which keeps the sort at two payload columns instead of `field_len` + 3.

    // Qualify: within threshold on every non-null compared field, not alpha, non-null impute_field.
    auto eligible_n = *(*(within * alpha_mask) * present_j);
    CDOUGH_SELECTION_TIMEPOINT("Thresholding");

    // Bitonic sort needs a power-of-two length. Padding rows carry eligible = 0 and label = 0, so
    // they can never be selected wherever the sort places them and need no sentinel key of their
    // own; they are keyed at random like every other row.
    size_t n_pad = 1;
    while (n_pad < n) {
        n_pad *= 2;
    }

    // Random key: the sum of one contribution per party, manifested as arithmetic shares. Each
    // contribution is an authenticated input, so no party can revise it after the fact.
    ASharedVector<S, E, Eng> key(n_pad, engine);
    {
        const int my_id = engine.getPartyID();
        const int num_parties = engine.getNumParties();
        for (int p = 0; p < num_parties; ++p) {
            Vector<S> contribution(n_pad, S(0));
            if (my_id == p) {
                engine.populateLocalRandom(contribution);
            }
            key += engine.secret_share_a(contribution, p);
        }
    }
    CDOUGH_SELECTION_TIMEPOINT("Random Key");

    // Row labels are 1-indexed so that "no eligible record at all" yields label 0, which matches
    // none of the one-hot comparisons below and therefore produces the null string.
    Vector<S> label_plain(n_pad, S(0));
    for (size_t j = 0; j < n; ++j) {
        label_plain[j] = static_cast<S>(j + 1);
    }
    auto label = engine.public_share_a(label_plain);

    ASharedVector<S, E, Eng> eligible(n_pad, engine);
    eligible.slice(0, n) = eligible_n;

    std::vector<ASharedVector<S, E, Eng>*> sort_payload = {&eligible, &label};
    bitonic_sort_edabits(key, sort_payload);
    engine.malicious_check();
    CDOUGH_SELECTION_TIMEPOINT("Bitonic Sort");

    // select[j] = eligible[j] and no eligible record precedes j (in sorted, i.e. random, order).
    auto one_pad = engine.public_share_a(Vector<S>(n_pad, S(1)));
    auto ineligible = *(one_pad - eligible);
    tree_prefix_product(ineligible);
    auto not_yet = engine.public_share_a(Vector<S>(1, S(1)));
    if (n_pad > 1) not_yet.concatenate(ineligible.slice(0, n_pad - 1));
    auto select = *(eligible * not_yet);
    CDOUGH_SELECTION_TIMEPOINT("Prefix Product");

    // Winner's original row label, then a one-hot mask back in the original row order.
    auto winner = *(select * label);
    winner.prefix_sum();
    auto winner_label = winner.slice(n_pad - 1, n_pad).repeated_subset_reference(n);

    Vector<S> labels_public(n);
    for (size_t j = 0; j < n; ++j) {
        labels_public[j] = static_cast<S>(j + 1);
    }
    auto labels_public_a = engine.public_share_a(labels_public);
    ASharedVector<S, E, Eng> onehot(n, engine);
    engine.equal_b(winner_label.vector, labels_public_a.vector, onehot.vector);
    CDOUGH_SELECTION_TIMEPOINT("Gather");

    // Copy the selected donor's string character by character.
    for (size_t l = 0; l < field_len; ++l) {
        auto contrib = *(onehot * fcols[l]);
        contrib.prefix_sum();
        imputed.concatenate(contrib.slice(n - 1, n));
    }
    CDOUGH_SELECTION_TIMEPOINT("Prefix Sum");
#else
    // Shuffle donor columns, distances, present flags, and the alpha mask under one permutation.
    std::vector<ASharedVector<S, E, Eng>*> shuffle_group_a;
    std::vector<BSharedVector<S, E, Eng>*> shuffle_group_b;
    shuffle_group_a.reserve(field_len + 3);
    for (size_t l = 0; l < field_len; ++l) shuffle_group_a.push_back(&fcols[l]);
    shuffle_group_a.push_back(&within);
    shuffle_group_a.push_back(&present_j);
    shuffle_group_a.push_back(&alpha_mask);
    shuffle(shuffle_group_a, shuffle_group_b, n);
    CDOUGH_SELECTION_TIMEPOINT("Shuffle");

    // Qualify: within threshold on every non-null compared field, not alpha, non-null impute_field.
    auto eligible = *(*(within * alpha_mask) * present_j);
    CDOUGH_SELECTION_TIMEPOINT("Thresholding");

    // select[j] = eligible[j] and no eligible record precedes j (in shuffled order).
    auto ineligible = *(one_n - eligible);
    tree_prefix_product(ineligible);
    auto not_yet = engine.public_share_a(Vector<S>(1, S(1)));
    if (n > 1) not_yet.concatenate(ineligible.slice(0, n - 1));
    auto select = *(eligible * not_yet);
    CDOUGH_SELECTION_TIMEPOINT("Prefix Product");

    // Copy the selected donor's string character by character.
    for (size_t l = 0; l < field_len; ++l) {
        auto contrib = *(select * fcols[l]);
        contrib.prefix_sum();
        imputed.concatenate(contrib.slice(n - 1, n));
    }
    CDOUGH_SELECTION_TIMEPOINT("Prefix Sum");
#endif

    // alpha's own value if present, else imputed.
    auto result = multiplex(is_null_alpha, own, imputed);
    stopwatch::timepoint("Selection");
    return result;
}

}  // namespace cdough::operators
