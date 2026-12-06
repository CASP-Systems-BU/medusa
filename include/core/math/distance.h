#include <algorithm>
#include <cstdlib>
#include <optional>

#include "core/containers/a_shared_vector.h"
#include "core/containers/b_shared_vector.h"
#include "core/containers/y_shared_vector.h"
#include "core/operators/circuits.h"
#include "core/operators/common.h"

#ifndef DISTANCE_H
#define DISTANCE_H

// Target number of character pairs per equality block
#ifndef LEVENSHTEIN_EQ_BLOCK_ELEMENTS
#define LEVENSHTEIN_EQ_BLOCK_ELEMENTS (1u << 22)
#endif

/**
 * Fine-grained timepoints inside the distance kernels ("Equality", "Iteration N", ...).
 */
#ifdef CDOUGH_PHASE_TIMEPOINTS_ONLY
#define CDOUGH_KERNEL_TIMEPOINT(label) ((void)0)
#else
#define CDOUGH_KERNEL_TIMEPOINT(label) stopwatch::timepoint(label)
#endif

namespace cdough::math::distance {

/**
 * @brief Ablation switches for the Medusa kernels (all on by default).
 *
 * ED_O1      one batched equality for every iteration (off: one equality per iteration)
 * ED_O2      lazy score: stash the Ph/Mh top bits and settle once (off: update every iteration)
 * ED_O3      stacked independent steps, 11 -> 6 operations (off: the sequential Myers body)
 * ED_HYYRO   Xh = carry | Eq (off: Xh = (sum ^ Pv) | Eq); in the packed kernels only consulted
 *            when ED_O3 is off, since the stacked body is built around the carry form
 * ED_B2A_BATCH  one B2A for Ph and Mh together (Hydra semi-honest; off: two)
 *
 * Process-wide, so the applications (imputation, schema matching) pick it up too. Set it with
 * `ed_opts() = mask` before calling a kernel; the benches expose it as --ed-opts.
 */
enum EDOpt : uint32_t {
    ED_O1 = 1u << 0,
    ED_O2 = 1u << 1,
    ED_O3 = 1u << 2,
    ED_HYYRO = 1u << 3,
    ED_B2A_BATCH = 1u << 4,
    ED_ALL = (1u << 5) - 1,
};

inline uint32_t& ed_opts() {
    // CDOUGH_ED_OPTS (an integer mask) sets the initial value, so whole test suites can be rerun
    // under an ablation without code changes.
    static uint32_t opts = [] {
        const char* env = std::getenv("CDOUGH_ED_OPTS");
        return env ? static_cast<uint32_t>(std::strtoul(env, nullptr, 0)) : uint32_t{ED_ALL};
    }();
    return opts;
}

inline bool ed_on(uint32_t bit) { return (ed_opts() & bit) != 0; }

/**
 * @brief Table-query Myers Levenshtein distance using edabits for SPDZ2k.
 *
 * Each Myers bit-vector is stored
 * unpacked (one authenticated bit per element, bit-major: block `k` = `[k*num_rows,
 * (k+1)*num_rows)`) so it only needs single-bit ops and arithmetic. Equality comes from
 * `equal_b`; the score is summed arithmetically.
 *
 * @param table r x c EncodedTable (each row a length-c string)
 * @param query length-c ASharedVector
 * @return r-length ASharedVector of per-row edit distances
 */
template <typename Table, typename S, typename E, typename Eng>
ASharedVector<S, E, Eng> levenshtein_distance_edabits(Table& table, ASharedVector<S, E, Eng>& query) {
    auto& engine = query.engine;

    const size_t num_rows = table.size();
    const size_t m = query.size();  // == num_cols
    const size_t N = num_rows * m;  // bit-major size of one m-bit state

    // single-bit op helpers
    auto AND = [&](const BSharedVector<S, E, Eng>& a, const BSharedVector<S, E, Eng>& b) {
        BSharedVector<S, E, Eng> o(a.size(), engine);
        engine.and_b_1(a.vector, b.vector, o.vector);
        return o;
    };
    auto OR = [&](const BSharedVector<S, E, Eng>& a, const BSharedVector<S, E, Eng>& b) {
        BSharedVector<S, E, Eng> o(a.size(), engine);
        engine.or_b_1(a.vector, b.vector, o.vector);
        return o;
    };
    auto XOR = [&](const BSharedVector<S, E, Eng>& a, const BSharedVector<S, E, Eng>& b) {
        BSharedVector<S, E, Eng> o(a.size(), engine);
        engine.xor_b_1(a.vector, b.vector, o.vector);
        return o;
    };
    auto NOT = [&](const BSharedVector<S, E, Eng>& a) {
        BSharedVector<S, E, Eng> o(a.size(), engine);
        engine.not_b_1(a.vector, o.vector);
        return o;
    };
    // bit k across all rows
    auto block = [&](const BSharedVector<S, E, Eng>& a, size_t k) {
        BSharedVector<S, E, Eng> o(num_rows, engine);
        o = a.slice(k * num_rows, (k + 1) * num_rows);
        return o;
    };
    // shift left one bit position: block k <- block k-1, block 0 <- 0
    auto shift_left = [&](const BSharedVector<S, E, Eng>& a) {
        BSharedVector<S, E, Eng> o(num_rows, engine);
        o.concatenate(a.slice(0, (m - 1) * num_rows));
        return o;
    };

    // Eq_all[col][i][row] = (query[i] == table[row][col])
    ASharedVector<S, E, Eng> a_concat(0, engine);
    for (auto& [col_name, col_ptr] : table.getSchema()) {
        if (Table::isReserved(col_name)) {
            continue;
        }
        a_concat.concatenate(table.asASharedVector(col_name));
    }
    auto query_full = query.repeated_subset_reference(N);
    auto concat_full = a_concat.cyclic_subset_reference(m);
    const uint32_t opts = ed_opts();
    // O1: one batched equality for all iterations; with O1 off, one per iteration below.
    BSharedVector<S, E, Eng> Eq_all((opts & ED_O1) ? query_full.size() : 0, engine);
    if (opts & ED_O1) {
        engine.equal_b(query_full.vector, concat_full.vector, Eq_all.vector);
    }
    CDOUGH_KERNEL_TIMEPOINT("Equality");

    // public constants: all-ones vector, and a single set LSB (bit 0 only)
    BSharedVector<S, E, Eng> ones_full = engine.public_share_b(cdough::Vector<S>(N, 1));
    BSharedVector<S, E, Eng> bit0 = engine.public_share_b(cdough::Vector<S>(num_rows, 1));
    bit0.concatenate(BSharedVector<S, E, Eng>(N - num_rows, engine));

    // Myers state: Pv = all ones, Mv = 0, score = m
    BSharedVector<S, E, Eng> Pv = ones_full;
    BSharedVector<S, E, Eng> Mv(N, engine);
    ASharedVector<S, E, Eng> score(num_rows, engine);
    score += (S)m;

    for (size_t col = 0; col < m; col++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(col));

        BSharedVector<S, E, Eng> Eqj(N, engine);
        if (opts & ED_O1) {
            Eqj = Eq_all.slice(col * N, (col + 1) * N);
        } else {
            auto qc = query.slice(col, col + 1);
            auto qc_full = qc.repeated_subset_reference(N);
            engine.equal_b(qc_full.vector, a_concat.vector, Eqj.vector);
        }

        BSharedVector<S, E, Eng> Xv = OR(Eqj, Mv);

        // sum = (Eqj & Pv) + Pv. Myers only needs Xh = (sum ^ Pv) | Eqj, which by the Hyyrö
        // identity equals carry | Eqj; so we compute just the carry-into-bit vector and never
        // materialize the sum
        BSharedVector<S, E, Eng> a = AND(Eqj, Pv);
        BSharedVector<S, E, Eng> G = a;
        BSharedVector<S, E, Eng> P = XOR(a, Pv);
        // a ^ Pv, kept (own storage) for the non-Hyyro sum
        BSharedVector<S, E, Eng> P0(P.size(), engine);
        if (!(opts & ED_HYYRO)) {
            P0 = P;
        }
        for (size_t stride = 1; stride < m; stride <<= 1) {
            size_t hi = stride * num_rows;
            size_t len = (m - stride) * num_rows;

            BSharedVector<S, E, Eng> and_lhs(0, engine);
            and_lhs.concatenate(P.slice(hi, N));
            and_lhs.concatenate(P.slice(hi, N));
            BSharedVector<S, E, Eng> and_rhs(0, engine);
            and_rhs.concatenate(G.slice(0, len));
            and_rhs.concatenate(P.slice(0, len));
            BSharedVector<S, E, Eng> prod = AND(and_lhs, and_rhs);

            BSharedVector<S, E, Eng> pg(len, engine);
            pg = prod.slice(0, len);
            BSharedVector<S, E, Eng> G_hi(len, engine);
            G_hi = G.slice(hi, N);
            BSharedVector<S, E, Eng> g_comb = OR(G_hi, pg);

            BSharedVector<S, E, Eng> G_next(0, engine);
            G_next.concatenate(G.slice(0, hi));
            G_next.concatenate(g_comb);
            G = G_next;
            BSharedVector<S, E, Eng> P_next(0, engine);
            P_next.concatenate(P.slice(0, hi));
            P_next.concatenate(prod.slice(len, 2 * len));
            P = P_next;
        }

        // carry into bit k = carry-out of bit k-1 = G[k-1]; carry into bit 0 = 0
        BSharedVector<S, E, Eng> carry(num_rows, engine);
        if (m > 1) {
            carry.concatenate(G.slice(0, (m - 1) * num_rows));
        }
        CDOUGH_KERNEL_TIMEPOINT("Addition");

        // Hyyro off: materialize sum = (a ^ Pv) ^ carry and use Xh = (sum ^ Pv) | Eq.
        BSharedVector<S, E, Eng> Xh = (opts & ED_HYYRO) ? OR(carry, Eqj)
                                                       : OR(XOR(XOR(P0, carry), Pv), Eqj);
        BSharedVector<S, E, Eng> Ph = OR(Mv, NOT(OR(Xh, Pv)));
        BSharedVector<S, E, Eng> Mh = AND(Pv, Xh);

        // score += Ph[m-1] - Mh[m-1] (top bits are already single-bit arithmetic shares)
        BSharedVector<S, E, Eng> ph_top = block(Ph, m - 1);
        BSharedVector<S, E, Eng> mh_top = block(Mh, m - 1);
        ASharedVector<S, E, Eng> ph_top_a(ph_top.vector, engine);
        ASharedVector<S, E, Eng> mh_top_a(mh_top.vector, engine);
        score += ph_top_a;
        score -= mh_top_a;

        // Ph = (Ph << 1) | 1 ;  Mh = Mh << 1
        Ph = OR(shift_left(Ph), bit0);
        Mh = shift_left(Mh);
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");

        Pv = OR(Mh, NOT(OR(Xv, Ph)));
        Mv = AND(Ph, Xv);
    }

    return score;
}

/**
 * @brief Batched table-vs-many-queries Myers Levenshtein distance using edabits, for SPDZ2k.
 *
 * The unpacked sibling of `levenshtein_distance_batched`. Like `levenshtein_distance_edabits`,
 * every Myers bit-vector is stored one authenticated bit per element, bit-major: block `c` (i.e.
 * pattern position `c`) occupies `[c*R, (c+1)*R)`, where a "lane" is one (query, row) pair and
 * `R = n_queries * num_rows`. Only single-bit ops, `equal_b` and arithmetic are used, so nothing
 * touches the packed Boolean primitives SPDZ2k lacks.
 *
 * The pattern is the table row and the text is the query, matching the packed kernel. Output
 * layout: score[q * num_rows + r] = Lev(queries[q], table_row_r).
 *
 * @param table an r x c EncodedTable; each row is a length-c string (one char per column)
 * @param queries length-n vector of length-c BSharedVector queries
 * @param pad_value optional trailing-padding sentinel; when unset, all positions are significant
 *
 * @return an (n_queries * num_rows)-length ASharedVector of distances
 */
template <typename Table, typename S, typename E, typename Eng>
ASharedVector<S, E, Eng> levenshtein_distance_batched_edabits(
    Table& table, std::vector<BSharedVector<S, E, Eng>>& queries,
    std::optional<S> pad_value = std::nullopt) {
    assert(!queries.empty());
    auto& engine = queries[0].engine;

    const size_t n_queries = queries.size();
    const size_t num_rows = table.size();
    const size_t m = queries[0].size();  // == num_cols == pattern length
    const size_t R = n_queries * num_rows;  // one lane per (query, row) pair
    const size_t N = m * R;                 // bit-major size of one m-bit state

    // single-bit op helpers
    auto AND = [&](const BSharedVector<S, E, Eng>& a, const BSharedVector<S, E, Eng>& b) {
        BSharedVector<S, E, Eng> o(a.size(), engine);
        engine.and_b_1(a.vector, b.vector, o.vector);
        return o;
    };
    auto OR = [&](const BSharedVector<S, E, Eng>& a, const BSharedVector<S, E, Eng>& b) {
        BSharedVector<S, E, Eng> o(a.size(), engine);
        engine.or_b_1(a.vector, b.vector, o.vector);
        return o;
    };
    auto XOR = [&](const BSharedVector<S, E, Eng>& a, const BSharedVector<S, E, Eng>& b) {
        BSharedVector<S, E, Eng> o(a.size(), engine);
        engine.xor_b_1(a.vector, b.vector, o.vector);
        return o;
    };
    auto NOT = [&](const BSharedVector<S, E, Eng>& a) {
        BSharedVector<S, E, Eng> o(a.size(), engine);
        engine.not_b_1(a.vector, o.vector);
        return o;
    };
    // block c across all lanes
    auto block = [&](const BSharedVector<S, E, Eng>& a, size_t c) {
        BSharedVector<S, E, Eng> o(R, engine);
        o = a.slice(c * R, (c + 1) * R);
        return o;
    };
    // shift left one bit position: block c <- block c-1, block 0 <- 0
    auto shift_left = [&](const BSharedVector<S, E, Eng>& a) {
        BSharedVector<S, E, Eng> o(R, engine);
        o.concatenate(a.slice(0, (m - 1) * R));
        return o;
    };
    // sum the m blocks of a bit-major vector into one per-lane arithmetic value
    auto block_sum = [&](const ASharedVector<S, E, Eng>& a) {
        ASharedVector<S, E, Eng> acc(R, engine);
        for (size_t c = 0; c < m; ++c) {
            acc += a.slice(c * R, (c + 1) * R);
        }
        return acc;
    };

    // Table characters expanded to the bit-major lane layout:
    // table_expanded[c*R + q*num_rows + r] = table[r][col c]
    ASharedVector<S, E, Eng> a_concat(0, engine);
    for (auto& [col_name, col_ptr] : table.getSchema()) {
        if (Table::isReserved(col_name)) {
            continue;
        }
        a_concat.concatenate(table.asASharedVector(col_name));
    }
    BSharedVector<S, E, Eng> table_expanded(0, engine);
    for (size_t c = 0; c < m; ++c) {
        BSharedVector<S, E, Eng> col_b(a_concat.slice(c * num_rows, (c + 1) * num_rows).vector,
                                       engine);
        table_expanded.concatenate(col_b.cyclic_subset_reference(n_queries));
    }

    // Pattern-side padding trim: nonnull[c] marks a real pattern character.
    // These two are sized up front (SharedVector assignment is elementwise and asserts matching
    // sizes) and stay empty when there is no padding to trim.
    BSharedVector<S, E, Eng> msb_onehot(pad_value.has_value() ? N : 0, engine);
    ASharedVector<S, E, Eng> pattern_len(R, engine);
    BSharedVector<S, E, Eng> sentinel_lane(pad_value.has_value() ? R : 0, engine);
    if (pad_value.has_value()) {
        auto pad_full = engine.public_share_b(cdough::Vector<S>(N, *pad_value));
        BSharedVector<S, E, Eng> is_pad(N, engine), nonnull(N, engine);
        engine.equal_b(table_expanded.vector, pad_full.vector, is_pad.vector);
        engine.not_b_1(is_pad.vector, nonnull.vector);

        // true pattern length per lane
        ASharedVector<S, E, Eng> nonnull_a(nonnull.vector, engine);
        pattern_len = block_sum(nonnull_a);

        // one-hot at the last non-null block: nonnull[c] & !nonnull[c+1] (nonnull[m] = 0)
        BSharedVector<S, E, Eng> next(0, engine);
        next.concatenate(nonnull.slice(R, N));
        next.concatenate(BSharedVector<S, E, Eng>(R, engine));
        msb_onehot = AND(nonnull, NOT(next));

        sentinel_lane = engine.public_share_b(cdough::Vector<S>(R, *pad_value));
    } else {
        pattern_len += (S)m;
    }

    // public constants: all-ones vector, and a single set LSB (block 0 only)
    BSharedVector<S, E, Eng> ones_full = engine.public_share_b(cdough::Vector<S>(N, 1));
    BSharedVector<S, E, Eng> bit0 = engine.public_share_b(cdough::Vector<S>(R, 1));
    bit0.concatenate(BSharedVector<S, E, Eng>(N - R, engine));

    // Myers state: Pv = all ones, Mv = 0, score = pattern length
    BSharedVector<S, E, Eng> Pv = ones_full;
    BSharedVector<S, E, Eng> Mv(N, engine);
    ASharedVector<S, E, Eng> score(R, engine);
    score += pattern_len;
    // Real text length per lane, for empty patterns (see after the loop).
    ASharedVector<S, E, Eng> text_len(pad_value.has_value() ? R : 0, engine);

    for (size_t col = 0; col < m; col++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(col));

        // text character at position `col` for every lane: qc_rows[q*num_rows + r] = queries[q][col]
        BSharedVector<S, E, Eng> qc_rows(0, engine);
        for (size_t q = 0; q < n_queries; ++q) {
            qc_rows.concatenate(queries[q].slice(col, col + 1).repeated_subset_reference(num_rows));
        }

        // Eqj[c*R + lane] = (queries[q][col] == table[r][c])
        BSharedVector<S, E, Eng> Eqj(N, engine);
        engine.equal_b(qc_rows.cyclic_subset_reference(m).vector, table_expanded.vector,
                       Eqj.vector);
        CDOUGH_KERNEL_TIMEPOINT("Equality");

        BSharedVector<S, E, Eng> Xv = OR(Eqj, Mv);

        // sum = (Eqj & Pv) + Pv. Myers only needs Xh = (sum ^ Pv) | Eqj, which by the Hyyro
        // identity equals carry | Eqj; so we compute just the carry-into-bit vector and never
        // materialize the sum
        BSharedVector<S, E, Eng> a = AND(Eqj, Pv);
        BSharedVector<S, E, Eng> G = a;
        BSharedVector<S, E, Eng> P = XOR(a, Pv);
        for (size_t stride = 1; stride < m; stride <<= 1) {
            size_t hi = stride * R;
            size_t len = (m - stride) * R;

            BSharedVector<S, E, Eng> and_lhs(0, engine);
            and_lhs.concatenate(P.slice(hi, N));
            and_lhs.concatenate(P.slice(hi, N));
            BSharedVector<S, E, Eng> and_rhs(0, engine);
            and_rhs.concatenate(G.slice(0, len));
            and_rhs.concatenate(P.slice(0, len));
            BSharedVector<S, E, Eng> prod = AND(and_lhs, and_rhs);

            BSharedVector<S, E, Eng> pg(len, engine);
            pg = prod.slice(0, len);
            BSharedVector<S, E, Eng> G_hi(len, engine);
            G_hi = G.slice(hi, N);
            BSharedVector<S, E, Eng> g_comb = OR(G_hi, pg);

            BSharedVector<S, E, Eng> G_next(0, engine);
            G_next.concatenate(G.slice(0, hi));
            G_next.concatenate(g_comb);
            G = G_next;
            BSharedVector<S, E, Eng> P_next(0, engine);
            P_next.concatenate(P.slice(0, hi));
            P_next.concatenate(prod.slice(len, 2 * len));
            P = P_next;
        }

        // carry into bit c = carry-out of bit c-1 = G[c-1]; carry into bit 0 is 0
        BSharedVector<S, E, Eng> carry(R, engine);
        if (m > 1) {
            carry.concatenate(G.slice(0, (m - 1) * R));
        }
        CDOUGH_KERNEL_TIMEPOINT("Addition");

        BSharedVector<S, E, Eng> Xh = OR(carry, Eqj);
        BSharedVector<S, E, Eng> Ph = OR(Mv, NOT(OR(Xh, Pv)));
        BSharedVector<S, E, Eng> Mh = AND(Pv, Xh);

        // score += Ph[last] - Mh[last] (bits are already single-bit arithmetic shares)
        ASharedVector<S, E, Eng> ph_bit(R, engine), mh_bit(R, engine);
        if (pad_value.has_value()) {
            // read at the last real pattern position, selected obliviously by the one-hot mask
            ASharedVector<S, E, Eng> onehot_a(msb_onehot.vector, engine);
            ASharedVector<S, E, Eng> ph_a(Ph.vector, engine), mh_a(Mh.vector, engine);
            ph_bit = block_sum(*(onehot_a * ph_a));
            mh_bit = block_sum(*(onehot_a * mh_a));

            // a lane stops accumulating once its own text character is padding
            BSharedVector<S, E, Eng> text_is_pad(R, engine), active(R, engine);
            engine.equal_b(qc_rows.vector, sentinel_lane.vector, text_is_pad.vector);
            engine.not_b_1(text_is_pad.vector, active.vector);
            ASharedVector<S, E, Eng> active_a(active.vector, engine);
            ph_bit = *(ph_bit * active_a);
            mh_bit = *(mh_bit * active_a);
            text_len += active_a;
        } else {
            BSharedVector<S, E, Eng> ph_top = block(Ph, m - 1);
            BSharedVector<S, E, Eng> mh_top = block(Mh, m - 1);
            ph_bit = ASharedVector<S, E, Eng>(ph_top.vector, engine);
            mh_bit = ASharedVector<S, E, Eng>(mh_top.vector, engine);
        }
        score += ph_bit;
        score -= mh_bit;

        // Ph = (Ph << 1) | 1 ;  Mh = Mh << 1
        Ph = OR(shift_left(Ph), bit0);
        Mh = shift_left(Mh);
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");

        Pv = OR(Mh, NOT(OR(Xv, Ph)));
        Mv = AND(Ph, Xv);
    }

    if (pad_value.has_value()) {
        // An empty pattern has no last real position, so nothing above was read for it; its
        // distance is the real text length. Its one-hot mask is all zero, so 1 - sum(one-hot)
        // flags it, linearly, and one multiplication adds the text length to exactly those lanes.
        ASharedVector<S, E, Eng> onehot_a(msb_onehot.vector, engine);
        auto is_empty = engine.public_share_a(cdough::Vector<S>(R, S(1)));
        is_empty -= block_sum(onehot_a);
        score += *(is_empty * text_len);
    }

    return score;
}

/**
 * @brief Compute Levenshtein distance between all rows in a table and a query point.
 *
 * This first requires a preprocessing step to get all Eq[j] bitstrings, where Eq[j]_i = (table[*,i]
 * == query[j]). We get this by concatenating all of the columns into one big vector and
 * performing the equality in parallel on each iteration. We then place the bits in the right
 * positions by slicing and shifting.
 *
 * Once we have Eq[j], we perform the Myers bit-vector algorithm as normal over the query vector.
 *
 * Heterogeneous lengths (`pad_value` set): records and query are padded at the end, with a
 * sentinel that is never a real character, to the common width c, and the distance is that of the
 * unpadded strings. The loop is unchanged; only the orientation and the initial state differ.
 * Each row is packed in reverse (bit i = column c-1-i), so its padding lands in the low bits, and
 * the query is consumed in reverse:
 *   - Pv_0 has a 1 exactly at the row's real positions (0^{c-m_i} 1^{m_i} from bit 0 up), and
 *     score_0 = m_i (one batched equality against the sentinel, then a popcount). Pattern rows
 *     below the real ones then reproduce the empty-pattern row D[i][j] = j, so the top row is
 *     the row-m_i of the real pattern.
 *   - The query's padding comes first; on those steps the row-0 carry-in (`Ph |= 1`) is 0, which
 *     makes the step leave Pv, Mv and the score unchanged.
 * Checked exhaustively against plaintext Levenshtein on short ragged strings (and by
 * tests/test_levenshtein.cpp). Under SPDZ2k the edaBit kernel's own padding trim is used.
 *
 * @param table an r x c EncodedTable representing the data
 * @param query a c-length ASharedVector representing the query input
 * @param pad_value optional trailing-padding sentinel (see above); unset, every position counts
 *
 * @return an r-length ASharedVector with the Levenshtein distance between each row of the table and
 * the query
 */
template <typename Table, typename S, typename E, typename Eng>
ASharedVector<S, E, Eng> levenshtein_distance(Table& table, ASharedVector<S, E, Eng>& query,
                                              std::optional<S> pad_value = std::nullopt) {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    // SPDZ2k has no packed boolean ops; route to the unpacked edaBit Myers kernel.
    if (pad_value.has_value()) {
        // A and B shares coincide under SPDZ2k; the batched kernel carries the padding trim.
        auto shares = query.vector;
        std::vector<BSharedVector<S, E, Eng>> queries;
        queries.emplace_back(std::move(shares), query.engine);
        return levenshtein_distance_batched_edabits(table, queries, pad_value);
    }
    return levenshtein_distance_edabits(table, query);
#else
    auto& engine = query.engine;
    size_t num_rows = table.size(), num_cols = query.size();
    auto query_b = query.a2b();
    const bool ragged = pad_value.has_value();

    Vector<S> one_(num_rows, 1);
    auto one = engine.public_share_b(one_);

    using US = std::make_unsigned_t<S>;
    static const size_t B = std::numeric_limits<US>::digits;
    const bool num_cols_aligned = (num_cols % B == 0);
    S top_mask_word = num_cols_aligned ? S(-1) : S((US(1) << (num_cols % B)) - US(1));
    auto full_mask = engine.public_share_b(Vector<S>(num_rows, top_mask_word));

    BSharedVector<S, E, Eng> Pv(num_rows, engine), Mv(num_rows, engine);
    Pv.inplace_invert();
    if (!num_cols_aligned) {
        Pv &= full_mask;
    }

    // since the row vectors and query vector are the same size, m = n = num_cols
    ASharedVector<S, E, Eng> score(num_rows, engine);
    if (!ragged) {
        score += num_cols;
    }

    // concatenate all columns in arithmetic shares first, then a single a2b on the full vector
    ASharedVector<S, E, Eng> a_concat(0, engine);
    for (auto& [col_name, col_ptr] : table.getSchema()) {
        if (Table::isReserved(col_name)) {
            continue;
        }
        a_concat.concatenate(table.asASharedVector(col_name));
    }
    engine.setBatchSize(-1 * engine.get_num_threads());
    auto concat = *a_concat.a2b();

    // Pack per-column bits (column-major, `bits[i * num_rows + r]` = column i of row r, in bit 0)
    // into one word per row: bit k = column k, or column c-1-k when ragged (padding in the low
    // bits). The shifted accumulator has bit 0 clear, so XOR is OR here.
    auto pack_rows = [&](const BSharedVector<S, E, Eng>& bits) {
        BSharedVector<S, E, Eng> w(num_rows, engine);
        for (size_t k = 0; k < num_cols; ++k) {
            const size_t i = ragged ? k : num_cols - 1 - k;
            auto slice = bits.slice(i * num_rows, (i + 1) * num_rows);
            w = *((w << 1) ^ slice);
        }
        return w;
    };

    // Ragged initial state: Pv_0 = the row's real positions, score_0 = m_i, and the query's
    // non-padding bits, which gate the row-0 carry-in step by step.
    std::unique_ptr<BSharedVector<S, E, Eng>> query_nonpad;
    if (ragged) {
        const size_t N = num_rows * num_cols;
        auto ones_n = engine.public_share_b(Vector<S>(N, S(1)));
        auto pad_n = engine.public_share_b(Vector<S>(N, *pad_value));
        auto row_nonpad = *(*(concat == pad_n) ^ ones_n);
        Pv = pack_rows(row_nonpad);
        auto nonpad_a = row_nonpad.b2a_bit();
        for (size_t i = 0; i < num_cols; ++i) {
            score += nonpad_a->slice(i * num_rows, (i + 1) * num_rows);
        }
        auto ones_c = engine.public_share_b(Vector<S>(num_cols, S(1)));
        auto pad_c = engine.public_share_b(Vector<S>(num_cols, *pad_value));
        query_nonpad = std::make_unique<BSharedVector<S, E, Eng>>(*(*(*query_b == pad_c) ^ ones_c));
    }

    const uint32_t opts = ed_opts();

    // single batched equality across all (query[j], column[i][row r]) pairs (O1); with O1 off,
    // each iteration computes its own m*R equalities instead.
    auto query_full = query_b->repeated_subset_reference(num_rows * num_cols);
    auto concat_full = concat.cyclic_subset_reference(num_cols);
    std::unique_ptr<BSharedVector<S, E, Eng>> Eq_all_p;
    if (opts & ED_O1) {
        Eq_all_p = (query_full == concat_full);
    }
    CDOUGH_KERNEL_TIMEPOINT("Equality");
    engine.setBatchSize(-1);

    // buffers for deferred score updates: ph_bits[r*num_cols + j] stores Ph[m-1] from iter j of row
    // r
    BSharedVector<S, E, Eng> ph_bits(num_rows * num_cols, engine);
    BSharedVector<S, E, Eng> mh_bits(num_rows * num_cols, engine);

    BSharedVector<S, E, Eng> Eqj(num_rows, engine);

    size_t col_idx = 0;
    for (auto& [col_name, col_ptr] : table.getSchema()) {
        // skip reserved/internal columns
        if (Table::isReserved(col_name)) {
            continue;
        }

        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(col_idx));

        // Text position of this iteration; the ragged orientation consumes the query backwards.
        const size_t t = ragged ? num_cols - 1 - col_idx : col_idx;

        // shift bits into Eqj from this iteration's slice of Eq_all
        std::unique_ptr<BSharedVector<S, E, Eng>> eq_iter;
        if (!(opts & ED_O1)) {
            auto qj = query_b->slice(t, t + 1);
            auto qj_full = qj.repeated_subset_reference(num_rows * num_cols);
            eq_iter = (qj_full == concat);
        }
        auto Eq_j = (opts & ED_O1)
                        ? Eq_all_p->slice(t * num_rows * num_cols, (t + 1) * num_rows * num_cols)
                        : eq_iter->slice(0, num_rows * num_cols);
        // `==` masks to the LSB, so packing by shift-and-XOR places each bit.
        Eqj = pack_rows(Eq_j);

        BSharedVector<S, E, Eng> Xv(num_rows, engine), Ph(num_rows, engine), Mh(num_rows, engine);
        if (opts & ED_O3) {
            // batch ANDs that all share Eqj
            auto not_Eqj = *~Eqj;
            auto neg_eqj_3 = not_Eqj.concatenated_view(Eqj).concatenated_view(not_Eqj);
            auto rhs_3 = (*~Mv).concatenated_view(Pv).concatenated_view(*~Pv);
            auto and1 = *(neg_eqj_3 & rhs_3);
            Xv = *~(and1.slice(0, num_rows));
            auto eqj_and_pv = and1.slice(num_rows, 2 * num_rows);
            auto not_eqj_not_pv = and1.slice(2 * num_rows, 3 * num_rows);

            auto [sum_ptr, carry_ptr] =
                cdough::operators::parallel_prefix_adder_with_carry<S, E, Eng>(eqj_and_pv, Pv,
                                                                               false);
            if (!num_cols_aligned) {
                *carry_ptr &= full_mask;
            }
            CDOUGH_KERNEL_TIMEPOINT("Addition");

            // Hyyrö: Xh = (sum ^ Pv) | Eqj simplifies to Xh = carry | Eqj
            auto carry_lhs = (*~*carry_ptr).concatenated_view(Pv);
            auto carry_rhs = not_eqj_not_pv.concatenated_view(*carry_ptr);
            auto and2 = *(carry_lhs & carry_rhs);
            auto neg_xhpv = and2.slice(0, num_rows);
            auto pv_and_carry = and2.slice(num_rows, 2 * num_rows);

            auto or_lhs = Mv.concatenated_view(pv_and_carry);
            auto or_rhs = neg_xhpv.concatenated_view(eqj_and_pv);
            auto ph_mh = *(or_lhs | or_rhs);
            Ph = ph_mh.slice(0, num_rows);
            Mh = ph_mh.slice(num_rows, 2 * num_rows);
        } else {
            // Sequential Myers body (no stacking).
            Xv = *(Eqj | Mv);
            auto eqj_and_pv = *(Eqj & Pv);
            auto [sum_ptr, carry_ptr] =
                cdough::operators::parallel_prefix_adder_with_carry<S, E, Eng>(eqj_and_pv, Pv,
                                                                               false);
            if (!num_cols_aligned) {
                *carry_ptr &= full_mask;
                *sum_ptr &= full_mask;
            }
            CDOUGH_KERNEL_TIMEPOINT("Addition");
            BSharedVector<S, E, Eng> Xh(num_rows, engine);
            if (opts & ED_HYYRO) {
                Xh = *(*carry_ptr | Eqj);
            } else {
                Xh = *(*(*sum_ptr ^ Pv) | Eqj);
            }
            Ph = *(Mv | *~(*(Xh | Pv)));
            Mh = *(Pv & Xh);
        }

        if (opts & ED_O2) {
            // stash Ph[m-1] and Mh[m-1] for this iteration
            auto ph_strided = ph_bits.simple_subset_reference(col_idx, num_cols);
            ph_strided.bit_logical_right_shift(Ph, num_cols - 1);
            ph_strided.mask(S(1));
            auto mh_strided = mh_bits.simple_subset_reference(col_idx, num_cols);
            mh_strided.bit_logical_right_shift(Mh, num_cols - 1);
            mh_strided.mask(S(1));
        } else {
            // Eager score: convert this iteration's top bits and update the score now.
            BSharedVector<S, E, Eng> ph_top(num_rows, engine), mh_top(num_rows, engine);
            ph_top.bit_logical_right_shift(Ph, num_cols - 1);
            ph_top.mask(S(1));
            mh_top.bit_logical_right_shift(Mh, num_cols - 1);
            mh_top.mask(S(1));
            if (opts & ED_B2A_BATCH) {
                auto pm = ph_top.concatenated_view(mh_top);
                auto pm_a = pm.b2a_bit();
                score += pm_a->slice(0, num_rows);
                score -= pm_a->slice(num_rows, 2 * num_rows);
            } else {
                auto ph_a1 = ph_top.b2a_bit();
                auto mh_a1 = mh_top.b2a_bit();
                score += *ph_a1;
                score -= *mh_a1;
            }
        }

        Ph <<= 1;
        if (ragged) {
            // Row-0 carry-in only on a real query character: a padding step is then a no-op.
            // Ph << 1 has bit 0 clear, so XOR is OR.
            BSharedVector<S, E, Eng> cin(num_rows, engine);
            cin = query_nonpad->slice(t, t + 1).repeated_subset_reference(num_rows);
            Ph ^= cin;
        } else {
            Ph |= one;
        }
        Mh <<= 1;
        if (!num_cols_aligned) {
            Ph &= full_mask;
            Mh &= full_mask;
        }
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");

        if (opts & ED_O3) {
            // batched computation of both ~Xv & ~Ph and Ph & Xv
            auto neg_xv_ph = *~Xv;
            neg_xv_ph.concatenate(Ph);
            auto neg_ph_xv = *~Ph;
            neg_ph_xv.concatenate(Xv);
            auto and3 = *(neg_xv_ph & neg_ph_xv);
            auto neg_xvph = and3.slice(0, num_rows);
            Mv = and3.slice(num_rows, 2 * num_rows);
            Pv = *(Mh | neg_xvph);
        } else {
            auto xv_or_ph = *(Xv | Ph);
            Mv = *(Ph & Xv);
            Pv = *(Mh | *~xv_or_ph);
        }

        col_idx++;
    }
    engine.setBatchSize(-1);

    if (opts & ED_O2) {
        // sum score across each row
        if (opts & ED_B2A_BATCH) {
            auto ph_mh_b = ph_bits.concatenated_view(mh_bits);
            auto ph_mh_a = ph_mh_b.b2a_bit();
            CDOUGH_KERNEL_TIMEPOINT("B2A");
            auto ph_a = ph_mh_a->slice(0, num_rows * num_cols);
            auto mh_a = ph_mh_a->slice(num_rows * num_cols, 2 * num_rows * num_cols);
            score += ph_a.chunkedSum(num_cols);
            score -= mh_a.chunkedSum(num_cols);
        } else {
            auto ph_a = ph_bits.b2a_bit();
            auto mh_a = mh_bits.b2a_bit();
            CDOUGH_KERNEL_TIMEPOINT("B2A");
            score += ph_a->chunkedSum(num_cols);
            score -= mh_a->chunkedSum(num_cols);
        }
    }
    CDOUGH_KERNEL_TIMEPOINT("Sum");

    return score;
#endif
}

/**
 * @brief Naive Wagner-Fischer Levenshtein distance between every row of a table and a query.
 *
 * The absolute baseline: builds the (m+1) x (n+1) dynamic-programming table cell by cell with
 * comparison/multiplex/addition gates, with no bit-parallel tricks. The R table rows are stacked
 * so each DP cell is a length-R BSharedVector and all rows advance together.
 *
 * @param table an r x c EncodedTable; each row is a length-c string (one char per column)
 * @param query a c-length ASharedVector representing the query input
 *
 * @return an r-length BSharedVector with the Levenshtein distance between each row and the query
 */
template <typename Table, typename S, typename E, typename Eng>
BSharedVector<S, E, Eng> levenshtein_distance_naive_baseline(Table& table,
                                                            ASharedVector<S, E, Eng>& query) {
    auto& engine = query.engine;
    size_t R = table.size();
    size_t n = query.size();
    auto query_b = query.a2b();

    // row characters, one length-R BSharedVector per column, in schema order
    std::vector<BSharedVector<S, E, Eng>> cols;
    for (auto& [col_name, col_ptr] : table.getSchema()) {
        if (Table::isReserved(col_name)) {
            continue;
        }
        auto col_a = table.asASharedVector(col_name);
        cols.push_back(*col_a.a2b());
    }
    size_t m = cols.size();

    auto one = engine.public_share_b(Vector<S>(R, S(1)));

    // prev[i] holds C[i][j-1] across all rows; column 0 is C[i][0] = i
    std::vector<BSharedVector<S, E, Eng>> prev;
    prev.reserve(m + 1);
    for (size_t i = 0; i <= m; i++) {
        prev.push_back(engine.public_share_b(Vector<S>(R, (S)i)));
    }

    for (size_t j = 1; j <= n; j++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(j - 1));
        auto qj = query_b->slice(j - 1, j).repeated_subset_reference(R);
        std::vector<BSharedVector<S, E, Eng>> cur;
        cur.reserve(m + 1);
        cur.push_back(engine.public_share_b(Vector<S>(R, (S)j)));  // C[0][j] = j
        for (size_t i = 1; i <= m; i++) {
            auto eq = (cols[i - 1] == qj);   // 1 if equal else 0
            auto cost = *(*eq ^ one);        // substitution cost: 0 if equal else 1
            auto diag = *(prev[i - 1] + cost);
            auto up = *(cur[i - 1] + one);
            auto left = *(prev[i] + one);
            auto min_ul = cdough::operators::multiplex(*(up < left), left, up);
            auto cell = cdough::operators::multiplex(*(min_ul < diag), diag, min_ul);
            cur.push_back(std::move(cell));
        }
        prev = std::move(cur);
    }

    return std::move(prev[m]);
}

/**
 * @brief Baseline Myers bit-vector Levenshtein distance between every row of a table and a query.
 *
 * Implements Figure 6 of Myers (1999) with no optimizations: the per-character equality vector is
 * recomputed every iteration and the bitwise formulas run in order. Each Myers state variable is a
 * length-R BSharedVector whose elements are the per-row bitstrings, so the row length must fit in
 * one machine word.
 *
 * @param table an r x c EncodedTable; each row is a length-c string (one char per column)
 * @param query a c-length ASharedVector representing the query input
 *
 * @return an r-length BSharedVector with the Levenshtein distance between each row and the query
 */
template <typename Table, typename S, typename E, typename Eng>
BSharedVector<S, E, Eng> levenshtein_distance_myers_baseline(Table& table,
                                                            ASharedVector<S, E, Eng>& query) {
    auto& engine = query.engine;
    size_t R = table.size();
    size_t n = query.size();
    auto query_b = query.a2b();

    std::vector<BSharedVector<S, E, Eng>> cols;
    for (auto& [col_name, col_ptr] : table.getSchema()) {
        if (Table::isReserved(col_name)) {
            continue;
        }
        auto col_a = table.asASharedVector(col_name);
        cols.push_back(*col_a.a2b());
    }
    size_t m = cols.size();  // row string length = pattern length

    using US = std::make_unsigned_t<S>;
    static const size_t B = std::numeric_limits<US>::digits;
    assert(m <= B && "baseline Myers requires row length <= machine word bits");

    S full_word = (m % B == 0) ? S(-1) : S((US(1) << m) - US(1));
    auto mask = engine.public_share_b(Vector<S>(R, full_word));
    auto one = engine.public_share_b(Vector<S>(R, S(1)));

    BSharedVector<S, E, Eng> Pv(R, engine), Mv(R, engine);
    Pv.inplace_invert();
    Pv &= mask;

    BSharedVector<S, E, Eng> score = engine.public_share_b(Vector<S>(R, (S)m));

    for (size_t j = 0; j < n; j++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(j));
        auto qj = query_b->slice(j, j + 1).repeated_subset_reference(R);

        // Eq bit i (per row) = (row char i == query char j); recomputed every iteration
        BSharedVector<S, E, Eng> Eq(R, engine);
        for (int i = (int)m - 1; i >= 0; i--) {
            auto bit = *(cols[i] == qj);
            Eq = *((Eq << 1) ^ bit);
        }
        CDOUGH_KERNEL_TIMEPOINT("Equality");

        auto Xv = *(Eq | Mv);
        auto eq_and_pv = *(Eq & Pv);
        auto sum = *(eq_and_pv + Pv);
        sum &= mask;
        CDOUGH_KERNEL_TIMEPOINT("Addition");
        auto Xh = *(*(sum ^ Pv) | Eq);
        auto Ph = *(Mv | *~(*(Xh | Pv)));
        Ph &= mask;
        auto Mh = *(Pv & Xh);

        // score += Ph[m-1] - Mh[m-1]
        BSharedVector<S, E, Eng> ph_bit(R, engine), mh_bit(R, engine);
        ph_bit.bit_logical_right_shift(Ph, m - 1);
        ph_bit.mask(S(1));
        mh_bit.bit_logical_right_shift(Mh, m - 1);
        mh_bit.mask(S(1));
        score = *(score + ph_bit);
        score = *(score - mh_bit);

        Ph <<= 1;
        Ph |= one;  // edit-distance boundary: horizontal +1 along the first column
        Ph &= mask;
        Mh <<= 1;
        Mh &= mask;
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");
        Pv = *(Mh | *~(*(Xv | Ph)));
        Pv &= mask;
        Mv = *(Ph & Xv);
    }

    return score;
}

/**
 * @brief Adds two W-word numbers `a` and `b` (low word first) and returns the
 * sum alongside the cross-word carry-in vector (carry[i] = carry into bit i).
 * The W*B bits are treated as one number and added with a ripple carry; every
 * `^` is free and every `&` is one half-gate.
 */
template <typename S, typename Eng>
static std::pair<cdough::yao::YSharedVector<S, Eng>, cdough::yao::YSharedVector<S, Eng>>
multi_word_add_with_carry(const cdough::yao::YSharedVector<S, Eng>& a,
                          const cdough::yao::YSharedVector<S, Eng>& b) {
    size_t W = a.size();
    using US = std::make_unsigned_t<S>;
    static const size_t B = std::numeric_limits<US>::digits;

    if (W == 1) {
        return a.ripple_carry_adder_with_carry(b);
    }

    auto& engine = a.engine;
    cdough::yao::YSharedVector<S, Eng> sum(W, engine), carry(W, engine);
    const bool m = a.mal();
    // The carry chains across the whole W*B-bit lane, so both operands need to
    // be one flat run: `flat()` shares the store for a slice and only copies a
    // concatenated view.
    auto af = a.flat(), bf = b.flat();
    // One lane of W*B bits: word w bit b lives at flat index w*B + b, which is
    // exactly the global bit index, so the whole number is contiguous.
    cdough::yao::ripple_carry_add(&a.ctx(), af.view(), bf.view(), sum.mutable_view(),
                               carry.mutable_view(), 1, W * B,
                               m ? af.abits() : nullptr, m ? bf.abits() : nullptr,
                               m ? sum.mutable_abits() : nullptr,
                               m ? carry.mutable_abits() : nullptr,
                               m ? af.lam() : nullptr, m ? bf.lam() : nullptr,
                               m ? sum.mutable_lam() : nullptr,
                               m ? carry.mutable_lam() : nullptr);
    return {std::move(sum), std::move(carry)};
}

/**
 * @brief Compute Levenshtein distance between two input vectors x (length m) and y (length n).
 *
 * Myers bit-vector algorithm with state packed into W = ceil(m / B) words of B bits each.
 * Implemented entirely over YSharedVector.
 *
 * @param x a YSharedVector of length m
 * @param y a YSharedVector of length n
 * @param yao the Yao_2PC engine used to public-share constants.
 *
 * @return a YSharedVector of size 1 holding the Levenshtein distance between x and y
 */
template <typename S, typename Eng>
cdough::yao::YSharedVector<S, Eng> levenshtein_distance(
    cdough::yao::YSharedVector<S, Eng>& x, cdough::yao::YSharedVector<S, Eng>& y,
    size_t char_bits = std::numeric_limits<std::make_unsigned_t<S>>::digits) {
    auto& engine = x.engine;
    size_t m = x.size(), n = y.size();
    if (m == 0) {
        return engine.public_share_y(Vector<S>(1, (S)n));
    }
    if (n == 0) {
        return engine.public_share_y(Vector<S>(1, (S)m));
    }

    cdough::yao::YSharedVector<S, Eng>*px = &x, *py = &y;
    if (n > m) {
        std::swap(px, py);
        std::swap(m, n);
    }

    static const size_t B = std::numeric_limits<std::make_unsigned_t<S>>::digits;
    using US = std::make_unsigned_t<S>;
    size_t W = (m + B - 1) / B;
    int msb_bit = (m - 1) % B;
    const bool m_aligned = (m % B == 0);

    S top_mask_word = (m % B == 0) ? S(-1) : S((US(1) << (m % B)) - US(1));

    // Clear the bits above m in the state's top word.
    auto clear_top = [&](cdough::yao::YSharedVector<S, Eng>& v) {
        v.slice(W - 1, W).mask(top_mask_word);
    };

    cdough::yao::YSharedVector<S, Eng> Pv(W, engine), Mv(W, engine);
    Pv.inplace_invert();
    if (!m_aligned) {
        clear_top(Pv);
    }

    const uint32_t opts = ed_opts();
    // O1 off: one equality per iteration instead of a block of rows at a time.
    const size_t rows_per_block =
        (opts & ED_O1) ? std::clamp<size_t>(size_t{LEVENSHTEIN_EQ_BLOCK_ELEMENTS} / m, 1, n) : 1;
    cdough::yao::YSharedVector<S, Eng> Eq_block(0, engine);
    size_t block_start = 0, block_end = 0;

    cdough::yao::YSharedVector<S, Eng> ph_bits(n, engine), mh_bits(n, engine);
    // O2 off: running sums of the Ph/Mh top bits, updated every iteration.
    cdough::yao::YSharedVector<S, Eng> acc_ph = engine.public_share_y(Vector<S>(1, S(0)));
    cdough::yao::YSharedVector<S, Eng> acc_mh = engine.public_share_y(Vector<S>(1, S(0)));

    auto one_share = engine.public_share_y(Vector<S>(1, S(1)));
    auto zero_share = engine.public_share_y(Vector<S>(1, S(0)));
    cdough::yao::YSharedVector<S, Eng> Eqj(W, engine);
    cdough::yao::YSharedVector<S, Eng> Ph_high(W, engine), Mh_high(W, engine);
    cdough::yao::YSharedVector<S, Eng> Ph_shifted(W, engine), Mh_shifted(W, engine);

    for (size_t j = 0; j < n; j++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(j));

        if (j >= block_end) {
            block_start = j;
            block_end = std::min(j + rows_per_block, n);
            auto py_block = py->slice(block_start, block_end);
            Eq_block = py_block.broadcast_equality(*px, char_bits);
        }
        const size_t r = j - block_start;
        auto Eq_j = Eq_block.slice(r * m, (r + 1) * m);
        Eqj.pack_from(Eq_j, 0);

        cdough::yao::YSharedVector<S, Eng> Xv(W, engine), Ph(W, engine), Mh(W, engine);
        if (opts & ED_O3) {
            auto neg_eqj_3 = (~Eqj).concatenated_view(Eqj).concatenated_view(~Eqj);
            auto rhs_3 = (~Mv).concatenated_view(Pv).concatenated_view(~Pv);
            auto and1 = neg_eqj_3 & rhs_3;
            Xv = ~(and1.slice(0, W));
            auto eqj_and_pv = and1.slice(W, 2 * W);
            auto not_eqj_not_pv = and1.slice(2 * W, 3 * W);

            auto [sum_val, carry_val] = multi_word_add_with_carry<S>(eqj_and_pv, Pv);
            if (!m_aligned) {
                clear_top(carry_val);
            }
            CDOUGH_KERNEL_TIMEPOINT("Addition");

            auto carry_lhs = (~carry_val).concatenated_view(Pv);
            auto carry_rhs = not_eqj_not_pv.concatenated_view(carry_val);
            auto and2 = carry_lhs & carry_rhs;
            auto neg_xhpv = and2.slice(0, W);
            auto pv_and_carry = and2.slice(W, 2 * W);

            auto or_lhs = Mv.concatenated_view(pv_and_carry);
            auto or_rhs = neg_xhpv.concatenated_view(eqj_and_pv);
            auto ph_mh = or_lhs | or_rhs;
            Ph = ph_mh.slice(0, W);
            Mh = ph_mh.slice(W, 2 * W);
        } else {
            // Sequential Myers body (no stacking): Xv = Eq|Mv; a = Eq&Pv; sum = a+Pv;
            // Xh = carry|Eq (Hyyro) or (sum^Pv)|Eq; Ph = Mv|~(Xh|Pv); Mh = Pv&Xh.
            Xv = Eqj | Mv;
            auto eqj_and_pv = Eqj & Pv;
            auto [sum_val, carry_val] = multi_word_add_with_carry<S>(eqj_and_pv, Pv);
            if (!m_aligned) {
                clear_top(carry_val);
                clear_top(sum_val);
            }
            CDOUGH_KERNEL_TIMEPOINT("Addition");
            cdough::yao::YSharedVector<S, Eng> Xh(W, engine);
            if (opts & ED_HYYRO) {
                Xh = carry_val | Eqj;
            } else {
                Xh = (sum_val ^ Pv) | Eqj;
            }
            Ph = Mv | ~(Xh | Pv);
            Mh = Pv & Xh;
        }
        if (!m_aligned) {
            clear_top(Ph);
        }

        // Bit (m-1) sits at bit msb_bit of the last word. Extract into bit 0 of element j.
        cdough::yao::YSharedVector<S, Eng> ph_bits_j(1, engine), mh_bits_j(1, engine);
        ph_bits_j.bit_logical_right_shift(Ph.slice(W - 1, W), msb_bit);
        ph_bits_j.mask(S(1));
        mh_bits_j.bit_logical_right_shift(Mh.slice(W - 1, W), msb_bit);
        mh_bits_j.mask(S(1));
        if (opts & ED_O2) {
            constexpr size_t bpe = cdough::yao::YSharedVector<S, Eng>::bits_per_elt;
            const bool m = ph_bits.mal();
            for (size_t b = 0; b < bpe; ++b) {
                ph_bits.mutable_view()[j * bpe + b] = ph_bits_j.view()[b];
                mh_bits.mutable_view()[j * bpe + b] = mh_bits_j.view()[b];
                if (m) {
                    ph_bits.mutable_abits()[j * bpe + b] = ph_bits_j.abits()[b];
                    mh_bits.mutable_abits()[j * bpe + b] = mh_bits_j.abits()[b];
                    ph_bits.mutable_lam()[j * bpe + b] = ph_bits_j.lam()[b];
                    mh_bits.mutable_lam()[j * bpe + b] = mh_bits_j.lam()[b];
                }
            }
        } else {
            // Eager score: one adder per counter per iteration.
            auto [next_ph, _cp] = acc_ph.ripple_carry_adder_with_carry(ph_bits_j);
            auto [next_mh, _cm] = acc_mh.ripple_carry_adder_with_carry(mh_bits_j);
            acc_ph = next_ph;
            acc_mh = next_mh;
        }

        Ph_high.bit_logical_right_shift(Ph, B - 1);
        Ph_high.mask(S(1));
        Mh_high.bit_logical_right_shift(Mh, B - 1);
        Mh_high.mask(S(1));

        auto carry_for_ph =
            (W > 1) ? one_share.concatenated_view(Ph_high.slice(0, W - 1)) : one_share;
        auto carry_for_mh =
            (W > 1) ? zero_share.concatenated_view(Mh_high.slice(0, W - 1)) : zero_share;

        Ph_shifted.bit_left_shift(Ph, 1);
        Mh_shifted.bit_left_shift(Mh, 1);
        Ph = Ph_shifted ^ carry_for_ph;
        Mh = Mh_shifted ^ carry_for_mh;
        if (!m_aligned) {
            clear_top(Ph);
            clear_top(Mh);
        }
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");

        if (opts & ED_O3) {
            auto neg_xv_ph = (~Xv).concatenated_view(Ph);
            auto neg_ph_xv = (~Ph).concatenated_view(Xv);
            auto neg_xvph_mv = neg_xv_ph & neg_ph_xv;
            auto neg_xvph = neg_xvph_mv.slice(0, W);
            Mv = neg_xvph_mv.slice(W, 2 * W);
            Pv = Mh | neg_xvph;
        } else {
            auto xv_or_ph = Xv | Ph;
            Mv = Ph & Xv;
            Pv = Mh | ~xv_or_ph;
        }
        if (!m_aligned) {
            clear_top(Pv);
        }
    }

    cdough::yao::YSharedVector<S, Eng> sum_ph(1, engine), sum_mh(1, engine);
    if (opts & ED_O2) {
        // only bit 0 of each element holds a meaningful value
        ph_bits.set_effective_bits(1);
        mh_bits.set_effective_bits(1);
        sum_ph = ph_bits.popcount();
        sum_mh = mh_bits.popcount();
    } else {
        sum_ph = acc_ph;
        sum_mh = acc_mh;
    }
    CDOUGH_KERNEL_TIMEPOINT("Popcount");

    auto m_plus_one = engine.public_share_y(Vector<S>(1, (S)(m + 1)));
    auto neg_mh = ~sum_mh;
    auto [m_plus_ph, _c1] = m_plus_one.ripple_carry_adder_with_carry(sum_ph);
    auto [score, _c2] = m_plus_ph.ripple_carry_adder_with_carry(neg_mh);
    CDOUGH_KERNEL_TIMEPOINT("Sum");

    engine.flush_yao();
    CDOUGH_KERNEL_TIMEPOINT("Flush");

    return score;
}

/**
 * @brief Batched all-pairs Levenshtein distance over Yao shares.
 *
 * Computes Lev(A[i], B[j]) for every i in [0, |A|), j in [0, |B|) and returns a
 * YSharedVector of size |A| * |B| with out[i * |B| + j] = Lev(A[i], B[j]).
 *
 * Every pair is one SIMD lane of a single bit-parallel Myers pass, so all pairs
 * advance together.
 * Each A[i] is the Myers "pattern" packed into one machine word, so every |A[i]|
 * must fit in the share bit width B. Element lengths may differ (ragged /
 * unpadded inputs): the per-lane pattern mask, the per-lane msb position, and
 * the per-iteration "active" mask are public constants derived from the (public)
 * element sizes, so a lane whose text is exhausted simply stops contributing to
 * its running score. Passing uniformly zero-padded inputs makes every lane share
 * the same geometry and hides the individual lengths.
 *
 * When `pad_value` is set, every input is expected to be uniformly padded (to a
 * common length L) with that sentinel character, and the per-lane length geometry
 * that would otherwise leak the true lengths is derived *obliviously* from the
 * sentinel instead of from the public element sizes: trailing-sentinel text
 * columns do not advance the score, and the score is read at (and seeded from)
 * the real, secret pattern length. The result therefore equals the trimmed edit
 * distance of the un-padded strings while keeping uniform, length-hiding
 * geometry. This relies on the padding being strictly trailing and the sentinel
 * never appearing as a genuine character.
 *
 * @param A vector of YSharedVector patterns (each length <= B)
 * @param B vector of YSharedVector texts
 * @param char_bits number of low bits that distinguish two characters
 * @param pad_value optional trailing-padding sentinel; when set, the padding is
 *        obliviously trimmed (see above). When unset, lengths come from the
 *        public element sizes.
 *
 * @return YSharedVector of size |A| * |B| holding the pairwise distances
 */
template <typename S, typename Eng>
cdough::yao::YSharedVector<S, Eng> levenshtein_distance_batched(
    std::vector<cdough::yao::YSharedVector<S, Eng>>& A,
    std::vector<cdough::yao::YSharedVector<S, Eng>>& B,
    size_t char_bits = std::numeric_limits<std::make_unsigned_t<S>>::digits,
    std::optional<S> pad_value = std::nullopt) {
    using Y = cdough::yao::YSharedVector<S, Eng>;
    using US = std::make_unsigned_t<S>;
    assert(!A.empty() && !B.empty());
    auto& engine = A[0].engine;
    static const size_t B_bits = std::numeric_limits<US>::digits;
    constexpr size_t bpe = Y::bits_per_elt;

    const size_t nA = A.size(), nB = B.size();
    const size_t P = nA * nB;  // one lane per pair

    // Public per-lane geometry derived from the (public) element lengths. Lane
    // p = i * nB + j has pattern A[i] (length m) and text B[j] (length n).
    size_t max_m = 0, max_n = 0;
    for (auto& a : A) max_m = std::max(max_m, a.size());
    for (auto& b : B) max_n = std::max(max_n, b.size());
    assert(max_m <= B_bits &&
           "levenshtein_distance_batched (Yao): pattern length exceeds share bit width");

    Vector<S> top_mask_data(P), msb_onehot_data(P), m_plus_one_data(P);
    std::vector<size_t> n_of(P);
    Vector<S> empty_data(P, S(0));
    bool any_empty = false;
    for (size_t i = 0; i < nA; ++i) {
        size_t m = A[i].size();
        S tm = (m % B_bits == 0) ? S(-1) : S((US(1) << (m % B_bits)) - US(1));  // low m bits
        S oh = (m == 0) ? S(0) : S(US(1) << (m - 1));                           // bit m-1
        for (size_t j = 0; j < nB; ++j) {
            size_t p = i * nB + j;
            top_mask_data[p] = tm;
            msb_onehot_data[p] = oh;
            m_plus_one_data[p] = static_cast<S>(m + 1);
            n_of[p] = B[j].size();
            empty_data[p] = (m == 0) ? S(1) : S(0);
            any_empty = any_empty || (m == 0);
        }
    }
    auto full_mask = engine.public_share_y(top_mask_data);
    auto msb_onehot = engine.public_share_y(msb_onehot_data);
    auto one_y = engine.public_share_y(Vector<S>(P, S(1)));

    // Precompute the per-pattern-position character columns once. xcols[pos][p]
    // holds A[i][pos] (lanes whose pattern is shorter than pos keep the zero
    // label; those bits are cleared by full_mask below).
    std::vector<Y> xcols;
    xcols.reserve(max_m);
    for (size_t pos = 0; pos < max_m; ++pos) {
        Y xchar(P, engine);
        for (size_t i = 0; i < nA; ++i) {
            if (pos >= A[i].size()) continue;
            for (size_t j = 0; j < nB; ++j) {
                size_t p = i * nB + j;
                for (size_t b = 0; b < bpe; ++b) {
                    xchar.mutable_view()[p * bpe + b] = A[i].view()[pos * bpe + b];
                    if (xchar.mal()) {
                        xchar.mutable_abits()[p * bpe + b] = A[i].abits()[pos * bpe + b];
                        xchar.mutable_lam()[p * bpe + b] = A[i].lam()[pos * bpe + b];
                    }
                }
            }
        }
        xchar.set_effective_bits(char_bits);
        xcols.push_back(std::move(xchar));
    }

    // Score seed (D[m][0] = m, so m + 1 for the final adder)
    Y m_plus_one(P, engine);
    std::optional<Y> sentinel_y;
    if (pad_value.has_value()) {
        auto sent = engine.public_share_y(Vector<S>(P, *pad_value));
        sent.set_effective_bits(char_bits);
        // nonnull[p] has bit `pos` = (A[i][pos] != sentinel); m_count[p] counts those bits
        Y nonnull(P, engine), m_count(P, engine);
        for (size_t pos = 0; pos < max_m; ++pos) {
            Y nn = ~(xcols[pos] == sent);
            nn.mask(S(1));
            Y sh(P, engine);
            sh.bit_left_shift(nn, static_cast<int>(pos));
            nonnull ^= sh;
            auto [s, c] = m_count.ripple_carry_adder_with_carry(nn);
            m_count = std::move(s);
        }
        nonnull &= full_mask;
        // one-hot at the last non-null bit = nonnull & ~(nonnull >> 1)
        Y nn_sh(P, engine);
        nn_sh.bit_logical_right_shift(nonnull, 1);
        msb_onehot = nonnull & ~nn_sh;
        auto [mp1, c] = m_count.ripple_carry_adder_with_carry(one_y);
        m_plus_one = std::move(mp1);
        sentinel_y = std::move(sent);
    } else {
        m_plus_one = engine.public_share_y(m_plus_one_data);
    }

    // Myers state, one word per lane
    Y Pv(P, engine), Mv(P, engine);
    Pv.inplace_invert();
    Pv &= full_mask;

    // Running per-lane counts of horizontal +/- deltas (score = m + sum_ph - sum_mh)
    Y sum_ph(P, engine), sum_mh(P, engine);

    auto or_reduce_to_bit0 = [&](Y v) -> Y {
        // OR every bit of each word down to bit 0
        for (size_t s = B_bits / 2; s >= 1; s >>= 1) {
            Y sh(P, engine);
            sh.bit_logical_right_shift(v, static_cast<int>(s));
            v = v | sh;
        }
        v.mask(S(1));
        return v;
    };

    // An empty pattern has no msb position, so the reads below give it nothing; its distance is
    // the text length, i.e. +1 per real text character (row 0: D[0][t] = t). Its read bit is then
    // 0, so XORing this flag in before the activity mask adds exactly that, with no extra AND per
    // step. With padding the flag is derived obliviously from the (secret) one-hot.
    std::optional<Y> empty_y;
    if (sentinel_y.has_value()) {
        Y e = ~or_reduce_to_bit0(msb_onehot);
        e.mask(S(1));
        empty_y = std::move(e);
    } else if (any_empty) {
        empty_y = engine.public_share_y(empty_data);
    }

    for (size_t t = 0; t < max_n; ++t) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(t));

        // Text character at position t for every lane
        Y ychar(P, engine);
        for (size_t i = 0; i < nA; ++i) {
            for (size_t j = 0; j < nB; ++j) {
                if (t >= B[j].size()) continue;
                size_t p = i * nB + j;
                for (size_t b = 0; b < bpe; ++b) {
                    ychar.mutable_view()[p * bpe + b] = B[j].view()[t * bpe + b];
                    if (ychar.mal()) {
                        ychar.mutable_abits()[p * bpe + b] = B[j].abits()[t * bpe + b];
                        ychar.mutable_lam()[p * bpe + b] = B[j].lam()[t * bpe + b];
                    }
                }
            }
        }
        ychar.set_effective_bits(char_bits);

        // Eqj[p] bit pos = (A[i][pos] == B[j][t]); bits beyond the pattern length
        // are cleared by full_mask
        Y Eqj(P, engine);
        for (size_t pos = 0; pos < max_m; ++pos) {
            Y eqbit = (xcols[pos] == ychar);
            Y shifted(P, engine);
            shifted.bit_left_shift(eqbit, static_cast<int>(pos));
            Eqj ^= shifted;
        }
        Eqj &= full_mask;
        CDOUGH_KERNEL_TIMEPOINT("Equality");

        // Single-word Myers update
        Y Xv = Eqj | Mv;
        Y eq_and_pv = Eqj & Pv;
        auto [sum_val, sum_carry] = eq_and_pv.ripple_carry_adder_with_carry(Pv);
        sum_val &= full_mask;
        Y Xh = (sum_val ^ Pv) | Eqj;
        Y Ph = Mv | ~(Xh | Pv);
        Ph &= full_mask;
        Y Mh = Pv & Xh;
        CDOUGH_KERNEL_TIMEPOINT("Addition");

        // score += Ph[m-1] - Mh[m-1], but only while the lane's text is unexhausted
        Y ph_bit = or_reduce_to_bit0(Ph & msb_onehot);
        Y mh_bit = or_reduce_to_bit0(Mh & msb_onehot);
        Y active_y(P, engine);
        if (sentinel_y.has_value()) {
            active_y = ~(ychar == *sentinel_y);
            active_y.mask(S(1));
        } else {
            Vector<S> active_data(P, S(0));
            for (size_t p = 0; p < P; ++p) {
                active_data[p] = (t < n_of[p]) ? S(1) : S(0);
            }
            active_y = engine.public_share_y(active_data);
        }
        if (empty_y.has_value()) {
            ph_bit ^= *empty_y;
        }
        ph_bit &= active_y;
        mh_bit &= active_y;
        auto [nsp, c2] = sum_ph.ripple_carry_adder_with_carry(ph_bit);
        sum_ph = std::move(nsp);
        auto [nsm, c3] = sum_mh.ripple_carry_adder_with_carry(mh_bit);
        sum_mh = std::move(nsm);

        // Shift the horizontal vectors down a row and advance the vertical state
        Y Ph_sh(P, engine), Mh_sh(P, engine);
        Ph_sh.bit_left_shift(Ph, 1);
        Ph_sh ^= one_y;
        Ph_sh &= full_mask;
        Mh_sh.bit_left_shift(Mh, 1);
        Mh_sh &= full_mask;
        Pv = Mh_sh | ~(Xv | Ph_sh);
        Pv &= full_mask;
        Mv = Ph_sh & Xv;
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");
    }

    // score = m + sum_ph - sum_mh = (m + 1) + sum_ph + ~sum_mh
    auto [acc, c4] = m_plus_one.ripple_carry_adder_with_carry(sum_ph);
    Y neg_mh = ~sum_mh;
    auto [score, c5] = acc.ripple_carry_adder_with_carry(neg_mh);
    CDOUGH_KERNEL_TIMEPOINT("Sum");

    engine.flush_yao();
    CDOUGH_KERNEL_TIMEPOINT("Flush");

    return score;
}

/**
 * @brief Naive Wagner-Fischer Levenshtein distance between two strings.
 *
 * The absolute baseline: fills the (m+1) x (n+1) dynamic-programming table one cell at a time using
 * comparison/multiplex/addition gates, with no bit-parallel tricks and no vectorization.
 *
 * @param x a BSharedVector of length m (one character per element)
 * @param y a BSharedVector of length n (one character per element)
 *
 * @return a BSharedVector of size 1 holding the Levenshtein distance between x and y
 */
template <typename S, typename E, typename Eng>
BSharedVector<S, E, Eng> levenshtein_distance_naive_baseline(BSharedVector<S, E, Eng>& x,
                                                            BSharedVector<S, E, Eng>& y) {
    auto& engine = x.engine;
    size_t m = x.size(), n = y.size();
    if (m == 0) {
        return engine.public_share_b(Vector<S>(1, (S)n));
    }
    if (n == 0) {
        return engine.public_share_b(Vector<S>(1, (S)m));
    }

    auto one = engine.public_share_b(Vector<S>(1, S(1)));

    // prev[i] holds C[i][j-1]; column 0 is C[i][0] = i
    std::vector<BSharedVector<S, E, Eng>> prev;
    prev.reserve(m + 1);
    for (size_t i = 0; i <= m; i++) {
        prev.push_back(engine.public_share_b(Vector<S>(1, (S)i)));
    }

    for (size_t j = 1; j <= n; j++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(j - 1));
        auto yj = y.slice(j - 1, j);
        std::vector<BSharedVector<S, E, Eng>> cur;
        cur.reserve(m + 1);
        cur.push_back(engine.public_share_b(Vector<S>(1, (S)j)));  // C[0][j] = j
        for (size_t i = 1; i <= m; i++) {
            auto xi = x.slice(i - 1, i);
            auto eq = (xi == yj);        // 1 if equal else 0
            auto cost = *(*eq ^ one);    // substitution cost: 0 if equal else 1
            auto diag = *(prev[i - 1] + cost);
            auto up = *(cur[i - 1] + one);
            auto left = *(prev[i] + one);
            auto min_ul = cdough::operators::multiplex(*(up < left), left, up);
            auto cell = cdough::operators::multiplex(*(min_ul < diag), diag, min_ul);
            cur.push_back(std::move(cell));
        }
        prev = std::move(cur);
    }

    return std::move(prev[m]);
}

/**
 * @brief Baseline Myers bit-vector Levenshtein distance between two strings.
 *
 * Implements Myers algorithm with no optimizations: the equality vector is recomputed
 * every iteration and the bitwise formulas run in order.
 *
 * @param x a BSharedVector of length m (one character per element)
 * @param y a BSharedVector of length n (one character per element)
 *
 * @return a BSharedVector of size 1 holding the Levenshtein distance between x and y
 */
template <typename S, typename E, typename Eng>
BSharedVector<S, E, Eng> levenshtein_distance_myers_baseline(BSharedVector<S, E, Eng>& x,
                                                            BSharedVector<S, E, Eng>& y) {
    auto& engine = x.engine;
    size_t m = x.size(), n = y.size();
    if (m == 0) {
        return engine.public_share_b(Vector<S>(1, (S)n));
    }
    if (n == 0) {
        return engine.public_share_b(Vector<S>(1, (S)m));
    }

    // Each Myers state variable is spread down a length-m BSharedVector, one bit per element
    auto ones = engine.public_share_b(Vector<S>(m, S(1)));

    auto Pv = engine.public_share_b(Vector<S>(m, S(1)));  // Pv starts all-ones
    BSharedVector<S, E, Eng> Mv(m, engine);               // Mv starts all-zeros

    auto score = engine.public_share_b(Vector<S>(1, (S)m));

    for (size_t j = 0; j < n; j++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(j));
        // Eq: element i = (x[i] == y[j]); recomputed every iteration
        auto yj = y.slice(j, j + 1).repeated_subset_reference(m);
        auto Eq = *(x == yj);
        CDOUGH_KERNEL_TIMEPOINT("Equality");

        auto Xv = *(Eq | Mv);

        // (Eq & Pv) + Pv, carry propagating down the vector via a Kogge-Stone prefix adder
        // p = propagate, g = generate; carry into element i is the prefix-OR of generates
        auto a = *(Eq & Pv);
        auto p = *(a ^ Pv);
        auto g = *(a & Pv);

        BSharedVector<S, E, Eng> G(m, engine), Pp(m, engine);
        G = g;
        Pp = p;
        for (size_t stride = 1; stride < m; stride <<= 1) {
            size_t len = m - stride;
            auto g_hi = *(G.slice(stride, m) | *(Pp.slice(stride, m) & G.slice(0, len)));
            auto p_hi = *(Pp.slice(stride, m) & Pp.slice(0, len));

            BSharedVector<S, E, Eng> G_next(stride, engine);
            G_next = G.slice(0, stride);
            G_next.concatenate(g_hi);
            G = G_next;

            BSharedVector<S, E, Eng> P_next(stride, engine);
            P_next = Pp.slice(0, stride);
            P_next.concatenate(p_hi);
            Pp = P_next;
        }

        // sum[0] = p[0] (carry-in 0); sum[i] = p[i] ^ carry_in[i], carry_in[i] = G[i-1]
        BSharedVector<S, E, Eng> sum(0, engine);
        sum.concatenate(p.slice(0, 1));
        if (m > 1) {
            sum.concatenate(*(p.slice(1, m) ^ G.slice(0, m - 1)));
        }
        CDOUGH_KERNEL_TIMEPOINT("Addition");

        auto Xh = *(*(sum ^ Pv) | Eq);
        auto Ph = *(Mv | *(*(Xh | Pv) ^ ones));  // NOT via XOR with ones keeps bits clean
        auto Mh = *(Pv & Xh);

        // score += Ph[m-1] - Mh[m-1]
        score = *(score + Ph.slice(m - 1, m));
        score = *(score - Mh.slice(m - 1, m));

        // Shift Ph and Mh down (element i -> i+1): Ph injects a 1 at element 0 (the edit-distance
        // horizontal +1 boundary), Mh injects a 0
        auto Ph_shift = engine.public_share_b(Vector<S>(1, S(1)));
        Ph_shift.concatenate(Ph.slice(0, m - 1));
        auto Mh_shift = engine.public_share_b(Vector<S>(1, S(0)));
        Mh_shift.concatenate(Mh.slice(0, m - 1));
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");

        Pv = *(Mh_shift | *(*(Xv | Ph_shift) ^ ones));
        Mv = *(Ph_shift & Xv);
    }

    return score;
}

/**
 * @brief levenshtein_distance_myers_baseline with the O1-O3 switches of ed_opts() (cumulative
 * ablation; semi-honest Boolean sharing).
 *
 * With ed_opts() == 0 this performs exactly the operations of
 * levenshtein_distance_myers_baseline. Each switch changes one thing:
 *   ED_O1     all n*m equalities in one SIMD operation, sliced per iteration (off: m per iteration)
 *   ED_O2     stash Ph[m-1] / Mh[m-1] per iteration and settle once with one batched B2A
 *             (off: a Boolean adder on the score every iteration)
 *   ED_O3     the stacked body: the ANDs that share an operand are batched into three calls per
 *             iteration, around the Hyyro carry form Xh = carry | Eq (off: the sequential body)
 *   ED_HYYRO  Xh = carry | Eq in the sequential body (the stacked body always uses it)
 * The prefix adder itself is the baseline's Kogge-Stone in every case.
 *
 * @return {Boolean score, nullptr} with O2 off, {nullptr, arithmetic score} with O2 on
 */
template <typename S, typename E, typename Eng>
std::pair<std::unique_ptr<BSharedVector<S, E, Eng>>, std::unique_ptr<ASharedVector<S, E, Eng>>>
levenshtein_distance_myers_opts(BSharedVector<S, E, Eng>& x, BSharedVector<S, E, Eng>& y) {
    auto& engine = x.engine;
    const size_t m = x.size(), n = y.size();
    assert(m > 0 && n > 0);
    const uint32_t opts = ed_opts();

    auto ones = engine.public_share_b(Vector<S>(m, S(1)));
    auto Pv = engine.public_share_b(Vector<S>(m, S(1)));
    BSharedVector<S, E, Eng> Mv(m, engine);
    auto score = engine.public_share_b(Vector<S>(1, (S)m));

    // O1: Eq_all[j*m + i] = (y[j] == x[i]) in one operation
    std::unique_ptr<BSharedVector<S, E, Eng>> Eq_all;
    if (opts & ED_O1) {
        auto y_full = y.repeated_subset_reference(m);
        auto x_full = x.cyclic_subset_reference(n);
        Eq_all = (y_full == x_full);
        CDOUGH_KERNEL_TIMEPOINT("Equality");
    }

    // O2: per-iteration top bits, settled after the loop
    BSharedVector<S, E, Eng> ph_stash(0, engine), mh_stash(0, engine);

    // The baseline's Kogge-Stone prefix: G[i] = carry out of element i
    auto prefix_generate = [&](const BSharedVector<S, E, Eng>& g, const BSharedVector<S, E, Eng>& p) {
        BSharedVector<S, E, Eng> G(m, engine), Pp(m, engine);
        G = g;
        Pp = p;
        for (size_t stride = 1; stride < m; stride <<= 1) {
            size_t len = m - stride;
            auto g_hi = *(G.slice(stride, m) | *(Pp.slice(stride, m) & G.slice(0, len)));
            auto p_hi = *(Pp.slice(stride, m) & Pp.slice(0, len));
            BSharedVector<S, E, Eng> G_next(stride, engine);
            G_next = G.slice(0, stride);
            G_next.concatenate(g_hi);
            G = G_next;
            BSharedVector<S, E, Eng> P_next(stride, engine);
            P_next = Pp.slice(0, stride);
            P_next.concatenate(p_hi);
            Pp = P_next;
        }
        return G;
    };
    // carry into element i = G[i-1], carry into element 0 = 0
    auto carry_in = [&](const BSharedVector<S, E, Eng>& G) {
        auto c = engine.public_share_b(Vector<S>(1, S(0)));
        if (m > 1) {
            c.concatenate(G.slice(0, m - 1));
        }
        return c;
    };

    for (size_t j = 0; j < n; j++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(j));
        BSharedVector<S, E, Eng> Eq(m, engine);
        if (opts & ED_O1) {
            Eq = Eq_all->slice(j * m, (j + 1) * m);
        } else {
            auto yj = y.slice(j, j + 1).repeated_subset_reference(m);
            Eq = *(x == yj);
            CDOUGH_KERNEL_TIMEPOINT("Equality");
        }

        BSharedVector<S, E, Eng> Xv(m, engine), Ph(m, engine), Mh(m, engine);
        if (opts & ED_O3) {
            // one AND for ~Xv = ~Eq & ~Mv, a = Eq & Pv, ~Eq & ~Pv
            auto notEq = *(Eq ^ ones);
            auto lhs = notEq.concatenated_view(Eq).concatenated_view(notEq);
            auto rhs = (*(Mv ^ ones)).concatenated_view(Pv).concatenated_view(*(Pv ^ ones));
            auto and1 = *(lhs & rhs);
            Xv = *(and1.slice(0, m) ^ ones);
            auto a = and1.slice(m, 2 * m);
            auto nEnP = and1.slice(2 * m, 3 * m);

            auto p = *(a ^ Pv);
            auto g = *(a & Pv);
            auto carry = carry_in(prefix_generate(g, p));
            CDOUGH_KERNEL_TIMEPOINT("Addition");

            // Hyyro: Xh = carry | Eq. One AND for ~(Xh | Pv) = ~carry & ~Eq & ~Pv and Pv & carry,
            // one OR for Ph = Mv | ~(Xh | Pv) and Mh = Pv & Xh = (Pv & carry) | (Eq & Pv)
            auto lhs2 = (*(carry ^ ones)).concatenated_view(Pv);
            auto rhs2 = nEnP.concatenated_view(carry);
            auto and2 = *(lhs2 & rhs2);
            auto or_lhs = Mv.concatenated_view(and2.slice(m, 2 * m));
            auto or_rhs = and2.slice(0, m).concatenated_view(a);
            auto ph_mh = *(or_lhs | or_rhs);
            Ph = ph_mh.slice(0, m);
            Mh = ph_mh.slice(m, 2 * m);
        } else {
            Xv = *(Eq | Mv);
            auto a = *(Eq & Pv);
            auto p = *(a ^ Pv);
            auto g = *(a & Pv);
            auto G = prefix_generate(g, p);
            BSharedVector<S, E, Eng> Xh(m, engine);
            if (opts & ED_HYYRO) {
                CDOUGH_KERNEL_TIMEPOINT("Addition");
                Xh = *(carry_in(G) | Eq);
            } else {
                BSharedVector<S, E, Eng> sum(0, engine);
                sum.concatenate(p.slice(0, 1));
                if (m > 1) {
                    sum.concatenate(*(p.slice(1, m) ^ G.slice(0, m - 1)));
                }
                CDOUGH_KERNEL_TIMEPOINT("Addition");
                Xh = *(*(sum ^ Pv) | Eq);
            }
            Ph = *(Mv | *(*(Xh | Pv) ^ ones));
            Mh = *(Pv & Xh);
        }

        if (opts & ED_O2) {
            ph_stash.concatenate(Ph.slice(m - 1, m));
            mh_stash.concatenate(Mh.slice(m - 1, m));
        } else {
            score = *(score + Ph.slice(m - 1, m));
            score = *(score - Mh.slice(m - 1, m));
        }

        auto Ph_shift = engine.public_share_b(Vector<S>(1, S(1)));
        Ph_shift.concatenate(Ph.slice(0, m - 1));
        auto Mh_shift = engine.public_share_b(Vector<S>(1, S(0)));
        Mh_shift.concatenate(Mh.slice(0, m - 1));
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");

        if (opts & ED_O3) {
            // one AND for ~Xv & ~Ph and Ph & Xv
            auto lhs3 = (*(Xv ^ ones)).concatenated_view(Ph_shift);
            auto rhs3 = (*(Ph_shift ^ ones)).concatenated_view(Xv);
            auto and3 = *(lhs3 & rhs3);
            Mv = and3.slice(m, 2 * m);
            Pv = *(Mh_shift | and3.slice(0, m));
        } else {
            Pv = *(Mh_shift | *(*(Xv | Ph_shift) ^ ones));
            Mv = *(Ph_shift & Xv);
        }
    }

    if (!(opts & ED_O2)) {
        auto out_b = std::make_unique<BSharedVector<S, E, Eng>>(1, engine);
        *out_b = score;
        return {std::move(out_b), nullptr};
    }
    // one batched B2A for every stashed bit, then local sums
    auto pm = ph_stash.concatenated_view(mh_stash);
    auto pm_a = pm.b2a_bit();
    auto out = std::make_unique<ASharedVector<S, E, Eng>>(1, engine);
    *out += (S)m;
    *out += pm_a->slice(0, n).chunkedSum(n);
    *out -= pm_a->slice(n, 2 * n).chunkedSum(n);
    CDOUGH_KERNEL_TIMEPOINT("Sum");
    return {nullptr, std::move(out)};
}

/**
 * @brief Batched table-vs-many-queries Levenshtein distance.
 *
 * Computes Levenshtein distance between every row of `table` and every query in `queries`.
 * All queries must have the same length as the table row strings (num_cols). Output layout:
 * score[q * num_rows + r] = Lev(queries[q], table_row_r). The j-loop runs num_cols times with
 * state vectors grown by ×n_queries, amortizing per-iteration AND rounds across all queries.
 *
 * @param table  an r x c EncodedTable; each row is a length-c string (one char per column)
 * @param queries length-n vector of length-c BSharedVector queries
 * @param pad_value optional trailing-padding sentinel to trim obliviously
 *
 * @return an (n_queries * num_rows)-length ASharedVector of distances
 */
template <typename Table, typename S, typename E, typename Eng>
ASharedVector<S, E, Eng> levenshtein_distance_batched(
    Table& table, std::vector<BSharedVector<S, E, Eng>>& queries,
    std::optional<S> pad_value = std::nullopt) {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    // SPDZ2k has no packed boolean ops; route to the unpacked edaBit Myers kernel.
    return levenshtein_distance_batched_edabits(table, queries, pad_value);
#else
    assert(!queries.empty());
    // Heterogeneous lengths: the same reversed orientation and initial state as the table/query
    // kernel (see `levenshtein_distance(Table&, ASharedVector&, pad_value)`).
    const bool ragged = pad_value.has_value();
    size_t n_queries = queries.size();
    size_t num_rows = table.size();
    size_t num_cols = queries[0].size();
    auto& engine = queries[0].engine;

    using US = std::make_unsigned_t<S>;
    static const size_t B = std::numeric_limits<US>::digits;
    const bool num_cols_aligned = (num_cols % B == 0);
    S top_mask_word = num_cols_aligned ? S(-1) : S((US(1) << (num_cols % B)) - US(1));
    const size_t state_size = n_queries * num_rows;
    auto full_mask = engine.public_share_b(Vector<S>(state_size, top_mask_word));

    BSharedVector<S, E, Eng> Pv(state_size, engine), Mv(state_size, engine);
    Pv.inplace_invert();
    if (!num_cols_aligned) {
        Pv &= full_mask;
    }

    Vector<S> one_(state_size, 1);
    auto one = engine.public_share_b(one_);

    ASharedVector<S, E, Eng> score(state_size, engine);
    if (!ragged) {
        score += num_cols;
    }

    // queries_interleaved[j * n_queries + q] = query_q[j]; built by local strided assignment
    BSharedVector<S, E, Eng> queries_concat(0, engine);
    for (auto& q : queries) {
        queries_concat.concatenate(q);
    }
    BSharedVector<S, E, Eng> queries_interleaved(num_cols * n_queries, engine);
    for (size_t j = 0; j < num_cols; j++) {
        for (size_t q = 0; q < n_queries; q++) {
            auto src = queries_concat.slice(q * num_cols + j, q * num_cols + j + 1);
            auto dst = queries_interleaved.slice(j * n_queries + q, j * n_queries + q + 1);
            dst = src;
        }
    }

    // concatenate table columns and a2b once
    ASharedVector<S, E, Eng> a_concat(0, engine);
    for (auto& [col_name, col_ptr] : table.getSchema()) {
        if (Table::isReserved(col_name)) {
            continue;
        }
        a_concat.concatenate(table.asASharedVector(col_name));
    }
    engine.setBatchSize(-1 * engine.get_num_threads());
    auto concat = *a_concat.a2b();

    // Eq_all layout [j][q][i][r], size num_cols * n_queries * num_cols * num_rows
    auto queries_full = queries_interleaved.repeated_subset_reference(num_cols * num_rows);
    auto concat_full = concat.cyclic_subset_reference(num_cols * n_queries);
    auto Eq_all = *(queries_full == concat_full);
    CDOUGH_KERNEL_TIMEPOINT("Equality");

    // Pack per-position bits into one word per lane ([q][r]): bit k = position k, or position
    // c-1-k when ragged. `slice_at(i)` gives position i's bit for every lane.
    auto pack_lanes = [&](auto slice_at) {
        BSharedVector<S, E, Eng> w(state_size, engine);
        for (size_t k = 0; k < num_cols; ++k) {
            const size_t i = ragged ? k : num_cols - 1 - k;
            auto sli = slice_at(i);
            w = *((w << 1) ^ sli);
        }
        return w;
    };

    // Ragged initial state: Pv_0 = each row's real positions, score_0 = its length m_r (both the
    // same for every query), and every query's non-padding bits for the carry-in.
    std::unique_ptr<BSharedVector<S, E, Eng>> query_nonpad;  // layout [j][q]
    if (ragged) {
        const size_t N = num_rows * num_cols;
        auto ones_n = engine.public_share_b(Vector<S>(N, S(1)));
        auto pad_n = engine.public_share_b(Vector<S>(N, *pad_value));
        auto row_nonpad = *(*(concat == pad_n) ^ ones_n);  // layout [i][r]
        Pv = pack_lanes([&](size_t i) {
            BSharedVector<S, E, Eng> v(0, engine);
            for (size_t q = 0; q < n_queries; q++) {
                v.concatenate(row_nonpad.slice(i * num_rows, (i + 1) * num_rows));
            }
            return v;
        });
        auto nonpad_a = row_nonpad.b2a_bit();
        ASharedVector<S, E, Eng> m_r(num_rows, engine);
        for (size_t i = 0; i < num_cols; ++i) {
            m_r += nonpad_a->slice(i * num_rows, (i + 1) * num_rows);
        }
        for (size_t q = 0; q < n_queries; q++) {
            auto dst = score.slice(q * num_rows, (q + 1) * num_rows);
            dst += m_r;
        }
        const size_t QN = num_cols * n_queries;
        auto ones_q = engine.public_share_b(Vector<S>(QN, S(1)));
        auto pad_q = engine.public_share_b(Vector<S>(QN, *pad_value));
        query_nonpad =
            std::make_unique<BSharedVector<S, E, Eng>>(*(*(queries_interleaved == pad_q) ^ ones_q));
    }

    // ph_bits[(q*num_rows+r) * num_cols + j] stash from iter j for (q, r)
    BSharedVector<S, E, Eng> ph_bits(state_size * num_cols, engine);
    BSharedVector<S, E, Eng> mh_bits(state_size * num_cols, engine);

    BSharedVector<S, E, Eng> Eqj(state_size, engine);

    for (size_t col_idx = 0; col_idx < num_cols; col_idx++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(col_idx));

        // Text position of this iteration; the ragged orientation consumes the queries backwards.
        const size_t t = ragged ? num_cols - 1 - col_idx : col_idx;

        // Eq_j for this iter: size n_queries * num_cols * num_rows, layout [q][i][r]
        auto Eq_j = Eq_all.slice(t * n_queries * num_cols * num_rows,
                                 (t + 1) * n_queries * num_cols * num_rows);

        // build_slice_i(i_): n_queries strided slices of size num_rows
        auto build_slice_i = [&](size_t i_) {
            BSharedVector<S, E, Eng> v(0, engine);
            for (size_t q = 0; q < n_queries; q++) {
                v.concatenate(Eq_j.slice(q * num_cols * num_rows + i_ * num_rows,
                                          q * num_cols * num_rows + (i_ + 1) * num_rows));
            }
            return v;
        };

        Eqj = pack_lanes(build_slice_i);

        // batch ANDs that share Eqj
        auto not_Eqj = *~Eqj;
        auto neg_eqj_3 = not_Eqj.concatenated_view(Eqj).concatenated_view(not_Eqj);
        auto rhs_3 = (*~Mv).concatenated_view(Pv).concatenated_view(*~Pv);
        auto and1 = *(neg_eqj_3 & rhs_3);
        auto Xv = *~(and1.slice(0, state_size));
        auto eqj_and_pv = and1.slice(state_size, 2 * state_size);
        auto not_eqj_not_pv = and1.slice(2 * state_size, 3 * state_size);

        auto [sum_ptr, carry_ptr] =
            cdough::operators::parallel_prefix_adder_with_carry<S, E, Eng>(eqj_and_pv, Pv, false);
        if (!num_cols_aligned) {
            *carry_ptr &= full_mask;
        }
        CDOUGH_KERNEL_TIMEPOINT("Addition");

        // Hyyrö: Xh = carry | Eqj
        auto carry_lhs = (*~*carry_ptr).concatenated_view(Pv);
        auto carry_rhs = not_eqj_not_pv.concatenated_view(*carry_ptr);
        auto and2 = *(carry_lhs & carry_rhs);
        auto neg_xhpv = and2.slice(0, state_size);
        auto pv_and_carry = and2.slice(state_size, 2 * state_size);

        auto or_lhs = Mv.concatenated_view(pv_and_carry);
        auto or_rhs = neg_xhpv.concatenated_view(eqj_and_pv);
        auto ph_mh = *(or_lhs | or_rhs);
        auto Ph = ph_mh.slice(0, state_size);
        auto Mh = ph_mh.slice(state_size, 2 * state_size);

        // stash Ph[m-1] and Mh[m-1] for this iteration: stride num_cols, start col_idx
        auto ph_strided = ph_bits.simple_subset_reference(col_idx, num_cols);
        ph_strided.bit_logical_right_shift(Ph, num_cols - 1);
        ph_strided.mask(S(1));
        auto mh_strided = mh_bits.simple_subset_reference(col_idx, num_cols);
        mh_strided.bit_logical_right_shift(Mh, num_cols - 1);
        mh_strided.mask(S(1));

        Ph <<= 1;
        if (ragged) {
            // Row-0 carry-in only on a real query character (Ph << 1 has bit 0 clear).
            BSharedVector<S, E, Eng> cin(0, engine);
            for (size_t q = 0; q < n_queries; q++) {
                cin.concatenate(query_nonpad->slice(t * n_queries + q, t * n_queries + q + 1)
                                    .repeated_subset_reference(num_rows));
            }
            Ph ^= cin;
        } else {
            Ph |= one;
        }
        Mh <<= 1;
        if (!num_cols_aligned) {
            Ph &= full_mask;
            Mh &= full_mask;
        }
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");

        auto neg_xv_ph = *~Xv;
        neg_xv_ph.concatenate(Ph);
        auto neg_ph_xv = *~Ph;
        neg_ph_xv.concatenate(Xv);
        auto and3 = *(neg_xv_ph & neg_ph_xv);
        auto neg_xvph = and3.slice(0, state_size);
        Mv = and3.slice(state_size, 2 * state_size);
        Pv = *(Mh | neg_xvph);
    }
    engine.setBatchSize(-1);

    auto ph_mh_b = ph_bits.concatenated_view(mh_bits);
    auto ph_mh_a = ph_mh_b.b2a_bit();
    CDOUGH_KERNEL_TIMEPOINT("B2A");

    auto ph_a = ph_mh_a->slice(0, state_size * num_cols);
    auto mh_a = ph_mh_a->slice(state_size * num_cols, 2 * state_size * num_cols);
    score += ph_a.chunkedSum(num_cols);
    score -= mh_a.chunkedSum(num_cols);
    CDOUGH_KERNEL_TIMEPOINT("Sum");

    return score;
#endif
}

/*
 * Packed Boolean-sharing Viper (semi-honest only), restored from 0b750fbf^ for the ablation
 * ("Viper without Yao"): the same O1/O2/O3/Hyyro Myers kernel over Boolean shares, with a
 * Kogge-Stone adder across the W packed words instead of a garbled ripple-carry adder.
 */
/**
 * @brief Add two W*B-bit integers packed across W elements of B bits each
 * (LSB word first) using a unified Kogge-Stone PPA across all W*B bit
 * positions. Returns sum alongside the cross-word carry-in vector
 * (carry[i] = carry into bit i across the full W*B-bit packed integer);
 * sum = propagate ^ carry.
 */
template <typename S, typename E, typename Eng>
static std::pair<std::unique_ptr<BSharedVector<S, E, Eng>>,
                 std::unique_ptr<BSharedVector<S, E, Eng>>>
multi_word_add_with_carry(const BSharedVector<S, E, Eng>& a, const BSharedVector<S, E, Eng>& b,
                          const BSharedVector<S, E, Eng>& zero_W_share) {
    auto& engine = a.engine;
    size_t W = a.size();
    using US = std::make_unsigned_t<S>;
    static const size_t B = std::numeric_limits<US>::digits;

    if (W == 1) {
        return cdough::operators::parallel_prefix_adder_with_carry<S, E, Eng>(a, b, false);
    }

    BSharedVector<S, E, Eng> propagate_orig(W, engine);
    propagate_orig = *(a ^ b);
    BSharedVector<S, E, Eng> p(W, engine), g(W, engine);
    p = propagate_orig;
    g = *(a & b);

    for (size_t stride = 1; stride < W * B; stride <<= 1) {
        size_t q = stride / B;
        size_t r = stride % B;
        if (q >= W) {
            break;
        }

        BSharedVector<S, E, Eng> g_shift(W, engine), p_shift(W, engine);

        if (r == 0) {
            g_shift = zero_W_share.slice(0, q).concatenated_view(g.slice(0, W - q));
            p_shift = zero_W_share.slice(0, q).concatenated_view(p.slice(0, W - q));
        } else {
            g_shift.bit_left_shift(g, r);
            BSharedVector<S, E, Eng> g_high(W, engine);
            g_high.bit_logical_right_shift(g, B - r);
            auto g_carry_zero = zero_W_share.slice(0, 1);
            auto g_carry =
                (W > 1) ? g_carry_zero.concatenated_view(g_high.slice(0, W - 1)) : g_carry_zero;
            g_shift = *(g_shift ^ g_carry);

            p_shift.bit_left_shift(p, r);
            BSharedVector<S, E, Eng> p_high(W, engine);
            p_high.bit_logical_right_shift(p, B - r);
            auto p_carry_zero = zero_W_share.slice(0, 1);
            auto p_carry =
                (W > 1) ? p_carry_zero.concatenated_view(p_high.slice(0, W - 1)) : p_carry_zero;
            p_shift = *(p_shift ^ p_carry);
        }

        std::tie(g, p) = cdough::operators::prefix_sum<S, E, Eng>({g, p}, {g_shift, p_shift});
    }

    auto carry = std::make_unique<BSharedVector<S, E, Eng>>(W, engine);
    carry->bit_left_shift(g, 1);
    BSharedVector<S, E, Eng> g_high(W, engine);
    g_high.bit_logical_right_shift(g, B - 1);
    auto g_carry_zero = zero_W_share.slice(0, 1);
    auto g_carry = (W > 1) ? g_carry_zero.concatenated_view(g_high.slice(0, W - 1)) : g_carry_zero;
    *carry = *(*carry ^ g_carry);

    auto sum = propagate_orig ^ *carry;
    return {std::move(sum), std::move(carry)};
}

/**
 * @brief Compute Levenshtein distance between two input vectors x (length m) and y (length n).
 *
 * Myers bit-vector algorithm with state packed into W = ceil(m / B) words of B bits each.
 *
 * @param x a BSharedVector of length m
 * @param y a BSharedVector of length n
 *
 * @return an ASharedVector of size 1 with the Levenshtein distance between x and y
 */
template <typename S, typename E, typename Eng>
ASharedVector<S, E, Eng> levenshtein_distance_boolean(BSharedVector<S, E, Eng>& x,
                                                      BSharedVector<S, E, Eng>& y) {
    auto& engine = x.engine;
    size_t m = x.size(), n = y.size();
    if (m == 0) {
        return engine.public_share_a(Vector<S>(1, (S)n));
    }
    if (n == 0) {
        return engine.public_share_a(Vector<S>(1, (S)m));
    }

    BSharedVector<S, E, Eng>*px = &x, *py = &y;
    if (n > m) {
        std::swap(px, py);
        std::swap(m, n);
    }

    static const size_t B = std::numeric_limits<std::make_unsigned_t<S>>::digits;
    using US = std::make_unsigned_t<S>;
    size_t W = (m + B - 1) / B;
    int msb_bit = (m - 1) % B;
    const bool m_aligned = (m % B == 0);

    // Mask clears bits >= m in the last word after ops that can dirty them.
    S top_mask_word = (m % B == 0) ? S(-1) : S((US(1) << (m % B)) - US(1));
    Vector<S> full_mask_data(W, S(-1));
    full_mask_data[W - 1] = top_mask_word;
    auto full_mask = engine.public_share_b(full_mask_data);

    BSharedVector<S, E, Eng> Pv(W, engine), Mv(W, engine);
    Pv.inplace_invert();
    if (!m_aligned) {
        Pv &= full_mask;
    }

    // One batched `==` of size n*m, sliced per iteration. Eq_all[j*m + i] = (py[j] == px[i]).
    engine.setBatchSize(-1 * engine.get_num_threads());
    auto y_full = py->repeated_subset_reference(m);
    auto x_full = px->cyclic_subset_reference(n);
    auto Eq_all = *(y_full == x_full);
    CDOUGH_KERNEL_TIMEPOINT("Equality");
    engine.setBatchSize(-1);

    BSharedVector<S, E, Eng> ph_bits(n, engine), mh_bits(n, engine);

    auto one_share = engine.public_share_b(Vector<S>(1, S(1)));
    auto zero_share = engine.public_share_b(Vector<S>(1, S(0)));
    auto zero_W_share = engine.public_share_b(Vector<S>(W, S(0)));
    BSharedVector<S, E, Eng> Eqj(W, engine);
    BSharedVector<S, E, Eng> Ph_high(W, engine), Mh_high(W, engine);
    BSharedVector<S, E, Eng> Ph_shifted(W, engine), Mh_shifted(W, engine);

    for (size_t j = 0; j < n; j++) {
        CDOUGH_KERNEL_TIMEPOINT("Iteration " + std::to_string(j));

        auto Eq_j = Eq_all.slice(j * m, (j + 1) * m);
        Eqj.pack_from(Eq_j, 0);

        // batch three ANDs that all share Eqj as an operand
        auto neg_eqj_3 = (*~Eqj).concatenated_view(Eqj).concatenated_view(*~Eqj);
        auto rhs_3 = (*~Mv).concatenated_view(Pv).concatenated_view(*~Pv);
        auto and1 = *(neg_eqj_3 & rhs_3);
        auto Xv = *~(and1.slice(0, W));
        auto eqj_and_pv = and1.slice(W, 2 * W);
        auto not_eqj_not_pv = and1.slice(2 * W, 3 * W);

        auto [sum_ptr, carry_ptr] =
            multi_word_add_with_carry<S, E, Eng>(eqj_and_pv, Pv, zero_W_share);
        if (!m_aligned) {
            *carry_ptr &= full_mask;
        }
        CDOUGH_KERNEL_TIMEPOINT("Addition");

        // Hyyrö: Xh = (sum ^ Pv) | Eqj simplifies to Xh = carry | Eqj
        auto carry_lhs = (*~*carry_ptr).concatenated_view(Pv);
        auto carry_rhs = not_eqj_not_pv.concatenated_view(*carry_ptr);
        auto and2 = *(carry_lhs & carry_rhs);
        auto neg_xhpv = and2.slice(0, W);
        auto pv_and_carry = and2.slice(W, 2 * W);

        auto or_lhs = Mv.concatenated_view(pv_and_carry);
        auto or_rhs = neg_xhpv.concatenated_view(eqj_and_pv);
        auto ph_mh = *(or_lhs | or_rhs);
        auto Ph = ph_mh.slice(0, W);
        auto Mh = ph_mh.slice(W, 2 * W);
        if (!m_aligned) {
            Ph &= full_mask;
        }

        // MSB (bit m-1) of Ph and Mh is at bit msb_bit of the last word
        auto ph_bits_j = ph_bits.slice(j, j + 1);
        ph_bits_j.bit_logical_right_shift(Ph.slice(W - 1, W), msb_bit);
        ph_bits_j.mask(S(1));
        auto mh_bits_j = mh_bits.slice(j, j + 1);
        mh_bits_j.bit_logical_right_shift(Mh.slice(W - 1, W), msb_bit);
        mh_bits_j.mask(S(1));

        // Shift Ph and Mh left by 1 bit across the packed integer (Ph injects a 1 at bit 0)
        Ph_high.bit_logical_right_shift(Ph, B - 1);
        Ph_high.mask(S(1));
        Mh_high.bit_logical_right_shift(Mh, B - 1);
        Mh_high.mask(S(1));

        auto carry_for_ph =
            (W > 1) ? one_share.concatenated_view(Ph_high.slice(0, W - 1)) : one_share;
        auto carry_for_mh =
            (W > 1) ? zero_share.concatenated_view(Mh_high.slice(0, W - 1)) : zero_share;

        Ph_shifted.bit_left_shift(Ph, 1);
        Mh_shifted.bit_left_shift(Mh, 1);
        Ph = *(Ph_shifted ^ carry_for_ph);
        Mh = *(Mh_shifted ^ carry_for_mh);
        if (!m_aligned) {
            Ph &= full_mask;
            Mh &= full_mask;
        }
        CDOUGH_KERNEL_TIMEPOINT("Bit shift");

        auto neg_xv_ph = (*~Xv).concatenated_view(Ph);
        auto neg_ph_xv = (*~Ph).concatenated_view(Xv);
        auto neg_xvph_mv = *(neg_xv_ph & neg_ph_xv);
        auto neg_xvph = neg_xvph_mv.slice(0, W);
        Mv = neg_xvph_mv.slice(W, 2 * W);
        Pv = *(Mh | neg_xvph);
        if (!m_aligned) {
            Pv &= full_mask;
        }
    }
    engine.setBatchSize(-1);

    auto ph_mh_b = ph_bits.concatenated_view(mh_bits);
    auto ph_mh_a = ph_mh_b.b2a_bit();
    CDOUGH_KERNEL_TIMEPOINT("B2A");

    ASharedVector<S, E, Eng> score(1, engine);
    score += (S)m;
    auto ph_a = ph_mh_a->slice(0, n);
    auto mh_a = ph_mh_a->slice(n, 2 * n);
    score += ph_a.chunkedSum(n);
    score -= mh_a.chunkedSum(n);
    CDOUGH_KERNEL_TIMEPOINT("Sum");

    return score;
}

}  // namespace cdough::math::distance

#endif  // DISTANCE_H