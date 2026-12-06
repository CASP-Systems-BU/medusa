#pragma once

/**
 * @file levenshtein_bench.h
 * @brief The edit-distance benchmark shapes, run over real sequence data.
 *
 * This is the body of micro_levenshtein -- the same three shapes, the same protocol calls in the
 * same order, the same batching -- with every character cut from a real FASTA file instead of
 * generated from an index formula:
 *
 *     mode 0  one length-m string against one length-n string
 *     mode 1  a length-C query against an R x C table
 *     mode 2  a length-m query against R length-n vectors, batched
 *
 * Nothing about the sizes or the circuit depends on the contents, so a sweep measures the same
 * work it measured against generated strings; only the bytes being compared are now real. Strings
 * are cut with SequencePool (see dataset_utils.h), which wraps when a sweep asks for more data
 * than the file holds -- so the sizes stay exactly as configured whatever dataset is used.
 */

#include <algorithm>
#include <stdexcept>
#include <string>
#include <vector>

#include "core/math/distance.h"
#include "dataset_utils.h"
#include "cdough.h"

namespace cdough::ed {

/**
 * @brief Garbled-circuit batch size for `work` gates split into `-gc_batch` flushes.
 *
 * A negative -G asks for a fixed number of flushes rather than a fixed batch size, so the batch is
 * `work / -gc_batch`. That division truncates, and for the smallest shapes in a sweep it truncates
 * to zero. Clamp to one: a batch of one gate is what "as many flushes as
 * there is work" means once the work is smaller than the requested flush count.
 */
inline size_t gc_batch_size(size_t work, int gc_batch) {
    if (gc_batch >= 0) {
        return static_cast<size_t>(gc_batch);
    }
    return std::max<size_t>(1, work / static_cast<size_t>(-gc_batch));
}

/** @brief Shape of one measurement; the fields mirror micro_levenshtein's flags. */
struct LevenshteinBench {
    int m = 1000;        // -M first string length
    int n = 1000;        // -N second string length
    int mode = 0;        // -B 0 = vector/vector, 1 = table/query, 2 = batched vector/vector
    int num_rows = 0;    // -R
    int num_cols = 0;    // -C
    int char_bits = 2;   // -E
    int gc_batch = -1;   // -G
    int gc_shards = 1;   // -S
    int alg = 2;         // -A 0 = naive DP, 1 = Myers baseline, 2 = ours, 3 = ours over Boolean
                         //    shares (mode 0, semi-honest only; the "Viper without Yao" ablation)
    uint32_t ed_opts = cdough::math::distance::ED_ALL;  // --ed-opts: ablation mask (distance.h)
    int xi = 0;          // -X mode 0: record the first string is cut from
    int yi = 1;          // -Y mode 0: record the second string is cut from
    bool verify = false;  // mode 0 only: check the result against a plaintext oracle
};

/** @brief Encode a DNA string over the 2-bit alphabet, widened to the share type. */
template <typename T>
inline cdough::Vector<T> encode_dna_as(const std::string& s) {
    auto encoded = encode_dna(s, s.size());
    cdough::Vector<T> v(s.size());
    for (size_t i = 0; i < s.size(); ++i) {
        v[i] = static_cast<T>(encoded[i]);
    }
    return v;
}

template <typename T>
void run_levenshtein_bench(COMPILED_MPC_PROTOCOL_NAMESPACE::EngineRef engine,
                           const SequencePool& pool, const LevenshteinBench& b) {
    using Engine = COMPILED_MPC_PROTOCOL_NAMESPACE::Engine;
    namespace stopwatch = cdough::benchmarking::stopwatch;
    namespace distance = cdough::math::distance;

    const bool is_data_party = (engine.getPartyID() == 0);
    distance::ed_opts() = b.ed_opts;

    if (b.mode == 1) {
        single_cout("# Edit distance (table/query) with R=" << b.num_rows << ", C=" << b.num_cols
                                                            << ", alg=" << b.alg);

        // Row r is the r-th window of the pool; the query is the window just past the table, so it
        // is real data that is not itself one of the rows.
        std::vector<cdough::Vector<T>> rows;
        rows.reserve(b.num_rows);
        for (int r = 0; r < b.num_rows; r++) {
            cdough::Vector<T> row(static_cast<size_t>(b.num_cols), 0);
            if (is_data_party) {
                row = encode_dna_as<T>(pool.window(r, b.num_cols));
            }
            rows.push_back(std::move(row));
        }

        std::vector<cdough::Vector<T>> table_data;
        std::vector<std::string> schema;
        for (int c = 0; c < b.num_cols; c++) {
            cdough::Vector<T> col(b.num_rows);
            for (int i = 0; i < b.num_rows; i++) {
                col[i] = rows[i][c];
            }
            table_data.push_back(std::move(col));
            schema.push_back(std::to_string(c));
        }
        auto table = engine.secret_share_table(table_data, schema, 0);

        cdough::Vector<T> query_plain(static_cast<size_t>(b.num_cols), 0);
        if (is_data_party) {
            query_plain = encode_dna_as<T>(pool.window(b.num_rows, b.num_cols));
        }
        auto query = engine.secret_share_a(query_plain, 0);

        stopwatch::timepoint("Start");

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        // SPDZ2k has no packed boolean ops; use the unpacked edaBit Myers kernel.
        distance::levenshtein_distance_edabits(table, query);
#else
        if (b.alg == 0) {
            distance::levenshtein_distance_naive_baseline(table, query);
        } else if (b.alg == 1) {
            distance::levenshtein_distance_myers_baseline(table, query);
        } else {
            distance::levenshtein_distance(table, query);
        }
#endif

        stopwatch::done();
    } else if (b.mode == 2) {
        single_cout("# Batched edit distance (vector/vector) with rows="
                    << b.num_rows << ", m=" << b.m << ", n=" << b.n << ", E=" << b.char_bits);

        cdough::Vector<T> query_plain(static_cast<size_t>(b.m), 0);
        if (is_data_party) {
            query_plain = encode_dna_as<T>(pool.window(0, b.m));
        }

        std::vector<cdough::yao::YSharedVector<T, Engine>> A, B;
        A.reserve(1);
        B.reserve(b.num_rows);
        A.push_back(engine.secret_share_y(query_plain, 0));
        for (int r = 0; r < b.num_rows; r++) {
            cdough::Vector<T> row(static_cast<size_t>(b.n), 0);
            if (is_data_party) {
                row = encode_dna_as<T>(pool.window(r + 1, b.n));
            }
            B.push_back(engine.secret_share_y(row, 0));
        }

        engine.setGCBatchSize(gc_batch_size(static_cast<size_t>(b.num_rows) *
                                                static_cast<size_t>(b.m) *
                                                static_cast<size_t>(b.n),
                                            b.gc_batch));
        engine.setGCShards(static_cast<size_t>(b.gc_shards));

        stopwatch::timepoint("Start");

        distance::levenshtein_distance_batched(A, B, static_cast<size_t>(b.char_bits));

        stopwatch::done();
    } else {
        single_cout("# Edit distance (vector/vector) with m=" << b.m << ", n=" << b.n << ", E="
                                                              << b.char_bits << ", alg=" << b.alg
                                                              << ", pair=(" << b.xi << ","
                                                              << b.yi << ")");

        // Only party 0 holds the data; everyone else sizes placeholders to match.
        cdough::Vector<T> x_plain(b.m), y_plain(b.n);
        cdough::Vector<int> expected(1);
        if (is_data_party) {
            x_plain = encode_dna_as<T>(pool.record_prefix(b.xi, b.m));
            y_plain = encode_dna_as<T>(pool.record_prefix(b.yi, b.n));
            if (b.verify) {
                cdough::Vector<int> xi_v(b.m), yi_v(b.n);
                for (int i = 0; i < b.m; i++) xi_v[i] = static_cast<int>(x_plain[i]);
                for (int j = 0; j < b.n; j++) yi_v[j] = static_cast<int>(y_plain[j]);
                expected[0] = plaintext_edit_distance(xi_v, yi_v);
            }
        }

        // The packed-boolean baselines (alg 0/1) need Boolean-sharing ops that SPDZ2k does not
        // implement; under -p 5 the Yao path (alg 2) is the only viable one.
#ifndef MPC_PROTOCOL_SPDZ_2K_NPC
        if (b.alg == 0) {
            auto x = engine.secret_share_b(x_plain, 0);
            auto y = engine.secret_share_b(y_plain, 0);
            stopwatch::timepoint("Start");
            distance::levenshtein_distance_naive_baseline(x, y);
            stopwatch::done();
        } else if (b.alg == 3) {
            auto x = engine.secret_share_b(x_plain, 0);
            auto y = engine.secret_share_b(y_plain, 0);
            stopwatch::timepoint("Start");
            auto result = distance::levenshtein_distance_boolean(x, y);
            stopwatch::done();
            if (b.verify) {
                auto result_open = result.open();
                if (is_data_party) {
                    single_cout("Edit distance = " << result_open[0] << " (expected "
                                                               << expected[0] << ")");
                    if (expected[0] != static_cast<int>(result_open[0])) {
                        throw std::runtime_error("Edit distance mismatch vs plaintext oracle");
                    }
                }
            }
        } else if (b.alg == 1) {
            auto x = engine.secret_share_b(x_plain, 0);
            auto y = engine.secret_share_b(y_plain, 0);
            stopwatch::timepoint("Start");
            distance::levenshtein_distance_myers_baseline(x, y);
            stopwatch::done();
        } else if (b.alg == 4) {
            // Cumulative ablation: the baseline Myers with the O1-O3 switches (-Q).
            auto x = engine.secret_share_b(x_plain, 0);
            auto y = engine.secret_share_b(y_plain, 0);
            stopwatch::timepoint("Start");
            auto [score_b, score_a] = distance::levenshtein_distance_myers_opts(x, y);
            stopwatch::done();
            if (b.verify) {
                int got = score_a ? static_cast<int>(score_a->open()[0])
                                  : static_cast<int>(score_b->open()[0]);
                if (is_data_party) {
                    single_cout("Edit distance = " << got << " (expected " << expected[0] << ")");
                    if (expected[0] != got) {
                        throw std::runtime_error("Edit distance mismatch vs plaintext oracle");
                    }
                }
            }
        } else
#endif
        {
            auto x = engine.secret_share_y(x_plain, 0);
            auto y = engine.secret_share_y(y_plain, 0);

            engine.setGCBatchSize(gc_batch_size(
                static_cast<size_t>(b.m) * static_cast<size_t>(b.n), b.gc_batch));
            engine.setGCShards(static_cast<size_t>(b.gc_shards));

            stopwatch::timepoint("Start");

            auto result = distance::levenshtein_distance(x, y, static_cast<size_t>(b.char_bits));

            stopwatch::done();

            if (b.verify) {
                auto result_open = engine.open(result);
                if (is_data_party) {
                    single_cout("Edit distance = " << result_open[0] << " (expected "
                                                               << expected[0] << ")");
                    if (expected[0] != static_cast<int>(result_open[0])) {
                        throw std::runtime_error("Edit distance mismatch vs plaintext oracle");
                    }
                }
            }
        }
    }
}

/**
 * @brief Reject a `-W` too narrow for the shape about to run.
 *
 * The element width is a real parameter of these kernels, not just a storage
 * choice, and each mode leans on it differently:
 *
 *   mode 0  packs the Myers state into ceil(m / width) words, so any width
 *           works and only the distance itself has to fit.
 *   mode 1  keeps a row's whole state in *one* element and indexes it with
 *           `num_cols % width` -- with no guard of its own. At num_cols above
 *           the width that reads as a perfectly aligned word and silently
 *           tracks the wrong bit positions (see core/math/distance.h).
 *   mode 2  asserts `max_m <= B_bits`, which disappears under -DNDEBUG.
 *
 * Every mode also opens the distance as the (signed) element type, and the
 * per-character equality AND-reduces `char_bits` bits of each element, so both
 * have to fit as well. Narrow defaults are worth having -- the wire count per
 * element is the width, so 16-bit elements move a quarter of the labels 64-bit
 * ones do -- but only if overshooting them fails loudly.
 */
inline void check_elt_bits(const LevenshteinBench& b, int width) {
    auto fail = [&](const std::string& why) {
        throw std::runtime_error("-W " + std::to_string(width) + " is too narrow: " + why +
                                 ". Pass a wider -W.");
    };
    // The shapes that pack the query into a single element.
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    // Under SPDZ2k mode 1 runs the edaBit kernel, which is bit-major (one bit per element), so
    // a row's state is not packed into one element and any num_cols works.
    const size_t packed = (b.mode == 2) ? static_cast<size_t>(b.m) : 0;
#else
    const size_t packed = (b.mode == 1)   ? static_cast<size_t>(b.num_cols)
                          : (b.mode == 2) ? static_cast<size_t>(b.m)
                                          : 0;
#endif
    if (packed > static_cast<size_t>(width)) {
        fail(std::to_string(packed) + " query characters do not fit in one element");
    }
    if (static_cast<size_t>(b.char_bits) > static_cast<size_t>(width)) {
        fail("-E " + std::to_string(b.char_bits) + " exceeds the element width");
    }
    // Signed element type, so the representable distance stops one bit early.
    const size_t longest = std::max<size_t>(b.m, b.n);
    if (width < 64 && longest >= (size_t{1} << (width - 1))) {
        fail("a distance of up to " + std::to_string(longest) + " does not fit");
    }
}

/** @brief Dispatch on the element width (-W), as micro_levenshtein does. */
inline void run_levenshtein_bench_sized(COMPILED_MPC_PROTOCOL_NAMESPACE::EngineRef engine,
                                        const SequencePool& pool, const LevenshteinBench& b,
                                        int elt_bits) {
    const int width = (elt_bits <= 8)    ? 8
                      : (elt_bits <= 16) ? 16
                      : (elt_bits <= 32) ? 32
                      : (elt_bits <= 64) ? 64
                                         : 128;
    check_elt_bits(b, width);

    if (width == 8) {
        run_levenshtein_bench<int8_t>(engine, pool, b);
    } else if (width == 16) {
        run_levenshtein_bench<int16_t>(engine, pool, b);
    } else if (width == 32) {
        run_levenshtein_bench<int32_t>(engine, pool, b);
    } else if (width == 64) {
        run_levenshtein_bench<int64_t>(engine, pool, b);
    } else {
        run_levenshtein_bench<__int128_t>(engine, pool, b);
    }
}

}  // namespace cdough::ed
