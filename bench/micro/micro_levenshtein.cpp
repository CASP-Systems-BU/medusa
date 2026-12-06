#include "cdough.h"
#include "../queries/edit-distance/levenshtein_bench.h"
#include "core/math/distance_cost.h"
#include "profiling/memory.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::math::distance;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

/**
 * @brief Resolve `-B -1` (auto) to a concrete shape, and say why.
 *
 * Consults the cost model in core/math/distance_cost.h, whose coefficients are
 * fit against the measurements in scripts/edit-distance/size-comparison/. The
 * single-pair Yao kernel (mode 0) is the answer when the query is too long for
 * either packed kernel, since it is the only one without a length ceiling.
 */
static int resolve_auto_mode(EngineRef engine, int num_rows, int num_cols, int elt_bits,
                             double latency_ms, double bandwidth_gbps) {
    const EditDistanceWorkload workload{static_cast<size_t>(num_rows),
                                        static_cast<size_t>(num_cols),
                                        static_cast<size_t>(elt_bits)};
    const NetworkProfile network{latency_ms, bandwidth_gbps};

    const auto hydra = estimate_hydra(workload, network);
    const auto viper = estimate_viper(workload, network);
    const auto choice = select_edit_distance_impl(workload, network);

    single_cout("# Auto: " << to_string(choice) << " for R=" << num_rows << ", C=" << num_cols
                           << ", W=" << elt_bits << " at " << latency_ms << " ms, "
                           << bandwidth_gbps << " Gbps");
    single_cout("#   Hydra " << hydra.seconds << " s (latency " << hydra.latency_s << ", link "
                             << hydra.bandwidth_s << ", compute " << hydra.compute_s << ", "
                             << hydra.bytes_mb << " MB over " << hydra.depth << " rounds)");
    single_cout("#   Viper " << viper.seconds << " s (latency " << viper.latency_s << ", link "
                             << viper.bandwidth_s << ", compute " << viper.compute_s << ", "
                             << viper.bytes_mb << " MB over " << viper.depth << " rounds)");

    switch (choice) {
        case EditDistanceImpl::Hydra:
            return 1;
        case EditDistanceImpl::Viper:
            return 2;
        default:
            return 0;
    }
}

template <typename T>
void run_levenshtein(EngineRef engine, int m, int n, int mode, int num_rows, int num_cols,
                     int char_bits, int gc_batch, int gc_shards, int alg) {
    if (mode == 1) {
        single_cout("# Testing edit distance (table/query) with R=" << num_rows << ", C=" << num_cols
                                                                    << ", alg=" << alg);

        std::vector<cdough::Vector<T>> table_data;
        std::vector<std::string> schema;
        for (int c = 0; c < num_cols; c++) {
            cdough::Vector<T> col(num_rows);
            for (int i = 0; i < num_rows; i++) {
                col[i] = (i + c) % 4;
            }
            table_data.push_back(std::move(col));
            schema.push_back(std::to_string(c));
        }
        auto table = engine.secret_share_table(table_data, schema);

        cdough::Vector<T> query_plain(num_cols);
        for (int c = 0; c < num_cols; c++) {
            query_plain[c] = c % 3;
        }
        auto query = engine.secret_share_a(query_plain, 0);

        stopwatch::timepoint("Start");

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        // SPDZ2k has no packed boolean ops; use the unpacked edaBit Myers kernel.
        levenshtein_distance_edabits(table, query);
#else
        if (alg == 0) {
            levenshtein_distance_naive_baseline(table, query);
        } else if (alg == 1) {
            levenshtein_distance_myers_baseline(table, query);
        } else {
            levenshtein_distance(table, query);
        }
#endif

        stopwatch::done();
    } else if (mode == 2) {
        single_cout("# Testing batched edit distance (vector/vector) with rows="
                    << num_rows << ", m=" << m << ", n=" << n << ", E=" << char_bits);

        // One length-m query compared against `num_rows` length-n vectors
        cdough::Vector<T> query_plain(m);
        for (int i = 0; i < m; i++) {
            query_plain[i] = i % 3;
        }

        std::vector<cdough::yao::YSharedVector<T, Engine>> A, B;
        A.reserve(1);
        B.reserve(num_rows);
        A.push_back(engine.secret_share_y(query_plain, 0));
        for (int r = 0; r < num_rows; r++) {
            cdough::Vector<T> row_plain(n);
            for (int j = 0; j < n; j++) {
                row_plain[j] = (j + r) % 5;
            }
            B.push_back(engine.secret_share_y(row_plain, 0));
        }

        engine.setGCBatchSize(cdough::ed::gc_batch_size(
            static_cast<size_t>(num_rows) * static_cast<size_t>(m) * static_cast<size_t>(n),
            gc_batch));
        engine.setGCShards(static_cast<size_t>(gc_shards));

        stopwatch::timepoint("Start");

        levenshtein_distance_batched(A, B, static_cast<size_t>(char_bits));

        stopwatch::done();
    } else {
        cdough::Vector<T> x_plain(m), y_plain(n);
        for (int i = 0; i < m; i++) {
            x_plain[i] = i % 3;
        }
        for (int j = 0; j < n; j++) {
            y_plain[j] = j % 5;
        }

        single_cout("# Testing edit distance (vector/vector) with m=" << m << ", n=" << n
                                                                      << ", E=" << char_bits
                                                                      << ", alg=" << alg);

        // The packed-boolean baselines (alg 0/1) need Boolean-sharing ops that
        // SPDZ2k does not implement; under -p 5 the Yao path (alg 2) is the only viable one
#ifndef MPC_PROTOCOL_SPDZ_2K_NPC
        if (alg == 0) {
            auto x = engine.secret_share_b(x_plain, 0);
            auto y = engine.secret_share_b(y_plain, 0);
            stopwatch::timepoint("Start");
            levenshtein_distance_naive_baseline(x, y);
            stopwatch::done();
        } else if (alg == 1) {
            auto x = engine.secret_share_b(x_plain, 0);
            auto y = engine.secret_share_b(y_plain, 0);
            stopwatch::timepoint("Start");
            levenshtein_distance_myers_baseline(x, y);
            stopwatch::done();
        } else
#endif
        {
            auto x = engine.secret_share_y(x_plain, 0);
            auto y = engine.secret_share_y(y_plain, 0);

            engine.setGCBatchSize(cdough::ed::gc_batch_size(
                static_cast<size_t>(m) * static_cast<size_t>(n), gc_batch));
            engine.setGCShards(static_cast<size_t>(gc_shards));

            stopwatch::timepoint("Start");

            levenshtein_distance(x, y, static_cast<size_t>(char_bits));

            stopwatch::done();
        }
    }
}

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);
    auto m = engine.getArg<int>("x-size", "M", 1000);
    auto n = engine.getArg<int>("y-size", "N", 1000);
    // -1 = auto (default; the cost model picks), 0 = vector/vector (single pair),
    // 1 = table/query, 2 = batched vector/vector (one length-m query vs
    // `num_rows` length-n vectors). Passing -B explicitly forces a shape, which
    // is what the size-comparison sweeps do -- they measure both and compare, so
    // they must not be given the answer.
    auto mode = engine.getArg<int>("table", "B", -1);
    auto num_rows = engine.getArg<int>("num-rows", "R", m);
    auto num_cols = engine.getArg<int>("num-cols", "C", n);
    auto char_bits = engine.getArg<int>("char-bits", "E", 2);
    auto gc_batch = engine.getArg<int>("gc-batch", "G", -engine.get_num_threads());
    auto gc_shards = engine.getArg<int>("gc-shards", "S", engine.get_num_threads());
    // 0 = naive Wagner-Fischer baseline, 1 = baseline Myers, 2 = optimized (default)
    auto alg = engine.getArg<int>("algorithm", "A", 2);
    auto elt_bits = engine.getArg<int>("elt-bits", "W", 32);

    // Network the auto mode should plan for. Defaults to what the runtime was
    // told through the global -l / -w, i.e. a free network unless someone said
    // otherwise. These are separate flags rather than a reuse of -l / -w because
    // those also feed BSharedVector::binary_adder's choice between the
    // ripple-carry and parallel-prefix adders; setting them globally would
    // change kernels this benchmark is trying to measure.
    auto ed_latency = engine.getArg<double>("ed-latency", "ll",
                                            engine.comm0()->getLatency());
    auto ed_bandwidth = engine.getArg<double>("ed-bandwidth", "ww",
                                              engine.comm0()->getBandwidth());

    if (mode < 0) {
        mode = resolve_auto_mode(engine, num_rows, num_cols, elt_bits, ed_latency, ed_bandwidth);
        m = n = num_cols;
    }

    if (elt_bits <= 8) {
        run_levenshtein<int8_t>(engine, m, n, mode, num_rows, num_cols, char_bits, gc_batch,
                                gc_shards, alg);
    } else if (elt_bits <= 16) {
        run_levenshtein<int16_t>(engine, m, n, mode, num_rows, num_cols, char_bits, gc_batch,
                                 gc_shards, alg);
    } else if (elt_bits <= 32) {
        run_levenshtein<int32_t>(engine, m, n, mode, num_rows, num_cols, char_bits, gc_batch,
                                 gc_shards, alg);
    } else if (elt_bits <= 64) {
        run_levenshtein<int64_t>(engine, m, n, mode, num_rows, num_cols, char_bits, gc_batch,
                                 gc_shards, alg);
    } else {
        run_levenshtein<__int128_t>(engine, m, n, mode, num_rows, num_cols, char_bits, gc_batch,
                                    gc_shards, alg);
    }

    engine.print_statistics();
    engine.print_communicator_statistics();

    return 0;
}
