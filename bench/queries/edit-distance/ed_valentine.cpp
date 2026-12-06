/**
 * @file ed_valentine.cpp
 * @brief Secure schema matching on the Valentine schema-matching benchmark.
 *
 * The default pair is OpenData/Unionable/miller2_horizontal_50_ac3_ev: 51 ground-truth
 * correspondences whose target names are the source names with vowels removed
 * (e.g. "Fiscal year" -> "fsclr").
 *
 * Both schemas are held as vectors of secret-shared (Yao) character strings and the n x n
 * pairwise Levenshtein distance matrix is computed with a single batched bit-parallel pass
 * (one SIMD lane per (source, target) pair). The distances feed a stable-matching protocol.
 *
 * Every name is zero-padded to the uniform cap L, so the share shapes and circuit geometry are
 * identical across names and reveal nothing about the individual lengths.
 *
 * Three stable-matching approaches run over the same distance matrix (-A), so the schema-matching
 * ablation measures real column names rather than generated strings:
 *
 *     A=0  Mondal et al., arithmetic-circuit Gale-Shapley
 *     A=1  Chothia et al., table operators
 *     A=2  ours: vector-operator stable matching (default)
 *
 * All three take their distances from the same batched kernel, converted only as far as each
 * matching needs -- Boolean shares for A=1, arithmetic for A=0. Either kernel can compute it (-P;
 * the cost model by default); under SPDZ2k the Yao one leaves through the authenticated daBit
 * conversion and the baselines run through their edaBits variants (see
 * core/operators/schema_matching.h).
 *
 * Args: -N schema size (matched columns per side, default 51), -L string length cap (default 45),
 *       -E char-bits (default 8, ASCII), -A algorithm (default 2), -K termination schedule for
 *       A=2 (0 every round, 1 powers of two, 2 fixed; default 0), -P edit-distance primitive
 *       (0 cost model, 1 Hydra, 2 Viper), -G gc-batch
 *       (default -num_threads), -S gc-shards (default num_threads).
 */

#include <algorithm>
#include <iterator>
#include <utility>
#include <vector>

#include "dataset_utils.h"
#include "core/math/distance.h"
#include "core/math/distance_cost.h"
#include "core/operators/schema_matching.h"
#include "cdough.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::operators;
using namespace cdough::ed;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

// Whether the distance matrix reaches the matching as arithmetic shares (SPDZ2k, where A and B
// shares coincide, and the plaintext estimator builds) or as packed Boolean shares out of Yao.
#if defined(SCHEMA_MATCHING_NO_YAO) || defined(MPC_PROTOCOL_SPDZ_2K_NPC)
#define VALENTINE_DIST_ARITH
#endif

static constexpr const char* kPair =
    "Valentine-datasets/OpenData/Unionable/miller2_horizontal_50_ac3_ev/"
    "miller2_horizontal_50_ac3_ev_mapping.json";

// A perfect, weakly-stable matching has a consistent 1-indexed bijection and no blocking pair.
template <typename T>
static bool is_stable_matching(const cdough::Vector<T>& s_m, const cdough::Vector<T>& r_m,
                               const std::vector<std::vector<int>>& dist, int n) {
    std::vector<int> seen(n, 0);
    for (int j = 0; j < n; ++j) {
        int k = s_m[j] - 1;
        if (k < 0 || k >= n || seen[k]++) return false;
        if (r_m[k] != j + 1) return false;
    }
    for (int j = 0; j < n; ++j) {
        int mj = s_m[j] - 1;
        for (int k = 0; k < n; ++k) {
            int mk = r_m[k] - 1;
            if (dist[j][k] < dist[j][mj] && dist[j][k] < dist[mk][k]) return false;
        }
    }
    return true;
}

// Parse a Valentine *_mapping.json into ground-truth (source_column, target_column) pairs.
static std::vector<std::pair<std::string, std::string>> read_valentine_matches(const fs::path& p) {
    std::ifstream in(p);
    if (!in.is_open()) throw std::runtime_error("Cannot open mapping: " + p.string());
    std::string text((std::istreambuf_iterator<char>(in)), std::istreambuf_iterator<char>());

    auto grab = [&](const std::string& key, size_t from) -> std::pair<std::string, size_t> {
        size_t k = text.find("\"" + key + "\"", from);
        if (k == std::string::npos) return {"", std::string::npos};
        size_t colon = text.find(':', k);
        size_t q1 = text.find('"', colon + 1);
        size_t q2 = text.find('"', q1 + 1);
        return {text.substr(q1 + 1, q2 - q1 - 1), q2};
    };

    std::vector<std::pair<std::string, std::string>> matches;
    size_t pos = 0;
    while (true) {
        auto [src, ps] = grab("source_column", pos);
        if (ps == std::string::npos) break;
        auto [tgt, pt] = grab("target_column", ps);
        if (pt == std::string::npos) break;
        matches.emplace_back(src, tgt);
        pos = pt;
    }
    return matches;
}

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);

    auto n = engine.getArg<int>("schema-size", "N", 51);
    auto L = engine.getArg<int>("string-length", "L", 45);
    auto char_bits = engine.getArg<int>("char-bits", "E", 8);
    // 0 = Mondal et al. (arithmetic), 1 = Chothia et al. (table ops), 2 = ours (vector ops)
    auto alg = engine.getArg<int>("algorithm", "A", 2);
    // When ours (A=2) opens its termination bit: 0 = every round (leaks the round count),
    // 1 = only after rounds 1, 2, 4, ... (leaks its log), 2 = never, running the worst case
    // n(n-1)/2+1 rounds (leaks nothing). See TerminationSchedule.
    const auto schedule = termination_schedule_from_int(engine.getArg<int>("sm-schedule", "K", 0));
    auto gc_batch = engine.getArg<int>("gc-batch", "G", -engine.get_num_threads());
    auto gc_shards = engine.getArg<int>("gc-shards", "S", engine.get_num_threads());
    // 0 = ask the cost model, 1 = Medusa-Hydra (batched table/query), 2 = Medusa-Viper
    // (batched Yao).
    auto primitive = engine.getArg<int>("primitive", "P", 0);

    // The Myers pattern is one L-character word inside a single element, so the element
    // width is the ceiling on -L. L defaults to 45 (the longest column name in the
    // default Valentine pair), so this is already the narrowest type that fits
    using T = int64_t;
    if (L > (int)(8 * sizeof(T))) {
        throw std::runtime_error("L=" + std::to_string(L) + " exceeds the " +
                                 std::to_string(8 * sizeof(T)) + "-bit share width");
    }

    EDDatasetConfig config{
        .name = "valentine",
        .data_dir = "../bench/queries/edit-distance/data/valentine",
        .ready_file = kPair,
        .is_private = false,
        .source_hint = "",
        .items = {{"https://zenodo.org/api/records/5084605/files/Valentine-datasets.zip/content",
                   "valentine.zip", Unpack::Zip,
                   "Valentine-datasets/OpenData/Unionable/miller2_horizontal_50_ac3_ev/*"}},
    };
    ensure_ed_dataset(config, engine);

    single_cout("# Schema matching (Valentine OpenData/Unionable): n=" << n << ", L=" << L);

    // Suitors are the source names, reviewers the target names. Party 0 holds both schemas; every
    // name is zero-padded to the public cap L, so the share shapes leak nothing about the lengths.
    std::vector<std::string> sources(n), targets(n);
    if (engine.getPartyID() == 0) {
        auto matches = read_valentine_matches(config.data_dir / config.ready_file);
        if ((int)matches.size() < n) {
            throw std::runtime_error("Requested n=" + std::to_string(n) + " but pair has only " +
                                     std::to_string(matches.size()) + " correspondences");
        }
        for (int i = 0; i < n; ++i) {
            sources[i] = matches[i].first;
            targets[i] = matches[i].second;
        }
    }

    // Encode a name into a length-`len` T-vector of upper-cased ASCII codes (0-padded / truncated).
    auto encode_name = [&](const std::string& s, int len) {
        auto e = encode_string_fixed(s, static_cast<size_t>(len));
        cdough::Vector<T> v(static_cast<size_t>(len), 0);
        for (int k = 0; k < len; ++k) v[k] = static_cast<T>(e[k]);
        return v;
    };

    // Plaintext oracle: the kernel trims the null padding, so distances equal those of the real
    // (length-capped) strings. Encode each name to its own min(L, size) length.
    // dist[j][k] = Lev(suitor j = source j, reviewer k = target k).
    std::vector<std::vector<int>> dist(n, std::vector<int>(n));
    if (engine.getPartyID() == 0) {
        for (int j = 0; j < n; ++j) {
            auto sj = encode_string_fixed(sources[j], std::min<size_t>(L, sources[j].size()));
            for (int k = 0; k < n; ++k) {
                auto tk = encode_string_fixed(targets[k], std::min<size_t>(L, targets[k].size()));
                dist[j][k] = plaintext_edit_distance(sj, tk);
            }
        }
    }

    cdough::Vector<T> s_m_open(n), r_m_open(n);

    const size_t nn = static_cast<size_t>(n) * static_cast<size_t>(n);

    // Which edit-distance kernel computes the matrix. Both trim the names' padding obliviously
    // (Hydra's packed and edaBit kernels and Viper's Yao kernel all take the pad sentinel), and
    // the Yao kernel's result reaches the matching through y2b (authenticated under SPDZ2k), so
    // -P 0 asks the cost model, as ed_openml does. The plaintext estimator builds have no garbled
    // circuits (SCHEMA_MATCHING_NO_YAO) and run the table kernel.
    namespace md = cdough::math::distance;
    if (primitive < 0 || primitive > 2) {
        throw std::runtime_error("P=" + std::to_string(primitive) +
                                 " must be 0 (cost model), 1 (Hydra) or 2 (Viper)");
    }
#if defined(SCHEMA_MATCHING_NO_YAO)
    if (primitive == 2) {
        throw std::runtime_error("P=2 (Viper): this build has no garbled circuits.");
    }
    const auto impl = md::EditDistanceImpl::Hydra;
#else
    const md::EditDistanceWorkload workload{nn, static_cast<size_t>(L), 8 * sizeof(T)};
    const auto impl = (primitive == 1)   ? md::EditDistanceImpl::Hydra
                      : (primitive == 2) ? md::EditDistanceImpl::Viper
                                         : md::select_edit_distance_impl(
                                               workload, md::NetworkProfile::from(engine));
#endif
    single_cout("# Edit distance primitive: " << md::to_string(impl)
                                              << (primitive == 0 ? " (cost model)" : " (-P)"));

    // Medusa-Hydra: the table/query kernel over Boolean shares. dist[q*n + r] = Lev(source q,
    // target r) matches the plaintext oracle above.
    auto hydra_distances = [&]() {
        int width = std::max(1, (int)std::to_string(L - 1).size());
        std::vector<cdough::Vector<T>> reviewer_cols;
        std::vector<std::string> col_names;
        for (int c = 0; c < L; ++c) {
            cdough::Vector<T> col(n, 0);
            if (engine.getPartyID() == 0)
                for (int k = 0; k < n; ++k) col[k] = encode_name(targets[k], L)[c];
            reviewer_cols.push_back(std::move(col));
            std::string name = std::to_string(c);
            col_names.push_back(std::string(width - (int)name.size(), '0') + name);
        }
        auto table_r = engine.secret_share_table(reviewer_cols, col_names, 0);

        std::vector<BSharedVector<T>> suitors;
        for (int j = 0; j < n; ++j) {
            cdough::Vector<T> sv(static_cast<size_t>(L), 0);
            if (engine.getPartyID() == 0) sv = encode_name(sources[j], L);
            suitors.push_back(engine.secret_share_b(sv, 0));
        }

        stopwatch::timepoint("Start");
        auto d = cdough::math::distance::levenshtein_distance_batched(
            table_r, suitors, std::optional<T>(static_cast<T>(ED_NULL)));
        stopwatch::timepoint("Edit Distance");
        return d;
    };
#ifndef SCHEMA_MATCHING_NO_YAO
    // Medusa-Viper: both schemas as vectors of Yao character strings (party 0 owns the data). All
    // three approaches share this one distance computation and differ only in the matching.
    auto viper_distances = [&]() {
        std::vector<cdough::yao::YSharedVector<T, Engine>> A, B;
        A.reserve(n);
        B.reserve(n);
        for (int i = 0; i < n; ++i) {
            cdough::Vector<T> sv(static_cast<size_t>(L), 0);
            if (engine.getPartyID() == 0) {
                sv = encode_name(sources[i], L);
            }
            A.push_back(engine.secret_share_y(sv, 0));
        }
        for (int i = 0; i < n; ++i) {
            cdough::Vector<T> tv(static_cast<size_t>(L), 0);
            if (engine.getPartyID() == 0) {
                tv = encode_name(targets[i], L);
            }
            B.push_back(engine.secret_share_y(tv, 0));
        }

        if (gc_batch < 0) {
            engine.setGCBatchSize(static_cast<size_t>(n) * static_cast<size_t>(n) *
                                  static_cast<size_t>(L) * static_cast<size_t>(L) /
                                  static_cast<size_t>(-gc_batch));
        } else {
            engine.setGCBatchSize(static_cast<size_t>(gc_batch));
        }
        engine.setGCShards(static_cast<size_t>(gc_shards));

        stopwatch::timepoint("Start");
        auto d = cdough::math::distance::levenshtein_distance_batched(
            A, B, static_cast<size_t>(char_bits), std::optional<T>(static_cast<T>(ED_NULL)));
        stopwatch::timepoint("Edit Distance");
        return d;
    };
#endif

    // Everything from the end of the distance kernel to stopwatch::done() is the matching,
    // including the conversion out of the kernel's sharing, which is the phase the figure
    // compares across approaches.
#if defined(SCHEMA_MATCHING_NO_YAO)
    (void)gc_batch;
    (void)gc_shards;
    (void)char_bits;
    auto dist_arith = hydra_distances();
    auto matching_counters = engine.communicator_counters();
#elif defined(MPC_PROTOCOL_SPDZ_2K_NPC)
    // A and B shares are one representation under SPDZ2k, so both kernels end in `dist_arith`.
    std::unique_ptr<ASharedVector<T>> dist_ptr;
    std::optional<cdough::yao::YSharedVector<T, Engine>> dist_y;
    if (impl == md::EditDistanceImpl::Hydra) {
        dist_ptr = std::make_unique<ASharedVector<T>>(hydra_distances());
    } else {
        dist_y.emplace(viper_distances());
    }
    auto matching_counters = engine.communicator_counters();
    if (dist_y) {
        // Out of Yao through the authenticated daBit conversion (RunTime::y2a_dabit_).
        dist_ptr = std::make_unique<ASharedVector<T>>(dist_y->template y2a<EVector<T>>());
    }
    auto& dist_arith = *dist_ptr;
#else
    // Semi-honest: the matching takes packed Boolean shares.
    std::unique_ptr<BSharedVector<T>> dist_bool_ptr;
    if (impl == md::EditDistanceImpl::Hydra) {
        auto d = hydra_distances();
        dist_bool_ptr = d.a2b();
    } else {
        auto dist_y = viper_distances();
        // Out of Yao only as far as the matching requires.
        dist_bool_ptr = std::make_unique<BSharedVector<T>>(dist_y.template y2b<EVector<T>>());
    }
    auto matching_counters = engine.communicator_counters();
    auto& dist_bool = *dist_bool_ptr;
#endif

    if (alg == 2) {
#ifdef VALENTINE_DIST_ARITH
        auto dist_b = dist_arith.a2b();
        auto [s_m, r_m] = stable_matching(*dist_b, n, schedule);
#else
        auto [s_m, r_m] = stable_matching<T, EVector<T>, Engine>(dist_bool, n, schedule);
#endif
        stopwatch::timepoint("Stable Matching");
        stopwatch::done();
        engine.print_communicator_statistics_since(matching_counters, "MATCHING");
        s_m_open = s_m.open();
        r_m_open = r_m.open();
    } else if (alg == 0) {
        // Mondal et al.: arithmetic-circuit Gale-Shapley (higher preference = closer)
#ifndef VALENTINE_DIST_ARITH
        auto dist_arith_owned = dist_bool.b2a();
        auto& dist_arith = *dist_arith_owned;
#endif
        auto L_plus_1 = engine.public_share_a(cdough::Vector<T>(nn, static_cast<T>(L + 1)));
        auto p_s = *(L_plus_1 - dist_arith);  // p_s[j*n+k] = (L+1) - dist(j,k)

        // p_r is the transpose: p_r[k*n+j] = p_s[j*n+k]
        ASharedVector<T> p_r(nn, engine);
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) {
                auto src = p_s.slice(j * n + k, j * n + k + 1);
                auto dst = p_r.slice(k * n + j, k * n + j + 1);
                dst = src;
            }
        }

        auto [s_m, r_m] = stable_matching_mondal_baseline(p_s, p_r, (size_t)n);
        stopwatch::timepoint("Stable Matching");
        stopwatch::done();
        engine.print_communicator_statistics_since(matching_counters, "MATCHING");
        s_m_open = s_m.open();
        r_m_open = r_m.open();
    } else {
#ifdef VALENTINE_DIST_ARITH
        auto dist_bool_owned = dist_arith.a2b();
        auto& dist_bool = *dist_bool_owned;
#endif

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        // Chothia et al., with each table operator replaced by its arithmetic equivalent: SPDZ2k
        // implements no packed Boolean ops, so sort / aggregate / anti_join cannot run.
        auto [s_m, r_m] = stable_matching_table_baseline_edabits(dist_bool, (size_t)n, T(L));
#else
        // Chothia et al. table operators
        using ActiveTable = EncodedTable<T>;
        ActiveTable active("stable_matching_active", {"[a]", "[b]", "[pa]", "[pb]"}, (int)nn,
                           engine);

        cdough::Vector<T> a_vec(nn), b_vec(nn);
        for (int j = 0; j < n; ++j) {
            for (int k = 0; k < n; ++k) {
                a_vec[j * n + k] = j + 1;
                b_vec[j * n + k] = k + 1;
            }
        }
        active.asBSharedVector("[a]") = engine.public_share_b(a_vec);
        active.asBSharedVector("[b]") = engine.public_share_b(b_vec);

        // Distances are symmetric, and already Boolean shared.
        active.asBSharedVector("[pa]") = dist_bool;
        active.asBSharedVector("[pb]") = dist_bool;

        auto [s_m, r_m] =
            stable_matching_table_baseline<T, EVector<T>, Engine, ActiveTable>(active, n);
#endif
        stopwatch::timepoint("Stable Matching");
        stopwatch::done();
        engine.print_communicator_statistics_since(matching_counters, "MATCHING");
        s_m_open = s_m.open();
        r_m_open = r_m.open();
    }

    if (engine.getPartyID() == 0) {
        if (!is_stable_matching(s_m_open, r_m_open, dist, n)) {
            throw std::runtime_error("Result is not a stable matching of the plaintext distances");
        }
        int correct = 0;
        for (int j = 0; j < n; ++j) correct += (s_m_open[j] == j + 1);
        single_cout("Stable matching verified. Ground-truth correspondences recovered: "
                    << correct << "/" << n);
    }

    engine.print_statistics();
    engine.print_communicator_statistics();
    single_cout("Schema matching (Valentine)...OK");
    return 0;
}
