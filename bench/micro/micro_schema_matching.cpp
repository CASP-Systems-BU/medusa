#include <string>
#include <vector>

#include "cdough.h"
#include "core/math/distance.h"
#include "core/operators/schema_matching.h"

// This microbenchmark measures the table/query kernel under SPDZ2k (and the plaintext estimator
// builds), and the Yao kernel under semi-honest security.
#if defined(SCHEMA_MATCHING_NO_YAO) || defined(MPC_PROTOCOL_SPDZ_2K_NPC)
#define MICRO_SM_TABLE_KERNEL
#endif

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::operators;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;


/**
 * @brief Generate n length-L deterministic strings from a per-index formula
 */
static std::vector<std::string> generate_strings(int n, int L, int offset) {
    std::vector<std::string> ret;
    ret.reserve(n);
    for (int i = 0; i < n; i++) {
        std::string s(L, 'a');
        for (int k = 0; k < L; k++) {
            s[k] = 'a' + ((offset + i * 7 + k * 3) % 26);
        }
        ret.push_back(std::move(s));
    }
    return ret;
}

/**
 * @brief Zero-padded column name so the table's alphabetical iteration matches position order
 */
static std::string col_name(int k, int width) {
    std::string s = std::to_string(k);
    return std::string(width - (int)s.size(), '0') + s;
}

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);
    auto n = engine.getArg<int>("schema-size", "N", 128);
    auto L = engine.getArg<int>("string-length", "L", 32);
    // 0 = Mondal et al. (arithmetic), 1 = Chothia et al. (table ops), 2 = Chothia et al. (vector ops)
    auto alg = engine.getArg<int>("algorithm", "A", 2);

    single_cout("# Schema matching: n=" << n << ", L=" << L << ", alg=" << alg);

    auto strings_a = generate_strings(n, L, 0);
    auto strings_b = generate_strings(n, L, 1);
    const size_t nn = (size_t)n * (size_t)n;

    if (alg == 2) {
#ifdef MICRO_SM_TABLE_KERNEL
        int width = std::max(1, (int)std::to_string(L - 1).size());
        std::vector<cdough::Vector<int>> schema_a_data;
        std::vector<std::string> col_names;
        for (int k = 0; k < L; k++) {
            cdough::Vector<int> col(n);
            for (int i = 0; i < n; i++) col[i] = (int)strings_a[i][k];
            schema_a_data.push_back(std::move(col));
            col_names.push_back(col_name(k, width));
        }
        auto table_a = engine.secret_share_table(schema_a_data, col_names);

        std::vector<BSharedVector<int>> schema_b;
        for (int j = 0; j < n; j++) {
            cdough::Vector<int> s(L);
            for (int k = 0; k < L; k++) s[k] = (int)strings_b[j][k];
            schema_b.push_back(engine.secret_share_b(s, 0));
        }

        stopwatch::timepoint("Start");

        auto dist_all = cdough::math::distance::levenshtein_distance_batched(table_a, schema_b);
        // dist_all[j*n + k] = Lev(strings_b[j], strings_a row k)

        stopwatch::timepoint("Edit Distance");

        auto dist_b = dist_all.a2b();
        auto [s_m, r_m] = stable_matching(*dist_b, n);
#else
        std::vector<cdough::yao::YSharedVector<int, Engine>> A, B;
        A.reserve(n);
        B.reserve(n);
        for (int j = 0; j < n; j++) {
            cdough::Vector<int> s(L);
            for (int k = 0; k < L; k++) s[k] = (int)strings_b[j][k];
            A.push_back(engine.secret_share_y(s, 0));
        }
        for (int i = 0; i < n; i++) {
            cdough::Vector<int> s(L);
            for (int k = 0; k < L; k++) s[k] = (int)strings_a[i][k];
            B.push_back(engine.secret_share_y(s, 0));
        }

        stopwatch::timepoint("Start");

        auto dist_y = cdough::math::distance::levenshtein_distance_batched(A, B, 8);
        // dist_y[j*n + k] = Lev(strings_b[j], strings_a[k])

        stopwatch::timepoint("Edit Distance");

        auto dist_b = dist_y.template y2b<EVector<int>>();
        auto [s_m, r_m] = stable_matching<int, EVector<int>, Engine>(dist_b, n);
#endif

        stopwatch::timepoint("Stable Matching");
        stopwatch::done();

        engine.print_statistics();
        engine.print_communicator_statistics();
        return 0;
    }

#ifdef MICRO_SM_TABLE_KERNEL
    // SPDZ2k, and the plaintext builds the estimators compile (no garbled circuits there):
    // the distance matrix comes from the table/query kernel over Boolean shares instead.
    int width = std::max(1, (int)std::to_string(L - 1).size());
    std::vector<cdough::Vector<int>> schema_a_data;
    schema_a_data.reserve(L);
    std::vector<std::string> col_names;
    for (int k = 0; k < L; k++) {
        cdough::Vector<int> col(n);
        for (int i = 0; i < n; i++) col[i] = (int)strings_a[i][k];
        schema_a_data.push_back(std::move(col));
        col_names.push_back(col_name(k, width));
    }
    auto table_a = engine.secret_share_table(schema_a_data, col_names);

    std::vector<BSharedVector<int>> schema_b;
    schema_b.reserve(n);
    for (int j = 0; j < n; j++) {
        cdough::Vector<int> s(L);
        for (int k = 0; k < L; k++) s[k] = (int)strings_b[j][k];
        schema_b.push_back(engine.secret_share_b(s, 0));
    }

    stopwatch::timepoint("Start");

    auto dist_arith = cdough::math::distance::levenshtein_distance_batched(table_a, schema_b);
    // dist_arith[j*n + k] = Lev(schema_b[j], schema_a row k)

    stopwatch::timepoint("Edit Distance");
#else
    // The same batched Yao kernel the vector approach uses, so all three variants are compared
    // over one distance computation and differ only in the stable matching that follows.
    std::vector<cdough::yao::YSharedVector<int, Engine>> A, B;
    A.reserve(n);
    B.reserve(n);
    for (int j = 0; j < n; j++) {
        cdough::Vector<int> s(L);
        for (int k = 0; k < L; k++) s[k] = (int)strings_b[j][k];
        A.push_back(engine.secret_share_y(s, 0));
    }
    for (int i = 0; i < n; i++) {
        cdough::Vector<int> s(L);
        for (int k = 0; k < L; k++) s[k] = (int)strings_a[i][k];
        B.push_back(engine.secret_share_y(s, 0));
    }

    stopwatch::timepoint("Start");

    auto dist_y = cdough::math::distance::levenshtein_distance_batched(A, B, 8);
    // dist_y[j*n + k] = Lev(strings_b[j], strings_a[k])

    stopwatch::timepoint("Edit Distance");

    // Out of Yao only as far as the matching requires: Boolean shares for the table baseline
    // below, and arithmetic ones for Mondal, converted at the point of use.
    auto dist_bool = dist_y.template y2b<EVector<int>>();
#endif

    if (alg == 0) {
        // Mondal et al.: arithmetic-circuit Gale-Shapley (higher preference = closer)
#ifndef MICRO_SM_TABLE_KERNEL
        auto dist_arith_owned = dist_bool.b2a();
        auto& dist_arith = *dist_arith_owned;
#endif
        auto L_plus_1 = engine.public_share_a(Vector<int>(nn, int(L + 1)));
        auto p_s = *(L_plus_1 - dist_arith);  // p_s[j*n+k] = (L+1) - dist(j,k)

        // p_r is transposed: p_r[k*n+j] = p_s[j*n+k]
        ASharedVector<int> p_r(nn, engine);
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++) {
                auto src = p_s.slice(j * n + k, j * n + k + 1);
                auto dst = p_r.slice(k * n + j, k * n + j + 1);
                dst = src;
            }
        }

        // Deduced template arguments: under SPDZ2k the share container is not EVector<int>.
        auto [s_m, r_m] = stable_matching_mondal_baseline(p_s, p_r, (size_t)n);

    } else {
#ifdef MICRO_SM_TABLE_KERNEL
        auto dist_bool_owned = dist_arith.a2b();
        auto& dist_bool = *dist_bool_owned;
#endif

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        // Chothia et al., with each table operator replaced by its arithmetic equivalent: SPDZ2k
        // implements no packed Boolean ops, so EncodedTable's sort / aggregate / anti_join cannot
        // run. Distances bound the sort key, so the string length is passed as that bound.
        auto [s_m, r_m] = stable_matching_table_baseline_edabits(dist_bool, (size_t)n, int(L));
#else
        // Chothia et al. table operators
        using ActiveTable = EncodedTable<int>;
        ActiveTable active("stable_matching_active", {"[a]", "[b]", "[pa]", "[pb]"},
                           (int)nn, engine);

        Vector<int> a_vec(nn), b_vec(nn);
        for (int j = 0; j < n; j++) {
            for (int k = 0; k < n; k++) {
                a_vec[j * n + k] = j + 1;
                b_vec[j * n + k] = k + 1;
            }
        }
        active.asBSharedVector("[a]") = engine.public_share_b(a_vec);
        active.asBSharedVector("[b]") = engine.public_share_b(b_vec);

        // Distances are symmetric: pa[j*n+k] = pb[j*n+k] = dist(j,k). They are already Boolean
        // shared, so the table needs no arithmetic staging columns.
        active.asBSharedVector("[pa]") = dist_bool;
        active.asBSharedVector("[pb]") = dist_bool;

        auto [s_m, r_m] =
            stable_matching_table_baseline<int, EVector<int>, Engine, ActiveTable>(active, n);
#endif
    }

    stopwatch::timepoint("Stable Matching");
    stopwatch::done();

    engine.print_statistics();
    engine.print_communicator_statistics();

    return 0;
}
