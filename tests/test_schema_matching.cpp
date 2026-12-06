#include <algorithm>
#include <numeric>
#include <string>
#include <vector>

#include "cdough.h"
#include "core/operators/schema_matching.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::operators;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

/**
 * @brief Check that (s_m, r_m) is a perfect, weakly stable matching for the symmetric distance
 * matrix `dist` (dist[j][k] = cost between suitor j and reviewer k; smaller = more preferred).
 *
 * Different Gale-Shapley variants can return different stable matchings when distances tie, so the
 * baselines are validated for stability rather than equality with the suitor-optimal oracle.
 */
template <typename T>
static bool is_stable_matching(const cdough::Vector<T>& s_m, const cdough::Vector<T>& r_m,
                               const std::vector<std::vector<int>>& dist, int n) {
    // perfect matching: 1-indexed bijection, consistent between the two sides
    std::vector<int> seen(n, 0);
    for (int j = 0; j < n; j++) {
        int k = static_cast<int>(s_m[j]) - 1;
        if (k < 0 || k >= n || seen[k]++) return false;
        if (static_cast<int>(r_m[k]) != j + 1) return false;
    }
    // no blocking pair: some (j, k) where both strictly prefer each other to their match
    for (int j = 0; j < n; j++) {
        int mj = static_cast<int>(s_m[j]) - 1;  // reviewer currently matched to suitor j
        for (int k = 0; k < n; k++) {
            int mk = static_cast<int>(r_m[k]) - 1;  // suitor currently matched to reviewer k
            if (dist[j][k] < dist[j][mj] && dist[j][k] < dist[mk][k]) {
                return false;
            }
        }
    }
    return true;
}

/**
 * @brief Plaintext Levenshtein distance between two strings
 */
static int plaintext_levenshtein(const std::string& x, const std::string& y) {
    int m = x.size(), n = y.size();
    std::vector<std::vector<int>> dp(n + 1, std::vector<int>(m + 1));
    for (int j = 0; j <= n; j++) dp[j][0] = j;
    for (int k = 0; k <= m; k++) dp[0][k] = k;
    for (int j = 1; j <= n; j++) {
        for (int k = 1; k <= m; k++) {
            int cost = y[j - 1] != x[k - 1];
            dp[j][k] = std::min({dp[j - 1][k] + 1, dp[j][k - 1] + 1, dp[j - 1][k - 1] + cost});
        }
    }
    return dp[n][m];
}

/**
 * @brief Generate n strings of length L from a deterministic per-index formula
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
 * @brief Generate n strings whose lengths vary over [L/2, L], so that uniformly zero-padding them
 * to L leaves a genuine, per-element amount of padding to trim.
 */
static std::vector<std::string> generate_ragged_strings(int n, int L, int offset) {
    std::vector<std::string> ret;
    ret.reserve(n);
    const int lo = std::max(1, L / 2);
    for (int i = 0; i < n; i++) {
        int len = lo + ((offset + i * 5) % (L - lo + 1));
        std::string s(len, 'a');
        for (int k = 0; k < len; k++) {
            s[k] = 'a' + ((offset + i * 7 + k * 3) % 26);
        }
        ret.push_back(std::move(s));
    }
    return ret;
}

/**
 * @brief Build a column name that sorts in position order (zero-padded decimal)
 */
static std::string col_name(int k, int width) {
    std::string s = std::to_string(k);
    return std::string(width - (int)s.size(), '0') + s;
}

/**
 * @brief Test schema matching against the plaintext oracle for n length-L generated string pairs
 *
 * @param engine MPC engine reference
 * @param n Number of strings in each schema
 * @param L Length of each string
 */
template <typename Engine>
void test_schema_matching(Engine& engine, int n, int L, int alg = 2) {
    auto strings_a = generate_strings(n, L, 0);
    auto strings_b = generate_strings(n, L, 1);

    // dist[j][k] = edit distance between suitor j (schema_b) and reviewer k (schema_a)
    std::vector<std::vector<int>> dist(n, std::vector<int>(n));
    for (int j = 0; j < n; j++) {
        for (int i = 0; i < n; i++) {
            dist[j][i] = plaintext_levenshtein(strings_a[i], strings_b[j]);
        }
    }

    const size_t nn = (size_t)n * (size_t)n;
    cdough::Vector<int> s_m_open(n), r_m_open(n);

    if (alg == 2) {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        // SPDZ2k builds the distances from an EncodedTable of reviewers plus BShared suitor queries and
        // route through the edaBits Myers kernel and arithmetic stable matching.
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

        auto dist_all = cdough::math::distance::levenshtein_distance_batched(table_a, schema_b);
        // dist_all[j*n + k] = Lev(schema_b[j], schema_a row k)
        auto dist_b = dist_all.a2b();
        auto [s_m, r_m] = stable_matching(*dist_b, n);
        s_m_open = s_m.open();
        r_m_open = r_m.open();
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

        auto dist_y = cdough::math::distance::levenshtein_distance_batched(A, B, 8);
        // dist_y[j*n + k] = Lev(strings_b[j], strings_a[k])
        auto dist_b = dist_y.template y2b<EVector<int>>();
        auto [s_m, r_m] = stable_matching<int, EVector<int>, Engine>(dist_b, n);
        s_m_open = s_m.open();
        r_m_open = r_m.open();
#endif
    } else {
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

        auto dist_all = cdough::math::distance::levenshtein_distance_batched(table_a, schema_b);

        if (alg == 0) {
            // Mondal et al. baseline: arithmetic-circuit Gale-Shapley (higher preference = closer)
            auto L_plus_1 = engine.public_share_a(cdough::Vector<int>(nn, int(L + 1)));
            auto p_s = *(L_plus_1 - dist_all);

            ASharedVector<int> p_r(nn, engine);
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < n; k++) {
                    auto src = p_s.slice(j * n + k, j * n + k + 1);
                    auto dst = p_r.slice(k * n + j, k * n + j + 1);
                    dst = src;
                }
            }

            // Deduced template arguments: under SPDZ2k the container is not EVector<int>.
            auto [s_m, r_m] = stable_matching_mondal_baseline(p_s, p_r, (size_t)n);
            s_m_open = s_m.open();
            r_m_open = r_m.open();
        } else {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
            // Chothia et al., with the table operators replaced by their arithmetic equivalents.
            auto dist_bt = dist_all.a2b();
            auto [s_m, r_m] =
                stable_matching_table_baseline_edabits(*dist_bt, (size_t)n, int(L));
            s_m_open = s_m.open();
            r_m_open = r_m.open();
#else
            // Chothia et al. table-operator baseline
            using ActiveTable = decltype(table_a);
            ActiveTable active("stable_matching_active",
                               {"[a]", "[b]", "[pa]", "[pb]", "pa_a", "pb_a"}, (int)nn, engine);

            cdough::Vector<int> a_vec(nn), b_vec(nn);
            for (int j = 0; j < n; j++) {
                for (int k = 0; k < n; k++) {
                    a_vec[j * n + k] = j + 1;
                    b_vec[j * n + k] = k + 1;
                }
            }
            active.asBSharedVector("[a]") = engine.public_share_b(a_vec);
            active.asBSharedVector("[b]") = engine.public_share_b(b_vec);
            active.asASharedVector("pa_a") = dist_all;
            active.asASharedVector("pb_a") = dist_all;
            active.convert_a2b("pa_a", "[pa]");
            active.convert_a2b("pb_a", "[pb]");
            active.deleteColumns({"pa_a", "pb_a"});

            auto [s_m, r_m] =
                stable_matching_table_baseline<int, EVector<int>, Engine, ActiveTable>(active, n);
            s_m_open = s_m.open();
            r_m_open = r_m.open();
#endif  // MPC_PROTOCOL_SPDZ_2K_NPC
        }
    }

    assert(is_stable_matching(s_m_open, r_m_open, dist, n));

    single_cout("Schema Matching (n=" + std::to_string(n) + ", L=" + std::to_string(L) +
                ", alg=" + std::to_string(alg) + ")...OK");
}

/**
 * @brief Schema matching over uniformly zero-padded, ragged-length names: the ed_valentine
 * configuration. This is the only coverage of levenshtein_distance_batched's oblivious
 * padding-trim path (`pad_value`), which ed_valentine is otherwise the sole caller of.
 *
 * The distance matrix is checked against the plaintext oracle *before* the matching runs, so a
 * trimming bug cannot be mistaken for a stable-matching bug.
 *
 * @param engine MPC engine reference
 * @param n Number of strings in each schema
 * @param L Uniform padded length cap
 * @param gc_like_bench Mirror ed_valentine's garbled-circuit batch and shard sizing
 */
template <typename T, typename Engine>
void test_schema_matching_padded(Engine& engine, int n, int L, bool gc_like_bench = false) {
    const size_t char_bits = 8;
    auto strings_a = generate_ragged_strings(n, L, 0);  // reviewers
    auto strings_b = generate_ragged_strings(n, L, 1);  // suitors

    // dist[j][k] = edit distance between suitor j and reviewer k, over the real (untrimmed) strings
    std::vector<std::vector<int>> dist(n, std::vector<int>(n));
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < n; k++) {
            dist[j][k] = plaintext_levenshtein(strings_a[k], strings_b[j]);
        }
    }

    // pad to the common cap L with the ED_NULL sentinel (0)
    auto encode = [&](const std::string& s) {
        cdough::Vector<T> v(L, 0);
        for (int k = 0; k < (int)s.size(); k++) v[k] = static_cast<T>(s[k]);
        return v;
    };

    cdough::Vector<T> s_m_open(n), r_m_open(n);
    cdough::Vector<T> dist_open(static_cast<size_t>(n) * static_cast<size_t>(n));

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    (void)char_bits;
    (void)gc_like_bench;  // no garbled circuits on the SPDZ2k path
    // Reviewers as an EncodedTable, suitors as BShared queries; the edaBits kernel trims the
    // zero-padding obliviously via pad_value, matching the Yao path.
    int width = std::max(1, (int)std::to_string(L - 1).size());
    std::vector<cdough::Vector<T>> schema_a_data;
    std::vector<std::string> col_names;
    for (int k = 0; k < L; k++) {
        cdough::Vector<T> col(n);
        for (int i = 0; i < n; i++) col[i] = encode(strings_a[i])[k];
        schema_a_data.push_back(std::move(col));
        col_names.push_back(col_name(k, width));
    }
    auto table_a = engine.secret_share_table(schema_a_data, col_names);

    std::vector<BSharedVector<T>> schema_b;
    for (int j = 0; j < n; j++) schema_b.push_back(engine.secret_share_b(encode(strings_b[j]), 0));

    auto dist_all = cdough::math::distance::levenshtein_distance_batched(table_a, schema_b,
                                                                      std::optional<T>(T(0)));
    // dist_all[j*n + k] = Lev(strings_b[j], strings_a[k])
    auto dist_b = dist_all.a2b();
    dist_open = dist_b->open();

    auto [s_m, r_m] = stable_matching(*dist_b, n);
    s_m_open = s_m.open();
    r_m_open = r_m.open();
#else
    std::vector<cdough::yao::YSharedVector<T, Engine>> A, B;
    A.reserve(n);
    B.reserve(n);
    for (int j = 0; j < n; j++) A.push_back(engine.secret_share_y(encode(strings_b[j]), 0));
    for (int k = 0; k < n; k++) B.push_back(engine.secret_share_y(encode(strings_a[k]), 0));

    if (gc_like_bench) {
        engine.setGCBatchSize(static_cast<size_t>(n) * static_cast<size_t>(n) *
                              static_cast<size_t>(L) * static_cast<size_t>(L) /
                              static_cast<size_t>(engine.get_num_threads()));
        engine.setGCShards(static_cast<size_t>(engine.get_num_threads()));
    }

    auto dist_y = cdough::math::distance::levenshtein_distance_batched(A, B, char_bits,
                                                                    std::optional<T>(T(0)));
    // dist_y[j*n + k] = Lev(strings_b[j], strings_a[k])
    auto dist_b = dist_y.template y2b<EVector<T>>();
    dist_open = dist_b.open();

    auto [s_m, r_m] = stable_matching<T, EVector<T>, Engine>(dist_b, n);
    s_m_open = s_m.open();
    r_m_open = r_m.open();
#endif

    // the trimmed distances must equal the plaintext distances of the unpadded strings
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < n; k++) {
            assert(static_cast<int>(dist_open[j * n + k]) == dist[j][k]);
        }
    }
    assert(is_stable_matching(s_m_open, r_m_open, dist, n));

    single_cout("Schema Matching padded (n=" + std::to_string(n) + ", L=" + std::to_string(L) +
                ", width=" + std::to_string(8 * sizeof(T)) +
                (gc_like_bench ? ", gc=bench" : "") + ")...OK");
}

#if defined(MPC_PROTOCOL_BEAVER_TWO) || defined(MPC_PROTOCOL_SPDZ_2K_NPC)
// Every termination schedule must return the same matching: rounds after convergence reject no
// proposal and so leave the state unchanged. The schedules differ only in what the round count
// leaks (see TerminationSchedule).
template <typename Engine>
void test_termination_schedules_agree(Engine& engine, int n, int max_dist, unsigned seed) {
    using cdough::operators::TerminationSchedule;
    std::vector<std::vector<int>> dist(n, std::vector<int>(n));
    cdough::Vector<int> flat(static_cast<size_t>(n) * n);
    unsigned x = seed;
    for (int j = 0; j < n; j++) {
        for (int k = 0; k < n; k++) {
            x = x * 1103515245u + 12345u;
            dist[j][k] = static_cast<int>((x >> 16) % static_cast<unsigned>(max_dist + 1));
            flat[j * n + k] = dist[j][k];
        }
    }

    std::vector<cdough::Vector<int>> s_open, r_open;
    for (auto sched : {TerminationSchedule::EveryRound, TerminationSchedule::PowersOfTwo,
                       TerminationSchedule::Fixed}) {
        BSharedVector<int> dist_b = engine.secret_share_b(flat, 0);
        auto [s_m, r_m] = stable_matching(dist_b, n, sched);
        s_open.push_back(s_m.open());
        r_open.push_back(r_m.open());
    }
    assert(is_stable_matching(s_open[0], r_open[0], dist, n));
    for (size_t i = 1; i < s_open.size(); i++) {
        assert(s_open[i].same_as(s_open[0]));
        assert(r_open[i].same_as(r_open[0]));
    }
    single_cout("Schema Matching termination schedules agree (n=" + std::to_string(n) + ")...OK");
}
#endif

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);

// The schema-matching protocol builds its distance matrix with either Yao
// sharing or the SPDZ2k edaBits kernel, so it exists only in the two-party
// protocols. Everywhere else this test is a no-op.
#if defined(MPC_PROTOCOL_BEAVER_TWO) || defined(MPC_PROTOCOL_SPDZ_2K_NPC)
    // alg 2: Chothia et al. vector operators (default)
    test_schema_matching(engine, 6, 5);
    test_schema_matching(engine, 8, 6);
    test_schema_matching(engine, 10, 7);

    // alg 0: Mondal et al. baseline
    test_schema_matching(engine, 6, 5, 0);
    test_schema_matching(engine, 8, 6, 0);
    test_schema_matching(engine, 10, 7, 0);

    // alg 1: Chothia et al. table-operator baseline
    test_schema_matching(engine, 6, 5, 1);
    test_schema_matching(engine, 8, 6, 1);
    test_schema_matching(engine, 10, 7, 1);

    test_schema_matching_padded<int>(engine, 6, 12);
    test_schema_matching_padded<int64_t>(engine, 6, 12);
    test_schema_matching_padded<int64_t>(engine, 10, 45);
    test_schema_matching_padded<int64_t>(engine, 51, 45);
    test_schema_matching_padded<int64_t>(engine, 51, 45, true);  // + bench GC batch/shard sizing

    test_termination_schedules_agree(engine, 5, 3, 1u);
    test_termination_schedules_agree(engine, 8, 6, 7u);
    test_termination_schedules_agree(engine, 9, 20, 42u);
#else
    single_cout("Schema matching requires a two-party protocol. Skipping.");
#endif

    return 0;
}
