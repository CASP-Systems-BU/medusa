#include <algorithm>
#include <numeric>

#include "cdough.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::math::distance;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

// compute expected edit distance between x_plain (length m) and y_plain (length n) via DP.
static int expected_edit_distance(const cdough::Vector<int>& x_plain, int m,
                                  const cdough::Vector<int>& y_plain, int n) {
    std::vector<std::vector<int>> dp(n + 1, std::vector<int>(m + 1));
    for (int j = 0; j <= n; j++) {
        dp[j][0] = j;
    }
    for (int k = 0; k <= m; k++) {
        dp[0][k] = k;
    }
    for (int j = 1; j <= n; j++) {
        for (int k = 1; k <= m; k++) {
            int cost = y_plain[j - 1] != x_plain[k - 1];
            dp[j][k] = std::min({dp[j - 1][k] + 1, dp[j][k - 1] + 1, dp[j - 1][k - 1] + cost});
        }
    }
    return dp[n][m];
}

// Yao sharing exists only in the two-party protocols, so the YShared tests
// below are compiled only there.
#if defined(MPC_PROTOCOL_BEAVER_TWO) || defined(MPC_PROTOCOL_SPDZ_2K_NPC)
template <typename Engine>
void test_levenshtein_vector_yshared(Engine& engine, int m, int n, size_t char_bits = 32,
                                     int shards = 1) {
    int alpha_x = std::min(3, char_bits >= 32 ? 3 : (1 << char_bits));
    int alpha_y = std::min(5, char_bits >= 32 ? 5 : (1 << char_bits));
    cdough::Vector<int> x_plain(m), y_plain(n);
    for (int i = 0; i < m; i++) {
        x_plain[i] = i % alpha_x;
    }
    for (int j = 0; j < n; j++) {
        y_plain[j] = j % alpha_y;
    }

    auto x = engine.secret_share_y(x_plain, 0);
    auto y = engine.secret_share_y(y_plain, 0);

    int k = std::min(shards, engine.get_num_threads());
    engine.setGCShards(static_cast<size_t>(k));

    cdough::Vector<int> expected(1);
    expected[0] = expected_edit_distance(x_plain, m, y_plain, n);

    auto result = levenshtein_distance(x, y, char_bits);

    assert(expected.same_as(engine.open(result)));
    single_cout("Distance (Levenshtein vector YShared, m=" + std::to_string(m) +
                " n=" + std::to_string(n) + " K=" + std::to_string(char_bits) +
                " S=" + std::to_string(k) + ")...OK");
}

// Exercise the batched all-pairs YShared edit distance over (possibly ragged) string sets.
template <typename Engine>
void test_levenshtein_batched_yshared(Engine& engine, std::vector<int> a_lens,
                                      std::vector<int> b_lens, size_t char_bits = 8) {
    size_t nA = a_lens.size(), nB = b_lens.size();

    int alpha_a = char_bits >= 31 ? 4 : std::min(4, 1 << char_bits);
    int alpha_b = char_bits >= 31 ? 5 : std::min(5, 1 << char_bits);
    std::vector<cdough::Vector<int>> a_plain, b_plain;
    std::vector<cdough::yao::YSharedVector<int, Engine>> A, B;
    for (size_t i = 0; i < nA; i++) {
        cdough::Vector<int> v(a_lens[i]);
        for (int k = 0; k < a_lens[i]; k++) {
            v[k] = (int)((k + i) % alpha_a);
        }
        a_plain.push_back(v);
        A.push_back(engine.secret_share_y(v, 0));
    }
    for (size_t j = 0; j < nB; j++) {
        cdough::Vector<int> v(b_lens[j]);
        for (int k = 0; k < b_lens[j]; k++) {
            v[k] = (int)((k + 2 * j) % alpha_b);
        }
        b_plain.push_back(v);
        B.push_back(engine.secret_share_y(v, 0));
    }

    auto result = levenshtein_distance_batched(A, B, char_bits);
    auto opened = engine.open(result);

    for (size_t i = 0; i < nA; i++) {
        for (size_t j = 0; j < nB; j++) {
            int exp = expected_edit_distance(a_plain[i], a_lens[i], b_plain[j], b_lens[j]);
            assert(opened[i * nB + j] == exp);
        }
    }
    single_cout("Distance (Levenshtein batched YShared, nA=" + std::to_string(nA) +
                " nB=" + std::to_string(nB) + ")...OK");
}

// The batched Yao kernel with uniform sentinel padding (as schema matching uses it): the result is
// the distance of the unpadded strings, empty strings included.
template <typename Engine>
void test_levenshtein_batched_yshared_padded(Engine& engine, std::vector<int> a_lens,
                                             std::vector<int> b_lens, int L) {
    const int PAD = 0;
    std::vector<cdough::Vector<int>> a_plain, b_plain;
    std::vector<cdough::yao::YSharedVector<int, Engine>> A, B;
    auto make = [&](int len, int salt) {
        cdough::Vector<int> real(len), padded(L, PAD);
        for (int k = 0; k < len; k++) real[k] = padded[k] = 1 + (k * 7 + salt) % 3;
        return std::make_pair(real, padded);
    };
    for (size_t i = 0; i < a_lens.size(); i++) {
        auto [real, padded] = make(a_lens[i], (int)i);
        a_plain.push_back(real);
        A.push_back(engine.secret_share_y(padded, 0));
    }
    for (size_t j = 0; j < b_lens.size(); j++) {
        auto [real, padded] = make(b_lens[j], 5 + (int)j);
        b_plain.push_back(real);
        B.push_back(engine.secret_share_y(padded, 0));
    }
    auto opened = engine.open(levenshtein_distance_batched(A, B, 8, std::optional<int>(PAD)));
    for (size_t i = 0; i < a_lens.size(); i++) {
        for (size_t j = 0; j < b_lens.size(); j++) {
            int exp = expected_edit_distance(a_plain[i], a_lens[i], b_plain[j], b_lens[j]);
            if (opened[i * b_lens.size() + j] != exp) {
                single_cout("  pair (" << i << "," << j << "): |a|=" << a_lens[i]
                                       << " |b|=" << b_lens[j] << " got "
                                       << opened[i * b_lens.size() + j] << " expected " << exp);
            }
            assert(opened[i * b_lens.size() + j] == exp);
        }
    }
    single_cout("Distance (Levenshtein batched YShared, padded to L=" + std::to_string(L) +
                ", nA=" + std::to_string(a_lens.size()) + " nB=" + std::to_string(b_lens.size()) +
                ")...OK");
}

// Medusa-Viper's result leaving Yao: the distance computed over garbled circuits is converted to
// arithmetic and Boolean shares (y2a / y2b) and opened there. Under SPDZ2k this is the
// authenticated daBit conversion, so the opens below also run the SPDZ2k MAC check over values
// derived from the garbled circuit.
template <typename Engine>
void test_levenshtein_viper_to_shares(Engine& engine, int m, int n, size_t char_bits = 8) {
    cdough::Vector<int> x_plain(m), y_plain(n);
    for (int i = 0; i < m; i++) x_plain[i] = (7 * i + 1) % 5;
    for (int j = 0; j < n; j++) y_plain[j] = (3 * j) % 4;
    auto x = engine.secret_share_y(x_plain, 0);
    auto y = engine.secret_share_y(y_plain, 1);
    const int expected = expected_edit_distance(x_plain, m, y_plain, n);

    auto result = levenshtein_distance(x, y, char_bits);
    auto a = result.template y2a<EVector<int>>();
    auto b = result.template y2b<EVector<int>>();

    // Downstream arithmetic on the converted share: dist - expected must open to zero.
    auto exp_a = engine.public_share_a(cdough::Vector<int>(1, expected));
    auto diff = (a - exp_a)->open();
    assert(diff[0] == 0);
    assert(a.open()[0] == expected);
    assert(b.open()[0] == expected);
    single_cout("Distance (Levenshtein Viper -> A/B shares, m=" + std::to_string(m) +
                " n=" + std::to_string(n) + ")...OK");
}

// Batched Viper distances leaving Yao as one vector.
template <typename Engine>
void test_levenshtein_batched_viper_to_shares(Engine& engine, std::vector<int> a_lens,
                                              std::vector<int> b_lens) {
    std::vector<cdough::Vector<int>> a_plain, b_plain;
    std::vector<cdough::yao::YSharedVector<int, Engine>> A, B;
    for (size_t i = 0; i < a_lens.size(); i++) {
        cdough::Vector<int> v(a_lens[i]);
        for (int k = 0; k < a_lens[i]; k++) v[k] = (int)((k + i) % 4);
        a_plain.push_back(v);
        A.push_back(engine.secret_share_y(v, 0));
    }
    for (size_t j = 0; j < b_lens.size(); j++) {
        cdough::Vector<int> v(b_lens[j]);
        for (int k = 0; k < b_lens[j]; k++) v[k] = (int)((k + 2 * j) % 5);
        b_plain.push_back(v);
        B.push_back(engine.secret_share_y(v, 1));
    }
    auto result = levenshtein_distance_batched(A, B, 8);
    auto opened = result.template y2a<EVector<int>>().open();
    for (size_t i = 0; i < a_lens.size(); i++) {
        for (size_t j = 0; j < b_lens.size(); j++) {
            int exp = expected_edit_distance(a_plain[i], a_lens[i], b_plain[j], b_lens[j]);
            assert(opened[i * b_lens.size() + j] == exp);
        }
    }
    single_cout("Distance (Levenshtein batched Viper -> A shares, nA=" +
                std::to_string(a_lens.size()) + " nB=" + std::to_string(b_lens.size()) + ")...OK");
}
#endif  // Yao sharing (2PC / SPDZ2k) only

template <typename T = int, typename Engine = void>
void test_levenshtein_table(Engine& engine, int num_rows, int num_columns) {
    // varied row data: column c, row i has value (i + c) % 4; query[c] = c % 3
    std::vector<cdough::Vector<T>> table_data;
    std::vector<std::string> schema;
    for (int c = 0; c < num_columns; c++) {
        cdough::Vector<T> col(num_rows);
        for (int i = 0; i < num_rows; i++) {
            col[i] = (i + c) % 4;
        }
        table_data.push_back(std::move(col));
        schema.push_back(std::to_string(c));
    }
    auto table = engine.secret_share_table(table_data, schema);

    cdough::Vector<T> query_plain(num_columns);
    for (int c = 0; c < num_columns; c++) {
        query_plain[c] = c % 3;
    }
    auto query = engine.secret_share_a(query_plain, 0);

    // build expected against the same column order to match
    std::vector<int> col_order(num_columns);
    std::iota(col_order.begin(), col_order.end(), 0);
    std::sort(col_order.begin(), col_order.end(),
              [](int a, int b) { return std::to_string(a) < std::to_string(b); });

    cdough::Vector<T> expected(num_rows);
    int n = num_columns;
    for (int i = 0; i < num_rows; i++) {
        std::vector<std::vector<int>> dp(n + 1, std::vector<int>(n + 1));
        for (int j = 0; j <= n; j++) dp[j][0] = j;
        for (int k = 0; k <= n; k++) dp[0][k] = k;
        for (int j = 1; j <= n; j++) {
            for (int k = 1; k <= n; k++) {
                int cost = query_plain[j - 1] != table_data[col_order[k - 1]][i];
                dp[j][k] = std::min({dp[j - 1][k] + 1, dp[j][k - 1] + 1, dp[j - 1][k - 1] + cost});
            }
        }
        expected[i] = static_cast<T>(dp[n][n]);
    }

    auto result = levenshtein_distance(table, query);
    assert(expected.same_as(result.open()));
    single_cout("Distance (Levenshtein table, R=" + std::to_string(num_rows) +
                " C=" + std::to_string(num_columns) +
                " width=" + std::to_string(8 * sizeof(T)) + ")...OK");
}

// Exercise the vector/vector baselines (alg 0 = naive Wagner-Fischer, 1 = baseline Myers).
template <typename Engine>
void test_levenshtein_vector_baseline(Engine& engine, int m, int n, int alg) {
    cdough::Vector<int> x_plain(m), y_plain(n);
    for (int i = 0; i < m; i++) {
        x_plain[i] = i % 3;
    }
    for (int j = 0; j < n; j++) {
        y_plain[j] = j % 5;
    }

    auto x = engine.secret_share_b(x_plain, 0);
    auto y = engine.secret_share_b(y_plain, 0);

    cdough::Vector<int> expected(1);
    expected[0] = expected_edit_distance(x_plain, m, y_plain, n);

    auto result = (alg == 0) ? levenshtein_distance_naive_baseline(x, y)
                             : levenshtein_distance_myers_baseline(x, y);

    assert(expected.same_as(result.open()));
    single_cout("Distance (Levenshtein vector " + std::string(alg == 0 ? "naive" : "Myers") +
                " baseline, m=" + std::to_string(m) + " n=" + std::to_string(n) + ")...OK");
}

// Exercise the table/query baselines (alg 0 = naive Wagner-Fischer, 1 = baseline Myers).
template <typename Engine>
void test_levenshtein_table_baseline(Engine& engine, int num_rows, int num_columns, int alg) {
    std::vector<cdough::Vector<int>> table_data;
    std::vector<std::string> schema;
    for (int c = 0; c < num_columns; c++) {
        cdough::Vector<int> col(num_rows);
        for (int i = 0; i < num_rows; i++) {
            col[i] = (i + c) % 4;
        }
        table_data.push_back(std::move(col));
        schema.push_back(std::to_string(c));
    }
    auto table = engine.secret_share_table(table_data, schema);

    cdough::Vector<int> query_plain(num_columns);
    for (int c = 0; c < num_columns; c++) {
        query_plain[c] = c % 3;
    }
    auto query = engine.secret_share_a(query_plain, 0);

    std::vector<int> col_order(num_columns);
    std::iota(col_order.begin(), col_order.end(), 0);
    std::sort(col_order.begin(), col_order.end(),
              [](int a, int b) { return std::to_string(a) < std::to_string(b); });

    cdough::Vector<int> expected(num_rows);
    int n = num_columns;
    for (int i = 0; i < num_rows; i++) {
        std::vector<std::vector<int>> dp(n + 1, std::vector<int>(n + 1));
        for (int j = 0; j <= n; j++) dp[j][0] = j;
        for (int k = 0; k <= n; k++) dp[0][k] = k;
        for (int j = 1; j <= n; j++) {
            for (int k = 1; k <= n; k++) {
                int cost = query_plain[j - 1] != table_data[col_order[k - 1]][i];
                dp[j][k] = std::min({dp[j - 1][k] + 1, dp[j][k - 1] + 1, dp[j - 1][k - 1] + cost});
            }
        }
        expected[i] = dp[n][n];
    }

    auto result = (alg == 0) ? levenshtein_distance_naive_baseline(table, query)
                             : levenshtein_distance_myers_baseline(table, query);

    assert(expected.same_as(result.open()));
    single_cout("Distance (Levenshtein table " + std::string(alg == 0 ? "naive" : "Myers") +
                " baseline, R=" + std::to_string(num_rows) +
                " C=" + std::to_string(num_columns) + ")...OK");
}

// Heterogeneous record lengths in Medusa-Hydra: rows and query are padded at the
// end with a sentinel to the common width C, and the kernel must return the distance between the
// unpadded strings. Lengths cover empty strings, full-width strings and everything between.
template <typename T = int, typename Engine = void>
void test_levenshtein_table_ragged(Engine& engine, int num_rows, int num_columns, int query_len,
                                   unsigned seed = 1) {
    const T PAD = 0;  // characters are 1..3, so the sentinel never occurs in a real string
    std::vector<std::vector<int>> rows(num_rows);
    unsigned x = seed;
    auto next = [&]() { return x = x * 1103515245u + 12345u, (x >> 16); };
    for (int r = 0; r < num_rows; r++) {
        int len = (r == 0)   ? 0
                  : (r == 1) ? num_columns
                             : static_cast<int>(next() % (num_columns + 1));
        for (int k = 0; k < len; k++) rows[r].push_back(1 + static_cast<int>(next() % 3));
    }
    std::vector<int> q;
    for (int k = 0; k < query_len; k++) q.push_back(1 + static_cast<int>(next() % 3));

    // zero-padded names keep the schema (lexicographic) order equal to the character order
    const int width = std::max(1, (int)std::to_string(num_columns - 1).size());
    std::vector<cdough::Vector<T>> table_data;
    std::vector<std::string> schema;
    for (int c = 0; c < num_columns; c++) {
        cdough::Vector<T> col(num_rows);
        for (int r = 0; r < num_rows; r++) {
            col[r] = c < (int)rows[r].size() ? static_cast<T>(rows[r][c]) : PAD;
        }
        table_data.push_back(std::move(col));
        std::string name = std::to_string(c);
        schema.push_back(std::string(width - name.size(), '0') + name);
    }
    auto table = engine.secret_share_table(table_data, schema);
    cdough::Vector<T> query_plain(num_columns);
    for (int c = 0; c < num_columns; c++) {
        query_plain[c] = c < query_len ? static_cast<T>(q[c]) : PAD;
    }
    auto query = engine.secret_share_a(query_plain, 0);

    auto result = levenshtein_distance(table, query, std::optional<T>(PAD)).open();
    cdough::Vector<int> qv(query_len);
    for (int k = 0; k < query_len; k++) qv[k] = q[k];
    for (int r = 0; r < num_rows; r++) {
        cdough::Vector<int> rv(rows[r].size());
        for (size_t k = 0; k < rows[r].size(); k++) rv[k] = rows[r][k];
        const int exp = expected_edit_distance(rv, (int)rows[r].size(), qv, query_len);
        if (static_cast<int>(result[r]) != exp) {
            single_cout("  row " << r << ": |row|=" << rows[r].size() << " |q|=" << query_len
                                 << " got " << (long long)result[r] << " expected " << exp);
        }
        assert(static_cast<int>(result[r]) == exp);
    }
    single_cout("Distance (Levenshtein table, ragged, R=" + std::to_string(num_rows) +
                " C=" + std::to_string(num_columns) + " |q|=" + std::to_string(query_len) +
                " width=" + std::to_string(8 * sizeof(T)) + ")...OK");
}

// The batched (table vs many queries) packed kernel with heterogeneous lengths.
template <typename Engine>
void test_levenshtein_batched_table_ragged(Engine& engine, int num_rows, int num_columns,
                                           std::vector<int> q_lens, unsigned seed = 1) {
    const int PAD = 0;
    unsigned x = seed;
    auto next = [&]() { return x = x * 1103515245u + 12345u, (x >> 16); };
    std::vector<std::vector<int>> rows(num_rows);
    for (int r = 0; r < num_rows; r++) {
        int len = (r == 0)   ? 0
                  : (r == 1) ? num_columns
                             : static_cast<int>(next() % (num_columns + 1));
        for (int k = 0; k < len; k++) rows[r].push_back(1 + static_cast<int>(next() % 3));
    }
    const int width = std::max(1, (int)std::to_string(num_columns - 1).size());
    std::vector<cdough::Vector<int>> table_data;
    std::vector<std::string> schema;
    for (int c = 0; c < num_columns; c++) {
        cdough::Vector<int> col(num_rows);
        for (int r = 0; r < num_rows; r++) col[r] = c < (int)rows[r].size() ? rows[r][c] : PAD;
        table_data.push_back(std::move(col));
        std::string name = std::to_string(c);
        schema.push_back(std::string(width - name.size(), '0') + name);
    }
    auto table = engine.secret_share_table(table_data, schema);
    std::vector<std::vector<int>> qs;
    std::vector<BSharedVector<int>> queries;
    for (int ql : q_lens) {
        std::vector<int> q;
        cdough::Vector<int> padded(num_columns, PAD);
        for (int k = 0; k < ql; k++) q.push_back(padded[k] = 1 + static_cast<int>(next() % 3));
        qs.push_back(q);
        queries.push_back(engine.secret_share_b(padded, 0));
    }
    auto result = levenshtein_distance_batched(table, queries, std::optional<int>(PAD)).open();
    for (size_t qi = 0; qi < qs.size(); qi++) {
        cdough::Vector<int> qv(qs[qi].size());
        for (size_t k = 0; k < qs[qi].size(); k++) qv[k] = qs[qi][k];
        for (int r = 0; r < num_rows; r++) {
            cdough::Vector<int> rv(rows[r].size());
            for (size_t k = 0; k < rows[r].size(); k++) rv[k] = rows[r][k];
            int exp = expected_edit_distance(rv, (int)rows[r].size(), qv, (int)qs[qi].size());
            if (static_cast<int>(result[qi * num_rows + r]) != exp) {
                single_cout("  q " << qi << " row " << r << ": got "
                                   << (long long)result[qi * num_rows + r] << " expected " << exp);
            }
            assert(static_cast<int>(result[qi * num_rows + r]) == exp);
        }
    }
    single_cout("Distance (Levenshtein batched table, ragged, R=" + std::to_string(num_rows) +
                " C=" + std::to_string(num_columns) + " nQ=" + std::to_string(q_lens.size()) +
                ")...OK");
}

// Ablation: every combination of the kernel switches (ED_O1, ED_O2, ED_O3,
// ED_HYYRO, ED_B2A_BATCH; see include/core/math/distance.h) must still compute the exact edit
// distance, so the ablation measures the cost of each optimization and nothing else. Each mask
// runs Medusa-Hydra (table/query), Medusa-Viper (vector and batched) where Yao exists, and the
// switchable Boolean Myers kernel (bench -A 4) where packed Boolean shares exist.
template <typename Engine>
void test_ablation_masks(Engine& engine) {
    const uint32_t saved = ed_opts();
    const int m = 37, n = 29;
    cdough::Vector<int> x_plain(m), y_plain(n);
    for (int i = 0; i < m; i++) x_plain[i] = (5 * i + 2) % 4;
    for (int j = 0; j < n; j++) y_plain[j] = (3 * j + 1) % 4;
    const int expected = expected_edit_distance(x_plain, m, y_plain, n);
    const int m_short = 30;
    cdough::Vector<int> x_short(m_short);
    for (int i = 0; i < m_short; i++) x_short[i] = x_plain[i];
    const int expected_short = expected_edit_distance(x_short, m_short, y_plain, n);

    // Hydra: a table of shifted windows of x against the query y.
    const int R = 6;
    std::vector<cdough::Vector<int>> table_data;
    std::vector<std::string> schema;
    for (int c = 0; c < n; c++) {
        cdough::Vector<int> col(R);
        for (int r = 0; r < R; r++) col[r] = x_plain[(r + c) % m];
        table_data.push_back(std::move(col));
        schema.push_back(std::to_string(c));
    }
    std::vector<int> col_order(n);
    std::iota(col_order.begin(), col_order.end(), 0);
    std::sort(col_order.begin(), col_order.end(),
              [](int a, int b) { return std::to_string(a) < std::to_string(b); });
    cdough::Vector<int> table_expected(R);
    for (int r = 0; r < R; r++) {
        cdough::Vector<int> row(n);
        for (int k = 0; k < n; k++) row[k] = table_data[col_order[k]][r];
        table_expected[r] = expected_edit_distance(row, n, y_plain, n);
    }

    for (uint32_t mask = 0; mask <= ED_ALL; ++mask) {
        ed_opts() = mask;

        auto table = engine.secret_share_table(table_data, schema);
        auto query = engine.secret_share_a(y_plain, 0);
        auto hydra = levenshtein_distance(table, query);
        assert(table_expected.same_as(hydra.open()));
        // and with heterogeneous lengths (padding trim), which changes the initial state
        test_levenshtein_table_ragged<int>(engine, 9, 13, 7, 3u + mask);

#if defined(MPC_PROTOCOL_BEAVER_TWO) || defined(MPC_PROTOCOL_SPDZ_2K_NPC)
        auto xy = engine.secret_share_y(x_plain, 0);
        auto yy = engine.secret_share_y(y_plain, 1);
        auto viper = levenshtein_distance(xy, yy, 2);
        assert(engine.open(viper)[0] == expected);

        // The batched kernel holds each pattern in one word, so it gets a 30-character prefix.
        std::vector<cdough::yao::YSharedVector<int, Engine>> A, B;
        A.push_back(engine.secret_share_y(x_short, 0));
        A.push_back(engine.secret_share_y(y_plain, 0));
        B.push_back(engine.secret_share_y(y_plain, 1));
        auto batched = engine.open(levenshtein_distance_batched(A, B, 2));
        assert(batched[0] == expected_short && batched[1] == 0);
#endif

#ifndef MPC_PROTOCOL_SPDZ_2K_NPC
        auto xb = engine.secret_share_b(x_plain, 0);
        auto yb = engine.secret_share_b(y_plain, 0);
        auto [score_b, score_a] = levenshtein_distance_myers_opts(xb, yb);
        const int got =
            score_a ? static_cast<int>(score_a->open()[0]) : static_cast<int>(score_b->open()[0]);
        assert(got == expected);
#endif
    }
    ed_opts() = saved;
    single_cout("Distance (ablation: all " + std::to_string(ED_ALL + 1) +
                " switch masks match the plaintext oracle)...OK");
}

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);

#if defined(MPC_PROTOCOL_BEAVER_TWO) || defined(MPC_PROTOCOL_SPDZ_2K_NPC)
    test_levenshtein_vector_yshared(engine, 190, 145, 32, 1);
    test_levenshtein_vector_yshared(engine, 175, 175, 32, 2);
    test_levenshtein_vector_yshared(engine, 145, 190, 32, 4);

    test_levenshtein_vector_yshared(engine, 175, 175, 2, 3);
    test_levenshtein_vector_yshared(engine, 175, 175, 3, 4);
    test_levenshtein_vector_yshared(engine, 145, 190, 4, 2);
    test_levenshtein_vector_yshared(engine, 190, 145, 8, 4);
    test_levenshtein_vector_yshared(engine, 100, 100, 1, 1);

    test_levenshtein_vector_yshared(engine, 16, 16, 32, 1);
    test_levenshtein_vector_yshared(engine, 31, 20, 32, 1);
    test_levenshtein_vector_yshared(engine, 32, 20, 32, 1);
    test_levenshtein_vector_yshared(engine, 33, 20, 32, 1);
    test_levenshtein_vector_yshared(engine, 20, 33, 32, 1);
    test_levenshtein_vector_yshared(engine, 64, 33, 32, 2);
    test_levenshtein_vector_yshared(engine, 65, 40, 32, 1);
#endif  // Yao sharing (2PC / SPDZ2k) only

    test_levenshtein_table(engine, 50, 8);
    test_levenshtein_table(engine, 100, 10);
    test_levenshtein_table(engine, 32, 17);

    test_levenshtein_table<int>(engine, 300, 16);
    test_levenshtein_table<int64_t>(engine, 300, 48);
    test_levenshtein_table<int64_t>(engine, 1000, 48);

    test_levenshtein_table_ragged<int>(engine, 40, 12, 12);
    test_levenshtein_table_ragged<int>(engine, 40, 12, 5);
    test_levenshtein_table_ragged<int>(engine, 40, 12, 0);
    test_levenshtein_table_ragged<int>(engine, 40, 32, 17);
    test_levenshtein_table_ragged<int64_t>(engine, 60, 45, 30);
    test_levenshtein_table_ragged<int64_t>(engine, 60, 64, 64);
    test_levenshtein_batched_table_ragged(engine, 20, 12, {12, 0, 5, 9});
    test_levenshtein_batched_table_ragged(engine, 17, 32, {32, 1, 20}, 9u);

#if defined(MPC_PROTOCOL_BEAVER_TWO) || defined(MPC_PROTOCOL_SPDZ_2K_NPC)
    // batched all-pairs YShared: uniform (padded) and ragged (unpadded) length sets
    test_levenshtein_batched_yshared(engine, {6, 6, 6}, {6, 6}, 8);
    test_levenshtein_batched_yshared(engine, {5, 8, 11}, {7, 4, 9, 6}, 8);
    test_levenshtein_batched_yshared(engine, {16, 1, 20}, {20, 16, 1}, 8);
    test_levenshtein_batched_yshared(engine, {32}, {1, 17, 32}, 8);
    test_levenshtein_batched_yshared(engine, {10, 10}, {10, 10}, 2);

    test_levenshtein_batched_yshared_padded(engine, {3, 7, 12, 1}, {12, 5, 2}, 12);
    test_levenshtein_batched_yshared_padded(engine, {0, 4, 12}, {6, 0, 12}, 12);

    test_levenshtein_viper_to_shares(engine, 40, 33);
    test_levenshtein_viper_to_shares(engine, 70, 64);
    test_levenshtein_batched_viper_to_shares(engine, {5, 8, 11}, {7, 4, 9, 6});
#endif  // Yao sharing (2PC / SPDZ2k) only

    test_ablation_masks(engine);

    return 0;
}
