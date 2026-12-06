#include <set>

#include "cdough.h"
#include "core/operators/imputation.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::operators;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

// Records come in near-duplicate clusters (2c, 2c+1): the same cluster strings, except 2c+1 carries
// a one-character typo in a compare field, and the impute field is null in 2c, present in 2c+1.
// So within a cluster every field's edit distance is at most 1 while across clusters it is large.
template <typename T = int>
static std::vector<std::vector<cdough::Vector<T>>> plaintext_records(int n, int num_fields,
                                                                 int field_len, int impute_field) {
    std::vector<std::vector<cdough::Vector<T>>> rec;
    rec.reserve(n);
    for (int r = 0; r < n; r++) {
        int cluster = r / 2, member = r % 2;
        std::vector<cdough::Vector<T>> row;
        row.reserve(num_fields);
        for (int f = 0; f < num_fields; f++) {
            cdough::Vector<T> s(field_len, 0);
            if (f == impute_field) {
                if (member == 1) {
                    for (int p = 0; p < field_len; p++) s[p] = (p == 0) ? 9 : cluster + 1;
                }  // member 0 stays null (all zero)
            } else {
                for (int p = 0; p < field_len; p++) s[p] = cluster + 1;
                if (member == 1 && f == 0) s[0] = cluster + 11;  // one-character typo
            }
            row.push_back(std::move(s));
        }
        rec.push_back(std::move(row));
    }
    return rec;
}

template <typename T = int>
static int lev(const cdough::Vector<T>& x, const cdough::Vector<T>& y) {
    int m = x.size(), n = y.size();
    std::vector<int> prev(m + 1), cur(m + 1);
    for (int k = 0; k <= m; k++) prev[k] = k;
    for (int j = 1; j <= n; j++) {
        cur[0] = j;
        for (int k = 1; k <= m; k++) {
            int cost = (y[j - 1] != x[k - 1]);
            cur[k] = std::min({prev[k] + 1, cur[k - 1] + 1, prev[k - 1] + cost});
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

template <typename T = int>
static bool present(const cdough::Vector<T>& s) {
    for (size_t i = 0; i < s.size(); i++)
        if (s[i] != IMPUTE_NULL) return true;
    return false;
}

// Allowed imputations for alpha's impute_field: own value if present, else every qualifying
// neighbor's value (or the null string when none qualifies).
template <typename T = int>
static std::set<std::vector<T>> allowed(const std::vector<std::vector<cdough::Vector<T>>>& rec,
                                        int alpha, int impute_field,
                                        const std::vector<size_t>& compare, int threshold) {
    int n = rec.size(), field_len = rec[0][impute_field].size();
    auto to_vec = [](const cdough::Vector<T>& v) {
        return std::vector<T>(v.begin(), v.end());
    };
    if (present(rec[alpha][impute_field])) { 
        return {to_vec(rec[alpha][impute_field])};
    }

    std::set<std::vector<T>> out;
    for (int j = 0; j < n; j++) {
        if (j == alpha || !present(rec[j][impute_field])) continue;
        bool within = true;
        for (size_t f : compare) {
            if (present(rec[alpha][f]) && lev(rec[alpha][f], rec[j][f]) > threshold) {
                within = false;
            }
        }
        if (within) {
            out.insert(to_vec(rec[j][impute_field]));
        }
    }
    if (out.empty()) out.insert(std::vector<T>(field_len, IMPUTE_NULL));
    return out;
}

// Records for the multi-donor cases. Record 0 is alpha: its impute field is null and its compare
// fields are the shared "near" value. Records 1..donors match alpha exactly on every compare field
// and each carries a *distinct* non-null impute value, so several neighbors qualify at once and the
// operator has to pick exactly one of them. Every later record differs from alpha in every position
// of every compare field, so it is excluded for any threshold below field_len.
template <typename T = int>
static std::vector<std::vector<cdough::Vector<T>>> multi_donor_records(int n, int num_fields,
                                                                    int field_len, int impute_field,
                                                                    int donors) {
    std::vector<std::vector<cdough::Vector<T>>> rec;
    rec.reserve(n);
    for (int r = 0; r < n; r++) {
        const bool near = (r <= donors);
        std::vector<cdough::Vector<T>> row;
        row.reserve(num_fields);
        for (int f = 0; f < num_fields; f++) {
            cdough::Vector<T> s(field_len, 0);
            if (f == impute_field) {
                // alpha's impute field is the only null one; the rest are pairwise distinct, so a
                // result that blends several donors cannot coincide with any single donor's value
                if (r != 0) {
                    for (int p = 0; p < field_len; p++) s[p] = (p == 0) ? 9 : r + 1;
                }
            } else {
                for (int p = 0; p < field_len; p++) s[p] = near ? 5 : 200 + r;
            }
            row.push_back(std::move(s));
        }
        rec.push_back(std::move(row));
    }
    return rec;
}

// Share `rec` as one EncodedTable per field (columns = character positions) and check impute()
// against the plaintext allowed set for each requested alpha.
template <typename T, typename Engine>
static void run_imputation_case(Engine& engine,
                                const std::vector<std::vector<cdough::Vector<T>>>& rec,
                                int impute_field, int threshold,
                                const std::vector<size_t>& compare, const std::vector<int>& alphas,
                                const std::string& label) {
    const int n = static_cast<int>(rec.size());
    const int num_fields = static_cast<int>(rec[0].size());
    const int field_len = static_cast<int>(rec[0][0].size());

    std::vector<size_t> cmp = compare;
    if (cmp.empty()) {
        for (int f = 0; f < num_fields; f++) {
            if (f != impute_field) cmp.push_back(f);
        }
    }

    for (int alpha : alphas) {
        // impute() shuffles the tables it is handed, so re-share per alpha rather than reusing a
        // permuted copy. This is also what ed_febrl does: it shares once and imputes once.
        std::vector<EncodedTable<T>> fields;
        for (int f = 0; f < num_fields; f++) {
            std::vector<cdough::Vector<T>> cols;
            std::vector<std::string> schema;
            for (int p = 0; p < field_len; p++) {
                cdough::Vector<T> col(n);
                for (int r = 0; r < n; r++) col[r] = rec[r][f][p];
                cols.push_back(std::move(col));
                // Zero-padded so lexicographic schema order matches character-position order.
                std::string name = std::to_string(p);
                if (name.size() < 2) name.insert(name.begin(), '0');
                schema.push_back(std::move(name));
            }
            fields.push_back(engine.secret_share_table(cols, schema));
        }

        auto exp = allowed<T>(rec, alpha, impute_field, cmp, threshold);
        auto threshold_vec =
            engine.public_share_a(cdough::Vector<T>(num_fields, static_cast<T>(threshold)));
        // Template arguments are deduced: the share container type is protocol-dependent
        // (SPDZ2k widens it for the MAC), so naming EVector<T> explicitly would not match.
        auto result = impute(fields, alpha, impute_field, threshold_vec, compare).open();
        std::vector<T> got(result.begin(), result.end());
        if (exp.count(got) != 1) {
            // Report which case and which value before aborting: with several cases sharing one
            // label shape, a bare assert does not say which alpha or which candidate set failed.
            auto show = [](const std::vector<T>& v) {
                std::string s = "[";
                for (size_t i = 0; i < v.size(); i++) {
                    s += (i ? " " : "") + std::to_string((long long)v[i]);
                }
                return s + "]";
            };
            single_cout(label << " FAILED at alpha=" << alpha << "\n  got      " << show(got)
                              << "\n  allowed (" << exp.size() << "):");
            for (const auto& e : exp) {
                single_cout("    " << show(e));
            }
            assert(false && "imputed value is not in the allowed set");
        }
    }
    single_cout(label + "...OK");
}

template <typename Engine>
void test_imputation(Engine& engine, int n, int num_fields, int field_len, int impute_field,
                     int threshold, std::vector<size_t> compare = {}) {
    auto rec = plaintext_records<int>(n, num_fields, field_len, impute_field);
    std::vector<int> alphas;
    for (int alpha = 0; alpha < n; alpha++) alphas.push_back(alpha);

    run_imputation_case<int>(
        engine, rec, impute_field, threshold, compare, alphas,
        "Imputation (n=" + std::to_string(n) + " fields=" + std::to_string(num_fields) +
            " L=" + std::to_string(field_len) + " H=" + std::to_string(threshold) + ")");
}

// The cluster layout above always leaves alpha with at most one qualifying neighbor, which never
// exercises the shuffle -> prefix-product -> one-hot selection with several simultaneous
// candidates. `donors` of them qualify here; only one may be selected.
template <typename T, typename Engine>
void test_imputation_multi_donor(Engine& engine, int n, int num_fields, int field_len,
                                 int impute_field, int threshold, int donors) {
    auto rec = multi_donor_records<T>(n, num_fields, field_len, impute_field, donors);

    run_imputation_case<T, Engine>(
        engine, rec, impute_field, threshold, {}, {0},
        "Imputation multi-donor (n=" + std::to_string(n) +
            " fields=" + std::to_string(num_fields) + " L=" + std::to_string(field_len) +
            " H=" + std::to_string(threshold) + " donors=" + std::to_string(donors) +
            " width=" + std::to_string(8 * sizeof(T)) + ")");
}

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);
    test_imputation(engine, 8, 4, 5, 3, 3);                  // single qualifier per alpha
    test_imputation(engine, 8, 4, 5, 3, 0);                  // threshold 0 => no qualifier
    test_imputation(engine, 10, 5, 6, 4, 3, {0, 1});         // explicit compare fields
    test_imputation(engine, 6, 3, 4, 0, 3);                  // impute field 0

    // Cases below build up to the ed_febrl shape (n=1000, 10 fields, L=48, int64_t, H=8, several
    // qualifying neighbors), one dimension at a time, so a failure localizes the cause.
    test_imputation_multi_donor<int>(engine, 16, 4, 5, 3, 2, 5);       // many candidates
    test_imputation_multi_donor<int64_t>(engine, 16, 4, 5, 3, 2, 5);   // 64-bit shares
    test_imputation_multi_donor<int64_t>(engine, 16, 4, 48, 3, 2, 5);  // L > 32 bits
    test_imputation_multi_donor<int64_t>(engine, 1000, 4, 48, 3, 2, 9);   // n = 1000
    test_imputation_multi_donor<int64_t>(engine, 1000, 10, 48, 0, 8, 9);  // full ed_febrl shape
    return 0;
}
