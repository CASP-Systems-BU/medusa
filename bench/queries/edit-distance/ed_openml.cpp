/**
 * @file ed_openml.cpp
 * @brief Secure nearest-neighbor imputation of a missing categorical field on the OpenML
 *        German Credit (credit-g) dataset.
 *
 * OpenML dataset 31 ("credit-g") is 1,000 loan-applicant records from a German bank, the classic
 * credit-scoring benchmark. Its discriminating attributes are *semantic strings*
 * ("critical/other existing credit", "radio/tv", "female div/dep/mar", "unskilled resident").
 *
 * Security framing. Each record is one person's financial profile (account balances, credit
 * history, employment, housing, what the loan is for). Imputing a withheld attribute of such a
 * record under MPC -- e.g. a second institution helping a bank fill a gap without either side
 * revealing raw applicant data -- is the paper's private-imputation threat model rather than a
 * contrived one.
 *
 * Injected missingness. credit-g has no native "?" values, so (as in the paper's MCAR protocol) a
 * hole is injected: alpha's target field is blanked to null before encoding, imputed from a
 * qualifying neighbor, and the recovered value is checked against the withheld ground truth. By
 * default alpha is the first record that actually has a qualifying donor under the thresholds
 * below, so the demo always produces a non-null imputation.
 *
 * Per-field thresholds. `impute()` takes a radius per attribute, which the paper argues for over a
 * single global k ("attribute-specific calibration"). Each field's default radius is its minimum
 * inter-category edit distance, i.e. tolerate the single closest-category confusion on that field
 * (e.g. checking_status bands, "new car"/"used car"). Exact per-field matching on all thirteen
 * fields at once starves the donor set on this many-attribute dataset; this one-merge radius yields
 * a qualifying donor for ~70% of records.
 *
 * The imputed string is opened on party 0 and checked against the plaintext neighbor set.
 *
 * Args: -M records (default 0 = all 1,000), -F field to impute (index into the field list,
 *       default 0 = purpose), -A alpha record (default -1 = first record with a qualifying donor),
 *       -L per-field char cap (default 32, <= 32 = the share width),
 *       -H uniform edit-distance threshold (default -1 = per-field defaults below),
 *       -P edit-distance primitive: 0 = ask the cost model, 1 = Medusa-Hydra (table/query),
 *          2 = Medusa-Viper (batched Yao). Default 0.
 *       -G garbled-circuit batch (default -threads, i.e. that many flushes), -S GC shards. Both
 *          are read only when the run ends up on Viper.
 *
 * Neither primitive dominates and the crossover moves with the record count, the security model
 * and the link (see core/math/distance_cost.h). `-P 0` asks the compiled cost model, but that only
 * knows the network the runtime was told about via `-l` / `-w`; the sweep in
 * scripts/edit-distance/imputation/run.py knows which link it is on and passes `-P` outright.
 */

// Report the pipeline as its two phases -- "Edit Distance" and "Selection" -- rather than a
// kernel-level breakdown.
#define CDOUGH_PHASE_TIMEPOINTS_ONLY

#include <set>

#include "dataset_utils.h"
#include "levenshtein_bench.h"
#include "core/operators/imputation.h"
#include "cdough.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::operators;
using namespace cdough::ed;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

struct OpenMLField {
    std::string name;
    int threshold;  // per-attribute edit-distance radius; unused for the imputed field
};

// Index 0 is imputed by default; the rest are comparison fields. Only the semantic (string-valued)
// columns are listed -- duration, credit_amount, age etc. are numeric and carry no edit-distance
// structure. Each radius is the field's minimum inter-category edit distance (see header comment).
static const std::vector<OpenMLField> kFields = {
    {"purpose", 3},              // imputed by default: 10 categories (radio/tv, new car, ...)
    {"checking_status", 4},      {"credit_history", 8},      {"savings_status", 3},
    {"employment", 2},           {"personal_status", 5},     {"other_parties", 8},
    {"property_magnitude", 10},  {"other_payment_plans", 3}, {"housing", 3},
    {"job", 11},                 {"own_telephone", 4},       {"foreign_worker", 3},
};

// Trim surrounding whitespace, then a single layer of single quotes: credit-g wraps multi-word
// categorical values like 'critical/other existing credit' in single quotes (read_delimited's
// unquote only strips double quotes).
static std::string clean_field(std::string s) {
    size_t a = s.find_first_not_of(" \t");
    size_t b = s.find_last_not_of(" \t");
    if (a == std::string::npos) return "";
    s = s.substr(a, b - a + 1);
    if (s.size() >= 2 && s.front() == '\'' && s.back() == '\'') {
        s = s.substr(1, s.size() - 2);
    }
    return s;
}

// Plaintext Levenshtein over the encoded (fixed-length) character vectors.
static int lev(const cdough::Vector<int>& x, const cdough::Vector<int>& y) {
    int m = x.size(), n = y.size();
    std::vector<int> prev(m + 1), cur(m + 1);
    for (int k = 0; k <= m; k++) prev[k] = k;
    for (int j = 1; j <= n; j++) {
        cur[0] = j;
        for (int k = 1; k <= m; k++)
            cur[k] = std::min({prev[k] + 1, cur[k - 1] + 1, prev[k - 1] + (y[j - 1] != x[k - 1])});
        std::swap(prev, cur);
    }
    return prev[m];
}

static bool present(const cdough::Vector<int>& s) {
    for (size_t i = 0; i < s.size(); i++)
        if (s[i] != 0) return true;
    return false;
}

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);

    auto requested = engine.getArg<int>("row-size", "M", 0);  // 0 => all records
    auto impute_field = engine.getArg<int>("field", "F", 0);
    auto alpha_arg = engine.getArg<int>("alpha", "A", -1);  // -1 => first record with a donor
    auto L = engine.getArg<int>("field-len", "L", 32);  // <= 64; longest credit-g value is 30 chars
    auto threshold_arg = engine.getArg<int>("threshold", "H", -1);  // -1 => per-field defaults
    // 0 = cost model, 1 = Medusa-Hydra (table/query), 2 = Medusa-Viper (batched Yao).
    auto primitive = engine.getArg<int>("primitive", "P", 0);
    auto gc_batch = engine.getArg<int>("gc-batch", "G", -engine.get_num_threads());
    auto gc_shards = engine.getArg<int>("gc-shards", "S", engine.get_num_threads());

    // The Myers pattern is one L-character word inside a single element, so the element
    // width is the ceiling on -L. L defaults to 32 (the longest credit-g value is 30
    // characters), which int32_t holds exactly, and a narrower element carries
    // proportionally fewer garbled wires under Viper.
    using T = int32_t;
    const int num_fields = static_cast<int>(kFields.size());
    // encode_string_fixed stores toupper() of an unsigned char, so a character is eight bits and
    // Viper's per-character equality needs to AND-reduce no more than that. Hydra ignores it.
    constexpr size_t CHAR_BITS = 8;

    // The Myers kernel packs one bit per character position into a share, and the zero-padded
    // column names below assume two digits are enough to keep them in position order.
    if (L < 1 || L > (int)(8 * sizeof(T))) {
        throw std::runtime_error("L=" + std::to_string(L) + " must be in [1, " +
                                 std::to_string(8 * sizeof(T)) + "]");
    }
    if (primitive < 0 || primitive > 2) {
        throw std::runtime_error("P=" + std::to_string(primitive) +
                                 " must be 0 (cost model), 1 (Hydra) or 2 (Viper)");
    }
    if (impute_field < 0 || impute_field >= num_fields) {
        throw std::runtime_error("F=" + std::to_string(impute_field) + " must be in [0, " +
                                 std::to_string(num_fields - 1) + "]");
    }

    // A uniform -H overrides the calibrated radii; otherwise each attribute keeps its own.
    std::vector<int> thresholds(num_fields);
    for (int f = 0; f < num_fields; f++) {
        thresholds[f] = (threshold_arg >= 0) ? threshold_arg : kFields[f].threshold;
    }

    EDDatasetConfig config{
        .name = "openml-credit-g",
        .data_dir = "../bench/queries/edit-distance/data/openml",
        .ready_file = "credit-g.csv",
        .is_private = false,
        .source_hint = "",
        // OpenML dataset 31 (file id 31), served as ARFF by the v1 API; it is converted to CSV
        // with a header row, which is what read_delimited expects. (The get_csv endpoint the
        // original runs used has been retired.)
        .items = {{"https://api.openml.org/data/v1/download/31", "credit-g.csv", Unpack::Arff}},
    };
    ensure_ed_dataset(config, engine);

    // Party 0 reads + encodes records; everyone agrees on the record count and alpha up front.
    int num_rows = requested;
    int alpha = alpha_arg;
    std::vector<std::vector<cdough::Vector<int>>> rec;  // rec[r][f], party 0 only
    cdough::Vector<int> ground_truth(L, 0);             // alpha's withheld target value, party 0 only
    if (engine.getPartyID() == 0) {
        auto table = read_delimited(config.data_dir / config.ready_file, ',');
        if (table.size() <= 1) throw std::runtime_error("credit-g table is empty");
        std::vector<std::string> header;
        for (auto& h : table.front()) header.push_back(clean_field(h));
        std::vector<size_t> idx;
        for (const auto& f : kFields) idx.push_back(column_index(header, f.name));

        int available = static_cast<int>(table.size()) - 1;
        num_rows = (requested <= 0) ? available : std::min(requested, available);

        rec.reserve(num_rows);
        for (int r = 0; r < num_rows; r++) {
            std::vector<cdough::Vector<int>> row;
            row.reserve(num_fields);
            for (int f = 0; f < num_fields; f++) {
                std::string v = clean_field(table[r + 1][idx[f]]);
                row.push_back(encode_string_fixed(is_missing_field(v) ? "" : v, L));
            }
            rec.push_back(std::move(row));
        }

        // Does record `a`'s target have a qualifying donor if its target were withheld? A donor is a
        // different record with a non-null target that is within threshold on every compared field.
        auto has_donor = [&](int a) {
            for (int j = 0; j < num_rows; j++) {
                if (j == a || !present(rec[j][impute_field])) continue;
                bool within = true;
                for (int f = 0; f < num_fields; f++) {
                    if (f != impute_field && present(rec[a][f]) &&
                        lev(rec[a][f], rec[j][f]) > thresholds[f]) {
                        within = false;
                        break;
                    }
                }
                if (within) return true;
            }
            return false;
        };

        if (alpha < 0) {  // first record that has a qualifying donor
            alpha = 0;
            for (int r = 0; r < num_rows; r++) {
                if (has_donor(r)) {
                    alpha = r;
                    break;
                }
            }
        }

        // Inject the hole: remember alpha's true target, then blank it so the operator imputes it
        // (credit-g has no native missing values, so missingness is introduced as in the paper).
        ground_truth = rec[alpha][impute_field];
        rec[alpha][impute_field] = cdough::Vector<int>(L, 0);
    }
    // Both are derived from the dataset, which only party 0 holds, so these must be
    // authenticated inputs from party 0 (the thresholds above are public parameters)
    num_rows = engine.secret_share_a(cdough::Vector<int>(1, num_rows), 0).open()[0];
    alpha = engine.secret_share_a(cdough::Vector<int>(1, alpha), 0).open()[0];

    single_cout("# Imputation (OpenML 31 credit-g): records="
                << num_rows << ", fields=" << num_fields
                << ", impute=" << kFields[impute_field].name << ", alpha=" << alpha
                << ", threshold="
                << (threshold_arg >= 0 ? std::to_string(threshold_arg) : "per-field"));

    // One EncodedTable per field (columns = character positions); only party 0 fills the chars.
    std::vector<EncodedTable<T>> fields;
    for (int f = 0; f < num_fields; f++) {
        std::vector<cdough::Vector<T>> cols;
        std::vector<std::string> schema;
        for (int p = 0; p < L; p++) {
            cdough::Vector<T> col(num_rows, 0);
            if (engine.getPartyID() == 0)
                for (int r = 0; r < num_rows; r++) col[r] = static_cast<T>(rec[r][f][p]);
            cols.push_back(std::move(col));
            // Zero-padded so the table's lexicographic schema order matches character-position
            // order ("00" < "01" < ... < "31"). L <= 64, so two digits always suffice.
            std::string name = std::to_string(p);
            if (name.size() < 2) {
                name.insert(name.begin(), '0');
            }
            schema.push_back(std::move(name));
        }
        fields.push_back(engine.secret_share_table(cols, schema, 0));
    }

    // Resolve the primitive before the clock starts, so the choice is reported with the run it
    // describes. -P 0 asks the compiled cost model, which reads the link off the communicator.
    namespace md = cdough::math::distance;
    const md::EditDistanceWorkload workload{static_cast<size_t>(num_rows), static_cast<size_t>(L),
                                            8 * sizeof(T)};
    md::EditDistanceImpl impl =
        (primitive == 1)   ? md::EditDistanceImpl::Hydra
        : (primitive == 2) ? md::EditDistanceImpl::Viper
                           : md::select_edit_distance_impl(workload,
                                                           md::NetworkProfile::from(engine));
    single_cout("# Edit distance primitive: " << md::to_string(impl)
                                              << (primitive == 0 ? " (cost model)" : " (-P)"));

    if (impl == md::EditDistanceImpl::Viper) {
        // One Myers pass per compared field, num_rows lanes wide and L x L gates deep. A negative
        // -G asks for that many flushes rather than a fixed batch, as in the other Yao runs.
        const size_t work = static_cast<size_t>(num_fields - 1) * static_cast<size_t>(num_rows) *
                            static_cast<size_t>(L) * static_cast<size_t>(L);
        engine.setGCBatchSize(cdough::ed::gc_batch_size(work, gc_batch));
        engine.setGCShards(static_cast<size_t>(gc_shards));
    }

    stopwatch::timepoint("Start");
    cdough::Vector<T> threshold_plain(num_fields);
    for (int f = 0; f < num_fields; f++) threshold_plain[f] = static_cast<T>(thresholds[f]);
    auto threshold_vec = engine.public_share_a(threshold_plain);
    auto result = impute(fields, static_cast<size_t>(alpha), static_cast<size_t>(impute_field),
                         threshold_vec, {}, impl, CHAR_BITS);
    stopwatch::done();

    auto imputed = result.open();
    if (engine.getPartyID() == 0) {
        // Allowed set: every qualifying neighbor's value (alpha's own target was withheld above).
        std::set<std::vector<int>> allowed;
        for (int j = 0; j < num_rows; j++) {
            if (j == alpha || !present(rec[j][impute_field])) continue;
            bool within = true;
            for (int f = 0; f < num_fields; f++) {
                if (f != impute_field && present(rec[alpha][f]) &&
                    lev(rec[alpha][f], rec[j][f]) > thresholds[f]) {
                    within = false;
                }
            }
            if (within) {
                allowed.insert({rec[j][impute_field].begin(), rec[j][impute_field].end()});
            }
        }
        if (allowed.empty()) allowed.insert(std::vector<int>(L, 0));

        std::vector<int> got(imputed.begin(), imputed.end());
        if (allowed.count(got) != 1) {
            throw std::runtime_error("Imputed value is not a qualifying neighbor value");
        }
        auto to_text = [](const std::vector<int>& v) {
            std::string t;
            for (int c : v)
                if (c) t += static_cast<char>(c);
            return t;
        };
        std::vector<int> truth(ground_truth.begin(), ground_truth.end());
        bool exact = (got == truth);
        single_cout("Imputed " << kFields[impute_field].name << " = \"" << to_text(got)
                               << "\" (withheld truth = \"" << to_text(truth) << "\", "
                               << (exact ? "exact match" : "within neighbor set") << ", "
                               << allowed.size() << " qualifying value(s)).");
    }

    engine.print_statistics();
    engine.print_communicator_statistics();
    single_cout("Imputation (OpenML credit-g)...OK");
    return 0;
}
