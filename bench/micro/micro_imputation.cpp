#include "cdough.h"
#include "core/operators/imputation.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::operators;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

// One EncodedTable per field, each m records x field_len character columns.
template <typename T, typename Engine>
std::vector<EncodedTable<T>> generate_fields(Engine& engine, int m, int num_fields, int field_len) {
    std::vector<EncodedTable<T>> fields;
    fields.reserve(num_fields);
    for (int f = 0; f < num_fields; f++) {
        std::vector<cdough::Vector<T>> cols;
        std::vector<std::string> schema;
        for (int p = 0; p < field_len; p++) {
            cdough::Vector<T> col(m);
            for (int r = 0; r < m; r++) {
                // near-duplicate clusters (2c, 2c+1); impute field null on even rows
                col[r] = (f == num_fields - 1 && r % 2 == 0) ? IMPUTE_NULL : (r / 2 + 1) + (p % 3);
            }
            cols.push_back(std::move(col));
            char name[8];
            snprintf(name, sizeof(name), "%02d", p);
            schema.push_back(name);
        }
        fields.push_back(engine.secret_share_table(cols, schema));
    }
    return fields;
}

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);
    auto m = engine.getArg<int>("row-size", "M", 1000);
    auto num_fields = engine.getArg<int>("field-count", "N", 8);
    auto field_len = engine.getArg<int>("field-len", "L", 16);
    auto h = engine.getArg<int>("threshold", "H", 4);

    using T = int;
    auto fields = generate_fields<T>(engine, m, num_fields, field_len);

    stopwatch::timepoint("Start");

    auto threshold = engine.public_share_a(cdough::Vector<T>(fields.size(), (T)h));
    auto result = impute(fields, 0, num_fields - 1, threshold);

    stopwatch::done();
}
