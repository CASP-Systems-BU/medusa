/**
 * @file ed_idash.cpp
 * @brief Secure Levenshtein edit distance on the iDASH 2016 genomic dataset.
 *
 * The iDASH 2016 data is genomic sequence data extracted from the high-divergence region of
 * gene ZNF717 (chromosome 3). The FASTA file is part of the repository, at
 * bench/queries/edit-distance/data/idash/idash.txt (the copy SecurED's experiments use).
 *
 * Two sequences compared in full is the default. The benchmark shapes the edit-distance sweeps
 * measure -- a table/query scan, a batched vector/vector comparison, and the DP and Myers
 * baselines -- are also available here (see levenshtein_bench.h), so those sweeps can run on real
 * genomic data at exactly the sizes they configure rather than on generated strings. Records
 * shorter than a requested length continue into the following ones, so any size is available.
 *
 * Args: -L length (default 3444, the full sequence), -M/-N per-string lengths (default L),
 *       -X first sequence index, -Y second sequence index, -B mode (0 = vector/vector,
 *       1 = table/query, 2 = batched), -R rows, -C columns, -A algorithm (0 = naive DP,
 *       1 = Myers baseline, 2 = ours), -E char-bits (default 2), -W element bits
 *       (default 16: the full 3,444-base sequence is the longest distance this can
 *       produce, and the element width is the wire count per element, so narrower is
 *       cheaper).
 */

#include "cdough.h"
#include "dataset_utils.h"
#include "levenshtein_bench.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::ed;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);

    auto L = engine.getArg<int>("string-length", "L", 3444);
    auto char_bits = engine.getArg<int>("char-bits", "E", 2);
    auto elt_bits = engine.getArg<int>("elt-bits", "W", 16);

    LevenshteinBench bench;
    bench.m = engine.getArg<int>("x-size", "M", L);
    bench.n = engine.getArg<int>("y-size", "N", L);
    bench.mode = engine.getArg<int>("table", "B", 0);
    bench.num_rows = engine.getArg<int>("num-rows", "R", bench.m);
    bench.num_cols = engine.getArg<int>("num-cols", "C", bench.n);
    bench.char_bits = char_bits;
    bench.gc_batch = engine.getArg<int>("gc-batch", "G", -engine.get_num_threads());
    bench.gc_shards = engine.getArg<int>("gc-shards", "S", engine.get_num_threads());
    bench.alg = engine.getArg<int>("algorithm", "A", 2);
    bench.ed_opts = static_cast<uint32_t>(
        engine.getArg<int>("ed-opts", "Q", static_cast<int>(cdough::math::distance::ED_ALL)));
    bench.xi = engine.getArg<int>("x-index", "X", 0);
    bench.yi = engine.getArg<int>("y-index", "Y", 1);
    // The single-pair comparison has a cheap plaintext oracle; the other shapes do not.
    bench.verify = (bench.mode == 0 && (bench.alg == 2 || bench.alg == 3 || bench.alg == 4));

    EDDatasetConfig config{
        .name = "idash",
        .data_dir = "../bench/queries/edit-distance/data/idash",
        .ready_file = "idash.txt",
        .is_private = true,
        .source_hint =
            "idash.txt is part of the repository; restore it with\n"
            "  git checkout -- bench/queries/edit-distance/data/idash/idash.txt",
    };
    ensure_ed_dataset(config, engine);

    single_cout("# Edit distance (iDASH 2016)");

    // Only party 0 holds the genomes; the others run on an empty pool and size their placeholders
    // from the arguments, which are public.
    SequencePool pool;
    if (engine.getPartyID() == 0) {
        pool = load_sequence_pool(config.data_dir / config.ready_file);
    }

    run_levenshtein_bench_sized(engine, pool, bench, elt_bits);

    engine.print_statistics();
    engine.print_communicator_statistics();
    single_cout("Edit distance (iDASH)...OK");
    return 0;
}
