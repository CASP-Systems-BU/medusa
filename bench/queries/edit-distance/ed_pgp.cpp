/**
 * @file ed_pgp.cpp
 * @brief Secure Levenshtein edit distance on public human mtDNA genomes.
 *
 * PGP whole genomes are large and credentialed, so this
 * script uses a public, equivalent stand-in. These are real per-individual human sequences in the same
 * low-variance edit-distance regime, fetched on demand from NCBI.
 *
 * To use actual PGP sections instead, drop a FASTA file at data/pgp/pgp.fasta before running.
 *
 * By default two whole genomes are selected by sequence index (0 = first record, 1 = second, ...),
 * encoded over the 2-bit {A,C,G,T} alphabet, secret-shared, and run through the optimized
 * vector/vector edit-distance protocol; their lengths need not match. The result is opened on
 * party 0 and checked against a plaintext oracle.
 *
 * Giving explicit sizes instead runs the benchmark shapes in levenshtein_bench.h over slices of
 * these genomes, so the edit-distance sweeps can use real sequence data at exactly the sizes they
 * configure. The mtDNA records are ~16.5k bases each, which is what makes this the dataset to use
 * for slices longer than the iDASH region.
 *
 * Args: -L per-sequence length cap (default 0 = whole sequence, no cap), -M/-N explicit per-string
 *       lengths (default 0 = whole sequence), -X first sequence index, -Y second sequence index,
 *       -B mode (0 = vector/vector, 1 = table/query, 2 = batched), -R rows, -C columns,
 *       -A algorithm (0 = naive DP, 1 = Myers baseline, 2 = ours), -E char-bits (default 2),
 *       -W element bits (default 16, which covers the ~16.5k-base mtDNA records; the
 *       element width is the wire count per element, so narrower is cheaper).
 */

#include "dataset_utils.h"
#include "levenshtein_bench.h"
#include "cdough.h"

using namespace cdough::debug;
using namespace cdough::service;
using namespace cdough::ed;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

// One NCBI efetch call returns all 53 Ingman 2000 human mtDNA genomes as a single FASTA.
static std::string ingman_efetch_url() {
    std::string ids;
    for (int acc = 346963; acc <= 347015; ++acc) {
        if (!ids.empty()) ids += ",";
        ids += "AF" + std::to_string(acc);
    }
    return "https://eutils.ncbi.nlm.nih.gov/entrez/eutils/efetch.fcgi?db=nuccore&id=" + ids +
           "&rettype=fasta&retmode=text";
}

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);

    auto L = engine.getArg<int>("string-length", "L", 0);
    auto m_arg = engine.getArg<int>("x-size", "M", 0);
    auto n_arg = engine.getArg<int>("y-size", "N", 0);
    auto elt_bits = engine.getArg<int>("elt-bits", "W", 16);

    LevenshteinBench bench;
    bench.mode = engine.getArg<int>("table", "B", 0);
    bench.char_bits = engine.getArg<int>("char-bits", "E", 2);
    bench.gc_batch = engine.getArg<int>("gc-batch", "G", -engine.get_num_threads());
    bench.gc_shards = engine.getArg<int>("gc-shards", "S", engine.get_num_threads());
    bench.alg = engine.getArg<int>("algorithm", "A", 2);
    bench.xi = engine.getArg<int>("x-index", "X", 0);
    bench.yi = engine.getArg<int>("y-index", "Y", 1);

    EDDatasetConfig config{
        .name = "pgp",
        .data_dir = "../bench/queries/edit-distance/data/pgp",
        .ready_file = "pgp.fasta",
        .is_private = false,
        .source_hint = "",
        .items = {{ingman_efetch_url(), "pgp.fasta", Unpack::Raw}},
    };
    ensure_ed_dataset(config, engine);

    // Only party 0 holds the genomes, so only it knows the two sequence lengths. Explicit sizes
    // are public, but the records differ in length, so the default path still has to agree.
    SequencePool pool;
    cdough::Vector<int> len_vec(2, 0);
    if (engine.getPartyID() == 0) {
        pool = load_sequence_pool(config.data_dir / config.ready_file);
        const auto& records = pool.records;
        if (bench.xi >= (int)records.size() || bench.yi >= (int)records.size()) {
            throw std::runtime_error("Sequence index out of range (have " +
                                     std::to_string(records.size()) + " sequences)");
        }
        size_t mlen = records[bench.xi].seq.size();
        size_t nlen = records[bench.yi].seq.size();
        if (L > 0) {
            mlen = std::min(mlen, static_cast<size_t>(L));
            nlen = std::min(nlen, static_cast<size_t>(L));
        }
        len_vec[0] = static_cast<int>(mlen);
        len_vec[1] = static_cast<int>(nlen);
    }
    // Only party 0 knows the lengths, so this must be an authenticated input from party 0
    auto lens = engine.secret_share_a(len_vec, 0).open();

    bench.m = (m_arg > 0) ? m_arg : lens[0];
    bench.n = (n_arg > 0) ? n_arg : lens[1];
    bench.num_rows = engine.getArg<int>("num-rows", "R", bench.m);
    bench.num_cols = engine.getArg<int>("num-cols", "C", bench.n);
    // The single-pair comparison has a cheap plaintext oracle; the other shapes do not.
    bench.verify = (bench.mode == 0 && bench.alg == 2);

    single_cout("# Edit distance (PGP / human mtDNA)");

    run_levenshtein_bench_sized(engine, pool, bench, elt_bits);

    engine.print_statistics();
    engine.print_communicator_statistics();
    single_cout("Edit distance (PGP)...OK");
    return 0;
}
