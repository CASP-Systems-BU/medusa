#pragma once

/**
 * @file dataset_utils.h
 * @brief Loading, encoding, and verification helpers for the edit-distance suite.
 */

#include <algorithm>
#include <cctype>
#include <chrono>
#include <cstdio>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <map>
#include <set>
#include <sstream>
#include <stdexcept>
#include <string>
#include <thread>
#include <vector>

#include "cdough.h"

namespace fs = std::filesystem;
using namespace cdough::service;

namespace cdough::ed {

static constexpr int ED_NULL = 0;

// Arff: the download is a Weka ARFF file, converted to CSV (header row of attribute names, then the
// @data rows verbatim, which keep ARFF's single quotes) under `out_name`.
enum class Unpack { Raw, Gzip, Zip, Arff };

/**
 * @brief Convert an ARFF file to CSV: one header row with the attribute names (unquoted), then
 * every non-empty, non-comment line after @data copied as is. Assumes, as for OpenML's credit-g,
 * that no value contains a comma.
 */
inline void arff_to_csv(const fs::path& src, const fs::path& dst) {
    std::ifstream in(src);
    if (!in) throw std::runtime_error("Cannot open " + src.string());
    std::vector<std::string> names;
    std::vector<std::string> rows;
    bool data = false;
    std::string line;
    auto lower_prefix = [](const std::string& l, const char* p) {
        size_t n = std::strlen(p);
        if (l.size() < n) return false;
        for (size_t i = 0; i < n; ++i) {
            if (std::tolower(static_cast<unsigned char>(l[i])) != p[i]) return false;
        }
        return true;
    };
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') line.pop_back();
        size_t a = line.find_first_not_of(" \t");
        if (a == std::string::npos || line[a] == '%') continue;
        std::string l = line.substr(a);
        if (data) {
            rows.push_back(l);
        } else if (lower_prefix(l, "@attribute")) {
            std::string rest = l.substr(10);
            size_t b = rest.find_first_not_of(" \t");
            if (b == std::string::npos) throw std::runtime_error("Malformed ARFF attribute: " + l);
            rest = rest.substr(b);
            if (rest[0] == '\'' || rest[0] == '"') {
                size_t e = rest.find(rest[0], 1);
                names.push_back(rest.substr(1, e - 1));
            } else {
                names.push_back(rest.substr(0, rest.find_first_of(" \t")));
            }
        } else if (lower_prefix(l, "@data")) {
            data = true;
        }
    }
    if (names.empty() || rows.empty()) {
        throw std::runtime_error("No attributes or data in ARFF file " + src.string());
    }
    std::ofstream out(dst);
    for (size_t i = 0; i < names.size(); ++i) out << (i ? "," : "") << names[i];
    out << "\n";
    for (const auto& r : rows) out << r << "\n";
}

struct DownloadItem {
    std::string url;
    std::string out_name;
    Unpack unpack = Unpack::Raw;
    std::string zip_member;
};

/**
 * @brief Description of a dataset and how to obtain it.
 *
 * If `is_private` is set the data is never downloaded; a missing `ready_file`
 * raises an error pointing the user at `source_hint` instead.
 */
struct EDDatasetConfig {
    std::string name;
    fs::path data_dir;
    std::string ready_file;  // relative to data_dir; presence => dataset is ready
    bool is_private = false;
    std::string source_hint;            // where to obtain a private/unavailable dataset
    std::vector<DownloadItem> items;    // files to download for a public dataset
};

inline bool run_command(const std::string& cmd) {
    FILE* pipe = popen(cmd.c_str(), "r");
    if (!pipe) {
        return false;
    }
    return pclose(pipe) == 0;
}

/**
 * @brief Ensure a dataset is available locally, downloading public ones on demand.
 *
 * Only party 0 reads the data, so only party 0 downloads. Private datasets are
 * never fetched: a missing file throws with a pointer to the official source.
 */
template <typename Engine>
inline void ensure_ed_dataset(const EDDatasetConfig& config, Engine& engine) {
    if (engine.getPartyID() != 0) {
        return;
    }

    fs::path ready = config.data_dir / config.ready_file;
    if (fs::exists(ready)) {
        return;
    }

    if (config.is_private) {
        throw std::runtime_error(
            config.name + " dataset not found at " + ready.string() +
            ".\nThis dataset is private and is not downloaded automatically.\n" + config.source_hint);
    }

    fs::create_directories(config.data_dir);

    // Lock directory so concurrent runs do not download the same files twice.
    fs::path lock = config.data_dir / ("." + config.name + "_download.lock");
    std::error_code ec;
    bool acquired = fs::create_directory(lock, ec);

    if (!acquired) {
        // Another process is downloading; wait for the ready file to appear.
        for (int waited = 0; waited < 1200; ++waited) {
            if (fs::exists(ready)) {
                return;
            }
            std::this_thread::sleep_for(std::chrono::seconds(1));
        }
        throw std::runtime_error("Timeout waiting for " + config.name + " download");
    }

    try {
        std::cout << config.name << " dataset not found. Downloading..." << std::endl;
        for (const auto& item : config.items) {
            fs::path dest = config.data_dir / item.out_name;
            std::cout << "  fetching " << item.out_name << "..." << std::endl;
            std::string cmd = "curl -fSL --retry 3 -o '" + dest.string() + "' '" + item.url + "'";
            if (!run_command(cmd)) {
                throw std::runtime_error("Failed to download " + item.url);
            }

            if (item.unpack == Unpack::Gzip) {
                if (!run_command("gzip -df '" + dest.string() + "'")) {
                    throw std::runtime_error("Failed to gunzip " + dest.string());
                }
            } else if (item.unpack == Unpack::Zip) {
                std::string member = item.zip_member.empty() ? "" : (" '" + item.zip_member + "'");
                if (!run_command("unzip -o -q '" + dest.string() + "'" + member + " -d '" +
                                 config.data_dir.string() + "'")) {
                    throw std::runtime_error("Failed to unzip " + dest.string());
                }
                fs::remove(dest);
            } else if (item.unpack == Unpack::Arff) {
                fs::path arff = dest;
                arff += ".arff";
                fs::rename(dest, arff);
                arff_to_csv(arff, dest);
                fs::remove(arff);
            }
        }
        std::cout << config.name << " dataset ready." << std::endl;
        fs::remove(lock);
    } catch (...) {
        fs::remove(lock);
        throw;
    }
}

struct FastaRecord {
    std::string id;
    std::string seq;
};

inline std::vector<FastaRecord> read_fasta(const fs::path& path) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open FASTA file: " + path.string());
    }
    std::vector<FastaRecord> records;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        if (line.empty()) {
            continue;
        }
        if (line[0] == '>') {
            records.push_back({line.substr(1), ""});
        } else if (!records.empty()) {
            records.back().seq += line;
        }
    }
    return records;
}

/**
 * @brief Encode a DNA string into a length-`len` integer vector over the 2-bit
 *        alphabet {A=0, C=1, G=2, T=3}. Unknown bases (e.g. N) map to A.
 *
 * The sequence is truncated to `len`; sequences shorter than `len` are an error
 * because the non-data parties size their placeholders to exactly `len`.
 */
inline cdough::Vector<int> encode_dna(const std::string& seq, size_t len) {
    if (seq.size() < len) {
        throw std::runtime_error("DNA sequence shorter than requested length (" +
                                 std::to_string(seq.size()) + " < " + std::to_string(len) + ")");
    }
    cdough::Vector<int> v(len);
    for (size_t i = 0; i < len; ++i) {
        switch (std::toupper(static_cast<unsigned char>(seq[i]))) {
            case 'C': v[i] = 1; break;
            case 'G': v[i] = 2; break;
            case 'T': v[i] = 3; break;
            default:  v[i] = 0; break;  // A and any ambiguous base
        }
    }
    return v;
}

/**
 * @brief The sequences of a FASTA file, plus the two ways the benchmarks cut strings out of them.
 *
 * Experiments are sized independently of whatever the file happens to contain -- a sweep may ask
 * for four thousand characters from a three-thousand-character record, or for ten million short
 * rows from a few dozen sequences -- so both accessors wrap around the pool rather than failing.
 * Every character handed out is real sequence data; only the number of times the pool is traversed
 * changes with the requested size.
 */
struct SequencePool {
    std::vector<FastaRecord> records;
    std::string chars;              // every record concatenated, in file order
    std::vector<size_t> offsets;    // where each record starts in `chars`

    size_t size() const { return chars.size(); }

    /**
     * @brief `len` characters starting at the beginning of record `i`.
     *
     * This is the historical "-X / -Y select a sequence" behaviour: for a record at least `len`
     * long it is exactly that record's prefix. Longer requests run on into the following records.
     */
    std::string record_prefix(size_t i, size_t len) const {
        if (records.empty()) {
            throw std::runtime_error("Sequence pool is empty");
        }
        return from_offset(offsets[i % records.size()], len);
    }

    /**
     * @brief The `i`-th consecutive length-`len` window of the pool.
     *
     * Windows tile the concatenated sequence end to end, so consecutive indices give distinct
     * strings until the pool is exhausted and the walk wraps.
     */
    std::string window(size_t i, size_t len) const {
        if (chars.empty()) {
            throw std::runtime_error("Sequence pool is empty");
        }
        return from_offset((i * len) % chars.size(), len);
    }

   private:
    std::string from_offset(size_t start, size_t len) const {
        std::string out;
        out.reserve(len);
        for (size_t k = 0; k < len; ++k) {
            out += chars[(start + k) % chars.size()];
        }
        return out;
    }
};

inline SequencePool load_sequence_pool(const fs::path& path) {
    SequencePool pool;
    pool.records = read_fasta(path);
    for (const auto& r : pool.records) {
        pool.offsets.push_back(pool.chars.size());
        pool.chars += r.seq;
    }
    if (pool.chars.empty()) {
        throw std::runtime_error("No sequence data in " + path.string());
    }
    return pool;
}

inline int plaintext_edit_distance(const cdough::Vector<int>& x, const cdough::Vector<int>& y) {
    const int m = static_cast<int>(x.size());
    const int n = static_cast<int>(y.size());
    std::vector<int> prev(m + 1), cur(m + 1);
    for (int k = 0; k <= m; ++k) {
        prev[k] = k;
    }
    for (int j = 1; j <= n; ++j) {
        cur[0] = j;
        for (int k = 1; k <= m; ++k) {
            int cost = (y[j - 1] != x[k - 1]) ? 1 : 0;
            cur[k] = std::min({prev[k] + 1, cur[k - 1] + 1, prev[k - 1] + cost});
        }
        std::swap(prev, cur);
    }
    return prev[m];
}

inline std::string unquote(std::string s) {
    if (s.size() >= 2 && s.front() == '"' && s.back() == '"') {
        s = s.substr(1, s.size() - 2);
    }
    return s;
}

/**
 * @brief Read a delimited (CSV/TSV) file into rows of string fields.
 *
 * A lightweight parser: it does not handle delimiters embedded inside quoted
 * fields, which is sufficient for the demographic columns we consume here.
 * Row 0 is the header. At most `max_rows` data rows are returned (0 = all).
 */
inline std::vector<std::vector<std::string>> read_delimited(const fs::path& path, char delim,
                                                            size_t max_rows = 0) {
    std::ifstream in(path);
    if (!in.is_open()) {
        throw std::runtime_error("Cannot open file: " + path.string());
    }
    std::vector<std::vector<std::string>> rows;
    std::string line;
    while (std::getline(in, line)) {
        if (!line.empty() && line.back() == '\r') {
            line.pop_back();
        }
        std::vector<std::string> fields;
        std::stringstream ss(line);
        std::string field;
        while (std::getline(ss, field, delim)) {
            fields.push_back(unquote(field));
        }
        rows.push_back(std::move(fields));
        if (max_rows && rows.size() > max_rows) {  // +1 for the header row
            break;
        }
    }
    return rows;
}

inline size_t column_index(const std::vector<std::string>& header, const std::string& name) {
    auto it = std::find(header.begin(), header.end(), name);
    if (it == header.end()) {
        throw std::runtime_error("Column not found: " + name);
    }
    return static_cast<size_t>(std::distance(header.begin(), it));
}

inline bool is_missing_field(const std::string& s) {
    std::string u = s;
    std::transform(u.begin(), u.end(), u.begin(),
                   [](unsigned char c) { return std::toupper(c); });
    return u.empty() || u == "?" || u == "NA" || u == "NULL" || u == "UNKNOWN";
}

/**
 * @brief Encode a categorical column into integer codes (1..k), with missing
 *        values mapped to ED_NULL so the imputation operator treats them as holes.
 */
inline cdough::Vector<int> encode_categorical(const std::vector<std::string>& values) {
    std::map<std::string, int> codes;
    cdough::Vector<int> out(values.size());
    for (size_t i = 0; i < values.size(); ++i) {
        if (is_missing_field(values[i])) {
            out[i] = ED_NULL;
            continue;
        }
        auto [it, inserted] = codes.try_emplace(values[i], static_cast<int>(codes.size()) + 1);
        out[i] = it->second;
    }
    return out;
}

/**
 * @brief Encode a string into a fixed-length integer vector of upper-cased ASCII
 *        codes, padded with 0 and truncated to `len`. Used as a "schema column".
 */
inline cdough::Vector<int> encode_string_fixed(const std::string& s, size_t len) {
    cdough::Vector<int> v(len, 0);
    for (size_t i = 0; i < len && i < s.size(); ++i) {
        v[i] = std::toupper(static_cast<unsigned char>(s[i]));
    }
    return v;
}

}  // namespace cdough::ed
