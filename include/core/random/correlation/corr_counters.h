#pragma once

/**
 * @file corr_counters.h
 * @brief Opt-in accounting of the correlated randomness a run consumes.
 *
 * Compiled in only with -DCOUNT_CORRELATIONS; otherwise CDOUGH_CORR_ADD is a no-op, so
 * timing builds are untouched. Counts are process-wide (atomic, summed over threads) and are
 * written once at exit, as one JSON line, appended to $CDOUGH_CORR_OUT or else to
 * ./corr-counts.jsonl.
 *
 * Units:
 *   bool_triple_bits   single-bit Beaver AND triples (word triples x word width)
 *   arith_triples      arithmetic Beaver triples (arith_triple_bits = x word width)
 *   ot_chosen          chosen-message OTs (Yao input labels / b2y)
 *   perms, perm_elems  permutation correlations reserved (and their total length)
 *   auth_triples       SPDZ2k authenticated multiplication triples
 *   auth_randoms       SPDZ2k authenticated random values (masks for opening)
 *   auth_masks         SPDZ2k input masks
 *   edabits, edabit_bits  edaBit requests and the authenticated random bits they carry
 *   dabits             SPDZ2k halves of the daBits / edaBit words that bridge Yao and SPDZ2k
 *   gc_and_gates       garbled AND gates (semi-honest or authenticated)
 *   gc_auth_bits       authenticated garbling bits (F_Pre) consumed
 */

#ifdef COUNT_CORRELATIONS
#include <atomic>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <unistd.h>

namespace cdough::corr {

struct Counters {
    std::atomic<uint64_t> bool_triple_bits{0}, arith_triples{0}, arith_triple_bits{0}, ot_chosen{0},
        perms{0}, perm_elems{0}, auth_triples{0}, auth_randoms{0}, auth_masks{0}, edabits{0},
        edabit_bits{0}, dabits{0}, gc_and_gates{0}, gc_auth_bits{0};

    ~Counters() {
        // Parties are usually started over ssh, which drops the environment, so default to a
        // file in the working directory (each host's build/ under startmpc).
        const char* path = std::getenv("CDOUGH_CORR_OUT");
        FILE* f = std::fopen(path ? path : "corr-counts.jsonl", "a");
        if (!f) return;
        char host[256] = {0};
        gethostname(host, sizeof(host) - 1);
        std::fprintf(f,
                     "{\"host\":\"%s\",\"pid\":%d,\"bool_triple_bits\":%llu,\"arith_triples\":%llu,"
                     "\"arith_triple_bits\":%llu,\"ot_chosen\":%llu,\"perms\":%llu,"
                     "\"perm_elems\":%llu,\"auth_triples\":%llu,\"auth_randoms\":%llu,"
                     "\"auth_masks\":%llu,\"edabits\":%llu,\"edabit_bits\":%llu,\"dabits\":%llu,"
                     "\"gc_and_gates\":%llu,\"gc_auth_bits\":%llu}\n",
                     host, (int)getpid(), (unsigned long long)bool_triple_bits.load(),
                     (unsigned long long)arith_triples.load(),
                     (unsigned long long)arith_triple_bits.load(),
                     (unsigned long long)ot_chosen.load(), (unsigned long long)perms.load(),
                     (unsigned long long)perm_elems.load(), (unsigned long long)auth_triples.load(),
                     (unsigned long long)auth_randoms.load(), (unsigned long long)auth_masks.load(),
                     (unsigned long long)edabits.load(), (unsigned long long)edabit_bits.load(),
                     (unsigned long long)dabits.load(), (unsigned long long)gc_and_gates.load(),
                     (unsigned long long)gc_auth_bits.load());
        std::fclose(f);
    }
};

inline Counters& counters() {
    static Counters c;
    return c;
}

}  // namespace cdough::corr

#define CDOUGH_CORR_ADD(field, n) (::cdough::corr::counters().field += (uint64_t)(n))
#else
#define CDOUGH_CORR_ADD(field, n) ((void)0)
#endif
