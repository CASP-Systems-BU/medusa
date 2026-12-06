// Validation for the SPDZ2k edaBit primitives (-p 5): ltz, equal_b and compare_b, which
// internally consume the dummy edaBit generator.
#define MAL_TEST_MODE

#include "cdough.h"

using namespace cdough::service;
using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
template <typename T, typename Engine>
static int test_edabits_width(Engine& engine, const Vector<T>& av, const Vector<T>& bv,
                              const std::string& label) {
    const size_t n = av.size();
    assert(bv.size() == n);

    auto sa = engine.secret_share_a(av, 0);
    auto sb = engine.secret_share_a(bv, 0);

    // ltz: sign bit of (a - b)
    auto diff = sa - sb;  // authenticated arithmetic difference
    BSharedVector<T> sign(n, engine);
    engine.ltz(diff->vector, sign.vector);
    ASharedVector<T> sign_a(sign.vector, engine);
    auto ltz_open = sign_a.open();

    // equal_b: (a == b)
    BSharedVector<T> eq(n, engine);
    engine.equal_b(sa.vector, sb.vector, eq.vector);
    ASharedVector<T> eq_a(eq.vector, engine);
    auto eq_open = eq_a.open();

    // compare_b: (a > b). This is what bitonic_sort_edabits and the threshold checks use.
    BSharedVector<T> ceq(n, engine), cgt(n, engine);
    engine.compare_b(sa.vector, sb.vector, ceq.vector, cgt.vector);
    ASharedVector<T> cgt_a(cgt.vector, engine);
    auto gt_open = cgt_a.open();

    int failures = 0;
    for (size_t i = 0; i < n; i++) {
        T exp_ltz = (av[i] - bv[i]) < 0 ? 1 : 0;
        T exp_eq = (av[i] == bv[i]) ? 1 : 0;
        T exp_gt = (av[i] > bv[i]) ? 1 : 0;
        bool bad = (ltz_open[i] != exp_ltz) || (eq_open[i] != exp_eq) || (gt_open[i] != exp_gt);
        if (bad) {
            single_cout(label << " MISMATCH i=" << i << " a=" << (long long)av[i]
                              << " b=" << (long long)bv[i] << " | ltz=" << (long long)ltz_open[i]
                              << " (exp " << (long long)exp_ltz
                              << ") eq=" << (long long)eq_open[i] << " (exp " << (long long)exp_eq
                              << ") gt=" << (long long)gt_open[i] << " (exp " << (long long)exp_gt
                              << ")");
        }
        if (ltz_open[i] != exp_ltz) failures++;
        if (eq_open[i] != exp_eq) failures++;
        if (gt_open[i] != exp_gt) failures++;
    }

    if (failures == 0) {
        single_cout(label << "... OK");
    } else {
        single_cout(label << "... FAILED (" << failures << " mismatches)");
    }
    return failures;
}
#endif

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    int failures = 0;

    // 32-bit, small magnitudes
    failures += test_edabits_width<int>(engine, {5, 3, 0, -2, 7, 100, -100, 1},
                                        {5, 4, 0, -2, 1, 99, -50, -1}, "edaBits 32-bit small");

    // 64-bit, same small magnitudes: isolates share width from value magnitude
    failures += test_edabits_width<int64_t>(engine, {5, 3, 0, -2, 7, 100, -100, 1},
                                            {5, 4, 0, -2, 1, 99, -50, -1},
                                            "edaBits 64-bit small");

    // 64-bit, magnitudes around 2^40: the range imputation's random sort keys live in
    const int64_t K = int64_t(1) << 40;
    failures += test_edabits_width<int64_t>(
        engine, {K, K + 1, K, 2 * K, -K, K / 2, 0, K - 1},
        {K, K, K + 1, K, K, K / 2, K, K - 1}, "edaBits 64-bit ~2^40");

    // 32-bit, magnitudes around 2^28: the corresponding 32-bit key range
    const int L = 1 << 28;
    failures += test_edabits_width<int>(engine, {L, L + 1, L, 2 * L, -L, L / 2, 0, L - 1},
                                        {L, L, L + 1, L, L, L / 2, L, L - 1},
                                        "edaBits 32-bit ~2^28");

    // Large vectors: small inputs fit in a single batch and never exercise the multi-threaded
    // split, so these are the cases that catch thread-safety problems in the edaBit path.
    for (size_t big : {size_t(1024), size_t(4096)}) {
        Vector<int64_t> ba(big), bb(big);
        for (size_t i = 0; i < big; i++) {
            ba[i] = static_cast<int64_t>((i * 2654435761u) % 100000) - 50000;
            bb[i] = static_cast<int64_t>((i * 40503u) % 100000) - 50000;
        }
        failures += test_edabits_width<int64_t>(engine, ba, bb,
                                                "edaBits 64-bit n=" + std::to_string(big));
    }

    // public_share_a must round-trip and must behave as a normal operand in arithmetic, at every
    // size. Operators built on public constants (sort payloads, argmin sentinels, index weights)
    // depend on this holding once the vector is long enough to be split into several batches.
    for (size_t sz : {size_t(64), size_t(1024), size_t(4096)}) {
        Vector<int64_t> v(sz);
        for (size_t i = 0; i < sz; i++) {
            v[i] = static_cast<int64_t>(i) - static_cast<int64_t>(sz / 2);
        }
        auto pub = engine.public_share_a(v);
        auto rt = pub.open();

        // same values, but secret-shared by party 0: isolates public_share_a from open()
        auto sec = engine.secret_share_a(v, 0);
        auto st = sec.open();

        // multiply by a secret all-ones vector: should leave the value unchanged
        auto one = engine.secret_share_a(Vector<int64_t>(sz, 1), 0);
        auto prod = (pub * one)->open();

        auto first_bad = [&](const Vector<int64_t>& got) {
            for (size_t i = 0; i < sz; i++) {
                if (got[i] != v[i]) return (long long)i;
            }
            return (long long)-1;
        };
        int local = 0;
        for (size_t i = 0; i < sz; i++) {
            if (rt[i] != v[i]) local++;
            if (prod[i] != v[i]) local++;
            if (st[i] != v[i]) local++;
        }
        if (local == 0) {
            single_cout("public/secret share round-trip (n=" << sz << ")... OK");
        } else {
            single_cout("public/secret share round-trip (n="
                        << sz << ")... FAILED (" << local << " mismatches)"
                        << "\n  first bad index: public=" << first_bad(rt)
                        << " secret=" << first_bad(st) << " product=" << first_bad(prod));
            long long b = first_bad(rt);
            if (b >= 0) {
                single_cout("  at public[" << b << "]: expected " << (long long)v[b] << " got "
                                           << (long long)rt[b]);
            }
        }
        failures += local;
    }

    if (failures == 0) {
        single_cout("edaBits ltz/equal_b/compare_b... OK");
    } else {
        single_cout("edaBits ltz/equal_b/compare_b... FAILED (" << failures << " total mismatches)");
    }
#else
    single_cout("test_edabits: only meaningful under SPDZ2k (-p 5)");
#endif

    return 0;
}
