/**
 * @file test_yao.cpp
 * @brief Tests for the Yao garbled-circuit machinery: the party-aware
 * YSharedVector and the four ABY-style conversions y2b/b2y/y2a/a2y.
 */

#include "cdough.h"

#include "core/containers/y_shared_vector.h"
#include "core/protocols/yao_gc/auth_half_gates.h"
#include "core/protocols/yao_gc/fixed_key_aes.h"

using namespace COMPILED_MPC_PROTOCOL_NAMESPACE;
using cdough::yao::Label;
using cdough::yao::YSharedVector;

template <typename T, typename Engine>
static cdough::Vector<T> random_vec(Engine& engine, size_t n) {
    cdough::Vector<T> v(n);
    engine.populateLocalRandom(v);
    return v;
}

// Open the YShared vector and (on the data party) compare to the original
// plaintext. Both parties recover the same value from `open`, but only the
// data party holds the `expected` vector that was actually encoded — the
// non-data party's `v` is independent random data under `populateLocalRandom`.
template <typename T, typename Engine>
static void check_open(Engine& engine, const cdough::yao::YSharedVector<T, Engine>& y,
                       const cdough::Vector<T>& expected, cdough::PartyID data_party) {
    auto opened = engine.open(y);
    if (engine.getPartyID() == data_party) {
        for (size_t i = 0; i < expected.size(); ++i) {
            assert(opened[i] == expected[i]);
        }
    }
}

template <typename T, typename Engine>
void test_yao_share_open(size_t n, Engine& engine) {
    single_cout_nonl("Yao share/open <" << (sizeof(T) * 8) << "b>... ");
    auto v = random_vec<T>(engine, n);
    auto y0 = engine.secret_share_y(v, 0);
    check_open(engine, y0, v, 0);
    auto y1 = engine.secret_share_y(v, 1);
    check_open(engine, y1, v, 1);
    single_cout("OK");
}

template <typename T, typename Engine, typename Op, typename Ref>
static void test_yao_binary(const char* name, size_t n, Engine& engine, Op op, Ref ref) {
    single_cout_nonl("Yao " << name << " <" << (sizeof(T) * 8) << "b>... ");
    auto a = random_vec<T>(engine, n);
    auto b = random_vec<T>(engine, n);
    auto ya = engine.secret_share_y(a, 0);
    auto yb = engine.secret_share_y(b, 0);
    auto yc = op(ya, yb);
    auto opened = engine.open(yc);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) assert(opened[i] == ref(a[i], b[i]));
    }
    single_cout("OK");
}

template <typename T, typename Engine>
void test_yao_xor(size_t n, Engine& e) {
    test_yao_binary<T>(
        "xor", n, e, [](auto& x, auto& y) { return x ^ y; }, [](T x, T y) { return T(x ^ y); });
}
template <typename T, typename Engine>
void test_yao_and(size_t n, Engine& e) {
    test_yao_binary<T>(
        "and", n, e, [](auto& x, auto& y) { return x & y; }, [](T x, T y) { return T(x & y); });
}
template <typename T, typename Engine>
void test_yao_or(size_t n, Engine& e) {
    test_yao_binary<T>(
        "or", n, e, [](auto& x, auto& y) { return ~(~x & ~y); }, [](T x, T y) { return T(x | y); });
}
template <typename T, typename Engine>
void test_yao_not(size_t n, Engine& engine) {
    single_cout_nonl("Yao not <" << (sizeof(T) * 8) << "b>... ");
    auto a = random_vec<T>(engine, n);
    auto ya = engine.secret_share_y(a, 0);
    auto opened = engine.open(~ya);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) assert(opened[i] == static_cast<T>(~a[i]));
    }
    single_cout("OK");
}

template <typename T, typename Engine>
void test_yao_equal(size_t n, Engine& engine) {
    single_cout_nonl("Yao equal <" << (sizeof(T) * 8) << "b>... ");
    auto a = random_vec<T>(engine, n);
    // Build b so roughly half the entries are equal to a, half differ.
    cdough::Vector<T> b(n);
    for (size_t i = 0; i < n; ++i) b[i] = (i & 1) ? a[i] : static_cast<T>(a[i] ^ T(1));
    auto ya = engine.secret_share_y(a, 0);
    auto yb = engine.secret_share_y(b, 0);
    auto opened = engine.open(ya == yb);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) {
            T expected = (a[i] == b[i]) ? T(1) : T(0);
            assert(opened[i] == expected);
        }
    }
    single_cout("OK");
}

// Ripple-carry add and logical shift (used by the edit-distance kernel but not
// by the boolean-op tests above).
template <typename T, typename Engine>
void test_yao_arith(size_t n, Engine& engine) {
    single_cout_nonl("Yao add/shift <" << (sizeof(T) * 8) << "b>... ");
    auto a = random_vec<T>(engine, n);
    auto b = random_vec<T>(engine, n);
    auto ya = engine.secret_share_y(a, 0);
    auto yb = engine.secret_share_y(b, 0);
    auto [sum, carry] = ya.ripple_carry_adder_with_carry(yb);
    auto opened = engine.open(sum);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i)
            assert(opened[i] == static_cast<T>(static_cast<std::make_unsigned_t<T>>(a[i]) +
                                               static_cast<std::make_unsigned_t<T>>(b[i])));
    }
    // Left shift by 3.
    cdough::yao::YSharedVector<T, Engine> sh(n, engine);
    sh.bit_left_shift(ya, 3);
    auto shl = engine.open(sh);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i)
            assert(shl[i] == static_cast<T>(static_cast<std::make_unsigned_t<T>>(a[i]) << 3));
    }
    // Right shift by 5.
    cdough::yao::YSharedVector<T, Engine> shr(n, engine);
    shr.bit_logical_right_shift(ya, 5);
    auto shro = engine.open(shr);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i)
            assert(shro[i] == static_cast<T>(static_cast<std::make_unsigned_t<T>>(a[i]) >> 5));
    }
    // Constant mask (keep low nibble).
    auto ym = ya;
    ym.mask(T(0xF));
    auto ymo = engine.open(ym);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) assert(ymo[i] == static_cast<T>(a[i] & 0xF));
    }
    single_cout("OK");
}

// Broadcast equality + popcount (Myers building blocks).
template <typename T, typename Engine>
void test_yao_bcast_pop(Engine& engine) {
    single_cout_nonl("Yao broadcast-eq/popcount... ");
    size_t na = 5, nb = 4;
    cdough::Vector<T> a(na), b(nb);
    for (size_t i = 0; i < na; ++i) a[i] = static_cast<T>(i % 3);
    for (size_t j = 0; j < nb; ++j) b[j] = static_cast<T>(j % 3);
    auto ya = engine.secret_share_y(a, 0);
    auto yb = engine.secret_share_y(b, 0);
    ya.set_effective_bits(8);
    yb.set_effective_bits(8);
    auto eq = ya.broadcast_equality(yb, 8);  // element (i*nb + j) = (a[i]==b[j])
    auto eqo = engine.open(eq);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < na; ++i)
            for (size_t j = 0; j < nb; ++j)
                assert((eqo[i * nb + j] & 1) == (a[i] == b[j] ? 1 : 0));
    }
    // popcount of a vector of single bits.
    cdough::Vector<T> bits(10);
    int ones = 0;
    for (size_t i = 0; i < 10; ++i) {
        bits[i] = static_cast<T>((i * 7) & 1);
        ones += bits[i];
    }
    auto ybits = engine.secret_share_y(bits, 0);
    ybits.set_effective_bits(1);
    auto pc = ybits.popcount();
    auto pco = engine.open(pc);
    if (engine.getPartyID() == 0) assert(pco[0] == static_cast<T>(ones));
    single_cout("OK");
}

/**
 * @brief Exhaustively verify the 8-bit YShared equality circuit on all
 * 256 * 256 input pairs.
 */
template <typename Engine>
void test_yao_equality_circuit(Engine& engine) {
    single_cout_nonl("Yao equality circuit (256x256 8-bit cases)... ");
    constexpr size_t N = 256 * 256;
    cdough::Vector<int8_t> a(N), b(N);
    for (size_t i = 0; i < N; ++i) {
        a[i] = static_cast<int8_t>(i / 256);
        b[i] = static_cast<int8_t>(i % 256);
    }
    auto ya = engine.secret_share_y(a, 0);
    auto yb = engine.secret_share_y(b, 0);
    auto opened = engine.open(ya == yb);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < N; ++i) {
            int8_t expected = (a[i] == b[i]) ? int8_t(1) : int8_t(0);
            assert(opened[i] == expected);
        }
    }
    single_cout("OK");
}

template <typename T, typename Engine>
void test_y2b(size_t n, Engine& engine) {
    single_cout_nonl("Yao y2b <" << (sizeof(T) * 8) << "b>... ");
    auto v = random_vec<T>(engine, n);
    auto y = engine.secret_share_y(v, 0);
    auto b = y.template y2b<EVector<T>>();
    auto opened = b.open();
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) assert(opened[i] == v[i]);
    }
    single_cout("OK");
}

template <typename T, typename Engine>
void test_b2y(size_t n, Engine& engine) {
    single_cout_nonl("Yao b2y <" << (sizeof(T) * 8) << "b>... ");
    auto v = random_vec<T>(engine, n);
    BSharedVector<T> b = engine.secret_share_b(v, 0);
    auto y = b.b2y();
    auto opened = engine.open(y);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) assert(opened[i] == v[i]);
    }
    single_cout("OK");
}

template <typename T, typename Engine>
void test_y2a(size_t n, Engine& engine) {
    single_cout_nonl("Yao y2a <" << (sizeof(T) * 8) << "b>... ");
    auto v = random_vec<T>(engine, n);
    auto y = engine.secret_share_y(v, 0);
    auto a = y.template y2a<EVector<T>>();
    auto opened = a.open();
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) assert(opened[i] == v[i]);
    }
    single_cout("OK");
}

template <typename T, typename Engine>
void test_a2y(size_t n, Engine& engine) {
    single_cout_nonl("Yao a2y <" << (sizeof(T) * 8) << "b>... ");
    auto v = random_vec<T>(engine, n);
    ASharedVector<T> a = engine.secret_share_a(v, 0);
    auto y = a.a2y();
    auto opened = engine.open(y);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) assert(opened[i] == v[i]);
    }
    single_cout("OK");
}

/**
 * @brief Deep circuit must collapse to one bulk-table ship on the garbler when
 * its tables fit in a single batch. Snapshots P0's byte counter before and
 * after a 100-deep `(x & y) ^ z` chain followed by an explicit `flush()`,
 * then asserts exactly three `sendShares` calls landed in that window: the
 * 2-element batch header (16 B: size + last-batch flag), the payload, and a
 * second 2-element header (16 B) that tears down the recv worker.
 */
template <typename Engine>
void test_yao_single_round(Engine& engine) {
    single_cout_nonl("Yao single-round bulk flush... ");
    constexpr size_t N = 32;
    constexpr size_t DEPTH = 100;
    cdough::Vector<int32_t> a(N), b(N), c(N);
    engine.populateLocalRandom(a);
    engine.populateLocalRandom(b);
    engine.populateLocalRandom(c);
    auto ya = engine.secret_share_y(a, 0);
    auto yb = engine.secret_share_y(b, 0);
    auto yc = engine.secret_share_y(c, 0);

    size_t bytes_before = engine.comm0()->getBytesSent();
    auto acc = ya;
    for (size_t d = 0; d < DEPTH; ++d) {
        acc = (acc & yb) ^ yc;
    }
    // Garbler shouldn't have sent any payload yet (only the bulk flush below).
    if (engine.getPartyID() == 0) {
        assert(engine.comm0()->getBytesSent() == bytes_before);
    }
    engine.flush_yao();
    size_t bytes_after = engine.comm0()->getBytesSent();
    if (engine.getPartyID() == 0) {
        // Final-batch header (2 * 8 B) + payload (DEPTH ANDs * N*32 wires *
        // 2 labels * 16 B) + worker-shutdown sentinel header (2 * 8 B).
        constexpr size_t bpe = cdough::yao::YSharedVector<int32_t, Engine>::bits_per_elt;
        size_t expected = 4 * sizeof(int64_t) + DEPTH * N * bpe * 2 * sizeof(cdough::yao::Label);
        assert(bytes_after - bytes_before == expected);
    }
    single_cout("OK");
}

template <typename T, typename Engine>
void test_a2y_roundtrip(size_t n, Engine& engine) {
    single_cout_nonl("Yao a->y->a roundtrip <" << (sizeof(T) * 8) << "b>... ");
    auto v = random_vec<T>(engine, n);
    ASharedVector<T> a = engine.secret_share_a(v, 0);
    auto y = a.a2y();
    auto a2 = y.template y2a<EVector<T>>();
    auto opened = a2.open();
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) assert(opened[i] == v[i]);
    }
    single_cout("OK");
}

template <typename T, typename Engine>
void test_y2a_bit(size_t n, Engine& engine) {
    single_cout_nonl("Yao y2a_bit <" << (sizeof(T) * 8) << "b>... ");
    auto a = random_vec<T>(engine, n);
    auto b = random_vec<T>(engine, n);
    auto ya = engine.secret_share_y(a, 0);
    auto yb = engine.secret_share_y(b, 0);
    auto bit = (ya == yb).template y2a_bit<EVector<T>>();
    auto bit2 = (ya == ya).template y2a_bit<EVector<T>>();
    auto opened = bit->open();
    auto opened2 = bit2->open();
    for (size_t i = 0; i < n; ++i) assert(opened2[i] == 1);
    if (engine.getPartyID() == 0) {
        for (size_t i = 0; i < n; ++i) assert(opened[i] == (a[i] == b[i] ? 1 : 0));
    }
    single_cout("OK");
}

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
// Clear the point-and-permute lsb of a garbler zero-label.
static Label lsb0(Label x) { return x ^ cdough::yao::auth_sel(cdough::yao::lsb(x), oc::OneBlock); }

// Drive one half-gate authenticated AND manually: build authenticated
// masks + AND-of-masks triple + fresh output mask (dummy generator), garble on
// P0 (2 ciphertexts + color bit), evaluate on P1, then run the deferred batched
// `c_gamma = 0` check. Optionally tamper G0. Sets `value_ok` (P1) and `abort`.
template <typename Engine>
static void auth_gate_once(Engine& engine, int vu, int vv, uint64_t gid, bool tamper,
                           bool& value_ok, bool& abort) {
    auto& gc = engine.gc_yao();
    std::vector<uint8_t> in_u, in_v, in_uv, in_w;
    if (gc.party == 0) {
        uint8_t lu = gc.prng.template get<uint8_t>() & 1;
        uint8_t lv = gc.prng.template get<uint8_t>() & 1;
        in_u = {lu};
        in_v = {lv};
        in_uv = {static_cast<uint8_t>(lu & lv)};
        in_w = {static_cast<uint8_t>(gc.prng.template get<uint8_t>() & 1)};
    }
    std::vector<uint8_t> cu, cv, cuv, cw;
    auto LU = gc.auth->authenticate(in_u, &cu);
    auto LV = gc.auth->authenticate(in_v, &cv);
    auto LUV = gc.auth->authenticate(in_uv, &cuv);
    auto LW = gc.auth->authenticate(in_w, &cw);
    uint8_t lw = cw[0];
    uint8_t za = static_cast<uint8_t>(vu ^ cu[0]);  // masked input values (public)
    uint8_t zb = static_cast<uint8_t>(vv ^ cv[0]);
    uint8_t zc = 0;

    if (gc.party == 0) {
        Label Lu0 = lsb0(gc.prng.template get<Label>());
        Label Lv0 = lsb0(gc.prng.template get<Label>());
        gc.send_labels({Lu0 ^ cdough::yao::auth_sel(za, gc.delta),
                        Lv0 ^ cdough::yao::auth_sel(zb, gc.delta)},
                       1);
        cdough::yao::AuthAndTable tbl;
        Label Lw0;
        cdough::yao::garble_auth_and(Lu0, Lv0, gc.delta, gid, LU[0], LV[0], LUV[0], LW[0], tbl, Lw0);
        // Flip the shipped color bit
        if (tamper) {
            tbl.b ^= 1;
        }
        gc.send_labels({tbl.G0, tbl.G1}, 1);
        gc.comm->sendShare(static_cast<int64_t>(tbl.b), 1);
    } else {
        auto lab = gc.recv_labels(2, 0);
        auto gg = gc.recv_labels(2, 0);
        int64_t bb = 0;
        gc.comm->receiveShare(bb, -1);
        cdough::yao::AuthAndTable tbl{gg[0], gg[1], static_cast<uint8_t>(bb & 1)};
        Label out = cdough::yao::evaluate_auth_and(lab[0], lab[1], gid, LU[0], LV[0], LUV[0], LW[0], tbl);
        zc = cdough::yao::lsb(out);
        value_ok = (static_cast<uint8_t>(zc ^ lw) == (vu & vv));
    }

    // Deferred batch check: evaluator reveals zc; both form [c_gamma] and open.
    if (gc.party == 1) {
        gc.comm->sendShare(static_cast<int64_t>(zc), 1);
    } else {
        int64_t z = 0;
        gc.comm->receiveShare(z, -1);
        zc = static_cast<uint8_t>(z & 1);
    }
    cdough::yao::AuthBit c =
        cdough::yao::auth_gate_row_bit(za, zb, LU[0], LV[0], LUV[0], LW[0], gc.party, gc.auth->delta);
    cdough::yao::auth_xor_public(c, zc, gc.party, gc.auth->delta);
    abort = false;
    auto opened = cdough::yao::auth_open_batch({c}, gc.party, gc.auth->delta, gc.comm, abort);
    if (opened[0] != 0) {
        abort = true;
    }
}

template <typename Engine>
void test_auth_gate(Engine& engine) {
    single_cout_nonl("Authenticated AND gate (half-gate garble/evaluate)... ");
    uint64_t gid = 1;
    for (int vu = 0; vu < 2; ++vu) {
        for (int vv = 0; vv < 2; ++vv) {
            bool value_ok = true, abort = false;
            auth_gate_once(engine, vu, vv, gid++, false, value_ok, abort);
            assert(!abort);
            if (engine.getPartyID() == 1) {
                assert(value_ok);
            }
        }
    }
    single_cout("OK");

    single_cout_nonl("Authenticated AND gate tamper -> batch check aborts... ");
    bool value_ok = true, abort = false;
    auth_gate_once(engine, 1, 1, gid++, true, value_ok, abort);
    assert(abort);
    single_cout("OK");
}

// Negative tests for the authenticated path: a tampered output wire must make
// `open` abort rather than return a wrong-but-accepted result. Two routes:
//  - a forged mask IT-MAC, caught by the authenticated open of the masks;
//  - an evaluator that lies about the masked value Lambda (modelled by flipping
//    the lsb of its active label), caught by the label digest in
//    `auth_reveal_masked`. Without that digest the garbler would take the
//    flipped bit on trust and open a wrong value.
// A tampered garbled row is caught by the batched AND check (`test_auth_gate`).
template <typename T, typename Engine, typename Build, typename Tamper>
static bool tampered_open_aborts(Engine& engine, Build build, Tamper tamper) {
    cdough::Vector<T> a(4), b(4);
    for (size_t i = 0; i < 4; ++i) {
        a[i] = static_cast<T>(i + 1);
        b[i] = static_cast<T>(2 * i + 1);
    }
    auto ya = engine.secret_share_y(a, 0);
    auto yb = engine.secret_share_y(b, 0);
    auto yc = build(ya, yb);
    if (engine.getPartyID() == 1) {
        tamper(yc);
    }
    try {
        engine.open(yc);
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

template <typename T, typename Engine, typename Build>
static bool forged_mac_aborts(Engine& engine, Build build) {
    return tampered_open_aborts<T>(engine, build, [](auto& y) {
        y.mutable_abits()[0].mac = y.mutable_abits()[0].mac ^ oc::OneBlock;
    });
}

template <typename T, typename Engine, typename Build>
static bool flipped_lambda_aborts(Engine& engine, Build build) {
    return tampered_open_aborts<T>(
        engine, build, [](auto& y) { y.mutable_view()[0] = y.mutable_view()[0] ^ oc::OneBlock; });
}

template <typename Engine>
void test_yao_malicious_tamper(Engine& engine) {
    // A forged mask IT-MAC on an AND-, XOR-, or adder-output wire must abort.
    single_cout_nonl("Yao malicious tamper (forged mask MAC, AND) -> abort... ");
    assert(forged_mac_aborts<int32_t>(engine, [](auto& x, auto& y) { return x & y; }));
    single_cout("OK");
    single_cout_nonl("Yao malicious tamper (forged mask MAC, XOR) -> abort... ");
    assert(forged_mac_aborts<int32_t>(engine, [](auto& x, auto& y) { return x ^ y; }));
    single_cout("OK");
    single_cout_nonl("Yao malicious tamper (forged mask MAC, adder) -> abort... ");
    assert(forged_mac_aborts<int32_t>(engine, [](auto& x, auto& y) {
        auto [sum, carry] = x.ripple_carry_adder_with_carry(y);
        return sum;
    }));
    single_cout("OK");
    single_cout_nonl("Yao malicious tamper (evaluator flips Lambda, AND) -> abort... ");
    assert(flipped_lambda_aborts<int32_t>(engine, [](auto& x, auto& y) { return x & y; }));
    single_cout("OK");
    single_cout_nonl("Yao malicious tamper (evaluator flips Lambda, XOR) -> abort... ");
    assert(flipped_lambda_aborts<int32_t>(engine, [](auto& x, auto& y) { return x ^ y; }));
    single_cout("OK");
}

// The authenticated Y -> A / Y -> B conversion (one daBit per bit) must abort,
// not hand SPDZ2k a wrong share, when the evaluator lies about Lambda or a mask
// MAC is forged. Either party detecting it makes both throw at the same point.
template <typename T, typename Engine, typename Tamper>
static bool tampered_y2a_aborts(Engine& engine, Tamper tamper) {
    cdough::Vector<T> a(8);
    for (size_t i = 0; i < a.size(); ++i) a[i] = static_cast<T>(3 * i + 1);
    auto y = engine.secret_share_y(a, 0);
    auto yc = y ^ y;  // a garbled wire, not an input wire
    yc = yc ^ y;
    if (engine.getPartyID() == 1) {
        tamper(yc);
    }
    try {
        auto x = yc.template y2a<EVector<T>>();
        (void)x;
    } catch (const std::runtime_error&) {
        return true;
    }
    return false;
}

template <typename Engine>
void test_y2a_malicious_tamper(Engine& engine) {
    single_cout_nonl("Yao y2a tamper (evaluator flips Lambda) -> abort... ");
    assert(tampered_y2a_aborts<int32_t>(
        engine, [](auto& y) { y.mutable_view()[5] = y.mutable_view()[5] ^ oc::OneBlock; }));
    single_cout("OK");
    single_cout_nonl("Yao y2a tamper (forged mask MAC) -> abort... ");
    assert(tampered_y2a_aborts<int32_t>(engine, [](auto& y) {
        y.mutable_abits()[3].mac = y.mutable_abits()[3].mac ^ oc::OneBlock;
    }));
    single_cout("OK");
}

// Honest-run confirmation: an end-to-end authenticated (malicious) garbling 
// of a multi-gate circuit must (a) NOT abort on an honest transcript and (b) 
// reconstruct the correct plaintext. Exercises AND, XOR, NOT and the ripple-carry 
// adder, each carrying per-wire IT-MACs.
template <typename T, typename Engine>
void test_yao_auth_honest_circuit(size_t n, Engine& engine) {
    single_cout_nonl("Yao authenticated honest circuit (no false abort)... ");
    auto a = random_vec<T>(engine, n);
    auto b = random_vec<T>(engine, n);
    auto ya = engine.secret_share_y(a, 0);
    auto yb = engine.secret_share_y(b, 0);
    auto y_bool = (ya & yb) ^ (~ya);                     // boolean layer
    auto [y_sum, y_carry] = ya.ripple_carry_adder_with_carry(yb);  // arithmetic layer
    bool aborted = false;
    try {
        auto ob = engine.open(y_bool);
        auto os = engine.open(y_sum);
        if (engine.getPartyID() == 0) {
            for (size_t i = 0; i < n; ++i) {
                assert(ob[i] == static_cast<T>((a[i] & b[i]) ^ static_cast<T>(~a[i])));
                assert(os[i] == static_cast<T>(static_cast<std::make_unsigned_t<T>>(a[i]) +
                                               static_cast<std::make_unsigned_t<T>>(b[i])));
            }
        }
    } catch (const std::runtime_error&) {
        aborted = true;
    }
    assert(!aborted);
    single_cout("OK");
}
#endif

int main(int argc, char** argv) {
    EngineRef engine = cdough_init(argc, argv);

#if defined(ENABLE_YAO_GC)
    // Pure-Yao tests (garbling + open, no A/B-share conversions)
    constexpr size_t n = 64;
    test_yao_share_open<int8_t>(n, engine);
    test_yao_share_open<int32_t>(n, engine);
    test_yao_share_open<int64_t>(n, engine);

    test_yao_xor<int8_t>(n, engine);
    test_yao_xor<int32_t>(n, engine);
    test_yao_and<int8_t>(n, engine);
    test_yao_and<int32_t>(n, engine);
    test_yao_or<int8_t>(n, engine);
    test_yao_or<int32_t>(n, engine);
    test_yao_not<int8_t>(n, engine);
    test_yao_not<int32_t>(n, engine);

    test_yao_equal<int8_t>(n, engine);
    test_yao_equal<int32_t>(n, engine);
    test_yao_equal<int64_t>(n, engine);
    test_yao_equality_circuit(engine);

    test_yao_arith<int32_t>(n, engine);
    test_yao_bcast_pop<int32_t>(engine);
#endif

#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    test_auth_gate(engine);
    test_yao_auth_honest_circuit<int32_t>(n, engine);
    test_yao_malicious_tamper(engine);
    test_y2a_malicious_tamper(engine);
#endif

    // The A/B <-> Y conversions: non-interactive / OT-based under semi-honest
    // security, daBit / edaBit-based (authenticated) under SPDZ2k.
#if defined(MPC_PROTOCOL_BEAVER_TWO) || defined(MPC_PROTOCOL_SPDZ_2K_NPC)
    test_y2b<int8_t>(n, engine);
    test_y2b<int32_t>(n, engine);
    test_y2b<int64_t>(n, engine);

    test_b2y<int8_t>(n, engine);
    test_b2y<int32_t>(n, engine);
    test_b2y<int64_t>(n, engine);

    test_y2a<int8_t>(n, engine);
    test_y2a<int32_t>(n, engine);
    test_y2a<int64_t>(n, engine);

    test_a2y<int8_t>(n, engine);
    test_a2y<int32_t>(n, engine);
    test_a2y<int64_t>(n, engine);

    test_a2y_roundtrip<int8_t>(n, engine);
    test_a2y_roundtrip<int32_t>(n, engine);
    test_a2y_roundtrip<int64_t>(n, engine);

    test_y2a_bit<int32_t>(n, engine);
#endif

#if defined(MPC_PROTOCOL_BEAVER_TWO)
    // Byte counts below are for semi-honest (2-label) garbled tables.
    test_yao_single_round(engine);
#endif
}
