#pragma once

#include <cryptoTools/Common/block.h>
#include <sodium.h>

#include <array>
#include <cstdint>
#include <vector>

#include "core/communication/communicator.h"
#include "core/protocols/yao_gc/fixed_key_aes.h"
#include "core/protocols/yao_gc/half_gates.h"           // lsb, tweak, H
#include "core/random/correlation/auth_garbling_gen.h"  // AuthBit + algebra

namespace cdough::yao {

/**
 * @brief One half-gate-compatible authenticated AND gate.
 * The garbler ships two half-gate ciphertexts `G0`, `G1` (2 kappa) plus a color
 * bit `b`; there is no per-row IT-MAC — authentication is deferred to a single
 * batched `c_gamma = 0` check at the circuit boundary (see
 * `GarbleContext::verify_pending_ands`).
 */
struct AuthAndTable {
    Label G0;
    Label G1;
    uint8_t b;  // color bit b_gamma = lsb(L_gamma,0) before normalization
};

// The masked-output authenticated bit for masked inputs (a, b):
//   [r] = a*b (public) ^ a*[lam_v] ^ b*[lam_u] ^ [lam_uv] ^ [lam_w]
//       = [(a ^ lam_u)(b ^ lam_v) ^ lam_w]
// Reused for the deferred batch check ([c_gamma] = [r] ^ zhat_gamma).
inline AuthBit auth_gate_row_bit(uint8_t a, uint8_t b, const AuthBit& lam_u, const AuthBit& lam_v,
                                 const AuthBit& lam_uv, const AuthBit& lam_w, PartyID party,
                                 Label delta) {
    AuthBit r = auth_and_public(lam_v, a);
    r = auth_xor(r, auth_and_public(lam_u, b));
    r = auth_xor(r, lam_uv);
    r = auth_xor(r, lam_w);
    auth_xor_public(r, static_cast<uint8_t>(a & b), party, delta);
    return r;
}

/**
 * @brief Garble one authenticated AND (P0). `Lu0`,`Lv0` are the input zero-labels
 * (lsb 0) and `delta` the free-XOR offset — which doubles as P0's IT-MAC key so
 * the evaluator's MACs inject its mask shares into the labels. `lam_u`,`lam_v`
 * are the input-mask shares; `lam_uv` = [lam_u & lam_v] (the AND triple)
 * and `lam_w` the fresh output mask. Emits `(G0, G1, b)` and the (lsb-0) output
 * zero-label `Lw0`.
 *
 *   G0 = H(Lu0,ta) ^ H(Lu0^d,ta) ^ K[s_v] ^ r_v*d
 *   G1 = H(Lv0,tb) ^ H(Lv0^d,tb) ^ K[s_u] ^ r_u*d ^ Lu0
 *   Lw0 = H(Lu0,ta) ^ H(Lv0,tb) ^ K[s_w] ^ r_w*d ^ K[s_uv] ^ r_uv*d
 * then b = lsb(Lw0); Lw0 ^= b   (keeping lsb(Lw0) = 0).
 */
inline void garble_auth_and(Label Lu0, Label Lv0, Label delta, uint64_t gid, const AuthBit& lam_u,
                            const AuthBit& lam_v, const AuthBit& lam_uv, const AuthBit& lam_w,
                            AuthAndTable& tbl, Label& Lw0) {
    Label ta = tweak(2 * gid);
    Label tb = tweak(2 * gid + 1);
    Label Ha0 = H(Lu0, ta);
    Label Ha1 = H(Lu0 ^ delta, ta);
    Label Hb0 = H(Lv0, tb);
    Label Hb1 = H(Lv0 ^ delta, tb);

    tbl.G0 = Ha0 ^ Ha1 ^ lam_v.key ^ auth_sel(lam_v.s, delta);
    tbl.G1 = Hb0 ^ Hb1 ^ lam_u.key ^ auth_sel(lam_u.s, delta) ^ Lu0;

    Lw0 = Ha0 ^ Hb0 ^ lam_w.key ^ auth_sel(lam_w.s, delta) ^ lam_uv.key ^
          auth_sel(lam_uv.s, delta);
    tbl.b = lsb(Lw0);
    Lw0 = Lw0 ^ auth_sel(tbl.b, oc::OneBlock);  // normalize: lsb(Lw0) = 0
}

/**
 * @brief Evaluate one authenticated AND (P1). `LuA`,`LvA` are the active input
 * labels; their lsbs are the public masked values `zu`,`zv`. Returns the active
 * output label whose lsb is the masked output value `zhat_gamma`. No MAC check
 * here — correctness is verified later by the batched `c_gamma` check.
 *
 *   G0 = tbl.G0 ^ M[s_v] ;  G1 = tbl.G1 ^ M[s_u]
 *   Lg = H(LuA,ta) ^ H(LvA,tb) ^ M[s_w] ^ M[s_uv] ^ zu*G0 ^ zv*(G1 ^ LuA)
 * then zhat = tbl.b ^ lsb(Lg); Lg ^= tbl.b   (so lsb(Lg) = zhat).
 */
inline Label evaluate_auth_and(Label LuA, Label LvA, uint64_t gid, const AuthBit& lam_u,
                               const AuthBit& lam_v, const AuthBit& lam_uv, const AuthBit& lam_w,
                               const AuthAndTable& tbl) {
    Label ta = tweak(2 * gid);
    Label tb = tweak(2 * gid + 1);
    Label G0 = tbl.G0 ^ lam_v.mac;
    Label G1 = tbl.G1 ^ lam_u.mac;
    uint8_t zu = lsb(LuA);
    uint8_t zv = lsb(LvA);

    Label Lg = H(LuA, ta) ^ H(LvA, tb) ^ lam_w.mac ^ lam_uv.mac ^ auth_sel(zu, G0) ^
               auth_sel(zv, G1 ^ LuA);
    Lg = Lg ^ auth_sel(tbl.b, oc::OneBlock);  // normalize: lsb(Lg) = zhat_gamma
    return Lg;
}

/**
 * @brief Batched authenticated open of a set of IT-MAC'd shared bits `[x]`, with
 * an abort on any MAC inconsistency. Each party ships its share `s` and MAC
 * `mac`, receives the peer's, reconstructs `x = s ^ s_peer`, and checks
 * `mac_peer == key_self ^ s_peer * delta_self`. A cheating party fails with
 * probability `1 - 2^-128`; `abort` is latched so the caller can refuse to
 * reveal. Peer exchange is ordered by party to avoid deadlock. Used both for the
 * `c_gamma` batch check and to reveal output-wire masks in `RunTime::open`.
 */
inline std::vector<uint8_t> auth_open_batch(const AuthBit* bits, size_t n, PartyID party,
                                            Label delta, Communicator* comm, bool& abort) {
    std::vector<uint8_t> out(n);
    if (n == 0) {
        return out;
    }

    // Pack my shares (bits) and MACs (blocks) for one exchange.
    cdough::Vector<int64_t> my_s(n);
    cdough::Vector<int64_t> my_mac(n * 2);
    for (size_t i = 0; i < n; ++i) {
        my_s[i] = bits[i].s;
        my_mac[2 * i] = static_cast<int64_t>(bits[i].mac.get<uint64_t>(0));
        my_mac[2 * i + 1] = static_cast<int64_t>(bits[i].mac.get<uint64_t>(1));
    }
    cdough::Vector<int64_t> pr_s(n), pr_mac(n * 2);

    if (party == 0) {
        comm->sendShares(my_s, 1);
        comm->sendShares(my_mac, 1);
        comm->receiveShares(pr_s, -1);
        comm->receiveShares(pr_mac, -1);
    } else {
        comm->receiveShares(pr_s, -1);
        comm->receiveShares(pr_mac, -1);
        comm->sendShares(my_s, 1);
        comm->sendShares(my_mac, 1);
    }

    for (size_t i = 0; i < n; ++i) {
        uint8_t sp = static_cast<uint8_t>(pr_s[i] & 1);
        out[i] = static_cast<uint8_t>(bits[i].s ^ sp);
        Label mp = oc::toBlock(static_cast<uint64_t>(pr_mac[2 * i + 1]),
                               static_cast<uint64_t>(pr_mac[2 * i]));
        Label expect = bits[i].key ^ auth_sel(sp, delta);
        if (mp != expect) {
            abort = true;
        }
    }
    return out;
}

// Convenience overload for callers holding the bits in a `std::vector`.
inline std::vector<uint8_t> auth_open_batch(const std::vector<AuthBit>& bits, PartyID party,
                                            Label delta, Communicator* comm, bool& abort) {
    return auth_open_batch(bits.data(), bits.size(), party, delta, comm, abort);
}

/**
 * @brief Authenticated transfer of the evaluator's masked values to the garbler.
 *
 * On every garbled wire the garbler holds the zero-label `W0` and the evaluator the active label
 * `W0 ^ Lambda*Delta`, whose lsb is the public masked value `Lambda`. The garbler does not know
 * `Lambda`, and taking the evaluator's word for it would let a malicious evaluator flip any bit of
 * an opened or converted value without touching a MAC. So the evaluator sends the bits *and* a
 * digest of its active labels; the garbler recomputes the digest from `W0` and the claimed bits.
 * Passing it with a flipped bit needs `W0 ^ (1 - Lambda)*Delta`, i.e. `Delta`. This costs one
 * digest per batch on top of the bits.
 *
 * @param labels This party's label on each wire (zero-labels on the garbler, P0).
 * @param delta The garbler's free-XOR offset (only read on P0).
 * @param abort Latched on the garbler when the digest does not match.
 * @return `Lambda`, one byte per wire, on both parties.
 */
inline std::vector<uint8_t> auth_reveal_masked(const std::vector<Label>& labels, PartyID party,
                                               Label delta, Communicator* comm, bool& abort) {
    const size_t n = labels.size();
    const size_t words = (n + 63) / 64;
    constexpr size_t digest_words = crypto_generichash_BYTES / sizeof(int64_t);
    static_assert(crypto_generichash_BYTES % sizeof(int64_t) == 0);
    std::vector<uint8_t> lambda(n, 0);

    auto digest = [&](auto label_at, int64_t* out) {
        crypto_generichash_state st;
        crypto_generichash_init(&st, nullptr, 0, crypto_generichash_BYTES);
        for (size_t i = 0; i < n; ++i) {
            Label l = label_at(i);
            crypto_generichash_update(&st, reinterpret_cast<const unsigned char*>(&l), sizeof(l));
        }
        crypto_generichash_final(&st, reinterpret_cast<unsigned char*>(out),
                                 crypto_generichash_BYTES);
    };

    cdough::Vector<int64_t> msg(words + digest_words);
    if (party == 1) {
        for (size_t i = 0; i < n; ++i) {
            lambda[i] = lsb(labels[i]);
            if (lambda[i]) {
                msg[i / 64] = static_cast<int64_t>(static_cast<uint64_t>(msg[i / 64]) |
                                                   (uint64_t(1) << (i % 64)));
            }
        }
        std::array<int64_t, digest_words> d{};
        digest([&](size_t i) { return labels[i]; }, d.data());
        for (size_t j = 0; j < digest_words; ++j) msg[words + j] = d[j];
        comm->sendShares(msg, 1);
    } else {
        comm->receiveShares(msg, -1);
        for (size_t i = 0; i < n; ++i) {
            lambda[i] = static_cast<uint8_t>((static_cast<uint64_t>(msg[i / 64]) >> (i % 64)) & 1);
        }
        std::array<int64_t, digest_words> d{};
        digest([&](size_t i) { return labels[i] ^ auth_sel(lambda[i], delta); }, d.data());
        for (size_t j = 0; j < digest_words; ++j) {
            if (msg[words + j] != d[j]) abort = true;
        }
    }
    return lambda;
}

}  // namespace cdough::yao
