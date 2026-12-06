#pragma once

#include "core/random/correlation/corr_counters.h"

#include <cryptoTools/Common/block.h>
#include <cryptoTools/Crypto/PRNG.h>

#include <cstdint>
#include <vector>

#include "core/communication/communicator.h"
#include "core/protocols/yao_gc/fixed_key_aes.h"  // cdough::yao::Label

namespace cdough::yao {

/**
 * @brief One party's view of a MAC'd shared bit `[x]`. The bit is additively shared
 * `x = s^0 ^ s^1`; party i holds its own share `s`, a MAC `mac` on that share
 * under the *other* party's global key, and a `key` it uses to verify the
 * other party's share. With `D0` = P0's global key and `D1` = P1's global key,
 * the invariants are
 *
 *   P0's MAC:  mac0 = key1 ^ s0 * D1     (P1 checks it with its key1 and D1)
 *   P1's MAC:  mac1 = key0 ^ s1 * D0     (P0 checks it with its key0 and D0)
 *
 * where `key0` is P0's field (its key for P1's share) and `key1` is P1's. All
 * ops below are XOR-linear, so free-XOR / NOT propagate MACs at no cost; the
 * authenticated AND gate (see auth_half_gates.h) consumes these masks.
 */
struct AuthBit {
    uint8_t s = 0;             // this party's additive share of the bit
    Label mac = oc::ZeroBlock;  // MAC on `s` under the peer's global key
    Label key = oc::ZeroBlock;  // this party's key for the peer's share
};

// bit ? delta : 0, branch-free.
inline Label auth_sel(uint8_t bit, Label delta) {
    Label mask = oc::toBlock(-static_cast<uint64_t>(bit & 1), -static_cast<uint64_t>(bit & 1));
    return delta & mask;
}

// [x] ^ [y]: componentwise XOR (both shares and MAC material are linear).
inline AuthBit auth_xor(const AuthBit& a, const AuthBit& b) {
    return AuthBit{static_cast<uint8_t>(a.s ^ b.s), a.mac ^ b.mac, a.key ^ b.key};
}

// [x] ^ public c. Only P0 absorbs the constant into its share; each party keeps
// its MAC relation consistent by folding `c * Delta` into the key it holds for
// P0's share. (P1 does that via `key`; P0's own key/mac are untouched.)
inline void auth_xor_public(AuthBit& x, uint8_t c, PartyID party, Label delta) {
    if ((c & 1) == 0) {
        return;
    }
    if (party == 0) {
        x.s ^= 1;
    } else {
        // P1's `key` authenticates P0's share; keep mac0 = key1 ^ s0*D1 valid
        // as s0 flips by c on P0's side.
        x.key ^= delta;
    }
}

// public d AND [x]: 0 -> the all-zero (public-0) authenticated bit, 1 -> [x].
inline AuthBit auth_and_public(const AuthBit& x, uint8_t d) {
    return (d & 1) ? x : AuthBit{};
}

/**
 * @brief Dummy (trusted-dealer, insecure) generator of authenticated bits and
 * authenticated AND triples for the online garbling layer.
 *
 * It stands in for the offline phase of authenticated garbling. Its
 * exchanges run when the pool is refilled, which can happen mid-circuit and
 * therefore inside timed regions. Both parties learn every bit it deals (the
 * cleartext `pool_clear_`); a real offline phase would give each party only
 * its `AuthBit` share. Online code reads the cleartext only where it stands in
 * for a preprocessing output: `make_authenticated(lam_u & lam_v)` for an
 * authenticated AND triple, the input-wire mask revealed to its owner, and the
 * daBit/edaBit bits shared with the SPDZ2k dealer. See README.md,
 * "Preprocessing and what is measured".
 *
 * P0 drives generation (picks the random values and one side's key material);
 * the two parties exchange just enough for each to hold a consistent
 * `(s, mac, key)`. Keys and the global `delta` are never transmitted.
 */
class DummyAuthGarblingGen {
   public:
    PartyID party;
    Communicator* comm;
    oc::PRNG* prng;
    Label delta;  // this party's global MAC key (D0 on P0, D1 on P1); private

    // `delta_` is this party's global IT-MAC key. The garbler's (P0)
    // MAC key must equal the free-XOR offset, so GarbleContext passes gc.delta
    // there; the evaluator (P1) passes a fresh random key.
    DummyAuthGarblingGen(PartyID p, Communicator* c, oc::PRNG* rng, Label delta_)
        : party(p), comm(c), prng(rng), delta(delta_) {}

    void send_blocks(const std::vector<Label>& b) {
        cdough::Vector<int64_t> p(b.size() * 2);
        for (size_t i = 0; i < b.size(); ++i) {
            p[2 * i] = static_cast<int64_t>(b[i].get<uint64_t>(0));
            p[2 * i + 1] = static_cast<int64_t>(b[i].get<uint64_t>(1));
        }
        comm->sendShares(p, 1);
    }
    std::vector<Label> recv_blocks(size_t n) {
        cdough::Vector<int64_t> p(n * 2);
        comm->receiveShares(p, -1);
        std::vector<Label> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = oc::toBlock(static_cast<uint64_t>(p[2 * i + 1]),
                                 static_cast<uint64_t>(p[2 * i]));
        }
        return out;
    }
    void send_bits(const std::vector<uint8_t>& b) {
        cdough::Vector<int64_t> p(b.size());
        for (size_t i = 0; i < b.size(); ++i) p[i] = b[i];
        comm->sendShares(p, 1);
    }
    std::vector<uint8_t> recv_bits(size_t n) {
        cdough::Vector<int64_t> p(n);
        comm->receiveShares(p, -1);
        std::vector<uint8_t> b(n);
        for (size_t i = 0; i < n; ++i) b[i] = static_cast<uint8_t>(p[i] & 1);
        return b;
    }

    /**
     * @brief Produce authenticated shares of `n` bits. On P0, `vals` supplies
     * the bit values (or is filled randomly if empty); the values are conveyed
     * to P1 as part of the dummy exchange, so both parties end up knowing them
     * (the deliberate offline leak). Returns this party's `AuthBit`s. If
     * `out_vals` is non-null it receives the (now mutually known) bit values.
     */
    std::vector<AuthBit> authenticate(std::vector<uint8_t> vals,
                                      std::vector<uint8_t>* out_vals = nullptr) {
        size_t n = (party == 0) ? (vals.empty() ? 0 : vals.size()) : 0;
        // P0 announces the batch size and values; P1 learns both.
        if (party == 0) {
            std::vector<uint8_t> s0(n), s1(n);
            std::vector<Label> key0(n), mac1(n);
            for (size_t i = 0; i < n; ++i) {
                s0[i] = prng->get<uint8_t>() & 1;
                s1[i] = vals[i] ^ s0[i];
                key0[i] = prng->get<Label>();
                mac1[i] = key0[i] ^ auth_sel(s1[i], delta);  // mac1 = key0 ^ s1*D0
            }
            // Send P1 everything it needs: its shares s1, its MACs mac1, and s0
            // (so P1 can build mac0 = key1 ^ s0*D1). Also send vals for clarity.
            comm->sendShare(static_cast<int64_t>(n), 1);
            send_bits(vals);
            send_bits(s0);
            send_bits(s1);
            send_blocks(mac1);
            auto mac0 = recv_blocks(n);  // P1 returns P0's MACs
            std::vector<AuthBit> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = AuthBit{s0[i], mac0[i], key0[i]};
            if (out_vals) *out_vals = vals;
            return out;
        } else {
            int64_t rn = 0;
            comm->receiveShare(rn, -1);
            n = static_cast<size_t>(rn);
            auto rvals = recv_bits(n);
            auto s0 = recv_bits(n);
            auto s1 = recv_bits(n);
            auto mac1 = recv_blocks(n);
            std::vector<Label> key1(n), mac0(n);
            for (size_t i = 0; i < n; ++i) {
                key1[i] = prng->get<Label>();
                mac0[i] = key1[i] ^ auth_sel(s0[i], delta);  // mac0 = key1 ^ s0*D1
            }
            send_blocks(mac0);
            std::vector<AuthBit> out(n);
            for (size_t i = 0; i < n; ++i) out[i] = AuthBit{s1[i], mac1[i], key1[i]};
            if (out_vals) *out_vals = rvals;
            return out;
        }
    }

    /**
     * @brief Generate `n` authenticated AND triples ([x],[y],[z]) with z = x&y.
     * P0 samples x, y at random; both parties recover the (leaked) values so z
     * is derived locally, then all three are authenticated.
     */
    void and_triples(size_t n, std::vector<AuthBit>& X, std::vector<AuthBit>& Y,
                     std::vector<AuthBit>& Z) {
        std::vector<uint8_t> xin, yin;
        if (party == 0) {
            xin.resize(n);
            yin.resize(n);
            for (size_t i = 0; i < n; ++i) {
                xin[i] = prng->get<uint8_t>() & 1;
                yin[i] = prng->get<uint8_t>() & 1;
            }
        }
        std::vector<uint8_t> xv, yv;
        X = authenticate(xin, &xv);
        Y = authenticate(yin, &yv);
        std::vector<uint8_t> zin;
        if (party == 0) {
            zin.resize(n);
            for (size_t i = 0; i < n; ++i) zin[i] = xv[i] & yv[i];
        }
        Z = authenticate(zin);
    }

    // Each entry is this party's authenticated share `[rho]` plus the (dummy-
    // leaked) cleartext `rho`, both known to both parties. Consumers derive an
    // authenticated bit for any *locally-known* value `v` comms-free by taking a
    // pool bit and folding in the public correction `v ^ rho`.
    std::vector<AuthBit> pool_;
    std::vector<uint8_t> pool_clear_;
    size_t pool_pos_ = 0;

    // Generate `n` fresh authenticated random bits and append them to the pool.
    // This is the only communicating step; call it up front / at circuit
    // boundaries so online garbling stays comms-free.
    void reserve(size_t n) {
        if (n == 0) return;
        // Reclaim already-consumed pool entries before growing. Consumers copy
        // each bit out (into the returned AuthBit / PendingAnd) before advancing
        // pool_pos_, so everything below pool_pos_ is dead.
        if (pool_pos_ > 0) {
            pool_.erase(pool_.begin(), pool_.begin() + pool_pos_);
            pool_clear_.erase(pool_clear_.begin(), pool_clear_.begin() + pool_pos_);
            pool_pos_ = 0;
        }
        std::vector<uint8_t> vals;
        if (party == 0) {
            vals.resize(n);
            for (size_t i = 0; i < n; ++i) vals[i] = prng->get<uint8_t>() & 1;
        }
        std::vector<uint8_t> clear;
        auto bits = authenticate(vals, &clear);
        pool_.insert(pool_.end(), bits.begin(), bits.end());
        pool_clear_.insert(pool_clear_.end(), clear.begin(), clear.end());
    }

    size_t pool_remaining() const { return pool_.size() - pool_pos_; }

    // Authenticated share of a *locally-known* bit `v`, consuming one pool bit.
    // Comms-free: `v ^ rho` is public (both know `v` and the leaked `rho`).
    AuthBit make_authenticated(uint8_t v) {
        CDOUGH_CORR_ADD(gc_auth_bits, 1);
        AuthBit ab = pool_[pool_pos_];
        uint8_t rho = pool_clear_[pool_pos_];
        ++pool_pos_;
        auth_xor_public(ab, static_cast<uint8_t>((v ^ rho) & 1), party, delta);
        return ab;
    }

    // A fresh authenticated random bit (an AND-output mask), consuming one pool
    // bit; `clear` receives its (leaked) cleartext value.
    void next_random(AuthBit& ab, uint8_t& clear) {
        CDOUGH_CORR_ADD(gc_auth_bits, 1);
        ab = pool_[pool_pos_];
        clear = pool_clear_[pool_pos_];
        ++pool_pos_;
    }
};

}  // namespace cdough::yao
