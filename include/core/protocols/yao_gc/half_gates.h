#pragma once

#include <cryptoTools/Common/block.h>

#include <cstddef>
#include <cstdint>
#include <vector>

#include "core/protocols/yao_gc/fixed_key_aes.h"

namespace cdough::yao {

// Two-ciphertext half-gates AND table.
struct HalfGateTable {
    Label t_g;
    Label t_e;
};

// Extract the point-and-permute bit of a label (its LSB).
inline uint8_t lsb(Label x) { return static_cast<uint8_t>(x.get<uint64_t>(0) & 1ULL); }

// Conditionally return delta or zero, branch-free in the bit value.
inline Label cond_delta(uint8_t bit, Label delta) {
    Label mask = oc::toBlock(-static_cast<uint64_t>(bit), -static_cast<uint64_t>(bit));
    return delta & mask;
}

/**
 * @brief Garble one AND gate under the free-XOR offset `delta`.
 * Inputs are the zero-labels `A0`, `B0` of the two input wires; `gate_id` is
 * the unique gate index used to derive the two hash tweaks. Returns the
 * zero-label of the output wire plus the two-ciphertext garbled table that
 * the evaluator needs.
 *
 * @param a0       Zero-label of input wire A.
 * @param b0       Zero-label of input wire B.
 * @param delta    Free-XOR offset (LSB == 1).
 * @param gate_id  Unique gate index (the evaluator uses the same value).
 * @param out_W0   Set on return to the zero-label of the output wire.
 * @return         The two ciphertexts the garbler sends to the evaluator.
 */
inline HalfGateTable garble_and(Label a0, Label b0, Label delta, uint64_t gate_id, Label& out_W0) {
    Label a1 = a0 ^ delta;
    Label b1 = b0 ^ delta;
    uint8_t pa = lsb(a0);
    uint8_t pb = lsb(b0);

    Label j = tweak(2 * gate_id);
    Label j1 = tweak(2 * gate_id + 1);

    Label HA0 = H(a0, j);
    Label HA1 = H(a1, j);
    Label HB0 = H(b0, j1);
    Label HB1 = H(b1, j1);

    HalfGateTable tbl;
    tbl.t_g = HA0 ^ HA1 ^ cond_delta(pb, delta);
    tbl.t_e = HB0 ^ HB1 ^ a0;

    // Generator's half: W_G0 = H(A0, j) ^ pa * T_G.
    Label W_G0 = HA0 ^ cond_delta(pa, tbl.t_g);
    // Evaluator's half: W_E0 = H(B0, j+1) ^ pb * (T_E ^ A0).
    Label W_E0 = HB0 ^ cond_delta(pb, tbl.t_e ^ a0);

    out_W0 = W_G0 ^ W_E0;
    return tbl;
}

/**
 * @brief Evaluate one half-gates AND given the active labels on the two input
 * wires and the garbler's two-ciphertext table. Returns the active label of
 * the output wire (its semantic value is the AND of the two input semantics,
 * but the evaluator does not learn it).
 *
 * @param Aa       Active label on input wire A.
 * @param Bb       Active label on input wire B.
 * @param tbl      The two ciphertexts received from the garbler.
 * @param gate_id  Unique gate index (must match the garbler's value).
 * @return         The active label of the output wire.
 */
inline Label evaluate_and(Label Aa, Label Bb, HalfGateTable tbl, uint64_t gate_id) {
    uint8_t sa = lsb(Aa);
    uint8_t sb = lsb(Bb);

    Label j = tweak(2 * gate_id);
    Label j1 = tweak(2 * gate_id + 1);

    Label W_G = H(Aa, j) ^ cond_delta(sa, tbl.t_g);
    Label W_E = H(Bb, j1) ^ cond_delta(sb, tbl.t_e ^ Aa);
    return W_G ^ W_E;
}

/**
 * @brief Garble `n` independent AND gates with contiguous ids
 * `[base_id, base_id + n)`. Equivalent to calling `garble_and` per gate, but
 * the four fixed-key-AES hashes per gate are gathered and run through one
 * pipelined `ecbEncBlocks` call so AES-NI stays saturated (it processes 8
 * blocks per iteration). `out_W0[i]` and `tables[i]` receive gate `i`'s output
 * zero-label and two-ciphertext table.
 */
inline void garble_and_batch(const Label* a0, const Label* b0, Label delta, uint64_t base_id,
                             size_t n, Label* out_W0, HalfGateTable* tables) {
    if (n == 0) {
        return;
    }
    thread_local std::vector<Label> in, tw, h;
    in.resize(4 * n);
    tw.resize(4 * n);
    h.resize(4 * n);
    for (size_t i = 0; i < n; ++i) {
        Label a1 = a0[i] ^ delta;
        Label b1 = b0[i] ^ delta;
        Label j = tweak(2 * (base_id + i));
        Label j1 = tweak(2 * (base_id + i) + 1);
        in[4 * i + 0] = a0[i]; tw[4 * i + 0] = j;
        in[4 * i + 1] = a1;    tw[4 * i + 1] = j;
        in[4 * i + 2] = b0[i]; tw[4 * i + 2] = j1;
        in[4 * i + 3] = b1;    tw[4 * i + 3] = j1;
    }
    H_batch(in.data(), tw.data(), 4 * n, h.data());
    for (size_t i = 0; i < n; ++i) {
        Label HA0 = h[4 * i + 0];
        Label HA1 = h[4 * i + 1];
        Label HB0 = h[4 * i + 2];
        Label HB1 = h[4 * i + 3];
        uint8_t pa = lsb(a0[i]);
        uint8_t pb = lsb(b0[i]);
        Label tg = HA0 ^ HA1 ^ cond_delta(pb, delta);
        Label te = HB0 ^ HB1 ^ a0[i];
        tables[i].t_g = tg;
        tables[i].t_e = te;
        Label W_G0 = HA0 ^ cond_delta(pa, tg);
        Label W_E0 = HB0 ^ cond_delta(pb, te ^ a0[i]);
        out_W0[i] = W_G0 ^ W_E0;
    }
}

/**
 * @brief Evaluate `n` independent AND gates with contiguous ids
 * `[base_id, base_id + n)`. Batched counterpart of `evaluate_and`: the two
 * hashes per gate go through one pipelined `ecbEncBlocks` call.
 */
inline void evaluate_and_batch(const Label* Aa, const Label* Bb, const HalfGateTable* tables,
                               uint64_t base_id, size_t n, Label* out) {
    if (n == 0) {
        return;
    }
    thread_local std::vector<Label> in, tw, h;
    in.resize(2 * n);
    tw.resize(2 * n);
    h.resize(2 * n);
    for (size_t i = 0; i < n; ++i) {
        Label j = tweak(2 * (base_id + i));
        Label j1 = tweak(2 * (base_id + i) + 1);
        in[2 * i + 0] = Aa[i]; tw[2 * i + 0] = j;
        in[2 * i + 1] = Bb[i]; tw[2 * i + 1] = j1;
    }
    H_batch(in.data(), tw.data(), 2 * n, h.data());
    for (size_t i = 0; i < n; ++i) {
        Label HA = h[2 * i + 0];
        Label HB = h[2 * i + 1];
        uint8_t sa = lsb(Aa[i]);
        uint8_t sb = lsb(Bb[i]);
        Label W_G = HA ^ cond_delta(sa, tables[i].t_g);
        Label W_E = HB ^ cond_delta(sb, tables[i].t_e ^ Aa[i]);
        out[i] = W_G ^ W_E;
    }
}

}  // namespace cdough::yao
