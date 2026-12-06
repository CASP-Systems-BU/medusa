#pragma once

#include <cryptoTools/Crypto/AES.h>

#include <cstddef>
#include <vector>

namespace cdough::yao {

using Label = oc::block;

/**
 * @brief Linear orthomorphism on GF(2)^128 over the two 64-bit halves of a
 * label: swap the halves, then XOR the original high half back, i.e.
 * sigma(lo, hi) = (hi, lo ^ hi). Both sigma and (sigma ^ identity) are
 * bijections.
 */
inline Label sigma(Label x) {
    return x.shuffle_epi32<0b01001110>() ^ (x & oc::toBlock(0xFFFFFFFFFFFFFFFFull, 0ull));
}

/**
 * @brief Fixed-key AES tweakable circular-correlation-robust (TCCR) hash:
 * H(x, j) = pi(sigma(x) XOR j) XOR sigma(x), where pi is AES under a fixed
 * public key.
 *
 * @param x  128-bit input label.
 * @param j  128-bit tweak (e.g. unique gate index).
 * @return   128-bit hash output.
 */
inline Label H(Label x, Label j) {
    Label s = sigma(x);
    Label t = s ^ j;
    return oc::mAesFixedKey.ecbEncBlock(t) ^ s;
}

/**
 * @brief Batched TCCR hash: for k in [0, n), out[k] = H(in[k], tweaks[k]).
 * The n permutation calls are gathered into one pipelined ecbEncBlocks so
 * AES-NI stays saturated (it processes 8 blocks per iteration). `out` must not
 * alias `in` or `tweaks`.
 *
 * @param in      n input labels.
 * @param tweaks  n tweaks, one per input.
 * @param n       number of hashes.
 * @param out     n output labels (written).
 */
inline void H_batch(const Label* in, const Label* tweaks, size_t n, Label* out) {
    if (n == 0) {
        return;
    }
    // s[k] = sigma(in[k]) is both the permutation input (after XOR tweak) and
    // the feed-forward term, so keep it around for the second pass.
    thread_local std::vector<Label> s, t;
    s.resize(n);
    t.resize(n);
    for (size_t k = 0; k < n; ++k) {
        s[k] = sigma(in[k]);
        t[k] = s[k] ^ tweaks[k];
    }
    oc::mAesFixedKey.ecbEncBlocks(t.data(), n, out);
    for (size_t k = 0; k < n; ++k) {
        out[k] = out[k] ^ s[k];
    }
}

// Build a 128-bit tweak from a 64-bit integer gate index.
inline Label tweak(uint64_t j) { return oc::toBlock(j); }

}  // namespace cdough::yao
