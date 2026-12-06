/**
 * @file circuits.h
 * @brief Implementation of various boolean circuits
 *
 * (moved out of BSharedVector.h)
 *
 */
#pragma once

#include "core/containers/b_shared_vector.h"

namespace cdough::operators {
/**
 * @brief Alias for a unique pointer to a BSharedVector.
 *
 * @tparam S
 * @tparam E
 */
template <typename S, typename E, typename Eng>
using unique_B = std::unique_ptr<BSharedVector<S, E, Eng>>;

/**
 * Computes vectorized boolean addition using a ripple carry adder. We use a slightly
 * non-traditional circuit to achieve exactly \f$\ell - 1\f$ rounds of computation (where \f$\ell\f$
 * is the bitwidth of the shares), and bit packing, which achieves asymptotically optimal bandwidth
 * as the input vectors grow. Thus, in many cases, RCA is actually superior to PPA, since we are
 * usually not round-constrained.
 *
 * @param a
 * @param b
 * @param carry_in the carry-in bit. used for subtraction. default false.
 * @return A unique pointer to a new shared vector that contains boolean shares of the elementwise
 * additions
 */
template <typename Share, typename EVector, typename Engine>
static unique_B<Share, EVector, Engine> ripple_carry_adder(
    const BSharedVector<Share, EVector, Engine>& a, const BSharedVector<Share, EVector, Engine>& b,
    const bool carry_in) {
    static const size_t MAX_BITS_NUMBER = std::numeric_limits<std::make_unsigned_t<Share>>::digits;
    size_t compressed_size = math::div_ceil(a.size(), MAX_BITS_NUMBER);
    auto& engine = a.engine;

    // Compressed vectors
    BSharedVector<Share, EVector, Engine> carry_i(compressed_size, engine);
    auto sum = std::make_unique<BSharedVector<Share, EVector, Engine>>(a.size(), engine);

    auto a_xor_b = a ^ b;

#ifndef USE_OPTIMIZED_BIT_DECOMPOSITION_FOR_RCA
    BSharedVector<Share, EVector, Engine> a_xor_b_i(compressed_size, engine),
        a_i(compressed_size, engine);
#else
    // Precompute bit decompositions
    auto a_xor_b_i_ = a_xor_b->bit_decomposition();
    auto a_i_ = a.bit_decomposition();
#endif

    if (carry_in) {
        carry_i.inplace_invert();
    }

    for (int i = 0; i < MAX_BITS_NUMBER; ++i) {
#ifndef USE_OPTIMIZED_BIT_DECOMPOSITION_FOR_RCA
        a_xor_b_i.pack_from(a_xor_b, i);
        a_i.pack_from(a, i);
#else
        auto& a_xor_b_i = a_xor_b_i_[i];
        auto& a_i = a_i_[i];
#endif

        sum->unpack_from(a_xor_b_i ^ carry_i, i);

        // don't compute carry on the last round
        if (i == MAX_BITS_NUMBER - 1) {
            break;
        }

        // This is not the canonical full-adder: you can do it with one AND
        // + 1 OR inside the loop, along with an extra AND up front (a & b).
        // However, while XORs are expensive in hardware, they are cheap in
        // MPC, so we should do it this way, instead (only 1 AND)

        // Effectively computing the recurrence
        //   c_i = ((c_{i-1} ^ a_i) & axb_i) ^ a_i
        carry_i ^= a_i;
        carry_i &= a_xor_b_i;
        carry_i ^= a_i;
    }

    return sum;
}

/**
 * @brief A variant of ripple_carry_adder that only computes the most significant bit
 * of the sum. This is useful for comparisons, where we only care about the sign bit.
 *
 * Note: The output size is n/MAX_BITS_NUMBER.
 *
 * @param a The first BSharedVector operand.
 * @param b The second BSharedVector operand.
 * @param carry_in The carry-in bit. Used for subtraction. Default is false.
 *
 * @return A unique pointer to a new BSharedVector that contains boolean shares of the most
 * significant bits of the elementwise additions.
 */
template <typename Share, typename EVector, typename Engine>
static unique_B<Share, EVector, Engine> ripple_carry_adder_packed_sign(
    const BSharedVector<Share, EVector, Engine>& a, const BSharedVector<Share, EVector, Engine>& b,
    const bool carry_in) {
    static const size_t MAX_BITS_NUMBER = std::numeric_limits<std::make_unsigned_t<Share>>::digits;
    size_t compressed_size = math::div_ceil(a.size(), MAX_BITS_NUMBER);
    auto& engine = a.engine;

    // Compressed vectors
    BSharedVector<Share, EVector, Engine> carry_i(compressed_size, engine);

    auto a_xor_b = a ^ b;
    auto a_xor_b_i_ = a_xor_b->bit_decomposition();
    auto a_i_ = a.bit_decomposition();

    if (carry_in) {
        carry_i.inplace_invert();
    }

    for (int i = 0; i < MAX_BITS_NUMBER; ++i) {
        auto& a_xor_b_i = a_xor_b_i_[i];
        auto& a_i = a_i_[i];

        // don't compute carry on the last round
        if (i == MAX_BITS_NUMBER - 1) {
            return a_xor_b_i ^ carry_i;
        }

        // This is not the canonical full-adder: you can do it with one AND
        // + 1 OR inside the loop, along with an extra AND up front (a & b).
        // However, while XORs are expensive in hardware, they are cheap in
        // MPC, so we should do it this way, instead (only 1 AND)

        // Effectively computing the recurrence
        //   c_i = ((c_{i-1} ^ a_i) & axb_i) ^ a_i
        carry_i ^= a_i;
        carry_i &= a_xor_b_i;
        carry_i ^= a_i;
    }

    std::cerr << "Unreachable code in ripple_carry_adder_packed_sign\n";
    exit(1);
    return nullptr;
}

/**
 * @brief Implements a comparison circuit using ripple_carry_adder; i.e.,
 * via boolean subtraction. `a < b` implies `a - b < 0`, and we can check
 * `ltz()` for free with boolean shares. So, subtract the two inputs and
 * return (a secret sharing of) the sign bit.
 *
 * This runs a slightly optimized version of RCA, since we only need to compute
 * carries (no sum bits). In most cases it is a bit faster, but is not round
 * optimal.
 *
 * @param a
 * @param b
 * @return unique pointer to a BSharedVector
 */
template <typename S, typename E, typename Eng>
static unique_B<S, E, Eng> rca_compare(const BSharedVector<S, E, Eng>& a,
                                       const BSharedVector<S, E, Eng>& b) {
    auto& engine = a.engine;

    // compute a + (~b) + 1
    auto nb = ~b;

    static const size_t MAX_BITS_NUMBER = std::numeric_limits<std::make_unsigned_t<S>>::digits;
    size_t compressed_size = math::div_ceil(a.size(), MAX_BITS_NUMBER);

    // Compressed vectors
    BSharedVector<S, E, Eng> carry_i(compressed_size, engine);

    auto sum = std::make_unique<BSharedVector<S, E, Eng>>(a.size(), engine);

    auto a_xor_b = a ^ nb;

#ifndef USE_OPTIMIZED_BIT_DECOMPOSITION_FOR_RCA
    BSharedVector<S, E, Eng> a_xor_b_i(compressed_size, engine), a_i(compressed_size, engine);
#else
    // Precompute bit decompositions
    auto a_xor_b_i_ = a_xor_b->bit_decomposition();
    auto a_i_ = a.bit_decomposition();
#endif

    // "+ 1" for subtraction
    carry_i.inplace_invert();

    int i = 0;
    for (; i < MAX_BITS_NUMBER; ++i) {
#ifndef USE_OPTIMIZED_BIT_DECOMPOSITION_FOR_RCA
        a_xor_b_i.pack_from(a_xor_b, i);
#else
        auto& a_xor_b_i = a_xor_b_i_[i];
        auto& a_i = a_i_[i];
#endif
        // don't care about intermediate sum bits - no unpack!
        if (i == MAX_BITS_NUMBER - 1) {
            break;
        }

#ifndef USE_OPTIMIZED_BIT_DECOMPOSITION_FOR_RCA
        a_i.pack_from(a, i);
#endif

        // Only compute carry bits
        carry_i ^= a_i;
        carry_i &= a_xor_b_i;
        carry_i ^= a_i;
    }

#ifdef USE_OPTIMIZED_BIT_DECOMPOSITION_FOR_RCA
    auto& a_xor_b_i = a_xor_b_i_.back();
#endif

    carry_i ^= a_xor_b_i;

    // i == MBN - 1
    // now, actually compute "sum" - just the carry bit
    // unfortunate need to unpack into full width datatype; TODO: 1-bit
    // types
    sum->unpack_from(carry_i, i);
    return sum->ltz();
}

/**
 * Computes a prefix graph component for the parallel prefix adder.
 *
 * @tparam Share Share data type
 * @tparam EVector Share container type
 * @tparam Engine Secure computation engine type
 * @param x A pair containing the non-shifted generate and propagate vectors of x
 * @param y A pair containing the shifted generate and propagate vectors of y
 * @return A new pair containing the output generate and propagate vectors, respectively.
 */
template <typename S, typename E, typename Eng>
std::pair<BSharedVector<S, E, Eng>, BSharedVector<S, E, Eng>> prefix_sum(
    const std::pair<BSharedVector<S, E, Eng>, BSharedVector<S, E, Eng>>& x,
    const std::pair<BSharedVector<S, E, Eng>, BSharedVector<S, E, Eng>>& y) {
    auto [g_x, p_x] = x;
    auto [g_y, p_y] = y;

    p_y &= p_x;  // propagate
    g_y &= p_x;

    // g_x & (g_y & p_x)
    BSharedVector<S, E, Eng> gpg = g_x & g_y;

    // This expression is equivalent to
    // g' := gx ^ gx.px ^ gx.gy.px
    // p' := py.px
    return {g_x ^ g_y ^ gpg, p_y};
}

/**
 * Computes vectorized boolean addition using a parallel prefix adder (specifically, a Kogge-Stone
 * circuit).
 *
 * A prior version used the Sklansky circuit, which has half the bandwidth, but the bandwidth
 * savings don't matter here: we always compute over the full-width types. Additionally, the greater
 * fan-out of Sklansky had higher local compute overheads due to data movement.
 *
 * @param current the first BSharedVector
 * @param other the second BSharedVector
 * @param carry_in the carry bit (default false)
 * @return A unique pointer to a new shared vector that contains boolean
 * shares of the elementwise additions
 */
template <typename S, typename E, typename Eng>
unique_B<S, E, Eng> parallel_prefix_adder(const BSharedVector<S, E, Eng>& current,
                                          const BSharedVector<S, E, Eng>& other,
                                          const bool carry_in) {
    static const uint MAX_BITS_NUMBER = std::numeric_limits<std::make_unsigned_t<S>>::digits;
    static const uint LOG_MAX_BITS_NUMBER = std::bit_width(MAX_BITS_NUMBER - 1);
    auto& engine = current.engine;

    BSharedVector<S, E, Eng> p = current ^ other, g = current & other,
                             propagate(current.size(), engine);

    if (carry_in) {
        // Copy the LSB of p into a new variable.
        propagate = p;
        propagate.mask(1);

        // if carry, flip LSB of p
        // ... p := (c ^ o ^ 1)
        p = p ^ 1;

        // Compute "dot product" between the 3 operands.
        // g := (c & 1) ^ (o & 1) ^ (c & o)
        // but this is just an XOR over the LSBs.
        g ^= propagate;
    }

    propagate = p;

    BSharedVector<S, E, Eng> g_shift(p.size(), engine), p_shift(p.size(), engine);

    for (int i = 0; i < LOG_MAX_BITS_NUMBER; ++i) {
        g_shift.bit_left_shift(g, 1 << i);
        p_shift.bit_left_shift(p, 1 << i);

        std::tie(g, p) = prefix_sum<S, E, Eng>({g, p}, {g_shift, p_shift});
    }
    // reuse temporary: p = g << 1
    p.bit_left_shift(g, 1);
    return propagate ^ p;
}

/**
 * Same as parallel_prefix_adder, but also returns the per-bit carry-in vector
 * (carry[i] = carry into bit i; bit 0 is the input carry_in).
 *
 * Sum is propagate ^ carry; exposing the carry directly lets callers fuse downstream
 * boolean ops.
 */
template <typename S, typename E, typename Eng>
std::pair<unique_B<S, E, Eng>, unique_B<S, E, Eng>> parallel_prefix_adder_with_carry(
    const BSharedVector<S, E, Eng>& current, const BSharedVector<S, E, Eng>& other,
    const bool carry_in) {
    static const uint MAX_BITS_NUMBER = std::numeric_limits<std::make_unsigned_t<S>>::digits;
    static const uint LOG_MAX_BITS_NUMBER = std::bit_width(MAX_BITS_NUMBER - 1);
    auto& engine = current.engine;

    BSharedVector<S, E, Eng> p = current ^ other, g = current & other,
                             propagate(current.size(), engine);

    if (carry_in) {
        propagate = p;
        propagate.mask(1);
        p = p ^ 1;
        g ^= propagate;
    }

    propagate = p;

    BSharedVector<S, E, Eng> g_shift(p.size(), engine), p_shift(p.size(), engine);

    for (int i = 0; i < LOG_MAX_BITS_NUMBER; ++i) {
        g_shift.bit_left_shift(g, 1 << i);
        p_shift.bit_left_shift(p, 1 << i);

        std::tie(g, p) = prefix_sum<S, E, Eng>({g, p}, {g_shift, p_shift});
    }

    auto carry = std::make_unique<BSharedVector<S, E, Eng>>(current.size(), engine);
    carry->bit_left_shift(g, 1);
    if (carry_in) {
        *carry = *(*carry ^ 1);
    }
    auto sum = propagate ^ *carry;
    return {std::move(sum), std::move(carry)};
}

/**
 * @brief Internal equals comparison equivalent to `bit_same` but using a linear
 * approach. Operates linearly by ANDing together the NXOR of *this and other. The two
 * inputs are used as temporary storage. Results returned by reference to shared vectors
 * passed as arguments.
 *
 * @param current
 * @param other
 * @param eq_bits output containing the equality result
 * @param gt_bits output containing the greater-than result.
 */
template <typename S, typename E, typename Eng>
static void linear_compare(const BSharedVector<S, E, Eng>& current,
                           const BSharedVector<S, E, Eng>& other, BSharedVector<S, E, Eng>& eq_bits,
                           BSharedVector<S, E, Eng>& gt_bits) {
    auto& engine = current.engine;
    const size_t size = current.size();
    assert(size == other.size());

    // Number of bits in the share representation
    const size_t MAX_BITS_NUMBER = std::numeric_limits<std::make_unsigned_t<S>>::digits;

    auto compressed_size = math::div_ceil(size, MAX_BITS_NUMBER);
    BSharedVector<S, E, Eng> b1(compressed_size, engine), b2(compressed_size, engine),
        r(compressed_size, engine);

    auto t = current ^ other;
    for (int i = MAX_BITS_NUMBER - 1; i >= 0; i--) {
        b1.pack_from(t, i);
        b1.inplace_invert();

        if (i == MAX_BITS_NUMBER - 1)
            r = b1;
        else
            r &= b1;

        eq_bits.unpack_from(r, i);
    }

    gt_bits.bit_arithmetic_right_shift(eq_bits, 1);
    gt_bits ^= eq_bits;
    gt_bits &= current;
    // inner expr is ((eq_bits >> 1) ^ eq_bits) & (*this))
    gt_bits.bit_xor(gt_bits);

    // If the shares are signed numbers, we need to treat the sign bits differently
    if (std::is_signed<S>::value) {
        // Extract MSB (sign bit), compressed
        b1.pack_from(current, MAX_BITS_NUMBER - 1);
        b2.pack_from(other, MAX_BITS_NUMBER - 1);

        // Extract LSB from above
        r.pack_from(gt_bits, 0);

        // Update greater bits: `this` is greater than `other` iff the
        // signs are different and `other` is negative, otherwise keep
        // the existing greater bits
        r ^= b2;
        b2 ^= b1;
        b2 |= r;
        b1 ^= b2;  // result is actually in s1, not r

        // Decompress result
        gt_bits.unpack_from(b1, 0);
    }

    eq_bits.mask(1);
    gt_bits.mask(1);
}
}  // namespace cdough::operators

// Out-of-line definitions for BSharedVector member circuits.

/**
 * @brief Internal greater-than and equals comparison. Equality is required for greater than,
 * and sorting requires both results, so fuse them here. Primarily calls down to the `bit_same`
 * subroutine, with some additional handling for the sign of the inputs. The two inputs are used
 * as temporary storage. Results returned by reference to shared vectors passed as arguments.
 *
 * @param other
 * @param eq_bits output containing the equality result
 * @param gt_bits output containing the greater-than result.
 */
template <typename T, typename E, typename Eng>
void cdough::BSharedVector<T, E, Eng>::_compare(const cdough::BSharedVector<T, E, Eng>& other,
                                                cdough::BSharedVector<T, E, Eng>& eq_bits,
                                                cdough::BSharedVector<T, E, Eng>& gt_bits) const {
    auto& engine = this->engine;
    const size_t size = this->size();
    assert(size == other.size());

    if constexpr (CONFIDENTIAL_1PC) {
        // In Confidential 1PC, "shares" are plaintext values, so we can use direct comparison - no
        // need for a circuit.

        using B = cdough::BSharedVector<T, E, Eng>;

        gt_bits = B(this->asContainer() > other.asContainer(), engine);
        eq_bits = B(this->asContainer() == other.asContainer(), engine);

        return;
    }

    // Number of bits in the share representation
    const size_t MAX_BITS_NUMBER = std::numeric_limits<std::make_unsigned_t<T>>::digits;

    auto compressed_size = math::div_ceil(size, MAX_BITS_NUMBER);

    // Compute same-bits prefix. Use eq_bits as temp storage, then copy
    // result in.
    eq_bits = this->bit_same(other, eq_bits);

    // If MSBs are different, `this` is greater than `other` iff the
    // MSB of `this` is set, else if MSBs are the same and the second
    // MSBs are not, then `this` is greater than `other` iff the second
    // MSB of `this` is set, else...
    //
    // The plaintext value of xEdgeBit will either be all zeros, or have
    // a one somewhere, but the secret-shared values will be random.
    // This is basically a distributed point function.
    // XOR bits to get the single-bit result
    gt_bits.bit_arithmetic_right_shift(eq_bits, 1);
    gt_bits ^= eq_bits;
    gt_bits &= *this;
    // inner expr is ((eq_bits >> 1) ^ eq_bits) & (*this))
    gt_bits.bit_xor(gt_bits);

    // If the shares are signed numbers, we need to treat the sign bits differently
    if (std::is_signed<T>::value) {
        BSharedVector<T, E, Eng> s1(compressed_size, engine), s2(compressed_size, engine),
            r(compressed_size, engine);

        // Extract MSB (sign bit), compressed
        s1.pack_from(*this, MAX_BITS_NUMBER - 1);
        s2.pack_from(other, MAX_BITS_NUMBER - 1);

        // Extract LSB from above
        r.pack_from(gt_bits, 0);

        // Update greater bits: `this` is greater than `other` iff the
        // signs are different and `other` is negative, otherwise keep
        // the existing greater bits

        // Original expression:
        //   diffs = s1 ^ s2
        //   r = (diffs & s2) ^ (!diffs & r)
        // Equivalent expression with one fewer AND:
        //  r = s1 ^ ((s1 ^ s2) | (s2 ^ r));
        // Below: same thing, using compound assignment

        r ^= s2;
        s2 ^= s1;
        s2 |= r;
        s1 ^= s2;  // result is actually in s1, not r

        // Decompress result
        gt_bits.unpack_from(s1, 0);
    }

    eq_bits.mask(1);
    gt_bits.mask(1);
}

/**
 * @brief Binary division using non-restoring algorithm.
 *
 * See: https://en.wikipedia.org/wiki/Division_algorithm for more.
 *
 * For now, only works for <= 64 bit ints, since we need twice as many
 * bits to implement the algorithm.
 *
 * Complexity is \f$\ell\times\f$ the complexity of boolean addition.
 *
 * @param other
 * @return std::unique_ptr<BSharedVector>
 */
template <typename T, typename E, typename Eng>
inline std::unique_ptr<cdough::BSharedVector<T, E, Eng>>
cdough::BSharedVector<T, E, Eng>::operator/(const cdough::BSharedVector<T, E, Eng>& other) const {
    // Division is not supported for 128-bit types (no 256-bit type exists for intermediate values)
    if constexpr (std::is_same_v<T, __int128_t> || std::is_same_v<T, __uint128_t>) {
        std::cerr << "Error: Division operator is not supported for 128-bit integer types."
                  << std::endl;
        exit(-1);
    } else {
        auto& engine = this->engine;

        /* The data type of intermediate values. Eventually, this could be
         * dynamically generated (i.e., for int8_t BSharedVector, use
         * int16_t intermediates).
         */
        using T2 = DoubleWidth<T>::type;

        /* The EVector type (this should mirror the current EVector type,
         * just with a larger base datatype T.)
         */
        using E2 = typename Eng::template GenericInnerContainer<T2>;

        auto size = this->size();

#ifdef INSTRUMENT_TABLES
        single_cout("[PRIV_DIV] n=" << size);
#endif

        BSharedVector<T2, E2, Eng> r(size, engine);
        r = *this;

        // Must do this in 3 steps to force larger types
        BSharedVector<T2, E2, Eng> d(size, engine);
        d = other;
        d <<= BSharedVector<T, E, Eng>::MAX_BITS_NUMBER;

        BSharedVector<T2, E2, Eng> q(size, engine);

        BSharedVector<T2, E2, Eng> c(size, engine);

        BSharedVector<T2, E2, Eng> neg_d = -d;

        for (int i = BSharedVector<T, E, Eng>::MAX_BITS_NUMBER - 1; i >= 0; i--) {
            // c := r >= 0
            c = !r.ltz();

            /* 1 bit of the division, q(i). Instead of indexing, use
             * bitshift to get bit `c` to the `i`th location.
             *
             * If r >= 0 (c == 1), q(i) := 1
             * Otherwise (c == 0), q(i) := 0
             */
            q ^= c << i;

#ifdef DEBUG_DIVISION
            single_cout_nonl(VAR(i) << "r ");
            print(r.open());
            single_cout_nonl("q ");
            print(q.open());
            single_cout_nonl("c ");
            print(c.open());
#endif

            /* Update r. We multiply by 2 (`r << 1`) and then either add or
             * subtract d, based on the sign of r.
             *
             * If c == 1, subtract d.
             * If c == 0, add d.
             *
             * Implement the above with multiplex.
             */
            r = (r << 1) + operators::multiplex(c, d, neg_d);
        }

        /* Perform final correction. At this point, we don't actually have
         * a real binary string: `0` bits represent -1. The expression
         * `q -= ~q` corrects this.
         *
         * Then, adjust the parity of q: at this stage, q is always odd. If
         * r is negative (`r.ltz() == 1`), we subtract 1.
         *
         */
        q -= (~q) + r.ltz();

        // Reassign to the base type
        auto res = std::make_unique<BSharedVector<T, E, Eng>>(size, engine);
        *res = q;

        return res;
    }
}
