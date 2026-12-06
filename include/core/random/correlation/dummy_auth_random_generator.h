#pragma once

#include <stdlib.h>

#include <limits>
#include <numeric>
#include <variant>

#include "core/containers/e_vector.h"
#include "core/random/correlation/corr_counters.h"
#include "correlation_generator.h"
#include "debug/cdough_debug.h"
#include "profiling/stopwatch.h"

using namespace cdough::benchmarking;

namespace cdough::random {

namespace testing {
    /**
     * Open additive shares across all parties.
     * @param shares The local shares to open.
     * @param pID The party ID.
     * @param pNum The number of parties.
     * @param communicator The communicator for exchanging shares.
     * @return The opened values.
     */
    template <typename T>
    cdough::Vector<T> OpenAdditiveShares(const cdough::Vector<T>& shares, const cdough::PartyID pID,
                                         int pNum, Communicator* communicator) {
        // Party Information
        auto othersCount = pNum - 1;

        // For 1PC, no other parties, so just return shares
        if (othersCount <= 0) {
            return shares;
        }

        auto size = shares.size();

        std::vector<Vector<T>> sharesLocal;
        std::vector<Vector<T>> sharesRemote;
        std::vector<cdough::PartyID> toPartyIDs;
        std::vector<cdough::PartyID> fromPartyIDs;

        for (int i = 0; i < othersCount; ++i) {
            sharesLocal.push_back(shares);
            sharesRemote.push_back(Vector<T>(size));
            toPartyIDs.push_back(i + 1);
            fromPartyIDs.push_back(-i - 1);
        }

        // Exchanging the shares
        communicator->exchangeShares(sharesLocal, sharesRemote, toPartyIDs, fromPartyIDs);

        // Opening the shares
        Vector<T> opened(size);
        for (int i = 0; i < othersCount; ++i) {
            opened += sharesRemote[i];
        }

        // Adding the local shares
        opened += sharesLocal[0];

        return opened;
    }

    /**
     * Open a single additive share across all parties.
     * @param share The local share to open.
     * @param pID The party ID.
     * @param pNum The number of parties.
     * @param communicator The communicator for exchanging shares.
     * @return The opened value.
     */
    template <typename T>
    T OpenAdditiveShare(const T& share, const cdough::PartyID pID, int pNum,
                        Communicator* communicator) {
        Vector<T> shares(1);
        shares[0] = share;
        auto sharesOpened = OpenAdditiveShares(shares, pID, pNum, communicator);
        return sharesOpened[0];
    }
}  // namespace testing

/**
 * @brief Base class for authenticated random generators.
 *
 * @tparam T The data type for the authenticated values
 * @tparam TensorT The tensor type for holding authenticated values
 */
template <typename T, typename TensorT>
class AuthRandomGeneratorBase : public CorrelationGenerator<TensorT> {
    using tensor_t = TensorT;

   public:
    /**
     * Constructor for the base class.
     * @param rank The rank of this party.
     */
    AuthRandomGeneratorBase(PartyID rank) : CorrelationGenerator<TensorT>(rank) {}

    virtual ~AuthRandomGeneratorBase() = default;

    /**
     * Generate authenticated random values.
     * @param n The number of values to generate.
     * @return A tensor containing values and their MACs.
     */
    virtual tensor_t getNext(const size_t n) = 0;

    /**
     * Generate authenticated random values along with their opened values.
     * Ideally this returns authenticated random numbers of size `k` bits.
     *
     * @param n The number of values to generate.
     * @param inputParty The party that will receive the opened values.
     * @return A pair containing a tensor of authenticated values and a vector of opened values.
     */
    virtual std::pair<tensor_t, Vector<T>> getNextMask(const size_t n,
                                                       const PartyID inputParty) = 0;

    /**
     * Generate `bit_length` authenticated random single-bit shares, each holding `n`
     * elements. The i-th returned tensor is a secret sharing of `n` uniformly random bits.
     * Their arithmetic composition (sum of bit_i * 2^i) forms an edaBit. Default: unsupported.
     *
     * @param n The number of elements per bit position.
     * @param bit_length The number of bit positions to generate.
     * @return A vector of `bit_length` authenticated single-bit tensors.
     */
    virtual std::vector<tensor_t> getNextEdaBits(const size_t n, const size_t bit_length) {
        throw std::runtime_error("getNextEdaBits() not supported by this generator");
    }

    /**
     * SPDZ2k half of the daBits / edaBits that bridge this protocol and authenticated garbling.
     *
     * The other half of each correlation is a wire whose authenticated mask the garbling
     * dealer drew (`DummyAuthGarblingGen::next_random`); `clear` holds those masks' values, so
     * this returns an authenticated sharing of the *same* bits under the SPDZ2k MAC key. When
     * `high_shift >= 0`, the dealer also adds `2^high_shift * rho` for a fresh random `rho`
     * that has no garbled counterpart (the top `s` bits of an edaBit word, which hide the
     * opened difference above bit `k`). Default: unsupported.
     *
     * @param clear The correlated values, known to the dealer.
     * @param high_shift Where the random high part starts, or -1 for none.
     */
    virtual tensor_t getNextFromClear(const Vector<T>& clear, int high_shift = -1) {
        throw std::runtime_error("getNextFromClear() not supported by this generator");
    }

    /**
     * Verify the authenticated values are correct.
     * @param bt The authenticated values to verify.
     */
    virtual void assertCorrelated(const tensor_t& bt) = 0;
};

/**
 * @brief Dummy generator for authenticated random numbers.
 *
 * Generates authenticated random numbers insecurely for testing purposes.
 * Takes a party key share [key]_i and generates ([x]_i, [x*key]_i).
 * Works for any number of parties.
 *
 * @tparam T The data type for the authenticated values
 * @tparam TensorT The tensor type for holding authenticated values
 */
template <typename T, typename TensorT>
class DummyAuthRandomGenerator : public AuthRandomGeneratorBase<T, TensorT> {
    // Authunticated random numbers are represented as two vectors.
    // If we have an `EVector<T, 2> x`, a Vector will hold
    // the secret share of the data inside x(0).
    // The othe vector x(1) will hold a secret share of the mac.
    // Each of the vectors is of `k+s` bits where k is the number of
    // bits for the data and s is the number of bits for the mask (i.e. security parameter).
    using tensor_t = TensorT;

   public:
    /**
     * Constructor for the dummy authenticated random generator.
     * @param partiesNum The number of parties.
     * @param keyShare The key share for this party.
     * @param rank The rank of this party.
     * @param localPRG The local PRG for generating randomness.
     * @param zeroSharingGenerator The zero sharing generator.
     * @param comm The communicator for this party.
     */
    DummyAuthRandomGenerator(int partiesNum, const T& keyShare, PartyID rank,
                             std::shared_ptr<CommonPRG> localPRG,
                             std::shared_ptr<ZeroSharingGenerator> zeroSharingGenerator,
                             Communicator* comm)
        : AuthRandomGeneratorBase<T, TensorT>(rank),
          partiesNum_(partiesNum),
          keyShare_(keyShare),
          key_(keyShare),
          localPRG_(localPRG),
          zeroSharingGenerator_(zeroSharingGenerator),
          comm_(comm) {
        std::vector<Vector<T>> keyLocalShares;
        std::vector<Vector<T>> keyRemoteShare;
        std::vector<cdough::PartyID> toPartyIDs;
        std::vector<cdough::PartyID> fromPartyIDs;

        for (int i = 0; i < partiesNum_ - 1; ++i) {
            // Initialize the key
            Vector<T> localShareVec(1);
            localShareVec[0] = keyShare;
            keyLocalShares.push_back(localShareVec);
            keyRemoteShare.push_back(Vector<T>(1));
            toPartyIDs.push_back(i + 1);
            fromPartyIDs.push_back(-i - 1);
        }

        // exchange the key shares
        comm->exchangeShares(keyLocalShares, keyRemoteShare, toPartyIDs, fromPartyIDs);

        // sum the shares
        for (int i = 0; i < partiesNum_ - 1; ++i) {
            key_ += keyRemoteShare[i][0];
        }
    }

    /**
     * Generate dummy authenticated random numbers.
     * @param n The number of authenticated values to generate.
     * @return A tensor containing the values and their MACs.
     */
    tensor_t getNext(const size_t n) override {
        CDOUGH_CORR_ADD(auth_randoms, n);
        // secret shares and their MACs
        Vector<T> a(n), am(n);

        // Generate Random Numbers
        zeroSharingGenerator_->getNextArithmetic(a);
        zeroSharingGenerator_->getNextArithmetic(am);

        if (this->rank == 0) {
            // Generate Opened Random Numbers
            Vector<T> a_opened(n);
            localPRG_->getNext(a_opened);

            // Adjust secret shares for data and MACs
            a += a_opened;
            am += a_opened * key_;
        }

        return std::vector({a, am});
    }

    /**
     * Generate dummy authenticated random numbers along with their opened values.
     *
     * @param n The number of authenticated values to generate.
     * @param inputParty The party that will receive the opened values.
     * @return A pair containing a tensor of authenticated values and a vector of opened values.
     */
    std::pair<tensor_t, Vector<T>> getNextMask(const size_t n, const PartyID inputParty) override {
        CDOUGH_CORR_ADD(auth_masks, n);
        // secret shares and their MACs
        Vector<T> a(n), am(n), a_opened(n);

        // Generate Random Numbers
        zeroSharingGenerator_->getNextArithmetic(a);
        zeroSharingGenerator_->getNextArithmetic(am);

        if (this->rank == inputParty) {
            // Generate Opened Random Numbers
            localPRG_->getNext(a_opened);

            // Adjust secret shares for data and MACs
            a += a_opened;
            am += a_opened * key_;
            std::pair<tensor_t, Vector<T>>(std::vector({a, am}), a_opened);
        }

        return std::pair<tensor_t, Vector<T>>(std::vector({a, am}), a_opened);
    }

    /**
     * Generate `bit_length` authenticated random single-bit shares (insecure/dummy).
     * Party 0 samples the plaintext bits and injects them (and their MACs) into an
     * additive-zero sharing, so the shares sum to a random bit with MAC `bit * key`.
     */
    std::vector<tensor_t> getNextEdaBits(const size_t n, const size_t bit_length) override {
        CDOUGH_CORR_ADD(edabits, n);
        CDOUGH_CORR_ADD(edabit_bits, n * bit_length);
        std::vector<tensor_t> bits;
        bits.reserve(bit_length);
        for (size_t i = 0; i < bit_length; ++i) {
            Vector<T> a(n), am(n);
            zeroSharingGenerator_->getNextArithmetic(a);
            zeroSharingGenerator_->getNextArithmetic(am);

            if (this->rank == 0) {
                // Sample uniformly random bits and authenticate with the full key.
                Vector<T> b(n);
                localPRG_->getNext(b);
                b = b & 1;
                a += b;
                am += b * key_;
            }

            bits.push_back(tensor_t(std::vector<Vector<T>>{a, am}));
        }
        return bits;
    }

    /**
     * SPDZ2k half of daBits / edaBits (insecure/dummy). Like the garbling dealer, this one
     * knows the correlated values: party 0 injects them (and their MACs) into an additive-zero
     * sharing, plus a random high part when asked, so the shares sum to `clear + 2^high_shift
     * * rho` with MAC under the full key. Every party passes the same length; only party 0's
     * `clear` is read.
     */
    tensor_t getNextFromClear(const Vector<T>& clear, int high_shift = -1) override {
        const size_t n = clear.size();
        CDOUGH_CORR_ADD(dabits, n);
        Vector<T> a(n), am(n);
        zeroSharingGenerator_->getNextArithmetic(a);
        zeroSharingGenerator_->getNextArithmetic(am);

        if (this->rank == 0) {
            Vector<T> v(n);
            for (size_t i = 0; i < n; ++i) v[i] = clear[i];
            if (high_shift >= 0 &&
                high_shift < std::numeric_limits<std::make_unsigned_t<T>>::digits) {
                Vector<T> rho(n);
                localPRG_->getNext(rho);
                for (size_t i = 0; i < n; ++i) {
                    v[i] +=
                        static_cast<T>(static_cast<std::make_unsigned_t<T>>(rho[i]) << high_shift);
                }
            }
            a += v;
            am += v * key_;
        }

        return tensor_t(std::vector<Vector<T>>{a, am});
    }

    /**
     * Verify that the authenticated values are correct.
     * @param a The authenticated values to verify.
     */
    void assertCorrelated(const tensor_t& a) override {
        auto size = a.size();

        // Opening the shares and MACS
        auto a_opened =
            testing::OpenAdditiveShares(a(0), this->rank, this->partiesNum_, this->comm_);
        auto am_opened =
            testing::OpenAdditiveShares(a(1), this->rank, this->partiesNum_, this->comm_);

        // Opening the key
        auto keyOpened =
            testing::OpenAdditiveShare(keyShare_, this->rank, this->partiesNum_, this->comm_);

        // Calculating the MACs
        auto am_calculated = a_opened * keyOpened;

        // Asserting that the MACs are correct
        assert(am_opened.same_as(am_calculated));

        // Asserting that the result is not zero
        bool allNotZero = false;
        for (int i = 0; i < size; ++i) {
            if (a_opened[i] != 0) {
                allNotZero = true;
                break;
            }
        }
        assert(allNotZero);
        assert(keyOpened != 0);

        return /* true */;
    }

   private:
    const int partiesNum_;
    const T keyShare_;
    T key_;

    std::shared_ptr<cdough::random::ZeroSharingGenerator> zeroSharingGenerator_;
    std::shared_ptr<CommonPRG> localPRG_;
    Communicator* comm_;
};

/**
 * @brief Authenticated random generator that outputs zeros.
 *
 * Used for testing where authenticated zero values are needed.
 *
 * @tparam T The data type for the authenticated values
 * @tparam TensorT The tensor type for holding authenticated values
 */
template <typename T, typename TensorT>
class ZeroAuthRandomGenerator : public AuthRandomGeneratorBase<T, TensorT> {
    using tensor_t = TensorT;

   public:
    /**
     * Constructor for the zero authenticated random generator.
     * @param rank The rank of this party.
     */
    ZeroAuthRandomGenerator(PartyID rank) : AuthRandomGeneratorBase<T, TensorT>(rank) {}

    /**
     * Generate zero authenticated values.
     * @param n The number of zero values to generate.
     * @return A tensor containing zero values and zero MACs.
     */
    tensor_t getNext(const size_t n) override {
        CDOUGH_CORR_ADD(auth_randoms, n);
        // secret shares and their MACs
        Vector<T> a(n), am(n);
        return std::vector({a, am});
    }

    /**
     * Generate zero authenticated values along with their opened values.
     * @param n The number of zero values to generate.
     * @param inputParty The party that will receive the opened values.
     * @return A pair containing a tensor of zero authenticated values and a vector of zero opened
     */
    std::pair<tensor_t, Vector<T>> getNextMask(const size_t n, const PartyID inputParty) override {
        CDOUGH_CORR_ADD(auth_masks, n);
        // secret shares and their MACs + the data in the clear
        Vector<T> a(n), am(n), a_opened(n);
        return std::pair<tensor_t, Vector<T>>(std::vector({a, am}), a_opened);
    }

    std::vector<tensor_t> getNextEdaBits(const size_t n, const size_t bit_length) override {
        CDOUGH_CORR_ADD(edabits, n);
        CDOUGH_CORR_ADD(edabit_bits, n * bit_length);
        std::vector<tensor_t> bits;
        bits.reserve(bit_length);
        for (size_t i = 0; i < bit_length; ++i) {
            Vector<T> a(n), am(n);
            bits.push_back(tensor_t(std::vector<Vector<T>>{a, am}));
        }
        return bits;
    }

    /**
     * Verify that all values are zero.
     * @param a The authenticated values to verify.
     */
    void assertCorrelated(const tensor_t& a) override {
        assert(a(0).size() == a(1).size());
        for (int i = 0; i < a(0).size(); ++i) {
            assert(a(0)[i] == 0);
            assert(a(1)[i] == 0);
        }
        return /* true */;
    }
};
}  // namespace cdough::random
