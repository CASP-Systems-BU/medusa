#pragma once

#include <sodium.h>

#include <span>

#include "core/communication/communicator.h"

namespace cdough {

/**
 * @brief Wrapper around crypto_generichash
 *
 */
class Hash {
   private:
    crypto_generichash_state state;
    bool finalized = false;

   public:
    /**
     * @brief Keyless constructor
     *
     */
    Hash() {
        crypto_generichash_init(&state, NULL, 0, crypto_generichash_BYTES);
        // TODO: domain separation
    }

    /**
     * @brief Keyed constructor
     *
     */
    Hash(std::array<uint8_t, crypto_generichash_KEYBYTES>& k) {
        crypto_generichash_init(&state, k.data(), k.size(), crypto_generichash_BYTES);
    }

    /**
     * @brief Update with an arbitrary contiguous span<T>
     *
     * @tparam T
     * @param s
     * @return requires span<T> is trivially copyable (contiguous memory layout)
     */
    template <typename T>
        requires std::is_trivially_copyable_v<T>
    void update(std::span<T> s) {
        if (finalized) {
            throw std::logic_error("Cannot update finalized hash!");
        }

        const auto bytes = std::as_bytes(s);
        crypto_generichash_update(&state, reinterpret_cast<const unsigned char*>(bytes.data()),
                                  bytes.size());
    }

    /**
     * @brief Special overload for GF2E (4PC verifier protocol). Serialize & pass span to standard
     * method.
     *
     * @param s
     */
    void update(std::span<const NTL::GF2E> s) { update(serializeGF2E(s).span()); }

    /**
     * @brief Finalize this hash and get a byte-vector output. Hash object cannot be used again.
     *
     * @return cdough::Vector<uint8_t>
     */
    cdough::Vector<uint8_t> finalize() {
        finalized = true;

        cdough::Vector<uint8_t> v(crypto_generichash_BYTES);
        crypto_generichash_final(&state, v.data(), v.size());

        return v;
    }
};
}  // namespace cdough