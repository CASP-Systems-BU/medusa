#pragma once

#include "core/random/correlation/corr_counters.h"

// The input OT is real whenever libOTe is linked, independently of how the Beaver triples are
// produced (TRIPLES=DUMMY|ZERO|REAL): CMake defines USE_LIBOTE_INPUT_OT for every Yao build
// (PROTOCOL=2, 5) unless configured with -DINPUT_OT=INSECURE.
#if defined(USE_LIBOTE) || defined(USE_LIBOTE_INPUT_OT)
#define CDOUGH_INPUT_OT_LIBOTE 1
#include "backend/common/libote_io.h"
#include "coproto/Socket/AsioSocket.h"
#include "libOTe/TwoChooseOne/OTExtInterface.h"
#include "libOTe/TwoChooseOne/SoftSpokenOT/SoftSpokenMalOtExt.h"
#include "libOTe/TwoChooseOne/SoftSpokenOT/SoftSpokenShOtExt.h"
#include "libOTe/config.h"
#else
#warning "Yao input OT is the INSECURE fallback (sends both labels); link libOTe for a real OT"
#endif

#include <cassert>
#include <cstdint>
#include <iostream>
#include <utility>
#include <vector>

#include "constants.h"
#include "core/protocols/yao_gc/garble_context.h"
#include "core/protocols/yao_gc/half_gates.h"
#include "core/random/correlation/silent_ot.h"

namespace cdough::yao {

const int YAO_INPUT_OT_BASE_PORT = SILENT_OT_BASE_PORT + (MAX_POSSIBLE_THREADS * 16);

/**
 * @brief Batched 1-of-2 chosen-message OT helper for the Yao input path,
 * used by `secret_share_y(v, data_party=1)` and by `b2y`. With libOTe linked
 * (the default for every Yao build, independent of TRIPLES) it derandomizes
 * libOTe's SoftSpoken random OT into chosen-message OT over 128-bit labels:
 * the semi-honest extension for semi-honest garbling, and the malicious one
 * (whose consistency check stops a malicious receiver from learning both
 * messages, and with them the garbler's delta) for authenticated garbling.
 * Built with -DINPUT_OT=INSECURE it falls back to sending both messages,
 * which is for local debugging only and announces itself at startup.
 */
class YaoInputOTGenerator {
   public:
    GarbleContext& ctx;
    size_t batched_call_count = 0;

#ifdef CDOUGH_INPUT_OT_LIBOTE
    oc::Socket sock;
    std::unique_ptr<oc::OtExtReceiver> recv;
    std::unique_ptr<oc::OtExtSender> send;
#endif

    explicit YaoInputOTGenerator(GarbleContext& c) : ctx(c) {
#ifdef CDOUGH_INPUT_OT_LIBOTE
        bool isServer = (ctx.party == 0);
        int port = YAO_INPUT_OT_BASE_PORT;
        // The io context is normally started by rand_setup; the thread count only matters if
        // this is the first use.
        auto& ioc = cdough::libote_io::libOTeContext::get_ioc(1);
        auto addr = ctx.comm->host_prefix + ":" + std::to_string(port);
        sock = oc::cp::asioConnect(addr, isServer, ioc);
        // P0 (the garbler) sends the label pairs, so it is the OT sender; P1 the receiver.
        if (isServer) {
            if (ctx.malicious) {
                send = std::make_unique<oc::SoftSpokenMalOtSender>();
            } else {
                send = std::make_unique<oc::SoftSpokenShOtSender<>>();
            }
        } else {
            if (ctx.malicious) {
                recv = std::make_unique<oc::SoftSpokenMalOtReceiver>();
            } else {
                recv = std::make_unique<oc::SoftSpokenShOtReceiver<>>();
            }
        }
#else
        if (ctx.party == 0) {
            std::cerr << "[CryptDough] WARNING: Yao input OT is the INSECURE fallback "
                         "(configured with INPUT_OT=INSECURE); do not use for measurements.\n";
        }
#endif
    }

    /**
     * @brief P0 inputs `(M0[i], M1[i])`; P1 inputs `choice[i]`; P1 receives
     * `M_{choice[i]}[i]`. One batched call regardless of input length.
     */
    std::vector<Label> batched_chosen_ot(const std::vector<Label>& M0, const std::vector<Label>& M1,
                                         const std::vector<uint8_t>& choice) {
        ++batched_call_count;
        size_t n = (ctx.party == 0) ? M0.size() : choice.size();
        CDOUGH_CORR_ADD(ot_chosen, n);

#ifdef CDOUGH_INPUT_OT_LIBOTE
        // Derandomize: sender gets random (m0, m1); receiver gets random b' and m_{b'}.
        // Receiver sends d = b' ^ choice; sender ships
        // (M0 ^ m_d, M1 ^ m_{d^1}); receiver recovers M_choice.
        if (ctx.party == 0) {
            assert(M0.size() == M1.size());
            oc::AlignedUnVector<std::array<oc::block, 2>> rand(n);
            oc::cp::sync_wait(send->send(rand, ctx.prng, sock));
            oc::cp::sync_wait(sock.flush());

            // Receive the receiver's randomization mask d.
            cdough::Vector<int64_t> d_payload(n);
            ctx.comm->receiveShares(d_payload, -1);

            std::vector<Label> wrap(2 * n);
            for (size_t i = 0; i < n; ++i) {
                uint8_t d = static_cast<uint8_t>(d_payload[i] & 1);
                wrap[2 * i] = M0[i] ^ rand[i][d];
                wrap[2 * i + 1] = M1[i] ^ rand[i][d ^ 1];
            }
            ctx.send_labels(wrap, 1);
            return {};
        }

        oc::BitVector b_rand(n);
        b_rand.randomize(ctx.prng);
        oc::AlignedUnVector<oc::block> rand_msg(n);
        oc::cp::sync_wait(recv->receive(b_rand, rand_msg, ctx.prng, sock));
        oc::cp::sync_wait(sock.flush());

        // Send d = b_rand ^ choice back to sender.
        cdough::Vector<int64_t> d_payload(n);
        for (size_t i = 0; i < n; ++i) {
            d_payload[i] = static_cast<int64_t>(b_rand[i] ^ (choice[i] & 1u));
        }
        ctx.comm->sendShares(d_payload, 1);

        auto wrap = ctx.recv_labels(2 * n, 0);
        std::vector<Label> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = wrap[2 * i + (choice[i] & 1u)] ^ rand_msg[i];
        }
        return out;
#else
        // Insecure fallback
        if (ctx.party == 0) {
            assert(M0.size() == M1.size());
            std::vector<Label> two_msgs(2 * n);
            for (size_t i = 0; i < n; ++i) {
                two_msgs[2 * i] = M0[i];
                two_msgs[2 * i + 1] = M1[i];
            }
            ctx.send_labels(two_msgs, 1);
            return {};
        }
        auto two_msgs = ctx.recv_labels(2 * n, 0);
        std::vector<Label> out(n);
        for (size_t i = 0; i < n; ++i) {
            out[i] = two_msgs[2 * i + (choice[i] & 1u)];
        }
        return out;
#endif
    }
};

}  // namespace cdough::yao
