#pragma once

#include <cryptoTools/Common/block.h>
#include <cryptoTools/Crypto/PRNG.h>

#include <cassert>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "backend/common/yao_table_comm.h"
#include "core/communication/communicator.h"
#include "core/protocols/yao_gc/auth_half_gates.h"
#include "core/protocols/yao_gc/half_gates.h"
#include "core/random/correlation/auth_garbling_gen.h"

namespace cdough::yao {

/**
 * @brief Per-party garbling state. Both parties hold a deterministic gate
 * counter (so each AND in source order shares the same tweak between them),
 * a shared public constant-1 wire (free NOT), and a pointer to the
 * Communicator they exchange tables over. Only P0 (garbler) holds the
 * free-XOR offset `delta`; only P1's `public_one_label` holds the active
 * label of the public-1 wire.
 */
class GarbleContext {
   public:
    PartyID party;
    Communicator* comm;
    oc::PRNG prng;
    uint64_t next_gate_id = 0;

    Label delta;             // valid on P0 only
    Label public_one_label;  // P0: W0_pub1, P1: Wa_pub1 = W0_pub1 ^ delta

    // Per-circuit buffering: P0 builds tables in `outbox` and hands the
    // buffer to the shipper when it crosses the batch threshold. P1 reads
    // tables from `inbox`, pulling the next batch from the shipper when the
    // current one is exhausted.
    std::shared_ptr<std::vector<__int128_t>> outbox;
    std::shared_ptr<std::vector<__int128_t>> inbox;
    size_t inbox_pos = 0;
    bool circuit_done = false;  // P1: set when last batch of current circuit is pulled
    YaoTableComm* shipper;

    // Parallel-garbling hook, wired up by the engine. `parallel_for(n, body)`
    // runs `body(start, end)` over contiguous partitions of [0, n) across the
    // worker pool and blocks until all are done; null until set. `num_threads`
    // mirrors the engine's thread count so callers can skip dispatch when it is
    // 1. `and_scratch` is a reusable per-context table buffer shared by the
    // workers during a parallel AND (each writes a disjoint range).
    std::function<void(size_t, const std::function<void(size_t, size_t)>&)> parallel_for;
    int num_threads = 1;
    std::vector<HalfGateTable> and_scratch;

    // Malicious authenticated-garbling state, populated only under
    // `-p 5`. `auth` is the dummy IT-MAC generator (global keys, AND triples);
    // `auth_abort` latches if any MAC/consistency check fails so that `open`
    // refuses to reveal. `malicious` mirrors the compile-time protocol.
    bool malicious = false;
    bool auth_abort = false;
    std::unique_ptr<DummyAuthGarblingGen> auth;

    // Deferred authentication: each AND gate records the four
    // authenticated masks it used, and (on the evaluator) the public masked
    // input/output values. At a circuit boundary the parties batch-check that
    // every gate's `c_gamma = (za^lam_a)(zb^lam_b) ^ lam_w ^ zc` is 0.
    struct PendingAnd {
        AuthBit lam_a, lam_b, lam_star, lam_w;
        uint8_t za = 0, zb = 0, zc = 0;  // evaluator-only
    };
    std::vector<PendingAnd> pending_;

    GarbleContext(PartyID p, Communicator* c, YaoTableComm* s, bool malicious_ = false)
        : party(p),
          comm(c),
          prng(oc::sysRandomSeed()),
          outbox(std::make_shared<std::vector<__int128_t>>()),
          inbox(std::make_shared<std::vector<__int128_t>>()),
          shipper(s),
          malicious(malicious_) {
        if (party == 0) {
            delta = prng.get<Label>() | oc::OneBlock;
            // Zero-label with lsb 0 so the evaluator's active-label lsb is the
            // point-and-permute color (the public masked value).
            Label w0 = prng.get<Label>() & ~oc::OneBlock;
            public_one_label = w0;
            Label wa = w0 ^ delta;
            // Ship the active label of the public-1 wire to P1 once at setup.
            send_labels(std::vector<Label>{wa}, 1);
        } else {
            auto v = recv_labels(1, 0);
            public_one_label = v[0];
        }
        if (malicious) {
            // P0's global IT-MAC key must equal the free-XOR offset (lsb 1) so
            // the evaluator's MAC injects the mask share into the output label.
            // P1 uses a fresh random key with lsb 0 (leaky-AND convention:
            // lsb(D_A)=1, lsb(D_B)=0).
            Label mac_key = (party == 0) ? delta : (prng.get<Label>() & ~oc::OneBlock);
            auth = std::make_unique<DummyAuthGarblingGen>(party, comm, &prng, mac_key);
        }
    }

    static __int128_t label_to_i128(Label l) {
        return static_cast<__int128_t>(l.get<uint64_t>(0)) |
               (static_cast<__int128_t>(l.get<uint64_t>(1)) << 64);
    }
    static Label i128_to_label(__int128_t v) {
        return oc::toBlock(static_cast<uint64_t>(static_cast<__uint128_t>(v) >> 64),
                           static_cast<uint64_t>(v));
    }

    // Pack a vector of 128-bit labels into Vector<int64_t> (two int64 per label) and ship it.
    void send_labels(const std::vector<Label>& labels, PartyID to) {
        cdough::Vector<int64_t> payload(labels.size() * 2);
        for (size_t i = 0; i < labels.size(); ++i) {
            payload[2 * i] = static_cast<int64_t>(labels[i].get<uint64_t>(0));
            payload[2 * i + 1] = static_cast<int64_t>(labels[i].get<uint64_t>(1));
        }
        comm->sendShares(payload, to == party ? 0 : 1);
    }

    std::vector<Label> recv_labels(size_t n, PartyID from) {
        cdough::Vector<int64_t> payload(n * 2);
        comm->receiveShares(payload, from == party ? 0 : -1);
        std::vector<Label> labels(n);
        for (size_t i = 0; i < n; ++i) {
            labels[i] = oc::toBlock(static_cast<uint64_t>(payload[2 * i + 1]),
                                    static_cast<uint64_t>(payload[2 * i]));
        }
        return labels;
    }

    void append_table(Label tg, Label te) {
        outbox->push_back(label_to_i128(tg));
        outbox->push_back(label_to_i128(te));
        if (outbox->size() >= 2 * shipper->batch_size()) {
            shipper->push_batch(outbox, false);
            outbox = std::make_shared<std::vector<__int128_t>>();
        }
    }

    HalfGateTable consume_table() {
        if (inbox_pos >= inbox->size()) {
            auto [buf, is_last] = shipper->pull_batch();
            inbox = std::move(buf);
            inbox_pos = 0;
            if (is_last) {
                circuit_done = true;
            }
        }
        HalfGateTable t{i128_to_label((*inbox)[inbox_pos]), i128_to_label((*inbox)[inbox_pos + 1])};
        inbox_pos += 2;
        return t;
    }

    // Authenticated AND table: 3 __int128_t words (G0, G1, and the color
    // bit b). Shipped/consumed through the same async pipeline as half-gate
    // tables.
    void append_auth_table(const AuthAndTable& t) {
        outbox->push_back(label_to_i128(t.G0));
        outbox->push_back(label_to_i128(t.G1));
        outbox->push_back(static_cast<__int128_t>(t.b & 1));
        if (outbox->size() >= 3 * shipper->batch_size()) {
            shipper->push_batch(outbox, false);
            outbox = std::make_shared<std::vector<__int128_t>>();
        }
    }

    AuthAndTable consume_auth_table() {
        if (inbox_pos >= inbox->size()) {
            auto [buf, is_last] = shipper->pull_batch();
            inbox = std::move(buf);
            inbox_pos = 0;
            if (is_last) {
                circuit_done = true;
            }
        }
        AuthAndTable t;
        t.G0 = i128_to_label((*inbox)[inbox_pos]);
        t.G1 = i128_to_label((*inbox)[inbox_pos + 1]);
        t.b = static_cast<uint8_t>((*inbox)[inbox_pos + 2] & 1);
        inbox_pos += 3;
        return t;
    }

    /**
     * @brief Set the AND-table batch size. Must be positive; the shipper
     * auto-ships every `n_tables` ANDs so the evaluator can start consuming
     * before the garbler is done.
     */
    void setGCBatchSize(size_t n_tables) { shipper->set_batch_size(n_tables); }

    // P0 hands its remaining outbox to the shipper as the last batch and
    // waits for the send queue to drain. P1 keeps pulling batches until it
    // has seen the last-batch flag, then resets its inbox for the next
    // circuit.
    void flush_yao() {
        if (party == 0) {
            shipper->push_batch(outbox, /*is_last=*/true);
            outbox = std::make_shared<std::vector<__int128_t>>();
            shipper->wait_for_drain();
        } else {
            while (!circuit_done) {
                auto [buf, is_last] = shipper->pull_batch();
                inbox = std::move(buf);
                inbox_pos = 0;
                if (is_last) {
                    circuit_done = true;
                }
            }
            circuit_done = false;
            inbox = std::make_shared<std::vector<__int128_t>>();
            inbox_pos = 0;
            shipper->close_recv();
        }
        verify_pending_ands();
    }

    /**
     * @brief Batched authentication. The evaluator reveals each pending
     * gate's public masked values (za, zb, zc); both parties then locally form
     * `[c_gamma] = [(za^lam_a)(zb^lam_b) ^ lam_w] ^ zc` and batch-open them,
     * requiring every `c_gamma = 0`. A tampered garbled row makes some zc wrong
     * (so c_gamma != 0); a forged mask fails the MAC. Either latches `auth_abort`.
     * No-op outside malicious mode / when nothing is pending.
     */
    void verify_pending_ands() {
        if (!malicious || pending_.empty()) {
            return;
        }
        size_t n = pending_.size();
        std::vector<uint8_t> za(n), zb(n), zc(n);
        if (party == 1) {
            cdough::Vector<int64_t> p(3 * n);
            for (size_t i = 0; i < n; ++i) {
                za[i] = pending_[i].za;
                zb[i] = pending_[i].zb;
                zc[i] = pending_[i].zc;
                p[3 * i] = za[i];
                p[3 * i + 1] = zb[i];
                p[3 * i + 2] = zc[i];
            }
            comm->sendShares(p, 1);
        } else {
            cdough::Vector<int64_t> p(3 * n);
            comm->receiveShares(p, -1);
            for (size_t i = 0; i < n; ++i) {
                za[i] = static_cast<uint8_t>(p[3 * i] & 1);
                zb[i] = static_cast<uint8_t>(p[3 * i + 1] & 1);
                zc[i] = static_cast<uint8_t>(p[3 * i + 2] & 1);
            }
        }
        std::vector<AuthBit> cbits(n);
        for (size_t i = 0; i < n; ++i) {
            AuthBit c = auth_gate_row_bit(za[i], zb[i], pending_[i].lam_a, pending_[i].lam_b,
                                          pending_[i].lam_star, pending_[i].lam_w, party,
                                          auth->delta);
            auth_xor_public(c, zc[i], party, auth->delta);
            cbits[i] = c;
        }
        auto opened = auth_open_batch(cbits, party, auth->delta, comm, auth_abort);
        for (size_t i = 0; i < n; ++i) {
            if (opened[i] != 0) {
                auth_abort = true;
            }
        }
        pending_.clear();
    }
};

}  // namespace cdough::yao
