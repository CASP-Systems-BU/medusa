#pragma once

#include <cassert>
#include <condition_variable>
#include <cstdint>
#include <memory>
#include <mutex>
#include <queue>
#include <thread>
#include <utility>
#include <vector>

#include "core/communication/communicator.h"

namespace cdough::yao {

/**
 * @brief Background half-gates table communication. Owns the machinery that decouples table
 * production (P0 garbling) from table transmission, so the evaluator can start consuming tables
 * before the garbler is done producing them.
 *
 * The stream is optionally sharded across K independent connections (one per
 * `Communicator` in `comms_`, each a distinct socket to the peer) to multiply
 * throughput on high bandwidth-delay-product (WAN) links. Batches are assigned
 * to shards by a global sequence counter; the receiver reconstructs
 * the global order by pulling shards in the same sequence. Each
 * shard is FIFO and TCP preserves per-socket order, so gate order is preserved.
 *
 * Per shard: P0 owns a send thread that drains a queue of buffers and ships each
 * as a `[size, kind]` header (2 int64s) + payload of `__int128_t` table words.
 * P1 owns a recv thread that pulls header+payload pairs off the wire and
 * enqueues them for the main thread to consume via `pull_batch`.
 */
class YaoTableComm {
   public:
    YaoTableComm(PartyID party, std::vector<Communicator*> comms, size_t batch_size = (1 << 17))
        : party_(party), comms_(std::move(comms)), batch_size_(batch_size) {
        assert(batch_size_ > 0);
        assert(!comms_.empty());
    }

    ~YaoTableComm() {
        if (running_) {
            stop_workers_();
        }
    }

    YaoTableComm(const YaoTableComm&) = delete;
    YaoTableComm& operator=(const YaoTableComm&) = delete;

    size_t batch_size() const { return batch_size_; }

    void set_batch_size(size_t n) {
        assert(n > 0 && "Yao GC batch size must be positive");
        batch_size_ = n;
    }

    /**
     * @brief Set the number of connections to shard the table stream across.
     * Bounded by the number of available communicators (one socket each), since
     * each shard needs its own socket. Must be set before any batch is shipped.
     */
    void set_shards(size_t k) {
        assert(!running_ && "cannot change shard count mid-circuit");
        assert(k >= 1 && k <= comms_.size() &&
               "num_shards must be in [1, num_threads] (each shard uses a per-worker socket)");
        num_shards_ = k;
    }

    size_t shards() const { return num_shards_; }

    /**
     * @brief P0 only. Hand a buffer to a send worker.
     * Returns immediately; the buffer must remain alive until the worker has
     * shipped it (we hold the shared_ptr in the queue to guarantee that).
     *
     * `is_last` marks the final batch of the current circuit; P1's consumer
     * sees this flag (on whichever shard the last batch lands) to know when to
     * stop pulling.
     */
    void push_batch(std::shared_ptr<std::vector<__int128_t>> buf, bool is_last) {
        assert(party_ == 0);
        if (!running_) {
            start_workers_();
        }
        size_t r = send_seq_++ % num_shards_;
        enqueue_send_(r, std::move(buf), is_last ? kLast : kMid);
#ifdef GC_SYNC_SHIP
        // Ablation: no garble/transfer overlap -- wait for this batch to hit the wire
        // before garbling the next one.
        Shard& sh = *shards_[r];
        std::unique_lock<std::mutex> lk(sh.mu);
        sh.cv.wait(lk, [&sh] { return sh.in_flight == 0; });
#endif
    }

    /**
     * @brief P1 only. Block until the next batch is available;
     * return the payload buffer and whether this was the final batch of the
     * circuit.
     */
    std::pair<std::shared_ptr<std::vector<__int128_t>>, bool> pull_batch() {
        assert(party_ != 0);
        if (!running_) {
            start_workers_();
        }
        size_t r = recv_seq_++ % num_shards_;
        Shard& sh = *shards_[r];
        std::unique_lock<std::mutex> lk(sh.mu);
        sh.cv.wait(lk, [&sh] { return !sh.recv_q.empty(); });
        auto out = std::move(sh.recv_q.front());
        sh.recv_q.pop();
        return out;
    }

    /**
     * @brief P0 only. Block until every shard's send queue has fully drained
     * onto the wire, then tear down the send workers so the comm channels are
     * free for non-batched ops that follow the circuit.
     */
    void wait_for_drain() {
        assert(party_ == 0);
        if (!running_) {
            return;
        }
        for (size_t r = 0; r < num_shards_; ++r) {
            Shard& sh = *shards_[r];
            std::unique_lock<std::mutex> lk(sh.mu);
            sh.cv.wait(lk, [&sh] { return sh.in_flight == 0; });
        }
        stop_workers_();
    }

    /**
     * @brief P1 only. Tear down the recv workers after the consumer has seen
     * the last batch of a circuit. Workers are restarted lazily on the next
     * `pull_batch`.
     */
    void close_recv() {
        assert(party_ != 0);
        if (running_) {
            stop_workers_();
        }
    }

   private:
    static constexpr int8_t kMid = 0;       // mid-circuit data batch
    static constexpr int8_t kLast = 1;      // last batch of current circuit
    static constexpr int8_t kShutdown = 2;  // worker-shutdown sentinel

    // Per-shard state: its own queue, lock, worker thread, and (P0) in-flight count.
    struct Shard {
        std::mutex mu;
        std::condition_variable cv;
        std::queue<std::pair<std::shared_ptr<std::vector<__int128_t>>, int8_t>> send_q;  // P0
        std::queue<std::pair<std::shared_ptr<std::vector<__int128_t>>, bool>> recv_q;    // P1
        size_t in_flight = 0;                                                            // P0
        std::thread thread;
    };

    PartyID party_;
    std::vector<Communicator*> comms_;  // one socket to the peer per entry
    size_t batch_size_;
    size_t num_shards_ = 1;

    bool running_ = false;
    std::vector<std::unique_ptr<Shard>> shards_;
    size_t send_seq_ = 0;
    size_t recv_seq_ = 0;

    void start_workers_() {
        // Both counters reset each circuit so the two parties agree on the
        // shard-by-index assignment from a clean start.
        send_seq_ = 0;
        recv_seq_ = 0;
        shards_.clear();
        shards_.reserve(num_shards_);
        for (size_t r = 0; r < num_shards_; ++r) {
            shards_.push_back(std::make_unique<Shard>());
        }
        for (size_t r = 0; r < num_shards_; ++r) {
            if (party_ == 0) {
                shards_[r]->thread = std::thread([this, r] { send_worker_(r); });
            } else {
                shards_[r]->thread = std::thread([this, r] { recv_worker_(r); });
            }
        }
        running_ = true;
    }

    void stop_workers_() {
        if (party_ == 0) {
            // Tell each shard's recv worker (on P1) to exit, then join sends.
            for (size_t r = 0; r < num_shards_; ++r) {
                enqueue_send_(r, nullptr, kShutdown);
            }
        }
        for (size_t r = 0; r < num_shards_; ++r) {
            shards_[r]->thread.join();
        }
        shards_.clear();
        running_ = false;
    }

    void enqueue_send_(size_t r, std::shared_ptr<std::vector<__int128_t>> buf, int8_t kind) {
        Shard& sh = *shards_[r];
        std::unique_lock<std::mutex> lk(sh.mu);
        sh.send_q.emplace(std::move(buf), kind);
        sh.in_flight++;
        lk.unlock();
        sh.cv.notify_all();
    }

    std::pair<std::shared_ptr<std::vector<__int128_t>>, int8_t> dequeue_send_(size_t r) {
        Shard& sh = *shards_[r];
        std::unique_lock<std::mutex> lk(sh.mu);
        sh.cv.wait(lk, [&sh] { return !sh.send_q.empty(); });
        auto out = std::move(sh.send_q.front());
        sh.send_q.pop();
        return out;
    }

    void mark_sent_(size_t r) {
        Shard& sh = *shards_[r];
        std::unique_lock<std::mutex> lk(sh.mu);
        sh.in_flight--;
        lk.unlock();
        sh.cv.notify_all();
    }

    void enqueue_recv_(size_t r, std::shared_ptr<std::vector<__int128_t>> buf, bool is_last) {
        Shard& sh = *shards_[r];
        std::unique_lock<std::mutex> lk(sh.mu);
        sh.recv_q.emplace(std::move(buf), is_last);
        lk.unlock();
        sh.cv.notify_all();
    }

    void send_worker_(size_t r) {
        Communicator* comm = comms_[r];
        while (true) {
            auto [buf, kind] = dequeue_send_(r);
            if (kind == kShutdown) {
                // Tell this shard's recv worker on P1 to exit.
                cdough::Vector<int64_t> hdr(2);
                hdr[0] = -1;
                hdr[1] = 0;
                comm->sendShares(hdr, 1);
                mark_sent_(r);
                return;
            }
            cdough::Vector<int64_t> hdr(2);
            hdr[0] = static_cast<int64_t>(buf ? buf->size() : 0);
            hdr[1] = (kind == kLast) ? 1 : 0;
            comm->sendShares(hdr, 1);
            if (buf && !buf->empty()) {
                cdough::Vector<__int128_t> view(buf);
                comm->sendShares(view, 1);
            }
            mark_sent_(r);
        }
    }

    void recv_worker_(size_t r) {
        Communicator* comm = comms_[r];
        while (true) {
            cdough::Vector<int64_t> hdr(2);
            comm->receiveShares(hdr, -1);
            int64_t size_field = hdr[0];
            bool is_last = (hdr[1] != 0);
            if (size_field < 0) {
                return;  // shutdown sentinel
            }
            auto buf = std::make_shared<std::vector<__int128_t>>(static_cast<size_t>(size_field));
            if (size_field > 0) {
                cdough::Vector<__int128_t> view(buf);
                comm->receiveShares(view, -1);
            }
            enqueue_recv_(r, std::move(buf), is_last);
        }
    }
};

}  // namespace cdough::yao
