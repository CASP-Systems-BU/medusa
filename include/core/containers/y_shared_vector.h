#pragma once

#include "core/random/correlation/corr_counters.h"

#include <cryptoTools/Common/block.h>
#include <cryptoTools/Crypto/PRNG.h>

#include <algorithm>
#include <cassert>
#include <cstdint>
#include <limits>
#include <memory>
#include <type_traits>
#include <vector>

#include "core/containers/a_shared_vector.h"
#include "core/containers/b_shared_vector.h"
#include "core/protocols/yao_gc/auth_half_gates.h"
#include "core/protocols/yao_gc/garble_context.h"
#include "core/random/correlation/yao_input_ot.h"

namespace cdough::yao {

/**
 * @brief Garble/evaluate a span of `n` independent AND gates. P0 garbles each
 * wire and appends its table to the outbox; P1 pulls and evaluates. Gate ids
 * are assigned contiguously and advanced by `n`, matching `operator&`.
 */
#ifndef GC_PARALLEL_MIN_GATES
#define GC_PARALLEL_MIN_GATES (1u << 11)
#endif

// Refill chunk for the preprocessing pool (authenticated random bits).
#ifndef GC_POOL_REFILL
#define GC_POOL_REFILL (1u << 14)
#endif

/**
 * @brief Malicious authenticated AND over a span of `n` gates. Each gate
 * consumes two preprocessed authenticated bits — the AND-of-masks `[lam_u&lam_v]`
 * (derived comms-free from a pool bit + the locally-known product) and a fresh
 * output mask `[lam_w]` — and ships a 4-row authenticated garbled table through
 * the shipper. The evaluator decrypts and verifies MACs locally (no
 * per-gate interaction). `*Lam` are the parallel cleartext masks, which only the
 * trusted dealer's stand-in for the preprocessed `[lam_u&lam_v]` reads (a real
 * offline phase supplies that bit as an authenticated AND triple).
 * If the pool runs low, we flush the shipper (freeing the channel) and refill.
 */
inline void gc_and_span_auth(GarbleContext* ctx, const Label* a, const Label* b, Label* out,
                             const AuthBit* aAuth, const AuthBit* bAuth, AuthBit* outAuth,
                             const uint8_t* aLam, const uint8_t* bLam, uint8_t* outLam, size_t n) {
    if (n == 0) {
        return;
    }
    if (ctx->auth->pool_remaining() < 2 * n) {
        // Refill only at a flushed boundary so the exchange doesn't race the
        // background shipper on the shared socket.
        ctx->flush_yao();
        ctx->auth->reserve(std::max<size_t>(2 * n, size_t{GC_POOL_REFILL}));
    }
    for (size_t i = 0; i < n; ++i) {
        AuthBit lam_uv = ctx->auth->make_authenticated(static_cast<uint8_t>(aLam[i] & bLam[i]));
        AuthBit lam_w;
        uint8_t lam_w_clear;
        ctx->auth->next_random(lam_w, lam_w_clear);
        uint64_t gid = ctx->next_gate_id + i;
        if (ctx->party == 0) {
            AuthAndTable tbl;
            Label Lw0;
            garble_auth_and(a[i], b[i], ctx->delta, gid, aAuth[i], bAuth[i], lam_uv, lam_w, tbl,
                            Lw0);
            ctx->append_auth_table(tbl);
            out[i] = Lw0;
        } else {
            AuthAndTable tbl = ctx->consume_auth_table();
            out[i] = evaluate_auth_and(a[i], b[i], gid, aAuth[i], bAuth[i], lam_uv, lam_w, tbl);
        }
        outAuth[i] = lam_w;
        outLam[i] = lam_w_clear;
        // Record the gate for the deferred batch check. The evaluator's
        // masked values are the label lsbs (garbler labels are lsb 0).
        GarbleContext::PendingAnd pend;
        pend.lam_a = aAuth[i];
        pend.lam_b = bAuth[i];
        pend.lam_star = lam_uv;
        pend.lam_w = lam_w;
        pend.za = lsb(a[i]);
        pend.zb = lsb(b[i]);
        pend.zc = lsb(out[i]);
        ctx->pending_.push_back(pend);
    }
    ctx->next_gate_id += n;
}

inline void gc_and_span(GarbleContext* ctx, const Label* a, const Label* b, Label* out, size_t n,
                        const AuthBit* aAuth = nullptr, const AuthBit* bAuth = nullptr,
                        AuthBit* outAuth = nullptr, const uint8_t* aLam = nullptr,
                        const uint8_t* bLam = nullptr, uint8_t* outLam = nullptr) {
    if (n == 0) {
        return;
    }
    CDOUGH_CORR_ADD(gc_and_gates, n);
    if (ctx->malicious) {
        gc_and_span_auth(ctx, a, b, out, aAuth, bAuth, outAuth, aLam, bLam, outLam, n);
        return;
    }
    if (n == 1) {
        // Single gate (e.g. a serial carry step): scalar path avoids the
        // batch-buffer overhead and there is nothing to pipeline anyway.
        if (ctx->party == 0) {
            Label w0;
            HalfGateTable t = garble_and(a[0], b[0], ctx->delta, ctx->next_gate_id, w0);
            out[0] = w0;
            ctx->append_table(t.t_g, t.t_e);
        } else {
            HalfGateTable t = ctx->consume_table();
            out[0] = evaluate_and(a[0], b[0], t, ctx->next_gate_id);
        }
        ctx->next_gate_id += 1;
        return;
    }

    // Reusable table buffer (shared across workers during a parallel garble: each worker writes a disjoint [start, end) range).
    auto& tables = ctx->and_scratch;
    tables.resize(n);
    const uint64_t base = ctx->next_gate_id;
    const bool parallel =
        ctx->parallel_for && ctx->num_threads > 1 && n >= size_t{GC_PARALLEL_MIN_GATES};

#ifdef GC_NO_HASH_BATCH
    // Ablation: hash each gate on its own instead of in fixed-key-AES batches (the
    // threading below is unchanged, so this isolates hash batching).
    auto garble_range = [&](size_t s, size_t e) {
        for (size_t i = s; i < e; ++i) {
            Label w0;
            tables[i] = garble_and(a[i], b[i], ctx->delta, base + i, w0);
            out[i] = w0;
        }
    };
    auto evaluate_range = [&](size_t s, size_t e) {
        for (size_t i = s; i < e; ++i) {
            out[i] = evaluate_and(a[i], b[i], tables[i], base + i);
        }
    };
#else
    auto garble_range = [&](size_t s, size_t e) {
        garble_and_batch(a + s, b + s, ctx->delta, base + s, e - s, out + s, tables.data() + s);
    };
    auto evaluate_range = [&](size_t s, size_t e) {
        evaluate_and_batch(a + s, b + s, tables.data() + s, base + s, e - s, out + s);
    };
#endif

    if (ctx->party == 0) {
        // Garbling each gate is independent so it parallelizes
        if (parallel) {
            ctx->parallel_for(n, garble_range);
        } else {
            garble_range(0, n);
        }
        for (size_t i = 0; i < n; ++i) {
            ctx->append_table(tables[i].t_g, tables[i].t_e);
        }
    } else {
        for (size_t i = 0; i < n; ++i) {
            tables[i] = ctx->consume_table();
        }
        if (parallel) {
            ctx->parallel_for(n, evaluate_range);
        } else {
            evaluate_range(0, n);
        }
    }
    ctx->next_gate_id += n;
}

/**
 * @brief Ripple-carry addition of `lanes` independent `len`-bit numbers stored
 * in flat label arrays, lane `l` bit `k` at index `l * len + k` (low bit
 * first). Writes `sum = a + b mod 2^len` and the carry-in vector
 * `carry[l*len + k]` = carry into bit `k` of lane `l` (carry into bit 0 is 0).
 *
 * With free-XOR a full adder needs a single AND on the carry path: `sum =
 * a^b^c` and `c_{k+1} = a ^ ((a^c)&(a^b))` are free XORs, so this costs
 * `lanes * (len - 1)` half-gates. Carries chain serially per lane, but each
 * step garbles all `lanes` gates at once.
 */
inline void ripple_carry_add(GarbleContext* ctx, const Label* a, const Label* b, Label* sum,
                             Label* carry, size_t lanes, size_t len, const AuthBit* aAuth = nullptr,
                             const AuthBit* bAuth = nullptr, AuthBit* sumAuth = nullptr,
                             AuthBit* carryAuth = nullptr, const uint8_t* aLam = nullptr,
                             const uint8_t* bLam = nullptr, uint8_t* sumLam = nullptr,
                             uint8_t* carryLam = nullptr) {
    if (len == 0) {
        return;
    }
    const bool mal = ctx->malicious;
    for (size_t l = 0; l < lanes; ++l) {
        carry[l * len] = oc::ZeroBlock;  // carry into bit 0 is public 0
        if (mal) {
            carryAuth[l * len] = AuthBit{};
            carryLam[l * len] = 0;
        }
    }
    std::vector<Label> lhs(lanes), rhs(lanes), andr(lanes);
    std::vector<AuthBit> lhsA(mal ? lanes : 0), rhsA(mal ? lanes : 0), andrA(mal ? lanes : 0);
    std::vector<uint8_t> lhsL(mal ? lanes : 0), rhsL(mal ? lanes : 0), andrL(mal ? lanes : 0);
    for (size_t k = 0; k + 1 < len; ++k) {
        for (size_t l = 0; l < lanes; ++l) {
            const size_t idx = l * len + k;
            lhs[l] = a[idx] ^ carry[idx];  // a ^ c   (free)
            rhs[l] = a[idx] ^ b[idx];      // p = a ^ b (free)
            if (mal) {
                lhsA[l] = auth_xor(aAuth[idx], carryAuth[idx]);
                rhsA[l] = auth_xor(aAuth[idx], bAuth[idx]);
                lhsL[l] = aLam[idx] ^ carryLam[idx];
                rhsL[l] = aLam[idx] ^ bLam[idx];
            }
        }
        gc_and_span(ctx, lhs.data(), rhs.data(), andr.data(), lanes, mal ? lhsA.data() : nullptr,
                    mal ? rhsA.data() : nullptr, mal ? andrA.data() : nullptr,
                    mal ? lhsL.data() : nullptr, mal ? rhsL.data() : nullptr,
                    mal ? andrL.data() : nullptr);
        for (size_t l = 0; l < lanes; ++l) {
            const size_t idx = l * len + k;
            carry[idx + 1] = a[idx] ^ andr[l];  // c_{k+1} = a ^ ((a^c)&(a^b))
            if (mal) {
                carryAuth[idx + 1] = auth_xor(aAuth[idx], andrA[l]);
                carryLam[idx + 1] = aLam[idx] ^ andrL[l];
            }
        }
    }
    for (size_t l = 0; l < lanes; ++l) {
        for (size_t k = 0; k < len; ++k) {
            const size_t idx = l * len + k;
            sum[idx] = a[idx] ^ b[idx] ^ carry[idx];
            if (mal) {
                sumAuth[idx] = auth_xor(auth_xor(aAuth[idx], bAuth[idx]), carryAuth[idx]);
                sumLam[idx] = aLam[idx] ^ bLam[idx] ^ carryLam[idx];
            }
        }
    }
}

/**
 * @brief Yao-garbled vector over `n` elements of `S`-bit width. Storage is
 * party-relative: P0 holds `n * bits_per_elt` zero-labels `W0[i]`, P1 holds
 * the corresponding active labels `Wa[i] = W0[i] ^ bit[i] * delta`. Both
 * parties run the same source code; party-aware logic lives inside the
 * operators. `^` and `~` are local; `&` appends each half-gates table to
 * `GarbleContext`'s bulk outbox.
 */
template <typename S, typename Engine>
class YSharedVector {
   public:
    using Share = S;
    static constexpr size_t bits_per_elt = std::numeric_limits<std::make_unsigned_t<S>>::digits;

    /**
     * @brief Backing wire storage for a run of elements. Held behind a
     * `shared_ptr` so slices and concatenation segments can point at another
     * vector's wires without copying them; the store outlives every view built
     * over it, even when that view was made from a temporary.
     */
    struct Store {
        std::vector<Label> labels;
        // Malicious lanes, parallel to `labels` and empty in semi-honest mode:
        // `abits` is each wire's authenticated mask `[lambda]`, `lam` its
        // cleartext value as leaked by the trusted dealer (DummyAuthGarblingGen).
        // `lam` is dealer state, not protocol state: no message or opened value
        // depends on it. It is read only to stand in for preprocessing outputs
        // (the AND-of-masks [lam_u & lam_v] in gc_and_span_auth, the input mask
        // revealed to the input's owner, daBit/edaBit bits); see README.md,
        // "Preprocessing and what is measured". XOR/NOT/permutations keep it in
        // step with `abits` so those stand-ins stay consistent.
        std::vector<AuthBit> abits;
        std::vector<uint8_t> lam;
    };

    /**
     * @brief A contiguous run of `len` elements starting at element `off` of
     * `store`. A vector holding a single segment is *contiguous* and hands out
     * raw wire pointers; `concatenated_view` builds multi-segment vectors whose
     * reads pass through to several stores.
     */
    struct Segment {
        std::shared_ptr<Store> store;
        size_t off = 0;
        size_t len = 0;
    };

    Engine& engine;

    YSharedVector(size_t n_elements, Engine& engine_)
        : engine(engine_),
          n_elts_(n_elements),
          ctx_(&engine_.gc_yao()),
          effective_bits_(bits_per_elt) {
        // Malicious garbling every wire carries an authenticated
        // *mask* [lambda] (the `abits` lane) plus its leaked cleartext value
        // (`lam`). A default AuthBit + 0 is the public-0 wire (mask 0), matching
        // the ZeroBlock label default (masked value 0 -> value 0).
        segs_.push_back(make_store_(n_elements));
    }

    // Copying is deep: the new vector owns a fresh contiguous store holding a
    // copy of every wire. Only `slice` / `concatenated_view` alias, so that
    // `auto b = a; b.mask(...)` cannot disturb `a`.
    YSharedVector(const YSharedVector& other)
        : engine(other.engine),
          n_elts_(other.n_elts_),
          ctx_(other.ctx_),
          effective_bits_(other.effective_bits_) {
        segs_.push_back(other.gather_());
    }

    YSharedVector(YSharedVector&&) = default;

    YSharedVector& operator=(const YSharedVector& other) {
        assert(&engine == &other.engine);
        ctx_ = other.ctx_;
        n_elts_ = other.n_elts_;
        effective_bits_ = other.effective_bits_;
        auto seg = other.gather_();
        segs_.clear();
        segs_.push_back(std::move(seg));
        return *this;
    }

    YSharedVector& operator=(YSharedVector&& other) noexcept {
        assert(&engine == &other.engine);
        n_elts_ = other.n_elts_;
        segs_ = std::move(other.segs_);
        ctx_ = other.ctx_;
        effective_bits_ = other.effective_bits_;
        return *this;
    }

    // Whether the malicious authenticated (mask) lane is active.
    bool mal() const { return ctx_->malicious; }

    // True when the wires live in a single run and can be addressed with a raw
    // pointer. Everything except a `concatenated_view` (and slices spanning one
    // of its seams) is contiguous.
    bool contiguous() const { return segs_.size() == 1; }
    size_t n_segments() const { return segs_.size(); }

    // Wire pointers. Valid for `n_wires()` wires and only on a contiguous
    // vector; go through `flat()` when the vector may be a concatenated view.
    // The malicious accessors return null in semi-honest mode.
    const Label* view() const { return contiguous_labels_(); }
    Label* mutable_view() { return contiguous_labels_(); }
    const AuthBit* abits() const { return contiguous_abits_(); }
    AuthBit* mutable_abits() { return contiguous_abits_(); }
    const uint8_t* lam() const { return contiguous_lam_(); }
    uint8_t* mutable_lam() { return contiguous_lam_(); }

    // Install the malicious mask lanes wholesale; input sharing builds them up
    // front and hands them over.
    void set_abits(std::vector<AuthBit> a) {
        assert(contiguous() && segs_[0].off == 0 && a.size() == n_wires());
        segs_[0].store->abits = std::move(a);
    }
    void set_lam(std::vector<uint8_t> l) {
        assert(contiguous() && segs_[0].off == 0 && l.size() == n_wires());
        segs_[0].store->lam = std::move(l);
    }

    /**
     * @brief A single-segment equivalent of `*this`. Shares the backing store
     * when `*this` is already contiguous (so slices cost nothing), and copies
     * the segments together only for a concatenated view. Use it before handing
     * wires to code that needs one flat buffer.
     */
    YSharedVector flat() const {
        YSharedVector out(ViewInit{}, engine, ctx_);
        out.n_elts_ = n_elts_;
        out.effective_bits_ = effective_bits_;
        out.segs_.push_back(contiguous() ? segs_[0] : gather_());
        return out;
    }

    /**
     * @brief Collapse a concatenated view into one owned contiguous store. A
     * no-op for freshly built vectors and for slices, which are already single
     * segments; for a multi-segment view this detaches it from its sources.
     */
    void materialize_inplace() {
        if (!contiguous()) {
            auto seg = gather_();
            segs_.clear();
            segs_.push_back(std::move(seg));
        }
    }

    // Hint that only the low `k` bits of each element carry meaningful data
    void set_effective_bits(size_t k) {
        assert(k <= bits_per_elt);
        effective_bits_ = k;
    }
    size_t effective_bits() const { return effective_bits_; }

    static YSharedVector from_labels(size_t n_elements, std::vector<Label> labels,
                                     Engine& engine_) {
        assert(labels.size() == n_elements * bits_per_elt);
        YSharedVector y(n_elements, engine_);
        y.segs_[0].store->labels = std::move(labels);
        return y;
    }

    // Free-XOR: each party XORs its own labels locally (and IT-MACs, also free).
    // Walks both operands run by run, so a concatenated view is never copied.
    YSharedVector operator^(const YSharedVector& other) const {
        assert(n_elts_ == other.n_elts_);
        YSharedVector out(n_elts_, engine);
        const bool m = mal();
        zip_runs_(other, [&](const Run& a, const Run& b, size_t e, size_t len) {
            Run o = out.run_at_(e);
            size_t nw = len * bits_per_elt;
            for (size_t i = 0; i < nw; ++i) {
                o.labels[i] = a.labels[i] ^ b.labels[i];
            }
            if (m) {
                for (size_t i = 0; i < nw; ++i) {
                    o.abits[i] = auth_xor(a.abits[i], b.abits[i]);
                    o.lam[i] = a.lam[i] ^ b.lam[i];  // masks XOR (free)
                }
            }
        });
        return out;
    }

    /**
     * @brief AND. In semi-honest mode P0 garbles half-gates that the background
     * shipper auto-ships. In malicious mode `gc_and_span` produces
     * authenticated 4-row tables (also async) whose output masks come from the
     * preprocessing pool.
     *
     * Operands are walked run by run: a concatenated view garbles one span per
     * maximal range that is contiguous on both sides instead of first copying
     * the two sides into flat buffers. Both parties split identically (segment
     * structure is public), so gate ids stay in lockstep.
     */
    YSharedVector operator&(const YSharedVector& other) const {
        assert(n_elts_ == other.n_elts_);
        YSharedVector out(n_elts_, engine);
        const bool m = mal();
        zip_runs_(other, [&](const Run& a, const Run& b, size_t e, size_t len) {
            Run o = out.run_at_(e);
            gc_and_span(ctx_, a.labels, b.labels, o.labels, len * bits_per_elt,
                        m ? a.abits : nullptr, m ? b.abits : nullptr, m ? o.abits : nullptr,
                        m ? a.lam : nullptr, m ? b.lam : nullptr, m ? o.lam : nullptr);
        });
        return out;
    }

    // Run `body(start, end)` over [0, total) across the worker pool when the
    // range is large enough to outweigh dispatch overhead (and threads exist);
    // otherwise run it serially
    template <typename F>
    void par_each_(size_t total, F&& body) const {
        if (ctx_->parallel_for && ctx_->num_threads > 1 && total >= size_t{GC_PARALLEL_MIN_GATES}) {
            ctx_->parallel_for(total, body);
        } else {
            body(size_t{0}, total);
        }
    }

    // AND-reduce `total` elements, each holding `K` equality bits in `cur`
    // (layout cur[el * K + b]), down to one bit per element, written to bit 0 of
    // `out`. `cur` is consumed.
    void and_reduce_equality_(std::vector<Label>& cur, std::vector<AuthBit>& cur_a,
                              std::vector<uint8_t>& cur_l, size_t total, size_t K,
                              YSharedVector& out) const {
        const bool m = mal();
        size_t k = K;
        while (k > 1) {
            size_t half = k / 2;
            size_t carry = k - 2 * half;  // 1 if k odd, 0 otherwise
            size_t next_k = half + carry;
            std::vector<Label> next(total * next_k);
            std::vector<AuthBit> next_a(m ? total * next_k : 0);
            std::vector<uint8_t> next_l(m ? total * next_k : 0);
            // Gather the `half` independent ANDs of every element, garble/evaluate
            // them in one batched-AES pass, then scatter the results.
            size_t ng = total * half;
            std::vector<Label> la(ng), lb(ng), lo(ng);
            std::vector<AuthBit> aa(m ? ng : 0), ab(m ? ng : 0), ao(m ? ng : 0);
            std::vector<uint8_t> al(m ? ng : 0), bl(m ? ng : 0), ol(m ? ng : 0);
            par_each_(total, [&](size_t s, size_t e) {
                for (size_t el = s; el < e; ++el) {
                    for (size_t i = 0; i < half; ++i) {
                        la[el * half + i] = cur[el * k + i];
                        lb[el * half + i] = cur[el * k + half + i];
                        if (m) {
                            aa[el * half + i] = cur_a[el * k + i];
                            ab[el * half + i] = cur_a[el * k + half + i];
                            al[el * half + i] = cur_l[el * k + i];
                            bl[el * half + i] = cur_l[el * k + half + i];
                        }
                    }
                }
            });
            gc_and_span(ctx_, la.data(), lb.data(), lo.data(), ng, m ? aa.data() : nullptr,
                        m ? ab.data() : nullptr, m ? ao.data() : nullptr, m ? al.data() : nullptr,
                        m ? bl.data() : nullptr, m ? ol.data() : nullptr);
            par_each_(total, [&](size_t s, size_t e) {
                for (size_t el = s; el < e; ++el) {
                    for (size_t i = 0; i < half; ++i) {
                        next[el * next_k + i] = lo[el * half + i];
                        if (m) {
                            next_a[el * next_k + i] = ao[el * half + i];
                            next_l[el * next_k + i] = ol[el * half + i];
                        }
                    }
                    if (carry) {
                        next[el * next_k + half] = cur[el * k + 2 * half];
                        if (m) {
                            next_a[el * next_k + half] = cur_a[el * k + 2 * half];
                            next_l[el * next_k + half] = cur_l[el * k + 2 * half];
                        }
                    }
                }
            });
            cur = std::move(next);
            if (m) {
                cur_a = std::move(next_a);
                cur_l = std::move(next_l);
            }
            k = next_k;
        }

        // cur now holds one label per element. Place it at bit 0; other bits
        // are constant-0 (ZeroBlock) from the YSharedVector constructor.
        Label* ol = out.contiguous_labels_();
        AuthBit* oa = m ? out.contiguous_abits_() : nullptr;
        uint8_t* om = m ? out.contiguous_lam_() : nullptr;
        par_each_(total, [&](size_t s, size_t e) {
            for (size_t el = s; el < e; ++el) {
                ol[el * bits_per_elt] = cur[el];
                if (m) {
                    oa[el * bits_per_elt] = cur_a[el];
                    om[el * bits_per_elt] = cur_l[el];
                }
            }
        });
    }

    /**
     * @brief Elementwise equality, result in bit 0 of each output element
     * (other bits forced to constant-0).
     */
    YSharedVector operator==(const YSharedVector& other) const {
        assert(n_elts_ == other.n_elts_);
        const size_t K = std::min(effective_bits_, other.effective_bits_);
        YSharedVector out(n_elts_, engine);
        out.effective_bits_ = 1;
        if (K == 0) {
            // Equality over 0 bits is constant 1: value 1 = masked value 1,
            // mask 0 (a public constant, not a masked wire).
            Label* ol = out.contiguous_labels_();
            for (size_t e = 0; e < n_elts_; ++e) {
                ol[e * bits_per_elt] = ctx_->public_one_label;
            }
            return out;
        }
        YSharedVector af = flat(), bf = other.flat();
        const Label* al = af.view();
        const Label* bl = bf.view();
        const AuthBit* aa = af.abits();
        const AuthBit* ba = bf.abits();
        const uint8_t* am = af.lam();
        const uint8_t* bm = bf.lam();
        std::vector<Label> cur(n_elts_ * K);
        std::vector<AuthBit> cur_a(mal() ? n_elts_ * K : 0);
        std::vector<uint8_t> cur_l(mal() ? n_elts_ * K : 0);
        par_each_(n_elts_, [&](size_t s, size_t e) {
            for (size_t el = s; el < e; ++el) {
                for (size_t b = 0; b < K; ++b) {
                    size_t ia = el * bits_per_elt + b;
                    if (mal()) {
                        // XNOR = NOT(a ^ b): flip the *mask*, leave the label
                        // (masked value) as the free-XOR a ^ b.
                        cur[el * K + b] = al[ia] ^ bl[ia];
                        AuthBit t = auth_xor(aa[ia], ba[ia]);
                        auth_xor_public(t, 1, ctx_->party, ctx_->auth->delta);
                        cur_a[el * K + b] = t;
                        cur_l[el * K + b] = am[ia] ^ bm[ia] ^ 1;
                    } else {
                        cur[el * K + b] = al[ia] ^ bl[ia] ^ ctx_->public_one_label;
                    }
                }
            }
        });
        and_reduce_equality_(cur, cur_a, cur_l, n_elts_, K, out);
        return out;
    }

    /**
     * @brief Fused broadcast equality. `*this` has length n and `other` length
     * m; returns a length-(n*m) vector whose element (j*m + i) holds in bit 0
     * the equality of `(*this)[j]` and `other[i]` over the low `K` bits.
     * Equivalent to
     *   repeated_subset_reference(m) == other.cyclic_subset_reference(n)
     * but builds the per-bit equalities by indexing the two operands directly,
     * so it never materializes the two n*m-element broadcast copies.
     */
    YSharedVector broadcast_equality(const YSharedVector& other, size_t K) const {
        assert(K <= bits_per_elt);
        const size_t m = other.n_elts_;
        const size_t total = n_elts_ * m;
        YSharedVector out(total, engine);
        out.effective_bits_ = 1;
        if (K == 0) {
            Label* ol = out.contiguous_labels_();
            par_each_(total, [&](size_t s, size_t e) {
                for (size_t el = s; el < e; ++el) {
                    ol[el * bits_per_elt] = ctx_->public_one_label;
                }
            });
            return out;
        }
        YSharedVector af = flat(), bf = other.flat();
        const Label* al = af.view();
        const Label* bl = bf.view();
        const AuthBit* aa = af.abits();
        const AuthBit* ba = bf.abits();
        const uint8_t* am = af.lam();
        const uint8_t* bm = bf.lam();
        std::vector<Label> cur(total * K);
        std::vector<AuthBit> cur_a(mal() ? total * K : 0);
        std::vector<uint8_t> cur_l(mal() ? total * K : 0);
        par_each_(total, [&](size_t s, size_t e) {
            for (size_t el = s; el < e; ++el) {
                const size_t j = el / m;  // index into *this
                const size_t i = el % m;  // index into other
                for (size_t b = 0; b < K; ++b) {
                    size_t ja = j * bits_per_elt + b;
                    size_t ib = i * bits_per_elt + b;
                    if (mal()) {
                        cur[el * K + b] = al[ja] ^ bl[ib];
                        AuthBit t = auth_xor(aa[ja], ba[ib]);
                        auth_xor_public(t, 1, ctx_->party, ctx_->auth->delta);
                        cur_a[el * K + b] = t;
                        cur_l[el * K + b] = am[ja] ^ bm[ib] ^ 1;
                    } else {
                        cur[el * K + b] = al[ja] ^ bl[ib] ^ ctx_->public_one_label;
                    }
                }
            }
        });
        and_reduce_equality_(cur, cur_a, cur_l, total, K, out);
        return out;
    }

    // Logical left shift (free wire-permutation). Shifts bits within each element.
    void bit_left_shift(const YSharedVector& in, int shift_size) {
        assert(in.n_elts_ == n_elts_);
        bit_shift_(in, [shift_size](size_t b) { return static_cast<int>(b) - shift_size; });
    }

    // Logical right shift (free wire-permutation). Does not sign-extend.
    void bit_logical_right_shift(const YSharedVector& in, int shift_size) {
        assert(in.n_elts_ == n_elts_);
        bit_shift_(in, [shift_size](size_t b) { return static_cast<int>(b) + shift_size; });
    }

    // NOT. Semi-honest: XOR the public-1 wire into the label. Malicious: flip the
    // *mask* (label = masked value, unchanged); value = masked ^ mask flips.
    YSharedVector operator~() const {
        YSharedVector out(n_elts_, engine);
        const bool m = mal();
        each_run_([&](size_t e, const Run& r) {
            Run o = out.run_at_(e);
            size_t nw = r.len * bits_per_elt;
            if (m) {
                for (size_t i = 0; i < nw; ++i) {
                    o.labels[i] = r.labels[i];
                    o.abits[i] = r.abits[i];
                    auth_xor_public(o.abits[i], 1, ctx_->party, ctx_->auth->delta);
                    o.lam[i] = r.lam[i] ^ 1;
                }
            } else {
                for (size_t i = 0; i < nw; ++i) {
                    o.labels[i] = r.labels[i] ^ ctx_->public_one_label;
                }
            }
        });
        return out;
    }

    // Local constant-AND mask. Zero-bit positions become constant-0 wires; one-bit positions stay.
    void mask(S m) {
        auto mu = static_cast<std::make_unsigned_t<S>>(m);
        const bool ml = mal();
        each_run_([&](size_t, const Run& r) {
            for (size_t e = 0; e < r.len; ++e) {
                for (size_t b = 0; b < bits_per_elt; ++b) {
                    if (((mu >> b) & 1u) == 0u) {
                        // Both parties zero out the wire (constant 0).
                        size_t i = e * bits_per_elt + b;
                        r.labels[i] = oc::ZeroBlock;
                        if (ml) {
                            r.abits[i] = AuthBit{};
                            r.lam[i] = 0;
                        }
                    }
                }
            }
        });
    }

    /**
     * @brief View over elements `[start, end)`. Shares the parent's backing
     * store instead of copying wires, so an in-place mutation of the slice
     * writes through to the parent (matching `BSharedVector::slice`). A slice of
     * a contiguous vector is contiguous; a slice crossing a concatenated view's
     * seam keeps the segments it spans.
     */
    YSharedVector slice(size_t start, size_t end) const {
        assert(start <= end && end <= n_elts_);
        YSharedVector out(ViewInit{}, engine, ctx_);
        std::vector<Segment> segs;
        size_t off = start, remaining = end - start;
        for (const auto& s : segs_) {
            if (off >= s.len) {
                off -= s.len;
                continue;
            }
            size_t take = std::min(remaining, s.len - off);
            segs.push_back(Segment{s.store, s.off + off, take});
            remaining -= take;
            off = 0;
            if (remaining == 0) {
                break;
            }
        }
        out.set_segments_(std::move(segs));
        return out;
    }

    YSharedVector slice(size_t start) const { return slice(start, n_elts_); }

    /**
     * @brief View representing the concatenation of `*this` and `other` without
     * copying either side's wires: the result is a multi-segment vector whose
     * reads pass through to both backing stores (which the segments keep alive,
     * so concatenating temporaries is safe). The elementwise operators walk the
     * segments directly; anything needing one flat buffer goes through `flat()`
     * or `materialize_inplace()` first.
     */
    YSharedVector concatenated_view(const YSharedVector& other) const {
        YSharedVector out(ViewInit{}, engine, ctx_);
        std::vector<Segment> segs = segs_;
        segs.insert(segs.end(), other.segs_.begin(), other.segs_.end());
        out.set_segments_(std::move(segs));
#ifdef CDOUGH_NO_VIRTUAL_CONCAT
        // Ablation: copy the wires into one owned store instead of returning a view.
        return out.flat();
#endif
        return out;
    }

    // In-place NOT: flip the mask (malicious) / XOR public-1 into the label (semi-honest).
    void inplace_invert() {
        const bool m = mal();
        each_run_([&](size_t, const Run& r) {
            size_t nw = r.len * bits_per_elt;
            if (m) {
                for (size_t i = 0; i < nw; ++i) {
                    auth_xor_public(r.abits[i], 1, ctx_->party, ctx_->auth->delta);
                    r.lam[i] ^= 1;
                }
            } else {
                for (size_t i = 0; i < nw; ++i) {
                    r.labels[i] = r.labels[i] ^ ctx_->public_one_label;
                }
            }
        });
    }

    // Compound AND. Routes through `operator&` so it still does one AND pass.
    YSharedVector& operator&=(const YSharedVector& other) {
        *this = *this & other;
        return *this;
    }

    // Compound XOR. Free, and applied in place run by run.
    YSharedVector& operator^=(const YSharedVector& other) {
        assert(n_elts_ == other.n_elts_);
        const bool m = mal();
        zip_runs_(other, [&](const Run& a, const Run& b, size_t, size_t len) {
            size_t nw = len * bits_per_elt;
            for (size_t i = 0; i < nw; ++i) {
                a.labels[i] = a.labels[i] ^ b.labels[i];
            }
            if (m) {
                for (size_t i = 0; i < nw; ++i) {
                    a.abits[i] = auth_xor(a.abits[i], b.abits[i]);
                    a.lam[i] = a.lam[i] ^ b.lam[i];
                }
            }
        });
        return *this;
    }

    // OR = NOT(NOT a AND NOT b). One half-gates AND.
    YSharedVector operator|(const YSharedVector& other) const { return ~(~*this & ~other); }

    // Repeat each element `k` times (a -> [a, a, ..., a, b, b, ..., b]).
    YSharedVector repeated_subset_reference(size_t k) const {
        return broadcast_(n_elts_ * k, [k](size_t d) { return d / k; });
    }

    // Cycle through elements `k` times (a -> [a, b, c, a, b, c, ...]).
    YSharedVector cyclic_subset_reference(size_t k) const {
        size_t n = n_elts_;
        return broadcast_(n_elts_ * k, [n](size_t d) { return d % n; });
    }

    /**
     * @brief Bit packing across elements: for each source element k, take the
     * wire at bit position `position` and stash it as bit (k % bits_per_elt) of
     * destination element (k / bits_per_elt). Mirrors `BSharedVector::pack_from`.
     */
    void pack_from(const YSharedVector& src, int position) {
        assert(position >= 0 && static_cast<size_t>(position) < bits_per_elt);
        size_t total = std::min(n_elts_ * bits_per_elt, src.n_elts_);
        materialize_inplace();
        const bool m = mal();
        Run d = run_at_(0);
        src.each_run_([&](size_t e0, const Run& r) {
            for (size_t i = 0; i < r.len; ++i) {
                size_t k = e0 + i;
                if (k >= total) {
                    break;
                }
                size_t dst_elt = k / bits_per_elt;
                size_t dst_bit = k % bits_per_elt;
                size_t di = dst_elt * bits_per_elt + dst_bit;
                size_t si = i * bits_per_elt + static_cast<size_t>(position);
                d.labels[di] = r.labels[si];
                if (m) {
                    d.abits[di] = r.abits[si];
                    d.lam[di] = r.lam[si];
                }
            }
        });
    }

    // Inverse of pack_from. Bit (k % bits_per_elt) of source element
    // (k / bits_per_elt) lands at bit `position` of destination element k.
    void unpack_from(const YSharedVector& src, int position) {
        assert(position >= 0 && static_cast<size_t>(position) < bits_per_elt);
        size_t total = std::min(n_elts_, src.n_elts_ * bits_per_elt);
        materialize_inplace();
        const bool m = mal();
        Run d = run_at_(0);
        YSharedVector sf = src.flat();
        const Label* sl = sf.view();
        const AuthBit* sa = sf.abits();
        const uint8_t* sm = sf.lam();
        for (size_t k = 0; k < total; ++k) {
            size_t src_elt = k / bits_per_elt;
            size_t src_bit = k % bits_per_elt;
            size_t di = k * bits_per_elt + static_cast<size_t>(position);
            size_t si = src_elt * bits_per_elt + src_bit;
            d.labels[di] = sl[si];
            if (m) {
                d.abits[di] = sa[si];
                d.lam[di] = sm[si];
            }
        }
    }

    // Elementwise ripple-carry adder. Returns (this + other) mod
    // 2^bits_per_elt alongside the per-bit carry-in vector. Each element is an
    // independent `bits_per_elt`-bit lane; see `ripple_carry_add`.
    std::pair<YSharedVector, YSharedVector> ripple_carry_adder_with_carry(
        const YSharedVector& other) const {
        assert(n_elts_ == other.n_elts_);
        // The adder chains carries across the whole lane, so it needs flat
        // operands; slices already are, only a concatenated view pays a copy.
        YSharedVector af = flat(), bf = other.flat();
        YSharedVector sum(n_elts_, engine), carry(n_elts_, engine);
        const bool m = mal();
        ripple_carry_add(ctx_, af.view(), bf.view(), sum.mutable_view(), carry.mutable_view(),
                         n_elts_, bits_per_elt, m ? af.abits() : nullptr, m ? bf.abits() : nullptr,
                         m ? sum.mutable_abits() : nullptr, m ? carry.mutable_abits() : nullptr,
                         m ? af.lam() : nullptr, m ? bf.lam() : nullptr,
                         m ? sum.mutable_lam() : nullptr, m ? carry.mutable_lam() : nullptr);
        return {std::move(sum), std::move(carry)};
    }

    // Count every 1-bit across all wires of `*this` and return the total as a
    // single-element YSharedVector. Pads to the next power of two with zero
    // wires and tree-reduces pairwise with a single-word Kogge-Stone adder.
    YSharedVector popcount() const {
        constexpr size_t B = bits_per_elt;
        const size_t K = effective_bits_;
        size_t total_bits = n_elts_ * K;
        if (total_bits == 0) {
            return YSharedVector(1, engine);
        }

        size_t L = 1;
        while (L < total_bits) {
            L <<= 1;
        }

        YSharedVector cur(L, engine);
        {
            Run d = cur.run_at_(0);
            const bool m = mal();
            each_run_([&](size_t e0, const Run& r) {
                for (size_t i = 0; i < r.len; ++i) {
                    for (size_t b = 0; b < K; ++b) {
                        size_t di = ((e0 + i) * K + b) * B;
                        size_t si = i * B + b;
                        d.labels[di] = r.labels[si];
                        if (m) {
                            d.abits[di] = r.abits[si];
                            d.lam[di] = r.lam[si];
                        }
                    }
                }
            });
        }

        size_t width = L;
        while (width > 1) {
            size_t half = width / 2;
            // Both halves are slices over `cur`'s store, so the tree reduction
            // adds in place rather than copying each level into fresh buffers.
            auto [sum, _carry] =
                cur.slice(0, half).ripple_carry_adder_with_carry(cur.slice(half, width));
            cur = std::move(sum);
            width = half;
        }
        return cur;
    }

    size_t n_wires() const { return n_elts_ * bits_per_elt; }
    size_t size() const { return n_elts_; }
    GarbleContext& ctx() const { return *ctx_; }

    /**
     * @brief Y -> B. Semi-honest: non-interactive; P0's boolean share is the
     * packed LSBs of its zero-labels, P1's the packed LSBs of its active labels,
     * and their XOR is the value. Malicious (SPDZ2k): authenticated, one daBit
     * per bit (see RunTime::y2a_dabit_).
     */
    template <typename EVector>
    auto y2b() const {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        // Malicious: the label lsbs are masked values, not shares. Boolean and arithmetic
        // shares are the same SPDZ2k representation (a whole authenticated value, not packed
        // bits), so Y -> B is the authenticated daBit conversion, relabelled. The result is
        // the engine's own B-share type; `EVector` names the semi-honest container.
        auto a = engine.y2a_dabit_(*this, bits_per_elt);
        return typename Engine::template BSVector<S>(std::move(a.vector), engine);
#else
        engine.flush_yao();
        size_t n = n_elts_;
        Vector<S> mine(n);
        each_run_([&](size_t e0, const Run& r) {
            for (size_t i = 0; i < r.len; ++i) {
                std::make_unsigned_t<S> v = 0;
                for (size_t b = 0; b < bits_per_elt; ++b) {
                    v |= (std::make_unsigned_t<S>(lsb(r.labels[i * bits_per_elt + b])) << b);
                }
                mine[e0 + i] = static_cast<S>(v);
            }
        });
        BSharedVector<S, EVector, Engine> out(n, engine);
        out.vector(0) = mine;
        return out;
#endif
    }

    /**
     * @brief Y -> A. Non-interactive `y2b` followed by per-bit `b2a_bit`
     * summed with `2^b` weights.
     */
    template <typename EVector>
    auto y2a() const {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        return engine.y2a_dabit_(*this, bits_per_elt);
#else
        auto b = y2b<EVector>();
        ASharedVector<S, EVector, Engine> acc(n_elts_, engine);
        for (size_t bit = 0; bit < bits_per_elt; ++bit) {
            BSharedVector<S, EVector, Engine> shifted(n_elts_, engine);
            shifted.bit_logical_right_shift(b, static_cast<int>(bit));
            shifted.mask(S(1));
            auto a_bit = shifted.b2a_bit();
            *a_bit *= static_cast<S>(static_cast<std::make_unsigned_t<S>>(1) << bit);
            acc += *a_bit;
        }
        return acc;
#endif
    }

    /**
     * @brief Single-bit Y -> A. Extracts bit 0 from each element via `y2b`,
     * masks to a single bit, and runs `b2a_bit`.
     */
    template <typename EVector>
    auto y2a_bit() const {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
        // Only bit 0 crosses: one daBit per element instead of one per bit.
        return std::make_unique<typename Engine::template ASVector<S>>(engine.y2a_dabit_(*this, 1));
#else
        auto b = y2b<EVector>();
        b.mask(S(1));
        return b.b2a_bit();
#endif
    }

   private:
    // Tag for the storage-free constructor used by the view builders, which
    // install their segments afterwards.
    struct ViewInit {};

    YSharedVector(ViewInit, Engine& engine_, GarbleContext* ctx)
        : engine(engine_), n_elts_(0), ctx_(ctx), effective_bits_(bits_per_elt) {}

    // Wire pointers for one contiguous run of `len` elements. The malicious
    // lanes are null in semi-honest mode.
    struct Run {
        Label* labels;
        AuthBit* abits;
        uint8_t* lam;
        size_t len;
    };

    static Label* labels_of(const Segment& s) {
        return s.store->labels.data() + s.off * bits_per_elt;
    }
    static AuthBit* abits_of(const Segment& s) {
        return s.store->abits.empty() ? nullptr : s.store->abits.data() + s.off * bits_per_elt;
    }
    static uint8_t* lam_of(const Segment& s) {
        return s.store->lam.empty() ? nullptr : s.store->lam.data() + s.off * bits_per_elt;
    }

    Label* contiguous_labels_() const {
        assert(contiguous() && "wire pointers need a contiguous vector; call flat() first");
        return labels_of(segs_[0]);
    }
    AuthBit* contiguous_abits_() const {
        assert(contiguous() && "wire pointers need a contiguous vector; call flat() first");
        return abits_of(segs_[0]);
    }
    uint8_t* contiguous_lam_() const {
        assert(contiguous() && "wire pointers need a contiguous vector; call flat() first");
        return lam_of(segs_[0]);
    }

    // Allocate a fresh zero-filled store as a single full-length segment. A
    // default AuthBit + 0 mask is the public-0 wire, matching the ZeroBlock
    // label default (masked value 0 -> value 0).
    Segment make_store_(size_t n) const {
        auto st = std::make_shared<Store>();
        st->labels.assign(n * bits_per_elt, oc::ZeroBlock);
        if (ctx_->malicious) {
            st->abits.assign(n * bits_per_elt, AuthBit{});
            st->lam.assign(n * bits_per_elt, 0);
        }
        return Segment{std::move(st), 0, n};
    }

    // Copy every segment's wires into one fresh contiguous store.
    Segment gather_() const {
        Segment out = make_store_(n_elts_);
        Store& st = *out.store;
        size_t w = 0;
        for (const auto& s : segs_) {
            size_t nw = s.len * bits_per_elt;
            size_t so = s.off * bits_per_elt;
            std::copy_n(s.store->labels.begin() + so, nw, st.labels.begin() + w);
            if (!st.abits.empty()) {
                std::copy_n(s.store->abits.begin() + so, nw, st.abits.begin() + w);
                std::copy_n(s.store->lam.begin() + so, nw, st.lam.begin() + w);
            }
            w += nw;
        }
        return out;
    }

    // Adopt `segs` as this vector's storage, dropping empty runs and keeping at
    // least one segment so an empty vector still counts as contiguous.
    void set_segments_(std::vector<Segment>&& segs) {
        segs_.clear();
        n_elts_ = 0;
        for (auto& s : segs) {
            if (s.len == 0) {
                continue;
            }
            n_elts_ += s.len;
            segs_.push_back(std::move(s));
        }
        if (segs_.empty()) {
            segs_.push_back(make_store_(0));
        }
    }

    // Wire pointers at global element `e`, plus how many elements remain in its
    // segment, so callers can process a maximal contiguous run at a time.
    Run run_at_(size_t e) const {
        for (const auto& s : segs_) {
            if (e < s.len) {
                size_t w = e * bits_per_elt;
                AuthBit* a = abits_of(s);
                uint8_t* l = lam_of(s);
                return Run{labels_of(s) + w, a ? a + w : nullptr, l ? l + w : nullptr, s.len - e};
            }
            e -= s.len;
        }
        return Run{nullptr, nullptr, nullptr, 0};
    }

    // Hand each contiguous run of `*this` to `body(elt_offset, run)`.
    template <typename F>
    void each_run_(F&& body) const {
        size_t e = 0;
        for (const auto& s : segs_) {
            body(e, Run{labels_of(s), abits_of(s), lam_of(s), s.len});
            e += s.len;
        }
    }

    // Split [0, n_elts_) at the union of `*this`'s and `other`'s segment
    // boundaries and hand each piece to `body(a_run, b_run, elt_offset, len)`,
    // so both operands are addressable with plain pointers inside the body.
    template <typename F>
    void zip_runs_(const YSharedVector& other, F&& body) const {
        size_t e = 0;
        while (e < n_elts_) {
            Run a = run_at_(e), b = other.run_at_(e);
            size_t len = std::min(a.len, b.len);
            body(a, b, e, len);
            e += len;
        }
    }

    // Shared body of the two bit shifts: `src_bit(b)` gives the source bit
    // position feeding destination bit `b`; out-of-range sources become
    // constant-0 wires.
    template <typename F>
    void bit_shift_(const YSharedVector& in, F src_bit) {
        materialize_inplace();
        const bool m = mal();
        Run d = run_at_(0);
        in.each_run_([&](size_t e0, const Run& r) {
            for (size_t i = 0; i < r.len; ++i) {
                for (size_t b = 0; b < bits_per_elt; ++b) {
                    int src = src_bit(b);
                    bool ok = (src >= 0 && src < static_cast<int>(bits_per_elt));
                    size_t si = i * bits_per_elt + static_cast<size_t>(src);
                    size_t di = (e0 + i) * bits_per_elt + b;
                    d.labels[di] = ok ? r.labels[si] : oc::ZeroBlock;
                    if (m) {
                        d.abits[di] = ok ? r.abits[si] : AuthBit{};
                        d.lam[di] = ok ? r.lam[si] : uint8_t{0};
                    }
                }
            }
        });
    }

    // Build a length-`total` vector whose element `d` copies source element
    // `src_elt(d)`. Backs the two broadcast helpers.
    template <typename F>
    YSharedVector broadcast_(size_t total, F src_elt) const {
        YSharedVector sf = flat();
        const Label* sl = sf.view();
        const AuthBit* sa = sf.abits();
        const uint8_t* sm = sf.lam();
        YSharedVector out(total, engine);
        Run d = out.run_at_(0);
        const bool m = mal();
        const size_t bpe = bits_per_elt;
        par_each_(total, [&](size_t s, size_t e) {
            for (size_t dst = s; dst < e; ++dst) {
                size_t src = src_elt(dst);
                for (size_t b = 0; b < bpe; ++b) {
                    d.labels[dst * bpe + b] = sl[src * bpe + b];
                    if (m) {
                        d.abits[dst * bpe + b] = sa[src * bpe + b];
                        d.lam[dst * bpe + b] = sm[src * bpe + b];
                    }
                }
            }
        });
        return out;
    }

    size_t n_elts_;
    // The wires of this vector, in order. Exactly one segment for an owning
    // vector or a slice; `concatenated_view` produces several.
    std::vector<Segment> segs_;
    GarbleContext* ctx_;
    size_t effective_bits_;
};

}  // namespace cdough::yao

namespace cdough {

/**
 * @brief B -> Y (OT-based). P0 picks fresh zero-labels per bit; the two OT
 * messages are `(W ^ b0*delta, W ^ b0*delta ^ delta)`. P1 selects with its
 * share bit, landing on `W ^ (b0^b1)*delta`.
 */
template <typename Share, typename EVector, typename Engine>
yao::YSharedVector<Share, Engine> BSharedVector<Share, EVector, Engine>::b2y() const {
#ifdef MPC_PROTOCOL_SPDZ_2K_NPC
    // Malicious: a SPDZ2k "Boolean" share is a whole authenticated value, so B -> Y is the
    // authenticated edaBit conversion (see RunTime::a2y_edabit_).
    auto shares = this->vector;  // shallow: Vector copies share storage
    return this->engine.a2y_edabit_(
        typename Engine::template ASVector<Share>(std::move(shares), this->engine));
#else
    auto& engine = this->engine;
    auto& gc = engine.gc_yao();
    auto& input_ot = engine.input_ot_yao();
    gc.flush_yao();
    constexpr size_t bpe = yao::YSharedVector<Share, Engine>::bits_per_elt;
    size_t n = this->size();
    size_t n_wires = n * bpe;

    auto unpack = [&](const Vector<Share>& packed, std::vector<uint8_t>& bits) {
        for (size_t e = 0; e < n; ++e) {
            auto u = static_cast<std::make_unsigned_t<Share>>(packed[e]);
            for (size_t bb = 0; bb < bpe; ++bb) {
                bits[e * bpe + bb] = (u >> bb) & 1u;
            }
        }
    };

    if (engine.getPartyID() == 0) {
        std::vector<uint8_t> b0_bits(n_wires);
        unpack(this->vector(0), b0_bits);
        std::vector<yao::Label> W0(n_wires), M0(n_wires), M1(n_wires);
        for (size_t i = 0; i < n_wires; ++i) {
            W0[i] = gc.prng.template get<yao::Label>();
            M0[i] = b0_bits[i] ? (W0[i] ^ gc.delta) : W0[i];
            M1[i] = M0[i] ^ gc.delta;
        }
        std::vector<uint8_t> ignored;
        input_ot.batched_chosen_ot(M0, M1, ignored);
        return yao::YSharedVector<Share, Engine>::from_labels(n, std::move(W0), engine);
    }

    std::vector<uint8_t> b1_bits(n_wires);
    unpack(this->vector(0), b1_bits);
    std::vector<yao::Label> empty;
    auto Wa = input_ot.batched_chosen_ot(empty, empty, b1_bits);
    return yao::YSharedVector<Share, Engine>::from_labels(n, std::move(Wa), engine);
#endif
}

/**
 * @brief A -> Y. Existing `ASharedVector::a2b` followed by `b2y`.
 */
template <typename Share, typename EVector, typename Engine>
yao::YSharedVector<Share, Engine> ASharedVector<Share, EVector, Engine>::a2y() const {
    auto b = this->a2b();
    return b->b2y();
}

}  // namespace cdough
