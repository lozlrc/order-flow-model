// Order flow features for one symbol, updated in constant time from the
// engine's hooks. Every input is something the feed has already said: nothing
// here looks past the message being processed.
//
// Sign convention: positive = pressure towards a higher price. Swapping the
// roles of bid and ask flips the sign of every feature except the three that
// describe the market rather than a direction (is_signed). Training and tests
// both rely on that.
//
//   queue imbalance     (bid size - ask size) / (bid size + ask size)
//   micro offset        imbalance x spread / 2, in ticks: where the
//                       size-weighted price sits relative to the midpoint
//   deep imbalance      the same over the first five levels
//   flows               four signed volumes, each with three memories:
//       ofi             best-level order flow imbalance (Cont, Kukanov and
//                       Stoikov 2014): what changed at the best bid and ask
//       trades          shares bought minus sold by the aggressive side
//       adds, cancels   shares joining / leaving within five ticks of the best
//   momentum            recent midpoint moves in ticks, two memories
//   spread, depth, pace not signed: what kind of market this is right now
//   fast flows          ofi, trades and momentum again, over 1 and 10 ms. Added
//                       later, so they sit at the end and older models, which
//                       never look past the first twenty, still work.
#pragma once

#include <array>
#include <cmath>
#include <cstdint>

#include "engine.hpp"

namespace flow {

constexpr int kFeatures = 26;
constexpr bool is_signed(int i) { return i < 17 || i >= 20; }
constexpr int kMem = 3;                                    // memories per flow
constexpr float kTau[kMem] = {0.1f, 1.0f, 10.0f};          // seconds
constexpr float kFast[2] = {0.001f, 0.010f};
using Vec = std::array<float, kFeatures>;

// Grows like the square root, so one huge order can't drown out the rest.
// A logarithm predicts no better and costs a library call for each feature.
inline float squash(float x) { return x / std::sqrt(1.0f + std::fabs(x)); }

class SymbolFlow {
  public:
    // --- hooks, in the order the engine fires them -----------------------------
    void on_resting(const lob::Resting& e) {
        decay(e.ts);
        const float s = float(e.shares);
        if (e.executed) {                                             // an offer was lifted
            bump(kTrades, e.side == 1 ? s : -s);
            for (float& x : fast_[1]) x += e.side == 1 ? s : -s;
        }
        else if (near(e.side, e.price)) bump(kCancels, e.side == 1 ? s : -s);
    }
    void on_added(const lob::Added& e) {
        decay(e.ts);
        if (near(e.side, e.price)) bump(kAdds, e.side == 0 ? float(e.shares) : -float(e.shares));
    }
    // Returns true when the book is two-sided and uncrossed, so features exist.
    bool on_book(const lob::Market& m, uint16_t locate, uint64_t ts) {
        decay(ts);
        const lob::Top t = m.top(locate);
        const bool ok = t.bid_px && t.ask_px && t.bid_px < t.ask_px;
        if (ok && valid_) {
            float e = 0;
            if (t.bid_px >= top_.bid_px) e += float(t.bid_qty);
            if (t.bid_px <= top_.bid_px) e -= float(top_.bid_qty);
            if (t.ask_px <= top_.ask_px) e -= float(t.ask_qty);
            if (t.ask_px >= top_.ask_px) e += float(top_.ask_qty);
            if (e != 0) {
                bump(kOfi, e);
                for (float& x : fast_[0]) x += e;
            }
            const int64_t move2 = (int64_t(t.bid_px) + t.ask_px) - (int64_t(top_.bid_px) + top_.ask_px);
            if (move2) {
                const float ticks = float(move2) / 200.0f;
                mom_[0] += ticks;
                mom_[1] += ticks;
                for (float& x : fast_[2]) x += ticks;
            }
        }
        if (ok) {
            const float size = 0.5f * float(t.bid_qty + t.ask_qty);
            // one-minute average of the size at the best price, the unit for volumes
            const float w = book_ts_ ? std::exp(-float(ts - book_ts_) * 1e-9f / 60.0f) : 0.0f;
            typical_ = w * typical_ + (1.0f - w) * size;
            book_ts_ = ts;
        }
        pace_[0] += 1;
        pace_[1] += 1;
        top_ = t;
        valid_ = ok;
        return ok && warm_;
    }

    const lob::Top& top() const { return top_; }

    void compute(const lob::Market& m, uint16_t locate, Vec& x) const {
        const float b = float(top_.bid_qty), a = float(top_.ask_qty);
        const float spread = float(top_.ask_px - top_.bid_px) / 100.0f;
        const float imb = (b - a) / (b + a);
        float depth[2] = {0, 0};
        for (uint8_t side = 0; side < 2; ++side) {
            int left = 5;
            m.walk(locate, side, [&](uint32_t, uint64_t q) { depth[side] += float(q); return --left > 0; });
        }
        const float unit = 1.0f / typical_;
        int k = 0;
        x[k++] = imb;
        x[k++] = squash(0.5f * imb * spread);
        x[k++] = (depth[0] - depth[1]) / (depth[0] + depth[1]);
        for (int f = 0; f < 4; ++f)
            for (int j = 0; j < kMem; ++j) x[size_t(k + f * kMem + j)] = squash(flow_[f][j] * unit);
        k += 4 * kMem;
        x[k++] = squash(mom_[0]);
        x[k++] = squash(mom_[1]);
        // not signed
        x[k++] = std::log(spread);
        x[k++] = std::log((b + a) * 0.5f * unit);
        x[k++] = std::log((pace_[0] / kTau[1] + 1.0f) / (pace_[1] / kTau[2] + 1.0f));
        for (int f = 0; f < 3; ++f)
            for (int j = 0; j < 2; ++j) x[size_t(k + f * 2 + j)] = squash(fast_[f][j] * (f < 2 ? unit : 1.0f));
    }

  private:
    enum { kOfi, kTrades, kAdds, kCancels };

    void decay(uint64_t ts) {
        if (ts == last_) return;
        const float dt = last_ ? float(ts - last_) * 1e-9f : 0.0f;
        last_ = ts;
        if (first_ == 0) first_ = ts;
        warm_ = warm_ || ts - first_ > 60'000'000'000ull;
        float d[kMem];
        for (int j = 0; j < kMem; ++j) d[j] = std::exp(-dt / kTau[j]);
        for (auto& f : flow_)
            for (int j = 0; j < kMem; ++j) f[j] *= d[j];
        for (int j = 0; j < 2; ++j) {
            const float q = std::exp(-dt / kFast[j]);
            for (auto& f : fast_) f[j] *= q;
        }
        mom_[0] *= d[1];
        mom_[1] *= d[2];
        pace_[0] *= d[1];
        pace_[1] *= d[2];
    }
    void bump(int f, float v) { for (float& x : flow_[f]) x += v; }
    bool near(uint8_t side, uint32_t px) const {
        if (!valid_) return false;
        return side == 0 ? px + 500 >= top_.bid_px : px <= top_.ask_px + 500;
    }

    float flow_[4][kMem] = {};
    float mom_[2] = {}, pace_[2] = {};
    float fast_[3][2] = {};  // ofi, trades, momentum
    float typical_ = 0;
    lob::Top top_;
    uint64_t last_ = 0, first_ = 0, book_ts_ = 0;
    bool valid_ = false, warm_ = false;
};

}  // namespace flow
