// Features against a slow recomputation from the full event history, and the
// symmetry the models rely on: swap bid and ask, and the signed ones flip.
#include <cassert>
#include <cstdio>
#include <random>

#include "features.hpp"

using namespace lob;
constexpr uint16_t L = 3;

struct Event { double t; int flow; float v; };

// One symbol, driven with the engine's real hook order. `mirror` reflects every
// price around 100.00 and swaps the sides.
struct Rig {
    Market m;
    flow::SymbolFlow f;
    bool mirror;
    std::vector<Event> log;              // signed volumes, recomputed here by hand
    std::vector<std::pair<double, float>> moves;
    std::vector<double> events;
    bool usable = false;
    explicit Rig(bool mi) : mirror(mi) {}
    uint8_t sd(uint8_t s) const { return mirror ? s ^ 1 : s; }
    uint32_t px(uint32_t p) const { return mirror ? 2'000'000 - p : p; }

    void book(uint64_t ts, const Top& before) {
        usable = f.on_book(m, L, ts);
        events.push_back(double(ts) * 1e-9);
        const Top a = before, b = m.top(L);
        if (!a.bid_px || !a.ask_px || a.bid_px >= a.ask_px || !b.bid_px || !b.ask_px || b.bid_px >= b.ask_px) return;
        double e = 0;
        if (b.bid_px >= a.bid_px) e += double(b.bid_qty);
        if (b.bid_px <= a.bid_px) e -= double(a.bid_qty);
        if (b.ask_px <= a.ask_px) e -= double(b.ask_qty);
        if (b.ask_px >= a.ask_px) e += double(a.ask_qty);
        log.push_back({double(ts) * 1e-9, 0, float(e)});
        const double mv = (double(b.bid_px) + b.ask_px - a.bid_px - a.ask_px) / 200.0;
        if (mv != 0) moves.emplace_back(double(ts) * 1e-9, float(mv));
    }
    bool near(uint8_t side, uint32_t p, const Top& t) const {
        if (!t.bid_px || !t.ask_px || t.bid_px >= t.ask_px) return false;
        return side == 0 ? p + 500 >= t.bid_px : p <= t.ask_px + 500;
    }
    void add(uint64_t ts, uint64_t ref, uint8_t side0, uint32_t sh, uint32_t p0) {
        const uint8_t side = sd(side0);
        const uint32_t p = px(p0);
        const Top t = m.top(L);
        m.add(ref, L, side, sh, p);
        f.on_added({ts, p, sh, L, side});
        if (near(side, p, t)) log.push_back({double(ts) * 1e-9, 2, side == 0 ? float(sh) : -float(sh)});
        book(ts, t);
    }
    void cut(uint64_t ts, uint64_t ref, uint32_t sh, bool exec) {
        const Order* o = m.order(ref);
        const Top t = m.top(L);
        const uint32_t n = std::min(sh, o->shares), p = m.price_of(*o);
        const uint8_t side = o->side;
        f.on_resting({ts, p, n, o->seq, L, side, exec});
        if (exec) log.push_back({double(ts) * 1e-9, 1, side == 1 ? float(n) : -float(n)});
        else if (near(side, p, t)) log.push_back({double(ts) * 1e-9, 3, side == 1 ? float(n) : -float(n)});
        m.reduce(ref, sh);
        book(ts, t);
    }
};

int main() {
    uint64_t checked = 0;
    for (uint64_t seed = 1; seed <= 8; ++seed) {
        std::mt19937_64 rng(seed);
        Rig a(false), b(true);
        std::vector<uint64_t> live;
        uint64_t ts = 34'200'000'000'000ull, ref = 1;
        for (int i = 0; i < 12000; ++i) {
            ts += rng() % 40'000'000;
            if (live.size() < 40 || rng() % 2) {
                const uint8_t side = uint8_t(rng() % 2);
                const uint32_t p = uint32_t(1'000'000 + (side ? 100 : -100) * int(1 + rng() % 9) + (rng() % 1500 == 0 ? (side ? -150 : 150) : 0));
                const uint32_t sh = uint32_t(1 + rng() % 400);
                a.add(ts, ref, side, sh, p);
                b.add(ts, ref, side, sh, p);
                live.push_back(ref++);
            } else {
                const size_t k = rng() % live.size();
                const uint32_t sh = uint32_t(1 + rng() % 400);
                const bool exec = rng() % 3 == 0;
                a.cut(ts, live[k], sh, exec);
                b.cut(ts, live[k], sh, exec);
                if (!a.m.order(live[k])) { live[k] = live.back(); live.pop_back(); }
            }
            assert(a.usable == b.usable);
            if (!a.usable || i % 11) continue;
            flow::Vec x, y;
            a.f.compute(a.m, L, x);
            b.f.compute(b.m, L, y);
            for (int k = 0; k < flow::kFeatures; ++k) {
                const float want = flow::is_signed(k) ? -y[size_t(k)] : y[size_t(k)];
                assert(std::fabs(x[size_t(k)] - want) < 2e-3f);
            }
            // flows and momentum, summed from scratch with their decay
            const double now = double(ts) * 1e-9;
            double flows[4][3] = {}, mom[2] = {};
            for (const Event& e : a.log)
                for (int j = 0; j < 3; ++j) flows[e.flow][j] += e.v * std::exp(-(now - e.t) / flow::kTau[j]);
            for (auto& [t, v] : a.moves) { mom[0] += v * std::exp(-(now - t)); mom[1] += v * std::exp(-(now - t) / 10.0); }
            // features 3..14 are squash(flow / typical size): undo the unknown unit using ratios of one flow
            const double s = std::fabs(x[5]), unsquashed = (s * s + s * std::sqrt(s * s + 4)) / 2;
            const double unit = unsquashed / std::max(1e-9, std::fabs(flows[0][2]));
            for (int f = 0; f < 4; ++f)
                for (int j = 0; j < 3; ++j)
                    assert(std::fabs(double(x[size_t(3 + f * 3 + j)]) - double(flow::squash(float(flows[f][j] * unit)))) < 2e-2);
            assert(std::fabs(x[15] - flow::squash(float(mom[0]))) < 5e-3 && std::fabs(x[16] - flow::squash(float(mom[1]))) < 5e-3);
            for (int j = 0; j < 2; ++j) {
                double ofi = 0, trades = 0, move = 0;
                for (const Event& e : a.log)
                    if (e.flow < 2) (e.flow ? trades : ofi) += e.v * std::exp(-(now - e.t) / flow::kFast[j]);
                for (auto& [t, v] : a.moves) move += v * std::exp(-(now - t) / flow::kFast[j]);
                assert(std::fabs(double(x[size_t(20 + j)]) - double(flow::squash(float(ofi * unit)))) < 2e-2);
                assert(std::fabs(double(x[size_t(22 + j)]) - double(flow::squash(float(trades * unit)))) < 2e-2);
                assert(std::fabs(x[size_t(24 + j)] - flow::squash(float(move))) < 5e-3);
            }
            ++checked;
        }
    }
    std::printf("features ok: %llu snapshots match a from-scratch recomputation and flip with the book\n", (unsigned long long)checked);
    return 0;
}
