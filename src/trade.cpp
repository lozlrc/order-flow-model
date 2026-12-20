// trade -- is a better prediction worth anything to a market maker?
//
//   build/trade data/07302019.NASDAQ_ITCH50
//
// The engine's plain market maker quotes both sides of all 40 symbols and steps
// back from the side the signal is against. Only the signal changes. Each signal
// gets its own cut-off, chosen on the validation hour, then one run on the test
// period, which neither the models nor the cut-offs have seen.
//
// Fills come from the engine's simulator: real queue position, 20 us each way,
// $0.0030 to take, $0.0020 rebate to add. The fee levels are assumptions.
#include <cinttypes>
#include <cstdlib>

#include "maker.hpp"
#include "model.hpp"
#include "sim.hpp"
#include "universe.hpp"

namespace {
using namespace lob;
constexpr int kSignals = 4;
const char* kName[kSignals] = {"no signal", "queue imbalance", "linear model", "neural network"};

// QuoteMaker decides from the imbalance of the Top it is shown. Show it one
// whose imbalance IS the signal: 2 x P(up) - 1, between -1 and +1.
class SignalMaker {
  public:
    SignalMaker() = default;
    SignalMaker(QuoteMaker::Config c, const float* signal) : maker_(c), signal_(signal) {}
    template <class Sim>
    void on_book(Sim& sim, const Top& t, uint64_t ts) {
        Top z = t;
        const double s = *signal_;
        z.bid_qty = uint64_t((1.0 + s) * 1e6) + 1;
        z.ask_qty = uint64_t((1.0 - s) * 1e6) + 1;
        maker_.on_book(sim, z, ts);
    }
    template <class Sim> void on_fill(Sim& s, const ExchangeReport& r, uint64_t ts) { maker_.on_fill(s, r, ts); }
    template <class Sim> void on_ack(Sim& s, const ExchangeReport& r, uint64_t ts) { maker_.on_ack(s, r, ts); }

  private:
    QuoteMaker maker_;
    const float* signal_ = nullptr;
};

struct Signals {
    std::vector<std::array<float, kSignals>> now;  // per symbol
    const flow::Model *imbalance, *linear, *net;
};

// Features and scores first, then the simulated traders that read them.
struct Desk {
    const flow::Universe& u;
    Signals& s;
    std::vector<flow::SymbolFlow> flows;
    SimFarm<SignalMaker> farm;
    Desk(const flow::Universe& universe, Signals& sig) : u(universe), s(sig), flows(universe.names.size()) {}

    void on_before_add(const Market& m, uint16_t l, uint64_t ts) { if (u.index[l] >= 0) farm.on_before_add(m, l, ts); }
    void on_resting(const Market& m, const Resting& e) {
        if (u.index[e.locate] < 0) return;
        farm.on_resting(m, e);
        flows[size_t(u.index[e.locate])].on_resting(e);
    }
    void on_added(const Market& m, const Added& e) {
        if (u.index[e.locate] < 0) return;
        farm.on_added(m, e);
        flows[size_t(u.index[e.locate])].on_added(e);
    }
    void on_book_event(const Market& m, uint16_t l, uint64_t ts) {
        const int i = u.index[l];
        if (i < 0) return;
        auto& f = flows[size_t(i)];
        auto& now = s.now[size_t(i)];
        if (f.on_book(m, l, ts)) {
            flow::Vec x;
            f.compute(m, l, x);
            auto squash = [](float z) { return std::tanh(0.5f * z); };  // log-odds -> 2p - 1
            now = {0.0f, squash((*s.imbalance)(x)), squash((*s.linear)(x)), squash((*s.net)(x))};
        } else {
            now = {};
        }
        farm.on_book_event(m, l, ts);
    }
    void on_trading_state(uint16_t l, bool on) { farm.on_trading_state(l, on); }
};

struct Total { double pnl = 0, markout = 0; uint64_t shares = 0, marked = 0; std::vector<double> by_symbol; };
}  // namespace

int main(int argc, char** argv) {
    if (argc != 2) { std::fprintf(stderr, "usage: %s <itch50-file>\n", argv[0]); return 2; }
    const flow::Universe u(argv[1], "symbols.txt");
    const flow::Model imbalance("models/imbalance_only.txt"), linear("models/linear_book_flow.txt"), net("models/network_book_flow.txt");
    const size_t n = u.names.size();
    Signals sig{std::vector<std::array<float, kSignals>>(n), &imbalance, &linear, &net};
    Desk desk(u, sig);

    const std::vector<double> cuts = {0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5};
    const SimConfig cfg{FillModel::Queue, 20'000, 20'000, 30, 20};
    struct Window { uint64_t from, to; } windows[2] = {{flow::hms(13, 15), flow::hms(14, 14)}, {flow::hms(14, 15), flow::hms(15, 45)}};
    for (const Window& w : windows)
        for (int k = 0; k < kSignals; ++k)
            for (double cut : cuts)
                for (size_t i = 0; i < n; ++i) {
                    QuoteMaker::Config c;
                    c.lean = k ? cut : 2.0;
                    c.start = w.from; c.stop = w.to; c.flat = w.to;
                    desk.farm.add(u.locates[i], cfg, SignalMaker(c, &sig.now[i][size_t(k)]));
                }
    Feed<Desk> feed(desk);
    const auto r = run_file(argv[1], feed, ~0ull, 0);
    std::printf("%" PRIu64 " messages in %.0f s, %zu simulated traders\n", r.msgs, r.wall_s, desk.farm.sims().size());

    size_t at = 0;
    std::vector<Total> t[2][kSignals];
    uint64_t open = 0;
    for (auto& window : t)
        for (auto& row : window)
            for (size_t c = 0; c < cuts.size(); ++c) {
                Total x;
                for (size_t i = 0; i < n; ++i) {
                    const auto& s = *desk.farm.sims()[at++];
                    const Account& a = s.account();
                    const Top q = feed.mkt.top(u.locates[i]);
                    const double p = double(a.marked(q.bid_px, q.ask_px)) / 1e4;
                    open += a.position != 0;
                    x.pnl += p;
                    x.by_symbol.push_back(p);
                    x.shares += a.shares;
                    x.markout += s.avg_markout() * double(s.markout_shares());
                    x.marked += s.markout_shares();
                }
                row.push_back(std::move(x));
            }
    auto line = [](const char* name, double cut, const Total& x) {
        char c[16] = "-";
        if (cut > 0) std::snprintf(c, sizeof c, "%.2f", cut);
        std::printf("%-18s %6s %12" PRIu64 " %12.0f %14.2f %16.2f\n", name, c, x.shares, x.pnl,
                    x.shares ? 100.0 * x.pnl / double(x.shares) : 0.0, x.marked ? x.markout / double(x.marked) / 100 : 0.0);
    };
    const char* head = "%-18s %6s %12s %12s %14s %16s\n";
    for (int w = 0; w < 2; ++w) {
        std::printf("\n%s: every cut-off\n", w ? "TEST 14:15-15:45" : "VALIDATION 13:15-14:14");
        std::printf(head, "signal", "cut", "shares", "P&L $", "cents/share", "cents after 1s");
        line(kName[0], 0, t[w][0][0]);
        for (int k = 1; k < kSignals; ++k)
            for (size_t c = 0; c < cuts.size(); ++c) line(kName[k], cuts[c], t[w][k][c]);
    }
    std::printf("\nTEST, cut-off with the best validation P&L\n");
    std::printf(head, "signal", "cut", "shares", "P&L $", "cents/share", "cents after 1s");
    size_t chosen[kSignals] = {};
    for (int k = 0; k < kSignals; ++k) {
        for (size_t c = 1; k && c < cuts.size(); ++c)
            if (t[0][k][c].pnl > t[0][k][chosen[k]].pnl) chosen[k] = c;
        line(kName[k], k ? cuts[chosen[k]] : 0, t[1][k][chosen[k]]);
    }
    for (int k = 2; k < kSignals; ++k) {
        int better = 0;
        for (size_t i = 0; i < n; ++i) better += t[1][k][chosen[k]].by_symbol[i] > t[1][1][chosen[1]].by_symbol[i];
        std::printf("%s beats queue imbalance in %d of %zu symbols\n", kName[k], better, n);
    }
    if (open) std::printf("note: %" PRIu64 " simulated traders did not finish flat\n", open);
    return 0;
}
