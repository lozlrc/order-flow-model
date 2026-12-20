// trade -- is a better prediction worth anything to a market maker?
//
//   build/trade <day>                      cut-offs from 13:15-14:14, test after
//   build/trade <validation day> <test day>
//   build/trade --explore <day>            every cut-off on one day, no test
//
// The engine's plain market maker quotes both sides of all 40 symbols and steps
// back from the side the signal is against. Only the signal changes. Each signal
// gets its own cut-off, chosen on the validation period, then one run on the test
// period, which neither the models nor the cut-offs have seen.
//
// Fills come from the engine's simulator: real queue position, 20 us each way,
// $0.0030 to take, $0.0020 rebate to add. The fee levels are assumptions.
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cstdlib>
#include <random>
#include <string>

#include "gateway.hpp"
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
    // Through the engine's order manager, like any other strategy. Left to
    // itself the maker only counts fills it has heard about, and a fill that
    // crosses a cancel on the wire takes it past its limit.
    using Trader = Gateway<SignalMaker>;
    SimFarm<Trader> farm;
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

struct Total { double pnl = 0, markout = 0; uint64_t shares = 0, marked = 0; std::vector<std::array<double, 4>> by_symbol; };  // P&L, shares, markout, marked

const std::vector<double> kCuts = {0.05, 0.1, 0.15, 0.2, 0.3, 0.4, 0.5};
using Table = std::array<std::vector<Total>, kSignals>;  // [signal][cut-off]

// One pass over a day with every signal and cut-off trading side by side.
Table trade_day(const char* path, uint64_t from, uint64_t to, const flow::Model* const models[3]) {
    const flow::Universe u(path, "symbols.txt");
    const size_t n = u.names.size();
    Signals sig{std::vector<std::array<float, kSignals>>(n), models[0], models[1], models[2]};
    Desk desk(u, sig);
    const SimConfig cfg{FillModel::Queue, 20'000, 20'000, 30, 20};
    const QuoteMaker::Config base;
    OmsLimits limits;
    limits.max_order_shares = base.size;
    limits.max_position = base.max_position;
    for (int k = 0; k < kSignals; ++k)
        for (double cut : kCuts)
            for (size_t i = 0; i < n; ++i) {
                QuoteMaker::Config c;
                c.lean = k ? cut : 2.0;
                c.start = from; c.stop = to; c.flat = to;
                desk.farm.add(u.locates[i], cfg, Desk::Trader(SignalMaker(c, &sig.now[i][size_t(k)]), u.names[i], limits));
            }
    Feed<Desk> feed(desk);
    const auto r = run_file(path, feed, ~0ull, 0);
    Table t;
    uint64_t open = 0, stopped = 0;
    int64_t peak = 0;
    size_t at = 0;
    for (auto& row : t)
        for (size_t c = 0; c < kCuts.size(); ++c) {
            Total x;
            for (size_t i = 0; i < n; ++i) {
                const auto& s = *desk.farm.sims()[at++];
                const Account& a = s.account();
                const Top q = feed.mkt.top(u.locates[i]);
                open += a.position != 0;
                peak = std::max(peak, s.peak_position());
                stopped += s.strategy().oms().killed() != KillReason::None;
                const double p = double(a.marked(q.bid_px, q.ask_px)) / 1e4, m = s.avg_markout() * double(s.markout_shares());
                x.by_symbol.push_back({p, double(a.shares), m, double(s.markout_shares())});
                x.pnl += p;
                x.shares += a.shares;
                x.markout += m;
                x.marked += s.markout_shares();
            }
            row.push_back(std::move(x));
        }
    std::printf("%s: %" PRIu64 " messages in %.0f s, anomalies %" PRIu64 "\n", path, r.msgs, r.wall_s, feed.anomalies());
    std::printf("  largest position %" PRId64 " of %" PRId64 " allowed, %" PRIu64 " traders not flat at the end, %" PRIu64 " kill switches tripped\n",
                peak, base.max_position, open, stopped);
    return t;
}

const char* kHead = "%-18s %6s %12s %12s %14s %16s\n";
void line(const char* name, double cut, const Total& x) {
    char c[16] = "-";
    if (cut > 0) std::snprintf(c, sizeof c, "%.2f", cut);
    std::printf("%-18s %6s %12" PRIu64 " %12.0f %14.3f %16.3f\n", name, c, x.shares, x.pnl,
                x.shares ? 100.0 * x.pnl / double(x.shares) : 0.0, x.marked ? x.markout / double(x.marked) / 100 : 0.0);
}
void everything(const char* title, const Table& t) {
    std::printf("\n%s: every cut-off\n", title);
    std::printf(kHead, "signal", "cut", "shares", "P&L $", "cents/share", "cents after 1s");
    line(kName[0], 0, t[0][0]);
    for (size_t k = 1; k < kSignals; ++k)
        for (size_t c = 0; c < kCuts.size(); ++c) line(kName[k], kCuts[c], t[k][c]);
}

// Difference a - b in a per-share figure, with a 95% interval from resampling symbols.
void compare(const char* what, const Total& a, const Total& b, size_t value, size_t weight, double unit) {
    std::mt19937_64 rng(1);
    const size_t n = a.by_symbol.size();
    auto gap = [&](const std::vector<size_t>& pick) {
        double v[2] = {0, 0}, w[2] = {0, 0};
        for (size_t i : pick) {
            v[0] += a.by_symbol[i][value]; w[0] += a.by_symbol[i][weight];
            v[1] += b.by_symbol[i][value]; w[1] += b.by_symbol[i][weight];
        }
        return unit * ((w[0] > 0 ? v[0] / w[0] : 0) - (w[1] > 0 ? v[1] / w[1] : 0));
    };
    std::vector<size_t> all(n), pick(n);
    for (size_t i = 0; i < n; ++i) all[i] = i;
    std::vector<double> draws;
    for (int d = 0; d < 4000; ++d) {
        for (size_t& i : pick) i = rng() % n;
        draws.push_back(gap(pick));
    }
    std::sort(draws.begin(), draws.end());
    std::printf("    %-24s %+.3f cents  [%+.3f, %+.3f]\n", what, gap(all), draws[100], draws[3899]);
}
}  // namespace

int main(int argc, char** argv) {
    const bool look = argc == 3 && std::string(argv[1]) == "--explore";
    if (argc != 2 && argc != 3) { std::fprintf(stderr, "usage: %s <day>  |  <validation day> <test day>  |  --explore <day>\n", argv[0]); return 2; }
    const flow::Model imbalance("models/imbalance_only.txt"), linear("models/linear_book_flow.txt"), net("models/network_book_flow.txt");
    const flow::Model* const models[3] = {&imbalance, &linear, &net};
    if (look) {  // one whole day, no choices made, nothing compared with an unseen day
        everything("EXPLORATION, not a test", trade_day(argv[2], flow::hms(9, 45), flow::hms(15, 45), models));
        return 0;
    }
    const bool days = argc == 3;
    const Table valid = days ? trade_day(argv[1], flow::hms(9, 45), flow::hms(15, 45), models)
                             : trade_day(argv[1], flow::hms(13, 15), flow::hms(14, 14), models);
    const Table test = days ? trade_day(argv[2], flow::hms(9, 45), flow::hms(15, 45), models)
                            : trade_day(argv[1], flow::hms(14, 15), flow::hms(15, 45), models);
    everything("VALIDATION", valid);
    everything("TEST", test);

    size_t best[kSignals] = {}, level[kSignals] = {};
    for (size_t k = 1; k < kSignals; ++k)
        for (size_t c = 1; c < kCuts.size(); ++c)
            if (valid[k][c].pnl > valid[k][best[k]].pnl) best[k] = c;
    const double volume = double(valid[1][best[1]].shares);
    auto off = [&](size_t k, size_t c) { return std::fabs(std::log(double(valid[k][c].shares) / volume)); };
    level[1] = best[1];
    for (size_t k = 2; k < kSignals; ++k)
        for (size_t c = 1; c < kCuts.size(); ++c)
            if (off(k, c) < off(k, level[k])) level[k] = c;

    for (int round = 0; round < 2; ++round) {
        const size_t* cut = round ? level : best;
        std::printf("\nTEST, %s\n", round ? "cut-offs with about the same validation volume" : "cut-offs with the best validation P&L");
        std::printf(kHead, "signal", "cut", "shares", "P&L $", "cents/share", "cents after 1s");
        for (size_t k = 0; k < kSignals; ++k) line(kName[k], k ? kCuts[cut[k]] : 0, test[k][cut[k]]);
        for (size_t k = 2; k < kSignals; ++k) {
            const Total &a = test[k][cut[k]], &b = test[1][cut[1]];
            std::printf("  %s minus queue imbalance\n", kName[k]);
            compare("P&L per share", a, b, 0, 1, 100);
            compare("price move after a fill", a, b, 2, 3, 0.01);
        }
    }
    return 0;
}
