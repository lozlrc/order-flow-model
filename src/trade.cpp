// trade -- is a better prediction worth anything to a market maker?
//
//   build/trade choose <day> > models/cutoffs.txt     pick cut-offs on a day already used
//   build/trade score <day> <out.tsv>                 one run with those, nothing to pick
//
// The engine's plain market maker quotes both sides of every symbol and steps back
// from the side the signal is against. Only the signal changes. A signal's cut-off
// is how strong it must be before the maker steps back. They are set so that every
// signal trades about the same number of shares on the day used for choosing;
// otherwise the pickiest signal wins by trading less.
//
// Fills come from the engine's simulator: real queue position, 20 us for an order
// to arrive and 20 us for a fill to be reported, $0.0030 to take, $0.0020 rebate to
// add. Market data is assumed to arrive at once. The fee levels are assumptions.
#include <algorithm>
#include <array>
#include <cinttypes>
#include <cmath>
#include <cstdlib>
#include <fstream>
#include <functional>
#include <map>
#include <string>

#include "gateway.hpp"
#include "maker.hpp"
#include "model.hpp"
#include "sim.hpp"
#include "universe.hpp"

namespace {
using namespace lob;
constexpr int kSignals = 6;
const char* kName[kSignals] = {"none", "imbalance", "linear", "richer_linear", "network", "network_fast"};
using Predictor = std::function<float(const flow::Vec&)>;

std::array<Predictor, kSignals> predictors() {
    return {[](const flow::Vec&) { return 0.0f; },
            flow::Model("models/imbalance_only.txt"), flow::Model("models/linear_book_flow.txt"),
            flow::RicherLinear("models/linear_richer.txt"), flow::Model("models/network_book_flow.txt"),
            flow::Model("models/network_fast.txt")};
}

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

constexpr uint64_t kFrom = flow::hms(9, 45), kTo = flow::hms(15, 45), kBlock = flow::hms(0, 30);
constexpr int64_t kTaker = 30, kRebate = 20;  // 1/10000 dollar per share

struct Totals { double pnl = 0, shares = 0, maker = 0, markout = 0, marked = 0; };

// Features and scores first, then the simulated traders that read them.
struct Desk {
    using Trader = Gateway<SignalMaker>;  // through the order manager: its limit counts orders still in flight
    const flow::Universe& u;
    std::array<Predictor, kSignals> models = predictors();
    std::vector<flow::SymbolFlow> flows;
    std::vector<std::array<float, kSignals>> now;  // each signal, per symbol
    SimFarm<Trader> farm;
    std::vector<std::vector<Totals>> history;      // running totals at the end of every half hour
    uint64_t next = kFrom + kBlock;

    explicit Desk(const flow::Universe& universe) : u(universe), flows(u.names.size()), now(u.names.size()) {}

    void add(size_t symbol, int signal, double cut) {
        QuoteMaker::Config c;
        c.lean = signal ? cut : 2.0;
        c.start = kFrom;
        c.stop = c.flat = kTo;
        OmsLimits limits;
        limits.max_order_shares = c.size;
        limits.max_position = c.max_position;
        const SimConfig sim{FillModel::Queue, 20'000, 20'000, kTaker, kRebate};
        farm.add(u.locates[symbol], sim, Trader(SignalMaker(c, &now[symbol][size_t(signal)]), u.names[symbol], limits));
    }
    void snapshot(const Market& m) {
        history.emplace_back();
        for (const auto& s : farm.sims()) {
            const Account& a = s->account();
            const Top t = m.top(s->locate());
            const double maker = (double(kTaker) * double(a.shares) - double(a.fees)) / double(kTaker + kRebate);
            history.back().push_back({double(a.marked(t.bid_px, t.ask_px)) / 1e4, double(a.shares), maker,
                                      s->avg_markout() * double(s->markout_shares()) / 1e4, double(s->markout_shares())});
        }
    }

    void on_before_add(const Market& m, uint16_t l, uint64_t ts) {
        if (u.index[l] < 0) return;
        while (ts >= next && next < kTo) { snapshot(m); next += kBlock; }
        farm.on_before_add(m, l, ts);
    }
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
        auto& score = now[size_t(i)];
        if (f.on_book(m, l, ts)) {
            flow::Vec x;
            f.compute(m, l, x);
            for (size_t k = 0; k < kSignals; ++k) score[k] = std::tanh(0.5f * models[k](x));  // log-odds -> 2p - 1
        } else {
            score = {};
        }
        farm.on_book_event(m, l, ts);
    }
    void on_trading_state(uint16_t l, bool on) { farm.on_trading_state(l, on); }
};

void replay(const char* path, Desk& desk) {
    Feed<Desk> feed(desk);
    const auto r = run_file(path, feed, ~0ull, 0);
    desk.snapshot(feed.mkt);
    int64_t peak = 0;
    size_t open = 0, stopped = 0;
    for (const auto& s : desk.farm.sims()) {
        peak = std::max(peak, s->peak_position());
        open += s->account().position != 0;
        stopped += s->strategy().oms().killed() != KillReason::None;
    }
    std::fprintf(stderr, "%s: %" PRIu64 " messages in %.0f s, anomalies %" PRIu64 ", largest position %" PRId64
                 ", not flat %zu, kill switches %zu\n", path, r.msgs, r.wall_s, feed.anomalies(), peak, open, stopped);
}

int choose(const char* path) {
    // Queue imbalance keeps the cut-off that earned most on this day with the corrected
    // maker. The others take whichever step of 0.01 trades closest to the same volume.
    constexpr double kAnchor = 0.10;
    const flow::Universe u(path, "symbols.txt");
    Desk desk(u);
    std::vector<double> cuts;
    for (int i = 4; i <= 35; ++i) cuts.push_back(i / 100.0);
    const size_t n = u.names.size();
    for (int k = 1; k < kSignals; ++k)
        for (double c : cuts)
            for (size_t i = 0; i < n; ++i) desk.add(i, k, c);
    replay(path, desk);
    std::map<std::pair<int, size_t>, Totals> sum;
    size_t at = 0;
    for (int k = 1; k < kSignals; ++k)
        for (size_t c = 0; c < cuts.size(); ++c)
            for (size_t i = 0; i < n; ++i) {
                const Totals& t = desk.history.back()[at++];
                Totals& x = sum[{k, c}];
                x.pnl += t.pnl; x.shares += t.shares; x.maker += t.maker; x.markout += t.markout; x.marked += t.marked;
            }
    double volume = 0;
    for (size_t c = 0; c < cuts.size(); ++c) if (std::fabs(cuts[c] - kAnchor) < 1e-9) volume = sum[{1, c}].shares;
    std::fprintf(stderr, "%-14s %5s %10s %8s %12s %14s\n", "signal", "cut", "shares", "P&L $", "cents/share", "cents after 1s");
    for (int k = 1; k < kSignals; ++k) {
        size_t best = 0;
        for (size_t c = 1; c < cuts.size(); ++c)
            if (std::fabs(sum[{k, c}].shares - volume) < std::fabs(sum[{k, best}].shares - volume)) best = c;
        const Totals& x = sum[{k, best}];
        std::printf("%s %.2f\n", kName[k], cuts[best]);
        std::fprintf(stderr, "%-14s %5.2f %10.0f %8.0f %12.3f %14.3f\n", kName[k], cuts[best], x.shares, x.pnl,
                     100 * x.pnl / x.shares, 100 * x.markout / x.marked);
    }
    return 0;
}

int score(const char* path, const char* out) {
    std::map<std::string, double> cut;
    std::ifstream f("models/cutoffs.txt");
    for (std::string name; f >> name;) f >> cut[name];
    const flow::Universe u(path, "symbols.txt");
    Desk desk(u);
    for (int k = 0; k < kSignals; ++k) {
        if (k && !cut.count(kName[k])) { std::fprintf(stderr, "models/cutoffs.txt has no %s\n", kName[k]); return 1; }
        for (size_t i = 0; i < u.names.size(); ++i) desk.add(i, k, k ? cut[kName[k]] : 0);
    }
    replay(path, desk);
    FILE* o = std::fopen(out, "w");
    if (!o) { std::perror(out); return 1; }
    std::fprintf(o, "signal\tsymbol\thalf_hour\tpnl\tshares\tmaker_shares\tmarkout\tmarked\n");
    for (size_t b = 0; b < desk.history.size(); ++b)
        for (size_t j = 0; j < desk.history[b].size(); ++j) {
            const Totals t = desk.history[b][j], p = b ? desk.history[b - 1][j] : Totals{};
            std::fprintf(o, "%s\t%s\t%zu\t%.6f\t%.0f\t%.0f\t%.6f\t%.0f\n", kName[j / u.names.size()],
                         u.names[j % u.names.size()].c_str(), b, t.pnl - p.pnl, t.shares - p.shares, t.maker - p.maker,
                         t.markout - p.markout, t.marked - p.marked);
        }
    std::fclose(o);
    return 0;
}
}  // namespace

int main(int argc, char** argv) {
    const std::string mode = argc > 1 ? argv[1] : "";
    if (mode == "choose" && argc == 3) return choose(argv[2]);
    if (mode == "score" && argc == 4) return score(argv[2], argv[3]);
    std::fprintf(stderr, "usage: %s choose <day>  |  %s score <day> <out.tsv>\n", argv[0], argv[0]);
    return 2;
}
