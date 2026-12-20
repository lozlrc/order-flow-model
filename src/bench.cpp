// bench -- what does prediction cost, in nanoseconds?
//
//   build/bench data/07302019.NASDAQ_ITCH50 [rounds]
//
// Replays the same day with one thing added at a time, rotating the order, and
// divides the extra time by the number of predictions made. Every usable book
// update in the 40 symbols is scored, not a sample of them.
#include <algorithm>
#include <cinttypes>
#include <cstdlib>

#include "model.hpp"
#include "universe.hpp"

namespace {
struct Off {
    uint64_t n = 0;
    void operator()(size_t, const flow::SymbolFlow&, const lob::Market&, uint16_t, uint64_t) { ++n; }
};
struct Compute {
    uint64_t n = 0;
    double sum = 0;
    void operator()(size_t, const flow::SymbolFlow& f, const lob::Market& m, uint16_t l, uint64_t) {
        flow::Vec x;
        f.compute(m, l, x);
        for (float v : x) sum += v;  // every feature has to be worked out
        ++n;
    }
};
template <class M>
struct Score {
    const M* model;
    uint64_t n = 0;
    double sum = 0;
    void operator()(size_t, const flow::SymbolFlow& f, const lob::Market& m, uint16_t l, uint64_t) {
        flow::Vec x;
        f.compute(m, l, x);
        sum += (*model)(x);
        ++n;
    }
};
// Every 500th real input, for timing the models by themselves.
struct Keep {
    std::vector<flow::Vec>* out;
    uint64_t n = 0;
    void operator()(size_t, const flow::SymbolFlow& f, const lob::Market& m, uint16_t l, uint64_t) {
        if (n++ % 500 == 0) { out->emplace_back(); f.compute(m, l, out->back()); }
    }
};
template <class M>
double alone(const M& m, const std::vector<flow::Vec>& xs) {
    std::vector<double> took;
    double sum = 0;
    for (int pass = 0; pass < 50; ++pass) {
        const uint64_t t = lob::now_ns();
        for (const auto& x : xs) sum += m(x);
        took.push_back(double(lob::now_ns() - t) / double(xs.size()));
    }
    if (sum == 0.123) std::puts("");  // the compiler must not drop the loop
    std::sort(took.begin(), took.end());
    return took[took.size() / 2];
}
struct Run { double seconds; uint64_t messages, scored; double sum; };

template <class S>
Run replay(const char* path, const flow::Universe& u, S sink) {
    flow::FlowBook<S> book(u, sink);
    lob::Feed<flow::FlowBook<S>> feed(book);
    const auto r = lob::run_file(path, feed, ~0ull, 0);
    if constexpr (requires { sink.sum; }) return {r.wall_s, r.msgs, book.sink().n, book.sink().sum};
    else return {r.wall_s, r.msgs, book.sink().n, 0};
}
double median(std::vector<double> v) { std::sort(v.begin(), v.end()); return v[v.size() / 2]; }
}  // namespace

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <itch50-file> [rounds]\n", argv[0]); return 2; }
    const int rounds = argc > 2 ? std::atoi(argv[2]) : 5;
    const flow::Universe u(argv[1], "symbols.txt");
    const flow::Model linear("models/linear_book_flow.txt"), net("models/network_book_flow.txt"), fast("models/network_fast.txt");
    const flow::RicherLinear richer("models/linear_richer.txt");
    constexpr size_t kModes = 7, kFeatureMode = 2;
    const char* name[kModes] = {"engine alone", "+ keep flows up to date", "+ compute 26 features", "  + linear", "  + richer linear", "  + network", "  + network, fast flows"};
    std::vector<double> secs[kModes];
    Run last[kModes]{};
    for (size_t r = 0; r < size_t(rounds); ++r)
        for (size_t k = 0; k < kModes; ++k) {
            const size_t mode = (k + r) % kModes;
            Run x{};
            switch (mode) {
                case 0: {
                    lob::Feed<> feed;
                    const auto q = lob::run_file(argv[1], feed, ~0ull, 0);
                    x = {q.wall_s, q.msgs, 0, 0};
                    break;
                }
                case 1: x = replay(argv[1], u, Off{}); break;
                case 2: x = replay(argv[1], u, Compute{}); break;
                case 3: x = replay(argv[1], u, Score<flow::Model>{&linear}); break;
                case 4: x = replay(argv[1], u, Score<flow::RicherLinear>{&richer}); break;
                case 5: x = replay(argv[1], u, Score<flow::Model>{&net}); break;
                default: x = replay(argv[1], u, Score<flow::Model>{&fast});
            }
            if (r && x.sum != last[mode].sum) { std::fprintf(stderr, "scores changed between rounds\n"); return 1; }
            last[mode] = x;
            secs[mode].push_back(x.seconds);
        }
    const double n = double(last[1].scored), msgs = double(last[0].messages);
    std::printf("%.0f messages, %.0f predictions (every update in %zu symbols), %d rounds, medians\n\n", msgs, n, u.names.size(), rounds);
    std::printf("%-26s %9s %14s %15s %24s\n", "", "seconds", "M messages/s", "ns/prediction", "added to the row above*");
    const double base = median(secs[0]);
    for (size_t k = 0; k < kModes; ++k) {
        const double sec = median(secs[k]);
        std::printf("%-26s %9.2f %14.2f", name[k], sec, msgs / sec / 1e6);
        if (k) {
            std::vector<double> step;  // paired within a round
            const size_t from = k > kFeatureMode ? kFeatureMode : k - 1;
            for (size_t r = 0; r < size_t(rounds); ++r) step.push_back((secs[k][r] - secs[from][r]) * 1e9 / n);
            std::printf(" %15.0f %24.0f", (sec - base) * 1e9 / n, median(step));
        }
        std::printf("\n");
    }
    std::printf("\n* each model is compared with the features row\n");
    std::vector<flow::Vec> xs;
    replay(argv[1], u, Keep{&xs});
    std::printf("\nmodel alone, %zu real inputs already in cache, median of 50 passes, ns:\n  linear %.0f, richer linear %.0f, network %.0f, network with fast flows %.0f\n",
                xs.size(), alone(linear, xs), alone(richer, xs), alone(net, xs), alone(fast, xs));
    return 0;
}
