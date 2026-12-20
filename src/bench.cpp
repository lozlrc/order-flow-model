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
        sum += x[0] + x[19];
        ++n;
    }
};
struct Score {
    const flow::Model* model;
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
double alone(const flow::Model& m, const std::vector<flow::Vec>& xs) {
    double best = 1e9, sum = 0;
    for (int pass = 0; pass < 50; ++pass) {
        const uint64_t t = lob::now_ns();
        for (const auto& x : xs) sum += m(x);
        best = std::min(best, double(lob::now_ns() - t) / double(xs.size()));
    }
    if (sum == 0.123) std::puts("");  // the compiler must not drop the loop
    return best;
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
    const flow::Model linear("models/linear_book_flow.txt"), net("models/network_book_flow.txt");
    constexpr int kModes = 5;
    const char* name[kModes] = {"engine alone", "+ keep flows up to date", "+ compute 20 features", "+ linear model", "+ neural network"};
    std::vector<double> secs[kModes];
    Run last[kModes]{};
    for (int r = 0; r < rounds; ++r)
        for (int k = 0; k < kModes; ++k) {
            const int mode = (k + r) % kModes;
            Run x{};
            if (mode == 0) {
                lob::Feed<> feed;
                const auto q = lob::run_file(argv[1], feed, ~0ull, 0);
                x = {q.wall_s, q.msgs, 0, 0};
            } else if (mode == 1) x = replay(argv[1], u, Off{});
            else if (mode == 2) x = replay(argv[1], u, Compute{});
            else x = replay(argv[1], u, Score{mode == 3 ? &linear : &net});
            if (r && x.sum != last[mode].sum) { std::fprintf(stderr, "scores changed between rounds\n"); return 1; }
            last[mode] = x;
            secs[mode].push_back(x.seconds);
        }
    const double n = double(last[1].scored), msgs = double(last[0].messages);
    std::printf("%.0f messages, %.0f predictions (every update in %zu symbols), %d rounds, medians\n\n", msgs, n, u.names.size(), rounds);
    std::printf("%-26s %10s %14s %16s %18s\n", "", "seconds", "M messages/s", "ns/prediction", "added by this step");
    const double base = median(secs[0]);
    for (int k = 0; k < kModes; ++k) {
        const double s = median(secs[k]);
        std::vector<double> step;  // paired within a round
        for (int r = 0; r < rounds && k; ++r) step.push_back((secs[k][size_t(r)] - secs[k == 4 ? 2 : k - 1][size_t(r)]) * 1e9 / n);
        std::printf("%-26s %10.2f %14.2f", name[k], s, msgs / s / 1e6);
        if (k) std::printf(" %16.1f %15.1f%s", (s - base) * 1e9 / n, median(step), k == 4 ? " *" : "");
        std::printf("\n");
    }
    std::printf("\n* against the features row, like the linear model\n");
    std::vector<flow::Vec> xs;
    replay(argv[1], u, Keep{&xs});
    std::printf("\nmodel alone, %zu real inputs already in cache: linear %.1f ns, network %.1f ns\n", xs.size(), alone(linear, xs), alone(net, xs));
    return 0;
}
