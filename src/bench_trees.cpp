// bench_trees -- network against boosted trees: do they match Python, and how long
// does one prediction take?
//
//   build/bench_trees build/trees_check.bin
//
// The file holds real inputs from October 30 with each tree model's Python answer.
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdio>
#include <fstream>
#include <vector>

#include "engine.hpp"
#include "model.hpp"
#include "trees.hpp"

int main(int argc, char** argv) {
    if (argc < 2) { std::fprintf(stderr, "usage: %s <trees_check.bin>\n", argv[0]); return 2; }
    struct Row { float x[flow::kFeatures], trees, trees_fast; };
    std::ifstream f(argv[1], std::ios::binary);
    std::vector<flow::Vec> xs;
    std::vector<std::array<float, 2>> want;
    for (Row r; f.read(reinterpret_cast<char*>(&r), sizeof r);) {
        xs.emplace_back();
        std::copy(std::begin(r.x), std::end(r.x), xs.back().begin());
        want.push_back({r.trees, r.trees_fast});
    }
    if (xs.empty()) { std::fprintf(stderr, "no inputs in %s\n", argv[1]); return 1; }
    const flow::Model net("models/network_book_flow.txt"), fast("models/network_fast.txt");
    const flow::Trees trees("models/trees.txt"), trees_fast("models/trees_fast.txt");
    double worst = 0;
    for (size_t i = 0; i < xs.size(); ++i)
        worst = std::max({worst, std::abs(double(trees.both_ways(xs[i])) - want[i][0]), std::abs(double(trees_fast.both_ways(xs[i])) - want[i][1])});
    std::printf("%zu real inputs, largest difference from Python %.1e\n", xs.size(), worst);
    for (const auto& x : xs) worst = std::max(worst, std::abs(double(trees(x)) - double(trees.one_by_one(x))));
    if (worst > 1e-4) return 1;

    std::vector<double> took[8];
    float sink = 0;
    const auto time = [&](size_t k, auto&& model) {
        const uint64_t t = lob::now_ns();
        for (const auto& x : xs) sink += model(x);
        took[k].push_back(double(lob::now_ns() - t) / double(xs.size()));
    };
    for (int pass = 0; pass < 25; ++pass) {
        time(0, net);
        time(1, fast);
        time(2, trees);
        time(3, trees_fast);
        time(4, [&](const flow::Vec& x) { return trees.both_ways(x); });
        time(5, [&](const flow::Vec& x) { return trees_fast.both_ways(x); });
        time(6, [&](const flow::Vec& x) { return trees.one_by_one(x); });
        time(7, [&](const flow::Vec& x) { return trees_fast.one_by_one(x); });
    }
    const char* name[] = {"network", "network, fast flows", "trees, one way", "trees, fast flows, one way", "trees, both ways (as scored)", "trees, fast flows, both ways",
                          "trees, one way, one by one", "trees, fast flows, one by one"};
    for (size_t k = 0; k < 8; ++k) {
        std::sort(took[k].begin(), took[k].end());
        std::printf("  %-30s %8.0f ns\n", name[k], took[k][took[k].size() / 2]);
    }
    std::printf("  (%zu and %zu trees)\n", trees.size(), trees_fast.size());
    return std::isnan(sink);
}
