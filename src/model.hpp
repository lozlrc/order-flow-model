// Runs the exported models. One format covers both: a linear model is a network
// with a single layer. Weights already include the input scaling, so raw
// features go straight in and log-odds that the next midpoint move is UP come out.
//
// Weights are stored by input, padded to whole groups of eight outputs, so the
// inner loop is "add a scaled column". The running sums are SIMD vectors held in
// registers for the whole layer (gcc and clang vector types, so the same code
// runs on ARM and x86).
#pragma once

#include <array>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <fstream>
#include <string>
#include <vector>

#include "features.hpp"

namespace flow {

class Model {
  public:
    static constexpr int kMax = 64;  // widest layer

    explicit Model(const std::string& path) {
        std::ifstream f(path);
        size_t layers = 0, inputs = 0;
        f >> layers >> inputs;
        if (!f || layers == 0 || layers > 8 || inputs == 0 || inputs > size_t(kFeatures)) fail(path);
        use_.resize(inputs);
        for (int& i : use_) {
            f >> i;
            if (!f || i < 0 || i >= kFeatures) fail(path);
        }
        size_t expect = inputs;
        for (size_t l = 0; l < layers; ++l) {
            Layer y;
            f >> y.in >> y.out;
            if (!f || size_t(y.in) != expect || y.out < 1 || y.out > kMax) fail(path);
            y.groups = (y.out + 7) / 8;
            y.w.assign(size_t(y.in * y.groups * 8), 0.0f);
            y.b.assign(size_t(y.groups * 8), 0.0f);
            for (int o = 0; o < y.out; ++o) {
                for (int i = 0; i <= y.in; ++i) {
                    double v = 0;  // not float: streams reject values too small for one
                    f >> v;
                    (i < y.in ? y.w[size_t(i * y.groups * 8 + o)] : y.b[size_t(o)]) = float(v);
                }
            }
            if (!f) fail(path);
            expect = size_t(y.out);
            layers_.push_back(std::move(y));
        }
        if (expect != 1) fail(path);
    }

    float operator()(const Vec& x) const {
        alignas(64) float a[kMax], b[kMax];
        for (size_t i = 0; i < use_.size(); ++i) a[i] = x[size_t(use_[i])];
        float *in = a, *out = b;
        for (size_t l = 0; l < layers_.size(); ++l) {
            const Layer& y = layers_[l];
            switch (y.groups) {  // a constant width lets the loop unroll fully
                case 1: run<1>(y, in, out); break;
                case 2: run<2>(y, in, out); break;
                case 4: run<4>(y, in, out); break;
                default: run<0>(y, in, out);
            }
            if (l + 1 < layers_.size())
                for (int o = 0; o < y.groups * 8; ++o) out[o] = out[o] > 0 ? out[o] : 0;
            std::swap(in, out);
        }
        return in[0];
    }

  private:
    struct Layer { int in = 0, out = 0, groups = 0; std::vector<float> w, b; };

    typedef float V4 __attribute__((vector_size(16)));
    static V4 load(const float* p) { V4 v; std::memcpy(&v, p, sizeof v); return v; }

    // G = groups of eight known at compile time, 0 = any width.
    template <int G>
    static void run(const Layer& y, const float* __restrict in, float* __restrict out) {
        const int n = (G ? G : y.groups) * 2;  // vectors of four
        const float* w = y.w.data();
        V4 sum[G ? G * 2 : kMax / 4];
        for (int o = 0; o < n; ++o) sum[o] = load(&y.b[size_t(o * 4)]);
        for (int i = 0; i < y.in; ++i, w += n * 4) {
            const V4 v = {in[i], in[i], in[i], in[i]};
            for (int o = 0; o < n; ++o) sum[o] += v * load(w + o * 4);
        }
        std::memcpy(out, sum, size_t(n) * sizeof(V4));
    }
    [[noreturn]] static void fail(const std::string& path) {
        std::fprintf(stderr, "%s: not a model file this program can read\n", path.c_str());
        std::exit(1);
    }

    std::vector<int> use_;
    std::vector<Layer> layers_;
};

// Logistic regression that can bend: each of the first seventeen features enters
// as itself and through tanh, and the tanh part's weight moves with the spread,
// the depth and the pace. Six weights per feature, one feature per line.
class RicherLinear {
  public:
    explicit RicherLinear(const std::string& path) {
        std::ifstream f(path);
        for (auto& row : w_)
            for (float& v : row) {
                double d = 0;
                f >> d;
                v = float(d);
            }
        if (!f) { std::fprintf(stderr, "%s: not a model file this program can read\n", path.c_str()); std::exit(1); }
    }
    float operator()(const Vec& x) const {
        const float spread = x[17], wide = spread > 0 ? 1.0f : 0.0f;
        const float depth = std::tanh(x[18]), pace = std::tanh(x[19]);
        float sum = 0;
        for (size_t i = 0; i < w_.size(); ++i) {
            const auto& w = w_[i];
            sum += w[0] * x[i] + std::tanh(3 * x[i]) * (w[1] + w[2] * wide + w[3] * spread + w[4] * depth + w[5] * pace);
        }
        return sum;
    }

  private:
    std::array<std::array<float, 6>, 17> w_{};
};

}  // namespace flow
