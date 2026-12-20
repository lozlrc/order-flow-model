// The C++ must give the same answer as the Python it was trained in, and the
// linear model must flip exactly when the book is mirrored.
#include <cassert>
#include <cstdio>
#include <fstream>

#include "model.hpp"

int main(int argc, char** argv) {
    std::ifstream f("tests/parity.txt");  // written by train/parity.py
    size_t rows = 0;
    f >> rows;
    assert(f && rows > 0);
    const char* files[] = {"models/linear_book_flow.txt", "models/network_book_flow.txt", "models/imbalance_only.txt", "models/network_book.txt"};
    const flow::Model models[] = {flow::Model(files[0]), flow::Model(files[1]), flow::Model(files[2]), flow::Model(files[3])};
    double worst = 0;
    for (size_t r = 0; r < rows; ++r) {
        flow::Vec x, y;
        for (float& v : x) {  // via double: streams reject values too small for a float
            double d = 0;
            f >> d;
            v = float(d);
        }
        y = x;
        for (int i = 0; i < flow::kSigned; ++i) y[size_t(i)] = -x[size_t(i)];
        for (const auto& m : models) {
            double want;
            f >> want;
            worst = std::max(worst, std::fabs(double(m(x)) - want));
        }
        assert(std::fabs(models[0](x) + models[0](y)) < 1e-5f);
    }
    assert(f);
    std::printf("models ok: 4 models x %zu real inputs, largest difference from Python %.1e\n", rows, worst);
    assert(worst < 1e-4);
    (void)argc; (void)argv;
    return 0;
}
