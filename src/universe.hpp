// The symbols we follow, and the hook-up between the engine and their features.
#pragma once

#include <cstdio>
#include <fstream>
#include <string>
#include <vector>

#include "features.hpp"

namespace flow {

inline std::vector<std::string> read_symbols(const std::string& path) {
    std::ifstream in(path);
    std::vector<std::string> out;
    for (std::string s; in >> s;) out.push_back(s);
    return out;
}

struct Universe {
    std::vector<std::string> names;
    std::vector<uint16_t> locates;
    std::vector<int16_t> index;  // stock locate -> position in `names`, or -1
    explicit Universe(const std::string& capture, const std::string& symbols)
        : names(read_symbols(symbols)), index(1 << 16, -1) {
        lob::Feed<> dir;
        lob::run_file(capture, dir, 200'000, 0);
        for (size_t i = 0; i < names.size(); ++i) {
            const int l = dir.locate_of(names[i]);
            locates.push_back(l < 0 ? 0 : uint16_t(l));
            if (l < 0) std::fprintf(stderr, "note: %s is not in this file\n", names[i].c_str());
            else index[size_t(l)] = int16_t(i);
        }
    }
};

// Keeps features up to date for the universe and calls
//   sink(symbol index, const SymbolFlow&, const Market&, locate, ts)
// after every update that leaves a symbol with a usable book.
template <class Sink>
class FlowBook {
  public:
    FlowBook(const Universe& u, Sink sink) : u_(u), flows_(u.names.size()), sink_(std::move(sink)) {}
    void on_resting(const lob::Market&, const lob::Resting& e) {
        if (const int i = u_.index[e.locate]; i >= 0) flows_[size_t(i)].on_resting(e);
    }
    void on_added(const lob::Market&, const lob::Added& e) {
        if (const int i = u_.index[e.locate]; i >= 0) flows_[size_t(i)].on_added(e);
    }
    void on_book_event(const lob::Market& m, uint16_t locate, uint64_t ts) {
        const int i = u_.index[locate];
        if (i < 0) return;
        SymbolFlow& f = flows_[size_t(i)];
        if (f.on_book(m, locate, ts)) sink_(size_t(i), f, m, locate, ts);
    }
    Sink& sink() { return sink_; }

  private:
    const Universe& u_;
    std::vector<SymbolFlow> flows_;
    Sink sink_;
};

constexpr uint64_t hms(uint64_t h, uint64_t m) { return (h * 3600 + m * 60) * 1'000'000'000ull; }

}  // namespace flow
