// extract -- turn one day of raw messages into training samples.
//
//   build/extract data/07302019.NASDAQ_ITCH50 build/20190730.bin
//
// One sample per symbol per 250 ms at most: the first book update in each slot.
// Label: which way the midpoint moves NEXT, whenever that is. The label is
// filled in when the move happens, long after the features were frozen.
#include <cinttypes>
#include <cstdlib>

#include "universe.hpp"

namespace {
#pragma pack(push, 1)
struct Sample {
    uint64_t ts, moved_at;
    uint16_t symbol;
    int8_t up;        // 1 up, 0 down
    uint8_t spread;   // ticks, capped at 255
    float move;       // size of the next move, ticks
    float x[flow::kFeatures];
};
#pragma pack(pop)

struct Writer {
    FILE* out;
    std::vector<std::vector<Sample>> waiting;
    std::vector<uint64_t> slot;
    std::vector<uint32_t> mid2;
    uint64_t written = 0, unresolved = 0;

    void operator()(size_t i, const flow::SymbolFlow& f, const lob::Market& m, uint16_t locate, uint64_t ts) {
        constexpr uint64_t from = flow::hms(9, 45), to = flow::hms(15, 50);
        const lob::Top& t = f.top();
        const uint32_t now2 = t.bid_px + t.ask_px;
        auto& w = waiting[i];
        if (mid2[i] && now2 != mid2[i] && !w.empty()) {
            for (Sample& s : w) {
                s.moved_at = ts;
                s.up = now2 > mid2[i];
                s.move = float(int64_t(now2) - int64_t(mid2[i])) / 200.0f;
            }
            std::fwrite(w.data(), sizeof(Sample), w.size(), out);
            written += w.size();
            w.clear();
        }
        mid2[i] = now2;
        if (ts < from || ts >= to || ts / 250'000'000 == slot[i]) return;
        slot[i] = ts / 250'000'000;
        Sample s{};
        s.ts = ts;
        s.symbol = uint16_t(i);
        s.spread = uint8_t(std::min<uint32_t>((t.ask_px - t.bid_px) / 100, 255));
        flow::Vec x;
        f.compute(m, locate, x);
        for (int k = 0; k < flow::kFeatures; ++k) s.x[k] = x[size_t(k)];
        w.push_back(s);
    }
};
}  // namespace

int main(int argc, char** argv) {
    if (argc != 3) { std::fprintf(stderr, "usage: %s <itch50-file> <out.bin>\n", argv[0]); return 2; }
    const flow::Universe u(argv[1], "symbols.txt");
    FILE* out = std::fopen(argv[2], "wb");
    if (!out) { std::perror(argv[2]); return 1; }
    const size_t n = u.names.size();
    flow::FlowBook<Writer> book(u, Writer{out, std::vector<std::vector<Sample>>(n), std::vector<uint64_t>(n), std::vector<uint32_t>(n)});
    lob::Feed<flow::FlowBook<Writer>> feed(book);
    const auto r = lob::run_file(argv[1], feed, ~0ull, 0);
    for (auto& w : book.sink().waiting) book.sink().unresolved += w.size();
    std::fclose(out);
    std::printf("%" PRIu64 " messages in %.1f s, %" PRIu64 " samples of %zu bytes, %" PRIu64 " never resolved, anomalies %" PRIu64 "\n",
                r.msgs, r.wall_s, book.sink().written, sizeof(Sample), book.sink().unresolved, feed.anomalies());
    return 0;
}
