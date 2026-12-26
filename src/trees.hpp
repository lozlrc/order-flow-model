// Runs boosted trees exported by train/trees.py. A node is eight bytes and its two
// children sit side by side, so one comparison picks the next node with no branch.
// Eight trees are walked at once, because each step waits on memory.
#pragma once

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <cstdlib>
#include <fstream>
#include <string>
#include <vector>

#include "features.hpp"

namespace flow {

class Trees {
  public:
    explicit Trees(const std::string& path) {
        std::ifstream f(path);
        size_t trees = 0;
        double base = 0;
        f >> trees >> base;
        base_ = float(base);
        for (size_t t = 0; f && t < trees; ++t) {
            uint32_t nodes = 0, depth = 0;
            f >> nodes >> depth;
            if (!f || nodes == 0 || nodes > 65535) break;
            roots_.push_back({uint32_t(nodes_.size()), depth});
            for (uint32_t i = 0; i < nodes; ++i) {
                double v = 0;
                int feature = 0;
                uint32_t left = 0;
                f >> feature >> v >> left;
                if (!f || feature >= kFeatures || left >= nodes) break;
                // A leaf points at itself: +infinity is never exceeded, so the walk stays put.
                nodes_.push_back(feature < 0 ? Node{INFINITY, 0, uint16_t(i)} : Node{float(v), uint16_t(feature), uint16_t(left)});
                value_.push_back(feature < 0 ? float(v) : 0.0f);
            }
        }
        if (!f || roots_.size() != trees || trees == 0) {
            std::fprintf(stderr, "%s: not a tree file this program can read\n", path.c_str());
            std::exit(1);
        }
    }

    size_t size() const { return roots_.size(); }

    float operator()(const Vec& x) const {
        float sum = base_;
        size_t t = 0;
        for (; t + 8 <= roots_.size(); t += 8) {
            uint32_t at[8] = {}, deepest = 0;
            for (size_t k = 0; k < 8; ++k) deepest = std::max(deepest, roots_[t + k].depth);
            for (uint32_t d = 0; d < deepest; ++d)
                for (size_t k = 0; k < 8; ++k) at[k] = step(roots_[t + k].start, at[k], x);
            for (size_t k = 0; k < 8; ++k) sum += value_[roots_[t + k].start + at[k]];
        }
        for (; t < roots_.size(); ++t) {
            uint32_t at = 0;
            for (uint32_t d = 0; d < roots_[t].depth; ++d) at = step(roots_[t].start, at, x);
            sum += value_[roots_[t].start + at];
        }
        return sum;
    }

    // The same answer one tree at a time, stopping at the leaf instead of walking on.
    float one_by_one(const Vec& x) const {
        float sum = base_;
        for (const Root& r : roots_) {
            uint32_t at = 0;
            for (uint32_t next; (next = step(r.start, at, x)) != at;) at = next;
            sum += value_[r.start + at];
        }
        return sum;
    }

    // The average of the sample and of its mirror image, bid and ask swapped.
    float both_ways(const Vec& x) const {
        Vec y = x;
        for (size_t i = 0; i < y.size(); ++i)
            if (i < 17 || i > 19) y[i] = -y[i];
        return ((*this)(x) - (*this)(y)) / 2;
    }

  private:
    struct Node { float cut; uint16_t feature, left; };
    struct Root { uint32_t start, depth; };
    static_assert(sizeof(Node) == 8);
    uint32_t step(uint32_t start, uint32_t at, const Vec& x) const {
        const Node& n = nodes_[start + at];
        return n.left + uint32_t(x[n.feature] > n.cut);
    }

    float base_ = 0;
    std::vector<Root> roots_;
    std::vector<Node> nodes_;
    std::vector<float> value_;
};

}  // namespace flow
