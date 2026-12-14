#pragma once
// Probability-preserving coverage order for the sampled worlds (Oct 21: king/queen hypotheses matter most).
// decide() searches the sampled worlds in list order until the clock runs out, so only a prefix is used. The current
// order is a random shuffle. coverage_order() keeps every world and its weight (a full pass gives the same estimate),
// and only orders them so that each prefix holds every stratum (here: enemy king square + enemy queen squares) close
// to its probability-mass share (within about 2 maximum world weights, test_world_order): an approximately proportional
// stratified prefix instead of a random one. Rare hypotheses are not over-represented: a stratum enters the prefix only
// as its mass share requires. A short prefix touches strata holding much of the mass, but the boards it evaluates hold
// far less of it (handoff 164: about 45% for the first 10).
#include <algorithm>
#include <cstdint>
#include <map>
#include <random>
#include <vector>

namespace world_order {

// keys[i]: stratum of world i; w[i] > 0: its weight. Returns a permutation of 0..n-1.
// Greedy proportional interleave: next, take the stratum whose weight in the prefix falls furthest below its share
// of the prefix that the step would make, (M_s / M) * (W + w_next) - W_s (ties: larger stratum mass, then lower key).
// Within a stratum the worlds keep the order given (callers shuffle them first).
template <class Key>
std::vector<size_t> coverage_order(const std::vector<Key> &keys, const std::vector<double> &w) {
    std::map<Key, std::vector<size_t>> groups;
    std::map<Key, double> mass;
    double total = 0;
    for (size_t i = 0; i < keys.size(); i++) groups[keys[i]].push_back(i), mass[keys[i]] += w[i], total += w[i];
    struct G { Key k; const std::vector<size_t> *v; double m, used = 0; size_t next = 0; };
    std::vector<G> gs;
    for (auto &kv : groups) gs.push_back({kv.first, &kv.second, mass[kv.first]});
    std::vector<size_t> out;
    out.reserve(keys.size());
    double W = 0;
    while (out.size() < keys.size()) {
        int best = -1;
        double bd = 0;
        for (int g = 0; g < (int)gs.size(); g++) {
            if (gs[g].next >= gs[g].v->size()) continue;
            double wn = w[(*gs[g].v)[gs[g].next]];
            double d = gs[g].m / total * (W + wn) - gs[g].used;
            if (best < 0 || d > bd + 1e-15 || (std::abs(d - bd) <= 1e-15 && gs[g].m > gs[best].m)) best = g, bd = d;
        }
        size_t i = (*gs[best].v)[gs[best].next++];
        out.push_back(i);
        gs[best].used += w[i], W += w[i];
    }
    return out;
}

}  // namespace world_order
