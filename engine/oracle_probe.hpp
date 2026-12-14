// Shared-table oracle probe, pure part (review fog-oracle-fairness-156 DESIGN Stage 0/1; Oct 20 21:00).
// One frozen table Q(state, move) is built once; normal (B), king-conditioned (K) and full-state (O) beliefs only
// re-weight it, so a different choice cannot come from extra search. No chess here: states are full-state keys
// (placement plus side, castling, en passant and halfmove clock), so this file is testable without the engine.
#pragma once
#include <cmath>
#include <map>
#include <stdexcept>
#include <string>
#include <tuple>
#include <utility>
#include <vector>

namespace oracle_probe {

struct StateKey {
    std::string placement;  // 64 chars, a1 = 0
    int side = 0, castle = 0, ep = -1, halfmove = 0;
    bool operator<(const StateKey &o) const {
        return std::tie(placement, side, castle, ep, halfmove) < std::tie(o.placement, o.side, o.castle, o.ep, o.halfmove);
    }
    bool operator==(const StateKey &o) const { return !(*this < o) && !(o < *this); }
};
using Dist = std::map<StateKey, double>;  // iteration order = canonical order

// Aggregate duplicates by full state and normalise once. Nonfinite or negative weights and zero mass are errors.
inline Dist normalized(const std::vector<std::pair<StateKey, double>> &rows) {
    Dist m;
    for (auto &[k, w] : rows) {
        if (!std::isfinite(w) || w < 0) throw std::invalid_argument("invalid weight");
        m[k] += w;
    }
    double t = 0;
    for (auto &[k, w] : m) t += w;
    if (!(t > 0)) throw std::invalid_argument("zero mass");
    Dist out;
    for (auto &[k, w] : m)
        if (w > 0) out[k] = w / t;
    return out;
}

// K(s) = B(s) 1[enemy king on sq] / Z, with Z over the whole of B. Z = 0 is reported, never a fallback to B.
struct Conditioned {
    bool supported = false;
    double z = 0;
    Dist weights;
};
inline Conditioned condition_king(const Dist &base, char enemy_king, int sq) {
    Conditioned c;
    for (auto &[k, w] : base)
        if (k.placement[sq] == enemy_king) c.z += w;
    if (c.z <= 0) return c;
    c.supported = true;
    for (auto &[k, w] : base)
        if (k.placement[sq] == enemy_king) c.weights[k] = w / c.z;
    return c;
}

// n systematic draws over the canonical order at offsets offset + i/n (offset in [0, 1/n)); duplicates aggregated
// into count/n. Particle storage order cannot matter: the input is already aggregated and sorted.
inline Dist systematic(const Dist &w, int n, double offset) {
    Dist out;
    if (w.empty()) return out;
    auto it = w.begin();
    double cum = it->second;
    for (int i = 0; i < n; i++) {
        double t = offset + (double)i / n;
        while (t >= cum && std::next(it) != w.end()) ++it, cum += it->second;
        out[it->first] += 1.0 / n;
    }
    return out;
}

// Table entry per (state, candidate index). A missing entry throws: it is never a loss or a silent drop.
using Table = std::map<std::pair<StateKey, int>, double>;
// The only place the evaluator runs: once per unique (state, candidate). eval returns false if it could not finish
// (deadline): the table is then incomplete and *complete = false; no entry is invented for it.
template <class F>
inline Table build_table(const std::vector<Dist> &arms, int n_candidates, F eval, bool *complete, long *calls) {
    Table q;
    *complete = true;
    for (auto &d : arms)
        for (auto &[k, w] : d)
            for (int a = 0; a < n_candidates; a++) {
                if (q.count({k, a})) continue;
                double v;
                ++*calls;
                if (!eval(k, a, v) || !std::isfinite(v)) { *complete = false; return q; }
                q[{k, a}] = v;
            }
    return q;
}

// argmax_a sum_s w(s) Q(s, a); ties go to the smaller name (UCI). Returns the candidate index.
inline int choose(const Dist &w, const std::vector<std::string> &names, const Table &q, std::vector<double> *scores = nullptr) {
    int best = -1;
    double bv = 0;
    std::vector<double> sc(names.size(), 0.0);
    for (size_t a = 0; a < names.size(); a++) {
        for (auto &[k, x] : w) sc[a] += x * q.at({k, (int)a});
        if (!std::isfinite(sc[a])) throw std::invalid_argument("invalid score");
        if (best < 0 || sc[a] > bv || (sc[a] == bv && names[a] < names[best])) best = (int)a, bv = sc[a];
    }
    if (scores) *scores = sc;
    return best;
}

}  // namespace oracle_probe
