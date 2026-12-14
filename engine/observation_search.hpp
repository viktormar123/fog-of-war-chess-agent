#pragma once
// Observation-aware continuation (arm 1; review plan 2026-10-20-observation-aware-search, design 146).
// Offline diagnostic only: nothing here is used by decide() or in games.
//
// After our root move a and an opponent reply, the boards we cannot tell apart must share our next move.
// For one root move, a frozen table holds every nonterminal branch j (world x reply) with probability mass
// rho_j, our observation history H_j and the value Q(j, m) of each of our continuation moves m, plus the
// terminal branches (the game ended before our next decision) with their values. Then
//   grouped G = T + sum_H max_m sum_{j in H} rho_j Q(j, m)     (one move per information group)
//   oracle  U = T + sum_j rho_j max_m Q(j, m)                  (a separate move per hidden board)
// G <= U always; they agree when every group holds one branch. U - G is the value the separate-board
// search credits itself for knowing which hidden board it is on.
//   fixed   B = T + max_m sum_j rho_j Q(j, m)                  (one next move whatever we observe; review 161)
// B <= G, equal when every branch shares one history. G - B is what the next observation is worth to the next
// decision; it is already inside G, so no separate information bonus is added on top.
#include <chrono>
#include <cstdint>
#include <cmath>
#include <functional>
#include <map>
#include <algorithm>
#include <random>
#include <string>
#include <vector>
#include "fow.hpp"

namespace obs_search {

// Our two new views in this branch: right after our root move and right after the opponent's reply.
// Both are needed: identical final views can follow different views we already saw (remembered_rook test).
struct HistoryKey {
    std::string after_own, after_reply;  // 64-character observations (Board::observation)
    bool operator<(const HistoryKey &o) const {
        return after_own != o.after_own ? after_own < o.after_own : after_reply < o.after_reply;
    }
};

struct ValueBranch {
    double mass;            // rho_j = world weight x reply probability
    HistoryKey history;
    std::vector<double> q;  // one entry per action of the shared action list; illegal = 0.0, never NaN
};

struct TerminalBranch {
    double mass, value;  // value in [0, 1] from our side
};

struct Values {
    bool ok = false;
    std::string reason;  // why the table was rejected (empty when ok)
    double grouped = 0, oracle = 0, fixed = 0;
    size_t groups = 0, branches = 0;
};

// Rejects malformed or incomplete tables instead of scoring them: a missing or NaN entry is not a loss.
inline Values reduce(const std::vector<ValueBranch> &rows, const std::vector<TerminalBranch> &terms,
                     const std::vector<Move> &actions) {
    Values v;
    auto fail = [&](const char *why) { v.ok = false; v.reason = why; return v; };
    double mass = 0, tval = 0;
    for (const auto &t : terms) {
        if (!std::isfinite(t.mass) || t.mass < 0) return fail("terminal mass not finite and nonnegative");
        if (!std::isfinite(t.value) || t.value < 0 || t.value > 1) return fail("terminal value outside [0,1]");
        mass += t.mass, tval += t.mass * t.value;
    }
    if (!rows.empty() && actions.empty()) return fail("nonterminal branches but no actions");
    for (const auto &r : rows) {
        if (!std::isfinite(r.mass) || r.mass < 0) return fail("branch mass not finite and nonnegative");
        if (r.q.size() != actions.size()) return fail("branch value row does not match the action list");
        if (r.history.after_own.size() != 64 || r.history.after_reply.size() != 64) return fail("malformed history key");
        for (double q : r.q)
            if (!std::isfinite(q) || q < 0 || q > 1) return fail("value entry missing, NaN or outside [0,1]");
        mass += r.mass;
    }
    if (std::abs(mass - 1.0) > 1e-9) return fail("probability mass does not sum to 1");
    std::map<HistoryKey, std::vector<double>> group;  // per information group: sum_j rho_j Q(j, m)
    double oracle = tval;
    for (const auto &r : rows) {
        auto &g = group[r.history];
        if (g.empty()) g.assign(actions.size(), 0.0);
        double best = 0;
        for (size_t m = 0; m < actions.size(); m++) g[m] += r.mass * r.q[m], best = std::max(best, r.q[m]);
        oracle += r.mass * best;
    }
    double grouped = tval;
    for (const auto &kv : group) {
        double best = 0;
        for (double x : kv.second) best = std::max(best, x);
        grouped += best;
    }
    std::vector<double> all(actions.size(), 0.0);  // sum_j rho_j Q(j, m) over every branch
    for (const auto &r : rows)
        for (size_t m = 0; m < actions.size(); m++) all[m] += r.mass * r.q[m];
    double fixed = tval + (all.empty() ? 0.0 : *std::max_element(all.begin(), all.end()));
    if (grouped > oracle + 1e-12 || grouped < -1e-12 || oracle > 1 + 1e-12) return fail("violates 0 <= G <= U <= 1");
    if (fixed > grouped + 1e-12) return fail("violates B <= G");
    v.ok = true;
    v.grouped = grouped, v.oracle = oracle, v.fixed = fixed;
    v.groups = group.size(), v.branches = rows.size();
    return v;
}

// ---- Task 2: build the table for each root move from a belief -------------------------------------------

struct World {
    Board board;
    double weight;
    Move opponent_prev = 0;  // the particle's `last` (for a history opponent model)
};

struct Limits {
    size_t worlds = 8, max_entries = 20000;
    double max_seconds = 0.200;
    uint64_t seed = 1;
};

struct RootResult {
    Move root;
    Values values;
    double terminal_mass = 0, illegal_mass = 0;  // illegal_mass: continuation entries scored as illegal, by rho
    size_t singleton_groups = 0, entries = 0;
};

struct ProbeResult {
    bool complete = false;
    std::string reason;
    std::vector<RootResult> roots;  // empty unless complete
    double elapsed = 0;
    size_t model_calls = 0, entries = 0, sampled = 0;
};

// reply_probs(board after our move, its game ply, opponent's previous move, moves, n, out): the opponent
// model's normalized distribution (out must sum to 1). leaf(board after our continuation, opponent to move):
// our value in [0, 1]. Both stay outside so tests can use tiny fixed rules and the agent its own model.
using ReplyProbs = std::function<bool(const Board &, int, Move, const Move *, int, double *)>;
using Leaf = std::function<double(const Board &)>;

// Referee order after a move (referee.py outcome): the side to move captures the mover's king > 50-move draw >
// the side to move has no move and loses. Repetition is not modelled (no counterfactual history here).
// Returns -1 if the game goes on, else our value.
inline double terminal_after(const Board &b, int us) {
    int mover = b.side ^ 1;
    if (b.king_exposed(mover)) return mover == us ? 0.0 : 1.0;
    if (b.halfmove >= 100) return 0.5;
    Move mv[256];
    if (b.gen_moves(mv) == 0) return b.side == us ? 0.0 : 1.0;
    return -1;
}

// Freeze one sample of at most lim.worlds boards (systematic, private RNG, repeated draws of one particle merged into
// weights); all boards with their own weights if the belief is that small. Weights sum to 1.
inline std::vector<World> sample_worlds(const std::vector<World> &belief, const Limits &lim) {
    double tot = 0;
    for (const auto &w : belief) tot += w.weight;
    std::vector<World> out;
    if (tot <= 0) return out;
    if (belief.size() <= lim.worlds) {
        for (auto w : belief) w.weight /= tot, out.push_back(w);
        return out;
    }
    std::mt19937_64 rng(lim.seed);
    double step = tot / lim.worlds, u = std::uniform_real_distribution<double>(0, step)(rng), acc = 0;
    size_t i = 0, last = SIZE_MAX;
    for (size_t k = 0; k < lim.worlds; k++) {
        double target = u + k * step;
        while (i + 1 < belief.size() && acc + belief[i].weight <= target) acc += belief[i++].weight;
        // Repeated draws of the same particle only (review 148): two particles with the same placement can
        // differ in halfmove clock or previous move, which change terminal values and history-model replies.
        if (i == last)
            out.back().weight += 1.0 / lim.worlds;
        else
            out.push_back({belief[i].board, 1.0 / lim.worlds, belief[i].opponent_prev}), last = i;
    }
    return out;
}

// For each root move: our move on every sampled world, every opponent reply weighted by the model, then
// every move of ours from the reply position, valued by `leaf`. Both reductions use the same table.
// Incomplete (deadline, entry cap, bad model output) -> complete = false and no values at all.
inline ProbeResult probe(const std::vector<World> &belief, const std::vector<Move> &roots, int us, int root_ply,
                         const ReplyProbs &reply_probs, const Leaf &leaf, const Limits &lim) {
    using clk = std::chrono::steady_clock;
    auto t0 = clk::now();
    auto secs = [&] { return std::chrono::duration<double>(clk::now() - t0).count(); };
    ProbeResult pr;
    auto stop = [&](const char *why) { pr.complete = false, pr.reason = why, pr.roots.clear(), pr.elapsed = secs(); return pr; };
    std::vector<World> W = sample_worlds(belief, lim);
    pr.sampled = W.size();
    if (W.empty()) return stop("empty belief");
    if (roots.empty()) return stop("no root moves");
    for (Move a : roots) {
        RootResult rr;
        rr.root = a;
        std::vector<ValueBranch> rows;
        std::vector<TerminalBranch> terms;
        std::vector<Move> actions;  // union of our continuation moves, promotions distinct
        struct Pending { double mass; HistoryKey key; Board d; };
        std::vector<Pending> pend;
        for (const auto &w : W) {
            if (secs() > lim.max_seconds) return stop("deadline");
            Board b = w.board;
            b.side = us;
            Move mv[256];
            int n = b.gen_moves(mv);
            if (std::find(mv, mv + n, a) == mv + n) { terms.push_back({w.weight, 0.0}); rr.terminal_mass += w.weight; continue; }
            Board c = b;
            c.make(a);
            double tv = terminal_after(c, us);
            if (tv >= 0) { terms.push_back({w.weight, tv}); rr.terminal_mass += w.weight; continue; }
            std::string v1 = c.observation(us);
            Move rv[256];
            int rn = c.gen_moves(rv);
            double p[256];
            pr.model_calls++;
            if (!reply_probs(c, root_ply + 1, w.opponent_prev, rv, rn, p)) return stop("opponent model failed");
            if (secs() > lim.max_seconds) return stop("deadline");
            double ps = 0;
            for (int j = 0; j < rn; j++) {
                if (!std::isfinite(p[j]) || p[j] < 0) return stop("opponent model returned a bad probability");
                ps += p[j];
            }
            if (std::abs(ps - 1) > 1e-6) return stop("opponent model probabilities do not sum to 1");
            for (int j = 0; j < rn; j++) {
                if (p[j] <= 0) continue;
                Board d = c;
                d.make(rv[j]);
                double m = w.weight * p[j] / ps;
                double t2 = terminal_after(d, us);
                if (t2 >= 0) { terms.push_back({m, t2}); rr.terminal_mass += m; continue; }
                pend.push_back({m, {v1, d.observation(us)}, d});
                Move om[256];
                int on = d.gen_moves(om);
                for (int k = 0; k < on; k++)
                    if (std::find(actions.begin(), actions.end(), om[k]) == actions.end()) actions.push_back(om[k]);
            }
        }
        for (auto &pd : pend) {
            if (secs() > lim.max_seconds) return stop("deadline");
            if (pr.entries + actions.size() > lim.max_entries) return stop("entry cap");
            Move om[256];
            int on = pd.d.gen_moves(om);
            ValueBranch vb{pd.mass, pd.key, std::vector<double>(actions.size(), 0.0)};
            for (size_t k = 0; k < actions.size(); k++) {
                if (std::find(om, om + on, actions[k]) == om + on) { rr.illegal_mass += pd.mass; continue; }  // referee: a loss
                Board e = pd.d;
                e.make(actions[k]);
                double t3 = terminal_after(e, us);
                vb.q[k] = t3 >= 0 ? t3 : leaf(e);
            }
            pr.entries += actions.size(), rr.entries += actions.size();
            rows.push_back(std::move(vb));
            if (secs() > lim.max_seconds) return stop("deadline");  // the last row's leaves count too
        }
        rr.values = reduce(rows, terms, actions);
        if (!rr.values.ok) return stop(("table rejected: " + rr.values.reason).c_str());
        std::map<HistoryKey, int> cnt;
        for (const auto &r : rows) cnt[r.history]++;
        for (auto &kv : cnt) rr.singleton_groups += kv.second == 1;
        pr.roots.push_back(rr);
    }
    if (secs() > lim.max_seconds) return stop("deadline");
    pr.complete = true;
    pr.elapsed = secs();
    return pr;
}

}  // namespace obs_search
