// Learned opponent-move model for the belief filter (replaces the one-ply heuristic prior).
// Given a hypothesized full board with the opponent to move, it predicts the opponent's move
// from what the opponent itself can see on that board: its own pieces, our pieces visible to
// it, its fog, its castling rights, game progress and our piece counts as it can know them
// (starting counts minus what it captured: our promotions are assumed unseen). Trained by behaviour
// cloning on top arena teams' replays (tools/om_dump + tools/policy_train.py --om).
// Same input layout as the policy net (policy_net.hpp), with the belief block left at zero.
#pragma once
#include <vector>

#include "fow.hpp"
#include "policy_net.hpp"
#include "search.hpp"

// Opponent-move likelihood from a cheap one-ply heuristic on the hypothesized board.
// att (optional): per-square cache of b.attacked(sq, enemy), -1 = not computed; reuse it across
// the moves of one board (many moves share a from- or to-square).
inline double heuristic_move_prior(const Board &b, Move m, double temp, double eps, signed char *att = nullptr) {
    int mover = b.side, enemy = mover ^ 1;
    int f = mfrom(m), t = mto(m);
    int pt = b.sq[f] % 6;
    auto attacked = [&](int sq) {
        if (!att) return b.attacked(sq, enemy);
        if (att[sq] < 0) att[sq] = b.attacked(sq, enemy) ? 1 : 0;
        return att[sq] == 1;
    };
    double s = 0;
    int victim = b.sq[t];
    if (victim >= 0) s += PIECE_VALUE[victim % 6];
    if (attacked(t)) s -= 0.6 * (pt == KING ? 300 : PIECE_VALUE[pt]);
    if (pt != KING && attacked(f)) s += 0.5 * PIECE_VALUE[pt];
    if (pt == KING) s += (std::abs(t - f) == 2) ? 60 : -50;
    int home = mover == WHITE ? 0 : 7;
    if ((pt == KNIGHT || pt == BISHOP) && rank_of(f) == home) s += 25;
    if (pt == PAWN && (file_of(f) == 3 || file_of(f) == 4)) s += 10;
    if (mpromo(m)) s += PIECE_VALUE[mpromo(m)];
    return eps + std::exp(std::min(s, 1200.0) / temp);
}

// Features of `b` from the side to move's own view; mirrored for Black.
// other_promos[t]: promotions to type t made so far by the side not to move (t = PAWN unused).
// hist: also encode the mover's own previous move (prev, 0 = none or unknown).
inline void om_features(const Board &b, int ply, const int *other_promos, std::vector<float> &f, bool hist = false,
                        Move prev = 0) {
    f.assign(hist ? N_OM_HIST_FEATURES : N_POLICY_FEATURES, 0.0f);
    int me = b.side, other = me ^ 1;
    auto m = [&](int s) { return me == WHITE ? s : s ^ 56; };
    U64 vis = b.visible_mask(me);
    for (int t = 0; t < 6; t++) {
        U64 x = b.pcs[me][t];
        while (x) f[t * 64 + m(pop_lsb(x))] = 1.0f;
        x = b.pcs[other][t] & vis;
        while (x) f[384 + t * 64 + m(pop_lsb(x))] = 1.0f;
    }
    U64 x = ~vis;
    while (x) f[1152 + m(pop_lsb(x))] = 1.0f;
    f[1216] = (b.castle & (me == WHITE ? 1 : 4)) ? 1.0f : 0.0f;
    f[1217] = (b.castle & (me == WHITE ? 2 : 8)) ? 1.0f : 0.0f;
    f[1218] = std::min(ply / 2, 150) / 150.0f;
    static const float init_count[6] = {8, 2, 2, 2, 1, 1};
    // What the mover can know of our counts: pieces it has not captured, with each unseen
    // promotion still counted as a pawn.
    int promos = 0;
    for (int t = KNIGHT; t <= QUEEN; t++) promos += other_promos[t];
    for (int t = 0; t < 5; t++) {
        int c = popcount(b.pcs[other][t]) + (t == PAWN ? promos : -other_promos[t]);
        f[1219 + t] = std::max(c, 0) / init_count[t];
    }
    if (hist && prev) f[N_POLICY_FEATURES + m(mfrom(prev))] = 1.0f, f[N_POLICY_FEATURES + 64 + m(mto(prev))] = 1.0f;
}

// Policy-net index of a move from the mover's (mirrored) view.
inline int om_index(Move mv, int me) {
    int a = mfrom(mv), t = mto(mv);
    if (me == BLACK) a ^= 56, t ^= 56;
    return a * 64 + t;
}

// Fast evaluation: the input is sparse (about 70 nonzeros), so the first layer is computed
// from the active columns only.
struct OppModel {
    PolicyNet net;
    std::vector<float> w1t;  // first layer transposed: in x out
    bool ok = false;
    double temp = 1.0;       // logits / temp (> 1 = less confident)

    bool load(const char *path) {
        if (!net.load(path) || net.trunk.empty()) return false;
        const auto &L = net.trunk[0];
        w1t.resize((size_t)L.in * L.out);
        for (int o = 0; o < L.out; o++)
            for (int i = 0; i < L.in; i++) w1t[(size_t)i * L.out + o] = L.w[(size_t)o * L.in + i];
        return ok = true;
    }

    // Probability of each move (moves sharing a from-to index split that index's mass).
    // prev: the mover's own previous move (used only by a history model; 0 = unknown).
    void probs(const Board &b, int ply, const int *other_promos, const Move *mv, int n, double *out, Move prev = 0) const {
        int share[256];
        scores(b, ply, other_promos, mv, n, out, share, prev);
        softmax(out, share, n, temp, out);
    }

    // Softmax of raw scores at temperature t (moves sharing a from-to index split its mass).
    static void softmax(const double *raw, const int *share, int n, double t, double *out) {
        double mx = -1e30, tot = 0;
        for (int j = 0; j < n; j++) mx = std::max(mx, raw[j] / t);
        double e[256];
        for (int j = 0; j < n; j++) tot += (e[j] = std::exp(raw[j] / t - mx) / share[j]);
        for (int j = 0; j < n; j++) out[j] = e[j] / tot;
    }

    // Raw (temperature-free) scores and each move's from-to share count.
    void scores(const Board &b, int ply, const int *other_promos, const Move *mv, int n, double *out, int *share, Move prev = 0) const {
        static thread_local std::vector<float> f, h, nh;
        om_features(b, ply, other_promos, f, net.nf == N_OM_HIST_FEATURES, prev);
        const auto &L0 = net.trunk[0];
        h.assign(L0.b.begin(), L0.b.end());
        for (int i = 0; i < L0.in; i++) {
            if (f[i] == 0.0f) continue;
            const float *w = &w1t[(size_t)i * L0.out];
            float v = f[i];
            for (int o = 0; o < L0.out; o++) h[o] += v * w[o];
        }
        for (auto &v : h) v = v > 0 ? v : 0;
        for (size_t l = 1; l < net.trunk.size(); l++) {
            const auto &L = net.trunk[l];
            nh.assign(L.out, 0.0f);
            for (int o = 0; o < L.out; o++) {
                const float *w = &L.w[(size_t)o * L.in];
                float s = L.b[o];
                for (int i = 0; i < L.in; i++) s += w[i] * h[i];
                nh[o] = s > 0 ? s : 0;
            }
            h.swap(nh);
        }
        int idx[256];
        for (int j = 0; j < n; j++) {
            idx[j] = om_index(mv[j], b.side);
            const float *w = &net.policy.w[(size_t)idx[j] * net.policy.in];
            float s = net.policy.b[idx[j]];
            for (int i = 0; i < net.policy.in; i++) s += w[i] * h[i];
            out[j] = s;
        }
        for (int j = 0; j < n; j++) {
            share[j] = 0;
            for (int k = 0; k < n; k++) share[j] += idx[k] == idx[j];
        }
    }
};
