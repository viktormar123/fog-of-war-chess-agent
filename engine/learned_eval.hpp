// Linear win-probability model over true-board features (Texel-style tuning).
// The same routine computes the dot product for search and dumps the feature
// vector for training, so training and play cannot disagree on features.
#pragma once
#include <cmath>
#include <cstdlib>
#include <vector>

#include "fow.hpp"

namespace learned {

// Feature layout (all White-minus-Black, White-relative squares):
//   [0, 384)    piece-square: type*64 + sq
//   [384, 448)  king square weighted by endgame factor
//   [448, ...)  misc terms listed in MISC_NAMES
enum Misc {
    M_STM = 0,
    M_SHIELD,
    M_OPEN_LINES,
    M_ENEMY_NEAR2,
    M_ENEMY_NEAR3,
    M_ENEMY_SLIDER_LINE,
    M_MOB_N,
    M_MOB_B,
    M_MOB_R,
    M_MOB_Q,
    M_BISHOP_PAIR,
    M_PASSED,
    M_DOUBLED,
    M_ISOLATED,
    M_KING_HOME,
    M_VISION,
    M_HANGING,
    M_COUNT
};
const int N_FEATURES = 448 + M_COUNT;

struct Weights {
    float w[N_FEATURES] = {};
    float bias = 0;
};

inline int mirror(int sq, int color) { return color == WHITE ? sq : sq ^ 56; }

// Returns the White-perspective logit; if `out` is set, adds features to it.
template <bool DUMP>
inline float eval_white(const Board &b, const Weights *W, float *out) {
    float acc = 0;
    auto add = [&](int idx, float v) {
        if (DUMP) out[idx] += v;
        else acc += W->w[idx] * v;
    };
    U64 o = b.all();
    int nonpawn[2] = {0, 0};
    static const int NP[6] = {0, 3, 3, 5, 9, 0};
    for (int c = 0; c < 2; c++)
        for (int t = KNIGHT; t <= QUEEN; t++) nonpawn[c] += popcount(b.pcs[c][t]) * NP[t];
    float phase_end = 1.0f - std::min(1.0f, (nonpawn[0] + nonpawn[1]) / 62.0f);
    // One pass per side: attack maps (for hanging pieces) and mobility.
    U64 att[2] = {0, 0};
    int mob[2][6] = {};
    for (int c = 0; c < 2; c++) {
        U64 x = b.pcs[c][PAWN];
        while (x) att[c] |= tables::pawn_att[c][pop_lsb(x)];
        x = b.pcs[c][KNIGHT];
        while (x) {
            U64 a = tables::knight[pop_lsb(x)];
            att[c] |= a;
            mob[c][KNIGHT] += popcount(a & ~b.occ[c]);
        }
        x = b.pcs[c][BISHOP];
        while (x) {
            U64 a = bishop_att(pop_lsb(x), o);
            att[c] |= a;
            mob[c][BISHOP] += popcount(a & ~b.occ[c]);
        }
        x = b.pcs[c][ROOK];
        while (x) {
            U64 a = rook_att(pop_lsb(x), o);
            att[c] |= a;
            mob[c][ROOK] += popcount(a & ~b.occ[c]);
        }
        x = b.pcs[c][QUEEN];
        while (x) {
            int q = pop_lsb(x);
            U64 a = bishop_att(q, o) | rook_att(q, o);
            att[c] |= a;
            mob[c][QUEEN] += popcount(a & ~b.occ[c]);
        }
        if (b.pcs[c][KING]) att[c] |= tables::king[lsb(b.pcs[c][KING])];
    }
    for (int c = 0; c < 2; c++) {
        float s = c == WHITE ? 1.0f : -1.0f;
        int e = c ^ 1;
        for (int t = 0; t < 6; t++) {
            U64 x = b.pcs[c][t];
            while (x) add(t * 64 + mirror(pop_lsb(x), c), s);
        }
        add(448 + M_MOB_N, s * mob[c][KNIGHT]);
        add(448 + M_MOB_B, s * mob[c][BISHOP]);
        add(448 + M_MOB_R, s * mob[c][ROOK]);
        add(448 + M_MOB_Q, s * mob[c][QUEEN]);
        add(448 + M_HANGING, s * popcount(b.occ[c] & ~b.pcs[c][KING] & att[e] & ~att[c]));
        if (popcount(b.pcs[c][BISHOP]) >= 2) add(448 + M_BISHOP_PAIR, s);
        U64 own_p = b.pcs[c][PAWN], opp_p = b.pcs[e][PAWN];
        for (int f = 0; f < 8; f++) {
            U64 file = 0x0101010101010101ULL << f;
            int n = popcount(own_p & file);
            if (n > 1) add(448 + M_DOUBLED, s * (n - 1));
            U64 adj = (f > 0 ? file >> 1 : 0) | (f < 7 ? file << 1 : 0);
            if (n && !(own_p & adj)) add(448 + M_ISOLATED, s * n);
        }
        U64 x = own_p;
        while (x) {
            int sq = pop_lsb(x);
            int f = file_of(sq), r = rank_of(sq);
            U64 span = 0;
            for (int ff = std::max(0, f - 1); ff <= std::min(7, f + 1); ff++)
                for (int rr = 0; rr < 8; rr++)
                    if (c == WHITE ? rr > r : rr < r) span |= bit(rr * 8 + ff);
            if (!(opp_p & span)) add(448 + M_PASSED, s);
        }
        int k = b.king_sq(c);
        if (k >= 0) {
            add(384 + mirror(k, c), s * phase_end);
            float mid = 1.0f - phase_end;
            add(448 + M_SHIELD, s * mid * popcount(tables::king[k] & b.occ[c]));
            add(448 + M_OPEN_LINES, s * mid * popcount((bishop_att(k, o) | rook_att(k, o)) & ~b.occ[c]));
            int near2 = 0, near3 = 0;
            U64 ep = b.occ[e];
            while (ep) {
                int q = pop_lsb(ep);
                int d = std::max(std::abs(file_of(q) - file_of(k)), std::abs(rank_of(q) - rank_of(k)));
                near2 += d <= 2;
                near3 += d <= 3;
            }
            add(448 + M_ENEMY_NEAR2, s * near2);
            add(448 + M_ENEMY_NEAR3, s * near3);
            // Enemy sliders sharing a line with the king (possibly through pieces).
            U64 lines = bishop_att(k, 0) & (b.pcs[e][BISHOP] | b.pcs[e][QUEEN]);
            lines |= rook_att(k, 0) & (b.pcs[e][ROOK] | b.pcs[e][QUEEN]);
            add(448 + M_ENEMY_SLIDER_LINE, s * popcount(lines));
            int home = c == WHITE ? rank_of(k) : 7 - rank_of(k);
            add(448 + M_KING_HOME, s * mid * (home == 0 ? 1.0f : 0.0f));
        }
        add(448 + M_VISION, s * popcount(att[c] & ~b.occ[c]) / 8.0f);
    }
    add(448 + M_STM, b.side == WHITE ? 1.0f : -1.0f);
    return DUMP ? 0.0f : acc + W->bias;
}

inline bool load(Weights &W, const char *path) {
    FILE *f = fopen(path, "r");
    if (!f) return false;
    int n = 0;
    if (fscanf(f, "%d %f", &n, &W.bias) != 2 || n != N_FEATURES) {
        fclose(f);
        return false;
    }
    for (int i = 0; i < n; i++)
        if (fscanf(f, "%f", &W.w[i]) != 1) {
            fclose(f);
            return false;
        }
    fclose(f);
    return true;
}

// Nonlinear version (tools/train_eval_mlp.py, Oct 23): MLP NF -> h1 -> h2 -> 1 (ReLU) over the same features.
// File: header "NF H1 H2 1", then per layer a bias line and the weight rows (out x in). Returns the White logit.
struct Mlp {
    int nf = 0, h1 = 0, h2 = 0;
    std::vector<float> b1, w1, b2, w2, b3, w3;
    bool load(const char *path) {
        FILE *f = fopen(path, "r");
        if (!f) return false;
        int one = 0;
        bool ok = fscanf(f, "%d %d %d %d", &nf, &h1, &h2, &one) == 4 && nf == N_FEATURES && one == 1;
        auto rd = [&](std::vector<float> &v, size_t n) {
            v.resize(n);
            for (auto &x : v)
                if (fscanf(f, "%f", &x) != 1) return false;
            return true;
        };
        ok = ok && rd(b1, h1) && rd(w1, (size_t)h1 * nf) && rd(b2, h2) && rd(w2, (size_t)h2 * h1) && rd(b3, 1) && rd(w3, h2);
        fclose(f);
        return ok;
    }
    float logit_white(const Board &b) const {
        float x[N_FEATURES] = {0};
        eval_white<true>(b, nullptr, x);
        std::vector<float> a(b1), c(h2);  // first layer over the nonzero inputs only (most features are zero)
        for (int i = 0; i < nf; i++)
            if (x[i] != 0.0f)
                for (int j = 0; j < h1; j++) a[j] += w1[(size_t)j * nf + i] * x[i];
        for (int j = 0; j < h1; j++) a[j] = a[j] > 0 ? a[j] : 0;
        for (int j = 0; j < h2; j++) {
            float s = b2[j];
            for (int i = 0; i < h1; i++) s += w2[(size_t)j * h1 + i] * a[i];
            c[j] = s > 0 ? s : 0;
        }
        float s = b3[0];
        for (int i = 0; i < h2; i++) s += w3[i] * c[i];
        return s;
    }
};

}  // namespace learned
