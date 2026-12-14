#include "search.hpp"
#include "learned_eval.hpp"

#include <chrono>
const learned::Weights *g_learned = nullptr;
double g_deadline = 1e18;
bool g_abort = false;
int g_check_ext = 0;
static long g_tick = 0;
static inline bool out_of_time() {
    if (g_abort) return true;
    if ((++g_tick & 2047) == 0) {
        double t = std::chrono::duration<double>(std::chrono::steady_clock::now().time_since_epoch()).count();
        if (t > g_deadline) g_abort = true;
    }
    return g_abort;
}
float g_learned_scale = 700.0f;

#include <algorithm>
#include <cstdlib>

const int PIECE_VALUE[6] = {100, 310, 320, 500, 900, 0};

static inline int centrality(int s) {
    int f = file_of(s), r = rank_of(s);
    return 7 - std::abs(2 * f - 7) - std::abs(2 * r - 7);  // -7 .. 7
}

// Static evaluation from White's perspective.
static int eval_white(const Board &b) {
    int score = 0;
    int nonpawn[2] = {0, 0};
    for (int c = 0; c < 2; c++)
        for (int t = KNIGHT; t <= QUEEN; t++) nonpawn[c] += popcount(b.pcs[c][t]) * PIECE_VALUE[t];
    U64 o = b.all();
    for (int c = 0; c < 2; c++) {
        int sgn = c == WHITE ? 1 : -1;
        int s_c = 0;
        for (int t = PAWN; t <= QUEEN; t++) s_c += popcount(b.pcs[c][t]) * PIECE_VALUE[t];
        U64 x = b.pcs[c][PAWN];
        while (x) {
            int s = pop_lsb(x);
            int adv = c == WHITE ? rank_of(s) - 1 : 6 - rank_of(s);
            s_c += adv * adv * 2 + (centrality(s) > 0 ? 3 : 0);
        }
        x = b.pcs[c][KNIGHT];
        while (x) s_c += 4 * centrality(pop_lsb(x));
        x = b.pcs[c][BISHOP];
        while (x) {
            int s = pop_lsb(x);
            s_c += 2 * centrality(s) + popcount(bishop_att(s, o)) * 2;
        }
        x = b.pcs[c][ROOK];
        while (x) s_c += popcount(rook_att(pop_lsb(x), o)) * 2;
        x = b.pcs[c][QUEEN];
        while (x) s_c += centrality(pop_lsb(x));
        int k = b.king_sq(c);
        if (k >= 0) {
            bool endgame = nonpawn[c ^ 1] <= 1300;
            if (endgame) {
                s_c += 3 * centrality(k);
            } else {
                int home = c == WHITE ? rank_of(k) : 7 - rank_of(k);
                s_c -= 20 * home;
                int f = file_of(k);
                if (home == 0 && (f >= 6 || f <= 2)) s_c += 20;
                // Shield: own pieces adjacent to the king block hidden attack lines.
                s_c += 6 * popcount(tables::king[k] & b.occ[c]);
                // Exposure: open diagonal/orthogonal lines from the king.
                int open = popcount(bishop_att(k, o) & ~b.occ[c]) + popcount(rook_att(k, o) & ~b.occ[c]);
                s_c -= 3 * open;
            }
        }
        score += sgn * s_c;
    }
    return score;
}

int evaluate(const Board &b) {
    int v = g_learned ? (int)(g_learned_scale * learned::eval_white<false>(b, g_learned, nullptr)) : eval_white(b);
    return b.side == WHITE ? v : -v;
}

static inline int mvv_lva(const Board &b, Move m) {
    int victim = b.sq[mto(m)];
    int v = victim >= 0 ? PIECE_VALUE[victim % 6] + (victim % 6 == KING ? 5000 : 0) : (b.is_capture(m) ? 100 : 0);
    int attacker = b.sq[mfrom(m)] % 6;
    int score = v * 16 - PIECE_VALUE[attacker] / 10;
    if (mpromo(m)) score += PIECE_VALUE[mpromo(m)];
    return score;
}

static void order(const Board &b, Move *mv, int n) {
    int keys[256];
    for (int i = 0; i < n; i++) keys[i] = mvv_lva(b, mv[i]);
    for (int i = 1; i < n; i++) {
        Move m = mv[i];
        int k = keys[i], j = i - 1;
        while (j >= 0 && keys[j] < k) {
            mv[j + 1] = mv[j];
            keys[j + 1] = keys[j];
            j--;
        }
        mv[j + 1] = m;
        keys[j + 1] = k;
    }
}

int qsearch(const Board &b, int alpha, int beta, int ply, int qd, long &nodes, bool prev_checked) {
    nodes++;
    if (out_of_time()) return 0;
    int us = b.side;
    if (!prev_checked && b.king_exposed(us ^ 1)) return WIN - ply;  // opponent left its king capturable
    bool in_check = b.attacked(b.king_sq(us), us ^ 1);
    Move mv[256];
    int n;
    int best;
    if (in_check && qd < 2) {
        // Must answer the threat: search all replies, no stand-pat.
        n = b.gen_moves(mv);
        best = -WIN + ply;
    } else {
        int stand = evaluate(b);
        if (stand >= beta) return stand;
        if (stand > alpha) alpha = stand;
        best = stand;
        if (qd >= 6) return stand;
        n = b.gen_captures(mv);
    }
    order(b, mv, n);
    for (int i = 0; i < n; i++) {
        Board c = b;
        c.make(mv[i]);
        if (c.king_exposed(us)) continue;
        int v = -qsearch(c, -beta, -alpha, ply + 1, qd + 1, nodes, true);
        if (v > best) best = v;
        if (v > alpha) alpha = v;
        if (alpha >= beta) break;
    }
    return best;
}

int negamax(const Board &b, int depth, int alpha, int beta, int ply, long &nodes, bool prev_checked) {
    int us = b.side;
    if (!prev_checked && b.king_exposed(us ^ 1)) return WIN - ply;
    // King-attack extension: do not stop the search while the side to move must answer a threat.
    if (g_check_ext && depth == 1 && ply < 8 && b.attacked(b.king_sq(us), us ^ 1)) depth++;
    if (depth <= 0) return qsearch(b, alpha, beta, ply, 0, nodes, true);
    nodes++;
    if (out_of_time()) return 0;
    Move mv[256];
    int n = b.gen_moves(mv);
    order(b, mv, n);
    int best = -WIN + ply;  // every move loses (or none exist)
    for (int i = 0; i < n; i++) {
        Board c = b;
        c.make(mv[i]);
        if (c.king_exposed(us)) continue;
        int v = -negamax(c, depth - 1, -beta, -alpha, ply + 1, nodes, true);
        if (v > best) best = v;
        if (v > alpha) alpha = v;
        if (alpha >= beta) break;
    }
    return best;
}
