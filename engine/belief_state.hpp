#pragma once
// Observation matching and hidden-state reconstruction for belief regeneration (review 140).
#include <cstdlib>
#include <unordered_map>
#include <vector>
#include "fow.hpp"

struct Obs {
    std::string s;
    U64 vis = 0;
    U64 pc[2][6] = {};
    explicit Obs(const std::string &str) : s(str) {
        for (int i = 0; i < 64; i++) {
            if (str[i] == '?') continue;
            vis |= bit(i);
            int code = piece_code(str[i]);
            if (code >= 0) pc[code / 6][code % 6] |= bit(i);
        }
    }
};

static bool compatible(const Board &b, const Obs &o, int us) {
    int them = us ^ 1;
    for (int t = 0; t < 6; t++) {
        if (b.pcs[us][t] != o.pc[us][t]) return false;
        if ((b.pcs[them][t] & o.vis) != o.pc[them][t]) return false;
    }
    return b.visible_mask(us) == o.vis;
}

// En passant (review 140/141): an en-passant target makes the target square and the double-pushed pawn
// visible to the side to move, so a regenerated board with ep cleared can contradict the observation, and a
// view can also match both ep and no ep. Returns every ep state (-1 = none) for which the board matches the
// view: no ep, plus each square behind an enemy pawn that could just have double-pushed (when we are to move).
// When the opponent is to move, ep is not part of our view: known_ep (the square our own double push just
// passed, or -1) is the only possibility.
static std::vector<int> ep_alternatives(Board b, const Obs &o, int us, int known_ep = -1) {
    int them = us ^ 1;
    std::vector<int> cand = {-1}, ok;
    if (b.side == us) {
        U64 x = b.pcs[them][PAWN] & (them == BLACK ? 0xFF00000000ULL : 0xFF000000ULL);
        U64 occ = 0;
        for (int c = 0; c < 2; c++)
            for (int t = 0; t < 6; t++) occ |= b.pcs[c][t];
        while (x) {
            int s = pop_lsb(x);
            int e = them == BLACK ? s + 8 : s - 8, start = them == BLACK ? s + 16 : s - 16;
            if (!(occ & bit(e)) && !(occ & bit(start))) cand.push_back(e);
        }
    } else if (known_ep >= 0) {
        cand = {known_ep};
    }
    for (int e : cand) {
        b.ep = e;
        b.hash = b.compute_hash();
        if (compatible(b, o, us)) ok.push_back(e);
    }
    return ok;
}

// Our own move, known to have been played, is applied to a particle only if it is Fog-of-War pseudo-legal
// there (review 141): Board::make would otherwise move a pawn diagonally without en passant (leaving the
// victim behind) or castle without the right. Ordinary moves go to squares our view shows, so they are legal
// in every compatible particle; only the two special shapes need the check (FoW castling ignores attacks,
// as gen_moves does).
static bool own_move_ok(const Board &b, Move m) {
    int f = mfrom(m), t = mto(m), pc = b.sq[f];
    bool ep_shape = pc >= 0 && pc % 6 == PAWN && file_of(f) != file_of(t) && b.sq[t] < 0;
    bool castle_shape = pc >= 0 && pc % 6 == KING && std::abs(file_of(f) - file_of(t)) == 2;
    if (!ep_shape && !castle_shape) return true;
    Move mv[256];
    int n = b.gen_moves(mv);
    for (int i = 0; i < n; i++)
        if (mv[i] == m) return true;
    return false;
}

// Castling rights the opponent has provably lost (review 140/141): a king or rook home square seen without
// that piece, or the king seen anywhere else, means it moved (or the rook was captured); never comes back. Bits as Board::castle.
static int lost_rights_seen(const Obs &o, int them) {
    int r0 = them == WHITE ? 0 : 56, k = them == WHITE ? 1 : 4, q = them == WHITE ? 2 : 8, lost = 0;
    auto gone = [&](int s, int t) { return (o.vis & bit(s)) && !(o.pc[them][t] & bit(s)); };
    if (gone(r0 + 4, KING) || (o.pc[them][KING] & ~bit(r0 + 4))) lost |= k | q;  // king seen away from home
    if (gone(r0 + 7, ROOK)) lost |= k;
    if (gone(r0, ROOK)) lost |= q;
    return lost;
}

// Regeneration keeps how often each board was drawn (review 140: dropping duplicates and giving every
// distinct board weight 1 flattened a 90/10 proposal to 50/50).
template <class P>
void add_draw(std::unordered_map<U64, size_t> &index, std::vector<P> &out, const Board &b, double w = 1.0) {
    auto it = index.find(b.hash);
    if (it != index.end()) { out[it->second].w += w; return; }
    index.emplace(b.hash, out.size());
    out.push_back({b, w});
}
