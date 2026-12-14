#include "fow.hpp"

#include <random>

namespace tables {
U64 knight[64], king[64], pawn_att[2][64];
U64 ray[8][64];
U64 zobrist[2][6][64], zob_side, zob_castle[16], zob_ep[8];

static const int DR[8] = {1, -1, 0, 0, 1, 1, -1, -1};
static const int DF[8] = {0, 0, 1, -1, 1, -1, 1, -1};

void init() {
    static bool done = false;
    if (done) return;
    done = true;
    for (int s = 0; s < 64; s++) {
        int r = rank_of(s), f = file_of(s);
        knight[s] = king[s] = 0;
        static const int KN[8][2] = {{1, 2}, {2, 1}, {-1, 2}, {-2, 1}, {1, -2}, {2, -1}, {-1, -2}, {-2, -1}};
        for (auto &d : KN) {
            int rr = r + d[0], ff = f + d[1];
            if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) knight[s] |= bit(rr * 8 + ff);
        }
        for (int dr = -1; dr <= 1; dr++)
            for (int df = -1; df <= 1; df++) {
                if (!dr && !df) continue;
                int rr = r + dr, ff = f + df;
                if (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) king[s] |= bit(rr * 8 + ff);
            }
        pawn_att[WHITE][s] = pawn_att[BLACK][s] = 0;
        for (int df : {-1, 1}) {
            int ff = f + df;
            if (ff < 0 || ff > 7) continue;
            if (r < 7) pawn_att[WHITE][s] |= bit((r + 1) * 8 + ff);
            if (r > 0) pawn_att[BLACK][s] |= bit((r - 1) * 8 + ff);
        }
        for (int d = 0; d < 8; d++) {
            ray[d][s] = 0;
            int rr = r + DR[d], ff = f + DF[d];
            while (rr >= 0 && rr < 8 && ff >= 0 && ff < 8) {
                ray[d][s] |= bit(rr * 8 + ff);
                rr += DR[d];
                ff += DF[d];
            }
        }
    }
    std::mt19937_64 rng(0x5EEDF06ULL);
    for (int c = 0; c < 2; c++)
        for (int t = 0; t < 6; t++)
            for (int s = 0; s < 64; s++) zobrist[c][t][s] = rng();
    zob_side = rng();
    for (int i = 0; i < 16; i++) zob_castle[i] = rng();
    for (int i = 0; i < 8; i++) zob_ep[i] = rng();
}
}  // namespace tables

using namespace tables;

// Directions 0 (N), 2 (E), 4 (NE), 5 (NW) increase square index; others decrease.
static inline U64 slide(int d, int sq, U64 occ) {
    U64 r = ray[d][sq];
    U64 block = r & occ;
    if (!block) return r;
    bool positive = (d == 0 || d == 2 || d == 4 || d == 5);
    int b = positive ? lsb(block) : 63 - __builtin_clzll(block);
    return r & ~ray[d][b];
}

U64 rook_att(int sq, U64 occ) { return slide(0, sq, occ) | slide(1, sq, occ) | slide(2, sq, occ) | slide(3, sq, occ); }
U64 bishop_att(int sq, U64 occ) { return slide(4, sq, occ) | slide(5, sq, occ) | slide(6, sq, occ) | slide(7, sq, occ); }

static const char *PIECE_CHARS = "PNBRQKpnbrqk";
char piece_char(int code) { return code < 0 ? '-' : PIECE_CHARS[code]; }
int piece_code(char c) {
    for (int i = 0; i < 12; i++)
        if (PIECE_CHARS[i] == c) return i;
    return -1;
}

std::string move_uci(Move m) {
    std::string s;
    s += char('a' + file_of(mfrom(m)));
    s += char('1' + rank_of(mfrom(m)));
    s += char('a' + file_of(mto(m)));
    s += char('1' + rank_of(mto(m)));
    if (mpromo(m)) s += "pnbrqk"[mpromo(m)];
    return s;
}

Move parse_uci(const std::string &s) {
    int f = (s[0] - 'a') + 8 * (s[1] - '1');
    int t = (s[2] - 'a') + 8 * (s[3] - '1');
    int p = 0;
    if (s.size() > 4) {
        switch (s[4]) {
            case 'n': p = KNIGHT; break;
            case 'b': p = BISHOP; break;
            case 'r': p = ROOK; break;
            case 'q': p = QUEEN; break;
        }
    }
    return mk(f, t, p);
}

void Board::clear() {
    memset(pcs, 0, sizeof(pcs));
    occ[0] = occ[1] = 0;
    for (int i = 0; i < 64; i++) sq[i] = -1;
    side = WHITE;
    castle = 0;
    ep = -1;
    halfmove = 0;
    hash = 0;
}

void Board::put(int s, int color, int type) {
    pcs[color][type] |= bit(s);
    occ[color] |= bit(s);
    sq[s] = (int8_t)(color * 6 + type);
    hash ^= zobrist[color][type][s];
}

void Board::remove(int s) {
    int code = sq[s];
    if (code < 0) return;
    int c = code / 6, t = code % 6;
    pcs[c][t] &= ~bit(s);
    occ[c] &= ~bit(s);
    sq[s] = -1;
    hash ^= zobrist[c][t][s];
}

U64 Board::compute_hash() const {
    U64 h = 0;
    for (int s = 0; s < 64; s++)
        if (sq[s] >= 0) h ^= zobrist[sq[s] / 6][sq[s] % 6][s];
    if (side == BLACK) h ^= zob_side;
    h ^= zob_castle[castle];
    if (ep >= 0) h ^= zob_ep[file_of(ep)];
    return h;
}

void Board::set_start() {
    tables::init();
    clear();
    static const int back[8] = {ROOK, KNIGHT, BISHOP, QUEEN, KING, BISHOP, KNIGHT, ROOK};
    for (int f = 0; f < 8; f++) {
        put(f, WHITE, back[f]);
        put(8 + f, WHITE, PAWN);
        put(48 + f, BLACK, PAWN);
        put(56 + f, BLACK, back[f]);
    }
    castle = 15;
    hash = compute_hash();
}

bool Board::from_strings(const std::string &b, int s, int c, int e) {
    tables::init();
    clear();
    if (b.size() != 64) return false;
    for (int i = 0; i < 64; i++) {
        int code = piece_code(b[i]);
        if (code >= 0) put(i, code / 6, code % 6);
    }
    side = s;
    castle = c;
    ep = e;
    hash = compute_hash();
    return true;
}

std::string Board::board_string() const {
    std::string s(64, '-');
    for (int i = 0; i < 64; i++) s[i] = piece_char(sq[i]);
    return s;
}

U64 Board::attackers(int s, int by) const {
    U64 o = all();
    U64 a = pawn_att[by ^ 1][s] & pcs[by][PAWN];
    a |= knight[s] & pcs[by][KNIGHT];
    a |= king[s] & pcs[by][KING];
    a |= bishop_att(s, o) & (pcs[by][BISHOP] | pcs[by][QUEEN]);
    a |= rook_att(s, o) & (pcs[by][ROOK] | pcs[by][QUEEN]);
    return a;
}

// Castling destinations available to `c` (FOW: no attack tests).
static inline U64 castle_targets(const Board &b, int c) {
    U64 res = 0;
    int r = c == WHITE ? 0 : 56;
    if (b.sq[r + 4] != c * 6 + KING) return 0;
    U64 o = b.all();
    if ((b.castle & (c == WHITE ? 1 : 4)) && b.sq[r + 7] == c * 6 + ROOK && !(o & (bit(r + 5) | bit(r + 6))))
        res |= bit(r + 6);
    if ((b.castle & (c == WHITE ? 2 : 8)) && b.sq[r] == c * 6 + ROOK &&
        !(o & (bit(r + 1) | bit(r + 2) | bit(r + 3))))
        res |= bit(r + 2);
    return res;
}

// Shared generator. If `cap_only`, emits captures and promotions only.
template <bool CAP_ONLY>
static int gen_impl(const Board &b, int us, int ep, Move *out) {
    int n = 0;
    U64 own = b.occ[us], opp = b.occ[us ^ 1], o = own | opp;
    U64 tmask = CAP_ONLY ? opp : ~own;
    for (int t = KNIGHT; t <= KING; t++) {
        U64 pieces = b.pcs[us][t];
        while (pieces) {
            int s = pop_lsb(pieces);
            U64 a;
            switch (t) {
                case KNIGHT: a = knight[s]; break;
                case BISHOP: a = bishop_att(s, o); break;
                case ROOK: a = rook_att(s, o); break;
                case QUEEN: a = bishop_att(s, o) | rook_att(s, o); break;
                default: a = king[s]; break;
            }
            a &= tmask;
            while (a) out[n++] = mk(s, pop_lsb(a));
        }
    }
    if (!CAP_ONLY) {
        U64 ct = castle_targets(b, us);
        int r = us == WHITE ? 0 : 56;
        while (ct) out[n++] = mk(r + 4, pop_lsb(ct));
    }
    U64 pawns = b.pcs[us][PAWN];
    int fwd = us == WHITE ? 8 : -8;
    int start_rank = us == WHITE ? 1 : 6, promo_rank = us == WHITE ? 7 : 0;
    while (pawns) {
        int s = pop_lsb(pawns);
        int t1 = s + fwd;
        if (!(o & bit(t1))) {
            if (rank_of(t1) == promo_rank) {
                for (int p = QUEEN; p >= KNIGHT; p--) out[n++] = mk(s, t1, p);
            } else if (!CAP_ONLY) {
                out[n++] = mk(s, t1);
                if (rank_of(s) == start_rank && !(o & bit(t1 + fwd))) out[n++] = mk(s, t1 + fwd);
            }
        }
        U64 caps = pawn_att[us][s] & opp;
        while (caps) {
            int t = pop_lsb(caps);
            if (rank_of(t) == promo_rank)
                for (int p = QUEEN; p >= KNIGHT; p--) out[n++] = mk(s, t, p);
            else
                out[n++] = mk(s, t);
        }
    }
    if (ep >= 0 && !(o & bit(ep))) {
        U64 cap = pawn_att[us ^ 1][ep] & b.pcs[us][PAWN] & (us == WHITE ? 0xFF00000000ULL : 0xFF000000ULL);
        while (cap) out[n++] = mk(pop_lsb(cap), ep);
    }
    return n;
}

int Board::gen_moves(Move *out) const { return gen_impl<false>(*this, side, ep, out); }
int Board::gen_captures(Move *out) const { return gen_impl<true>(*this, side, ep, out); }
void Board::gen_moves(std::vector<Move> &v) const {
    Move buf[256];
    int n = gen_moves(buf);
    v.assign(buf, buf + n);
}

bool Board::is_capture(Move m) const {
    int t = mto(m);
    if (sq[t] >= 0) return true;
    return t == ep && sq[mfrom(m)] == side * 6 + PAWN && file_of(mfrom(m)) != file_of(t);
}

void Board::make(Move m) {
    int f = mfrom(m), t = mto(m), promo = mpromo(m);
    int code = sq[f];
    int us = side, type = code % 6;
    int old_ep = ep;
    if (ep >= 0) hash ^= zob_ep[file_of(ep)];
    hash ^= zob_castle[castle];
    ep = -1;
    halfmove++;
    bool capture = sq[t] >= 0;
    int clear_mask = 0;
    if (capture && sq[t] % 6 == KING) clear_mask |= (us == WHITE ? 12 : 3);
    if (capture) {
        remove(t);
        halfmove = 0;
    }
    if (type == PAWN) {
        halfmove = 0;
        int diff = t - f;
        if (diff == 16 && rank_of(f) == 1)
            ep = f + 8;
        else if (diff == -16 && rank_of(f) == 6)
            ep = f - 8;
        else if (t == old_ep && !capture && (diff == 7 || diff == 9 || diff == -7 || diff == -9))
            remove(us == WHITE ? t - 8 : t + 8);
    }
    // Castling rights: touching a corner square or moving the king removes rights.
    auto touch = [&](int s) {
        if (s == 0) clear_mask |= 2;
        if (s == 7) clear_mask |= 1;
        if (s == 56) clear_mask |= 8;
        if (s == 63) clear_mask |= 4;
    };
    touch(f);
    touch(t);
    if (type == KING) clear_mask |= (us == WHITE ? 3 : 12);
    castle &= ~clear_mask;
    remove(f);
    if (type == KING && (t - f == 2 || f - t == 2)) {
        int r = us == WHITE ? 0 : 56;
        if (t > f) {
            remove(r + 7);
            put(r + 5, us, ROOK);
        } else {
            remove(r);
            put(r + 3, us, ROOK);
        }
    }
    put(t, us, promo ? promo : type);
    side ^= 1;
    hash ^= zob_side;
    hash ^= zob_castle[castle];
    if (ep >= 0) hash ^= zob_ep[file_of(ep)];
}

U64 Board::visible_mask(int v) const {
    U64 own = occ[v], opp = occ[v ^ 1], o = own | opp;
    U64 vis = own;
    U64 x;
    x = pcs[v][KNIGHT];
    while (x) vis |= knight[pop_lsb(x)];
    x = pcs[v][BISHOP] | pcs[v][QUEEN];
    while (x) vis |= bishop_att(pop_lsb(x), o);
    x = pcs[v][ROOK] | pcs[v][QUEEN];
    while (x) vis |= rook_att(pop_lsb(x), o);
    x = pcs[v][KING];
    while (x) vis |= king[pop_lsb(x)];
    vis |= castle_targets(*this, v);
    int fwd = v == WHITE ? 8 : -8;
    int start_rank = v == WHITE ? 1 : 6;
    x = pcs[v][PAWN];
    while (x) {
        int s = pop_lsb(x);
        int t1 = s + fwd;
        if (!(o & bit(t1))) {
            vis |= bit(t1);
            if (rank_of(s) == start_rank && !(o & bit(t1 + fwd))) vis |= bit(t1 + fwd);
        }
        vis |= pawn_att[v][s] & opp;
    }
    int e = (v == side) ? ep : -1;
    if (e >= 0 && !(o & bit(e))) {
        U64 cap = pawn_att[v ^ 1][e] & pcs[v][PAWN] & (v == WHITE ? 0xFF00000000ULL : 0xFF000000ULL);
        if (cap) vis |= bit(e) | bit(v == WHITE ? e - 8 : e + 8);
    }
    return vis;
}

std::string Board::observation(int v) const {
    U64 vis = visible_mask(v);
    std::string s(64, '?');
    for (int i = 0; i < 64; i++)
        if (vis & bit(i)) s[i] = piece_char(sq[i]);
    return s;
}
