// Fog-of-War chess rules core: bitboards, pseudo-legal moves, observations.
// Semantics mirror starter-kit/referee.py (python-chess pseudo-legal moves,
// castling without attack tests, observation = own pieces + move destinations).
#pragma once
#include <cstdint>
#include <cstring>
#include <string>
#include <vector>

typedef uint64_t U64;

enum Color { WHITE = 0, BLACK = 1 };
enum PieceType { PAWN = 0, KNIGHT, BISHOP, ROOK, QUEEN, KING, NONE = 6 };

inline U64 bit(int sq) { return 1ULL << sq; }
inline int lsb(U64 b) { return __builtin_ctzll(b); }
inline int popcount(U64 b) { return __builtin_popcountll(b); }
inline int pop_lsb(U64 &b) { int s = lsb(b); b &= b - 1; return s; }
inline int rank_of(int sq) { return sq >> 3; }
inline int file_of(int sq) { return sq & 7; }

namespace tables {
extern U64 knight[64], king[64], pawn_att[2][64];
extern U64 ray[8][64];  // N, S, E, W, NE, NW, SE, SW
extern U64 zobrist[2][6][64], zob_side, zob_castle[16], zob_ep[8];
void init();
}

// Move: from | to<<6 | promo<<12 (promo piece type, 0 = none)
typedef uint16_t Move;
inline int mfrom(Move m) { return m & 63; }
inline int mto(Move m) { return (m >> 6) & 63; }
inline int mpromo(Move m) { return m >> 12; }
inline Move mk(int f, int t, int p = 0) { return (Move)(f | (t << 6) | (p << 12)); }
std::string move_uci(Move m);
Move parse_uci(const std::string &s);

U64 rook_att(int sq, U64 occ);
U64 bishop_att(int sq, U64 occ);

struct Board {
    U64 pcs[2][6];
    U64 occ[2];
    int8_t sq[64];  // -1 empty, else color*6+type
    int side;
    int castle;  // 1: white h-side, 2: white a-side, 4: black h-side, 8: black a-side
    int ep;      // -1 or square
    int halfmove;
    U64 hash;

    void clear();
    void set_start();
    void put(int s, int color, int type);
    void remove(int s);
    U64 all() const { return occ[0] | occ[1]; }
    int king_sq(int c) const { return pcs[c][KING] ? lsb(pcs[c][KING]) : -1; }
    U64 attackers(int sq, int by) const;  // pieces of color `by` attacking sq
    bool attacked(int sq, int by) const { return attackers(sq, by) != 0; }
    // True if `c`'s king is missing or capturable by the other side.
    bool king_exposed(int c) const {
        int k = king_sq(c);
        return k < 0 || attacked(k, c ^ 1);
    }
    void gen_moves(std::vector<Move> &out) const;  // pseudo-legal for side to move
    int gen_moves(Move *out) const;                  // returns count
    int gen_captures(Move *out) const;               // captures/promotions only
    void make(Move m);
    bool is_capture(Move m) const;
    U64 compute_hash() const;
    std::string observation(int viewer) const;  // 64-char string
    U64 visible_mask(int viewer) const;          // squares visible to viewer
    std::string board_string() const;
    bool from_strings(const std::string &board64, int side, int castle, int ep);
};

char piece_char(int code);
int piece_code(char c);  // -1 if not a piece
