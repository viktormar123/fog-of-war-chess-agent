// Squares the revealed-squares oracle diagnostic shows (--oracle-diagnostic 3; Oct 20 22:00).
// rk / rq: -1 off, 0 the enemy king's / every enemy queen's square, 1 that square and its neighbours (at most 9;
// 4 in a corner). No enemy queen: the queen part reveals nothing.
// ring > 0 (Oct 20 22:50): also the enemy king's square plus only the squares at exactly that Chebyshev
// distance (ring 2: up to 16), leaving the squares in between hidden.
#pragma once
#include <algorithm>
#include <cstdlib>
#include "fow.hpp"

inline U64 reveal_mask(const Board &t, int them, int rk, int rq, int ring = 0) {
    U64 m = 0;
    auto add = [&](int s, int r) {
        for (int df = -r; df <= r; df++)
            for (int dr = -r; dr <= r; dr++) {
                int f = s % 8 + df, k = s / 8 + dr;
                if (f >= 0 && f < 8 && k >= 0 && k < 8) m |= 1ULL << (k * 8 + f);
            }
    };
    if (rk >= 0 && t.king_sq(them) >= 0) add(t.king_sq(them), rk);
    if (ring > 0 && t.king_sq(them) >= 0) {
        int s = t.king_sq(them);
        m |= 1ULL << s;
        for (int df = -ring; df <= ring; df++)
            for (int dr = -ring; dr <= ring; dr++) {
                int f = s % 8 + df, k = s / 8 + dr;
                if (std::max(std::abs(df), std::abs(dr)) == ring && f >= 0 && f < 8 && k >= 0 && k < 8) m |= 1ULL << (k * 8 + f);
            }
    }
    for (U64 x = rq >= 0 ? t.pcs[them][QUEEN] : 0; x; x &= x - 1) add(__builtin_ctzll(x), rq);
    return m;
}
