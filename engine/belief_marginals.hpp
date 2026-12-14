#pragma once
// Exact enemy-piece marginals of the whole weighted belief, for offline evaluation only (review 139).
// policy_features() visits every (N/20000)-th particle once N >= 40000, which is a fast input for play but
// an order-dependent projection of the belief; this function weighs every particle, in double precision.
// Layout as features 768..1151: type * 64 + square, squares mirrored for Black (we are always "White").
#include <array>
#include <vector>
#include "fow.hpp"

template <class P>
std::array<double, 384> exact_enemy_marginals(const std::vector<P> &ps, int us, U64 fog) {
    std::array<double, 384> f{};
    int them = us ^ 1;
    double tot = 0;
    for (const auto &p : ps) {
        tot += p.w;
        for (int t = 0; t < 6; t++) {
            U64 x = p.b.pcs[them][t] & fog;
            while (x) {
                int s = pop_lsb(x);
                f[t * 64 + (us == WHITE ? s : s ^ 56)] += p.w;
            }
        }
    }
    if (tot > 0)
        for (auto &v : f) v /= tot;
    return f;
}
