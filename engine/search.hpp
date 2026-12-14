// Determinized alpha-beta search with Fog-of-War terminal semantics:
// a side whose king is capturable when the opponent is to move has lost.
#pragma once
#include "fow.hpp"

const int WIN = 30000;
const int INF = 32000;

struct SearchParams {
    int depth = 3;            // root move + (depth-1) plies + quiescence
    double scale = 300.0;     // centipawns -> expected-score logistic scale
    double hidden_check = 0.35;  // assumed chance a hidden attack on their king goes unanswered
};

int evaluate(const Board &b);  // from side-to-move perspective
// prev_checked: the caller already verified that the previous mover's king is not capturable
// (internal recursion only; outside callers keep the default and get the full check).
int negamax(const Board &b, int depth, int alpha, int beta, int ply, long &nodes, bool prev_checked = false);
int qsearch(const Board &b, int alpha, int beta, int ply, int qd, long &nodes, bool prev_checked = false);
extern const int PIECE_VALUE[6];
namespace learned { struct Weights; }
extern const learned::Weights *g_learned;
extern float g_learned_scale;
extern double g_deadline;  // steady-clock seconds; search returns junk after g_abort is set
extern bool g_abort;
extern int g_check_ext;  // extend depth-1 nodes whose side to move is attacked
