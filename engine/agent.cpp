// Fog-of-War chess agent: weighted particle beliefs + determinized alpha-beta.
// Inputs are only the protocol header, own observations, clock prompts and our
// own moves. Hypothetical boards are internal simulations.
#include <algorithm>
#include <chrono>
#include <cmath>
#include <cstdio>
#include <iostream>
#include <random>
#include <string>
#include <unordered_map>
#include <array>
#include <vector>

#include "opp_model.hpp"
#include "proposer.hpp"
#include "belief_residual.hpp"
#include "cap_resample.hpp"
#include "oracle_probe.hpp"
#include "reveal.hpp"
#include "world_order.hpp"
#include <unistd.h>
#include "search.hpp"
#include "learned_eval.hpp"
#include "policy_net.hpp"
#include "sf_bridge.hpp"
#include "maia_bridge.hpp"
#include "top_k.hpp"
#include "belief_marginals.hpp"
#include "belief_state.hpp"
#include "observation_search.hpp"
#include <sstream>
#include <tuple>

using Clock = std::chrono::steady_clock;
// Static exchange on square s of b (a copy), `side` capturing first; v0 = the value of the piece on s. `side`'s net
// material gain when both sides capture with their least valuable attacker and may stop at any point; x-rays open
// as the capturers leave. A king captures last and is worth the game (Oct 25, --cfr-ppen).
static int see_on(Board b, int s, int side, int v0) {
    static const int V[6] = {100, 310, 320, 500, 900, 100000};
    int gain[32], d = 0;
    gain[0] = v0;
    for (;;) {
        int from = -1;
        for (U64 a = b.attackers(s, side); a;) {
            int f = pop_lsb(a);
            if (from < 0 || V[b.sq[f] % 6] < V[b.sq[from] % 6]) from = f;
        }
        if (from < 0 || d == 31) break;
        d++;
        gain[d] = V[b.sq[from] % 6] - gain[d - 1];  // no early exit: it keeps only the sign (Oct 25 review)
        int pc = b.sq[from];
        b.remove(s);
        b.remove(from);
        b.put(s, pc / 6, pc % 6);
        side ^= 1;
    }
    if (d == 0) return 0;  // nothing attacks s
    while (--d > 0) gain[d - 1] = -std::max(-gain[d - 1], gain[d]);
    return gain[0];
}

static double now_s() { return std::chrono::duration<double>(Clock::now().time_since_epoch()).count(); }

// Squares attacked by the piece `code` (color * 6 + type) standing on s, with occupancy o (pawns: capture diagonals).
static U64 piece_attacks(int code, int s, U64 o) {
    switch (code % 6) {
    case PAWN: return tables::pawn_att[code / 6][s];
    case KNIGHT: return tables::knight[s];
    case BISHOP: return bishop_att(s, o);
    case ROOK: return rook_att(s, o);
    case QUEEN: return bishop_att(s, o) | rook_att(s, o);
    default: return tables::king[s];
    }
}

static const PolicyNet *g_policy = nullptr;
static const OppModel *g_om = nullptr;  // learned opponent-move model for the belief (--om)
static const learned::Weights *g_cfr_le = nullptr;
static const learned::Mlp *g_cfr_mlp = nullptr;  // --cfr-le-mlp: nonlinear learned eval (takes precedence over --cfr-le)  // --cfr-le: learned FoW win-probability eval blended into CFR leaves
static const ProposerNet *g_prop = nullptr;
static const BeliefResidual *g_lb = nullptr;  // Plan A learned belief correction (--lb), applied at decision time only  // hidden-board proposer for regeneration/rejuvenation (--proposer)
// --book FILE (Oct 23, Greek Gift opening book; tools/build_book.py): hist_hash of our own history -> move
static std::unordered_map<uint64_t, Move> g_book;
static SFBridge *g_sf = nullptr;
static MaiaBridge *g_maia = nullptr;
static SFBridge *g_lc0 = nullptr;     // Lc0 (or a Maia-1 net) via UCI: local experiments only (--lc0)  // local experiments only (--maia), never in the arena bundle

struct Particle {
    Board b;
    double w;
    Move last = 0;  // the opponent move that produced this board (0 = unknown)
};

struct Config {
    int cap = 100000;
    // Board proposer (PLAN_OCT19 12:03): prop_regen 1 = regeneration draws from the proposer instead of the
    // sighting heuristic; prop_mix > 0 = after each opponent move, add proposed boards carrying this share of
    // the belief mass (prop_draws accepted draws). Both off by default.
    int prop_regen = 0, prop_draws = 200;
    double prop_mix = 0.0;
    int cap_mode = 1;  // over the cap: 1 systematic resampling with multiplicity weights (unbiased); 0 old flat-weight reservoir;
                       // 2 proposer-guided resampling (cap_resample.hpp; needs --proposer)
    double cap_beta = 0.5, cap_gamma = 0.5, cap_defense = 0.1;
    int world_scope = 0;      // with --world-order 1: 0 every phase; 1 phases 1-2 only; 2 Stockfish loop only (diagnostic)
    int world_key = 0;        // coverage strata: 0 king sq + queen bitboard; 1 king sq; 2 king sq + queen quadrant(s); 3 king 3x3 block + queen quadrant(s)
    // --search pomcp (Oct 22, direction B): replace the root decision by a POMCP-style search over our
    // own observation histories (pomcp()); the belief, clock and protocol are shared with the default agent.
    double lb_king = 1.0, lb_queen = 1.0;  // --lb: exponents of the king / queen correction factors (0 = off)
    int risk_dump = 0;    // --risk-dump 1: per-move king-risk predictions and truth in replay dump rows (Oct 23 gate)
    int temp_dump = 0;    // --temp-dump 1: world-temp calibration (log-losses at a grid of T) in replay dump rows (Oct 25)
    double lb_other = 0;  // --lb-other: exponent for knights, bishops and rooks (ratios clamped to [0.1, 10]; Oct 23)
    int search_mode = 0;      // 0 default (determinized phases + Stockfish); 1 pomcp; 2 cfr (cfr_* below)
    int cfr_worlds = 128, cfr_leaf_depth = 1, cfr_max_nodes = 400000, cfr_expand = 32;
    double cfr_frac = 0.9, cfr_c = 0.5;
    int cfr_sf = 0, cfr_sf_depth = 1;
    int cfr_decoys = 0;
    int cfr_pick = 0;
    double cfr_mix_eps = 0;
    double cfr_safe = -1;  // --cfr-safe tau: exact all-particle king risk veto (< 0 off)
    double cfr_qsafe = -1;  // --cfr-qsafe tau: all-particle queen risk veto, hidden attackers only (< 0 off; Oct 25)
    double cfr_qpen = 0;    // --cfr-qpen k: action value minus k x that queen risk (0 off; Oct 25)
    double cfr_ppen = 0;    // --cfr-ppen k: as --cfr-qpen, the risk also counting the moved piece of any kind (0 off; Oct 25)
    double om_check_boost = 1.0;  // --om-check-boost k: opponent moves that check our king get prior x k, renormalized (Oct 23)
    // --om-class-mult a,b,c,d (Oct 24, V2 plan R1): the move prior's calibration by move class, fitted on held-out
    // >= 1800 movers (runs/research/belief_om): visible check, hidden check (from a square we do not attack),
    // non-capture onto a square we attack, capture; other moves x1, renormalized per parent. --om-class-mult-h: the
    // same for parents the model does not score (heuristic prior, ~80% of parents; its miscalibration differs).
    std::vector<double> om_cm, om_cmh;
    // --om-class-phase (Oct 24, docs/BELIEF_HISTORY_PLAN_OCT24.md A1): --om-class-mult by the opponent's move number,
    // 5 bins (< 10, 10-20, 20-30, 30-45, 45+) x the same 4 classes, for model-scored parents (needs --om-class-mult).
    std::vector<double> om_cphase;
    // --om-hchk-piece p,n,b,r,q,k (Oct 24, the Qa4+ trap): the hidden-check multiplier by checking piece, replacing
    // --om-class-mult's for model-scored parents; --om-hchk-qphase: the queen's by phase bin (as --om-class-phase).
    std::vector<double> om_hpc, om_hqph;
    // --om-class-thr a0..a4 (Oct 24, v3 plan arm 1, runs/research/v3_errors): class 5, a quiet move (no check, no
    // capture, onto a square we do not attack) whose piece newly attacks one of our N/B/R/Q, x the factor of its
    // --om-class-phase bin, for model-scored parents (needs --om-class-mult).
    std::vector<double> om_thr;
    // --om-class-grd a0..a4 (Nov 19, tools/rx_danger_classes.py: top teams' guard moves are under-predicted ~1.8x at
    // moves 10-30): class 6, a quiet move (no check, no capture, onto a square we do not attack) whose piece then
    // defends one of the mover's pieces that we attack and that was undefended (the trap for our capture), x the factor
    // of its --om-class-phase bin, for model-scored parents (needs --om-class-mult). Checked before class 5.
    std::vector<double> om_grd;
    // --om-class-kz a0..a4 (Nov 19, tools/rx_danger_classes.py: ~1.45-1.54x under-predicted at moves 10-30): class 7, a
    // quiet non-king move (no check, no capture, onto a square we do not attack) whose piece newly attacks a square next
    // to our king that the mover did not attack before, x the factor of its phase bin (model-scored parents; needs
    // --om-class-mult). Checked after class 6 and before class 5.
    std::vector<double> om_kz;
    // --om-hchk-view a,b (Nov 19, outside review: we lost at once on 44/89 hidden checks that left our view unchanged vs
    // 7/63 that changed it): the hidden-check multiplier x a when the opponent's move left our observation unchanged,
    // x b when it changed it (one flag per update: every parent shares the old view, every kept child the new one).
    // Model-scored parents; needs --om-class-mult.
    std::vector<double> om_hview;
    // --om-hid-curve a,b,c,s (Oct 24, v3 plan arm 4, runs/research/v3_smooth): the hidden-check multiplier as a smooth
    // function of the opponent's move number mi, exp(a + b (u e^(1-u))^s) with u = min(mi, 80) / c, for model-scored
    // parents (needs --om-class-mult, whose other three classes stay).
    std::vector<double> om_hcurve;
    // --world-temp-curve te,tl,dm,w (Oct 25 13:25: the temperature as a smooth decreasing function of the move,
    // as --om-hid-curve smoothed v3's phase bins): tl + (te - tl) / (1 + exp((d - dm) / w)) at our move d (1-based);
    // replaces --world-temp when given. w -> 0 is a step at dm; te = tl is the constant.
    std::vector<double> world_temp_curve;
    int om_heavy = 0;  // --om-heavy 1 (A2): the model scores the om_max heaviest parents, not every om_step-th one
    double cfr_rcal_a = -0.274, cfr_rcal_b = 0;  // --cfr-rcal-a/-b: Platt map for the king risk (b <= 0 off; Oct 23)
    int cfr_rep = 0;       // --cfr-rep: c10's repetition pull on the CFR action values
    double cfr_rep_eps = 0.05;  // --cfr-rep-eps: with --cfr-rep 2, the action-value window of the repetition re-pick (Oct 24)
    double cfr_prior = 0;  // --cfr-prior tau: PUCT policy prior, softmax of child values / tau (Student of Games)
    double cfr_om_p = 0;   // --cfr-om-p p: opponent nodes play p * opponent model + (1 - p) * CFR (Johanson 2007)
    double cfr_r0 = 0;     // --cfr-r0 R: smooth PRM+ (Farina et al. 2023), regret sums kept >= R
    int cfr_verify = 0;    // --cfr-verify D: re-score near-tied moves with Stockfish depth D on the heaviest root boards
    double cfr_verify_eps = 0.03, cfr_verify_share = 0.15, cfr_verify_margin = 0.02;
    int cfr_verify_boards = 8;
    double cfr_scale = 0;  // --cfr-scale: logistic scale of CFR leaf values (0 = --scale); offline best 300 (ZS21)
    double cfr_le_w = 0;  // --cfr-le-w beta: leaf value = (1 - beta) * Stockfish + beta * learned eval (--cfr-le)
    double cfr_le_w_late = -1;  // --cfr-le-w-late beta2: once we have made --cfr-le-switch D moves, beta2 instead (-1 off)
    int cfr_le_switch = 20;     // (Oct 25 13:00: a step in game phase, as v3's hidden-check factor by phase)
    int cfr_reuse = 0, cfr_reuse_max = 256, cfr_gadget = 0, cfr_pcfr = 0, cfr_var = 0, cfr_uniform = 0;
    double cfr_reuse_dw = 1.0;
    double cfr_decoy_w = 1.0;
    int mc_depth = 2;         // our decision levels in the tree (root = 1)
    double mc_c = 0.4;        // UCB1 exploration constant (values are expected scores in [0, 1])
    int mc_nodes = 1250;      // Stockfish nodes per leaf evaluation
    double mc_frac = 0.9;     // share of the move budget the search may use
    int mc_risk = 1;          // root: exact immediate risk over up to 30,000 particles (as the default agent);
                              // value = (1 - risk) x mean over simulated boards where the move is available and safe
    int mc_opp = 0;           // opponent reply: 0 sampled from the opponent model (POMCP chance node); 1 UCB over its
                              // moves minimizing our value, availability counts (single-observer ISMCTS)
    int world_order = 0;      // 1: coverage order of the sampled worlds by enemy king + queen squares (world_order.hpp); 2: heaviest first; 3: coverage with heaviest first inside each stratum
    double def_prior = 0;     // --def-prior q: P(a visible checker our king can take is defended) >= q (EDA Oct 23)
    double world_temp = 1.0;  // decision-time belief weights w^world_temp (diagnostic)  // cap_mode 2, fixed before measuring (PLAN 20:50)
    int depth = 4;
    int late_move = 0, late_extra = 0;  // from our move late_move on, search depth + late_extra (0: off)
    int min_worlds = 6;
    int max_worlds = 64;
    double time_frac = 1.0;
    // Time schedule (Oct 24: use the clock like Greek Gift, ~249 s per game vs our ~111 s). Defaults = v1.
    double time_div = 22.0, time_add = 1.2, time_cap = 8.0;  // --time-div/--time-add/--time-cap: min(clock/div + add, clock/4, cap)
    int time_open = 0;            // --time-open N: own moves 1..N get --time-open-frac x the budget
    double time_open_frac = 1.0;
    double time_ext = 0;          // --time-ext F: unstable-search extension, each adds F x the CFR budget (0 = off)
    int time_ext_n = 1;           // --time-ext-n: at most this many extensions per move
    double time_ext_eps = 0;      // --time-ext-eps e: unstable = top-2 action values within e (0: last iterate's move != best action value)
    double time_floor = 30.0;     // --time-floor s: never extend below this much clock left
    double hidden_check = 0.35;
    // --hidden-check-phase a,b,c: hidden-check credit by our move number 1-8 / 9-20 / 21+ (replaces
    // --hidden-check when set). Calibrated Oct 19 on public replays (tools/threat_calib.py): rated >= 1850
    // defenders miss a hidden threat 1.8% / 6.4% / 24.7% of the time in those phases.
    double hc_phase[3] = {-1, -1, -1};
    double blind_defense = 0.5;
    int prior = 1;
    double rep_weight = 0.35;
    int rep_survival = 1;  // repetition pulls toward a draw only in the worlds where our king survives
    int explore_plies = 0;
    int exact_risk = 1;
    int weighted_worlds = 1;
    int deepen_top = 0;
    double deepen_share = 0.5;
    int deepen_min_worlds = 4;
    double explore_margin = 0.05;
    double explore_temp = 0.02;
    double prior_temp = 80.0;
    double prior_eps = 0.02;
    double om_weight = 0.75;  // opponent prior = w * learned model + (1-w) * heuristic
    int om_max = 5000;        // parents scored by the model per update (an even subset above this)
    // Stockfish as a third opponent-prior component (Oct 19 evening; offline +0.13 log-lik on dev): on the
    // sf_prior_parents heaviest parents, prior = (1 - w) * current prior + w * softmax(cp / T) over all
    // opponent moves, cp from a depth-limited all-move search; Fog-only moves get min cp - pen. 0 = off.
    double sf_prior_weight = 0.0, sf_prior_temp = 50.0, sf_prior_pen = 1000.0;
    int sf_prior_parents = 100, sf_prior_depth = 2;
    double sf_prior_ms = 300.0;  // one shared Stockfish allowance per belief update (also <= 5% of our clock)
    int sf_prior_log = 0;        // 1: one stderr line per belief update (selected, scored, mass, ms, failures)
    // --sf-prior-quad a0,b0,...,a4,b4 (Nov 19, tools/rx_sfmix_fit.py: the linear mix over-predicts the moves where the
    // model and Stockfish disagree most, top teams' November games): on Stockfish-mixed parents, each move's mixed
    // prior x exp(a r + b r^2) of the mover's --om-class-phase bin, r = log(Stockfish softmax / prior before the mix)
    // clipped to [-8, 4]; renormalized with the rest. Empty = off.
    std::vector<double> sf_quad;
    // --sf-prior-q2 c[35] (Nov 19, tools/rx_sfmix_q2.py): the general form, 7 coefficients per phase bin, bin-major:
    // eta = c1 ls + c2 lm + c3 ls^2 + c4 lm^2 + c5 ls lm + c6 r + c7 r^2 with ls = log s - max log s, lm = log p0 -
    // max log p0 (max over all of the parent's moves, clipped to [-12, 0]), r as above; prior x exp(eta). Empty = off.
    std::vector<double> sf_q2;
    // --om-terms-sf / --om-terms-nosf v[40] (Nov 19, tools/rx_sfmix_terms.py, runs/research/nov19/feature_calib.json): 8
    // data-fitted move terms x 5 phase bins, term-major: thr_m_u grd_e_u dpush_u castle_u pN_u kzone_u thr_r_u chk_hid_u
    // (definitions: tools/rx_nov19_feat.py; _u = the destination is not in our visible_mask after the move). Terms
    // overlap: a model-scored parent's move prior x the product of the multipliers of every term it has (after the
    // class table), renormalized; Stockfish-mixed parents use the sf table, the others the nosf table. Empty = off.
    std::vector<double> om_terms_sf, om_terms_nosf;
    double om_reply = 0.0;   // move value = (1-l) * worst reply + l * expected over the model's replies
    int policy_top = 0;          // search only the policy's top K moves (+ visible captures)
    double policy_lambda = 0.0;  // weight of log pi added to each move's expected score
    double policy_floor = -3.0;  // log pi is clipped here: max shift = lambda * 3
    double mix_temp = 0.0;       // >0: sample the final move all game (mixed strategy)
    double mix_margin = 0.03;
    int sf_top = 0;         // >0: Stockfish re-scores our top M moves on sampled boards
    int sf_nodes = 20000;   // Stockfish nodes per sampled board
    double sf_total = 0;    // >0: fixed total Stockfish nodes per move, split over the boards available
                            // (nodes per board = total / boards, clamped to [5k, 40k]); overrides sf_nodes
    double sf_weight = 0.5; // blend: (1-w) * our value + w * Stockfish value
    double risk_a = 1.0, risk_b = 0.0;
    int maia_play = 0;        // 1: play Maia's move averaged over belief samples, times survival (sparring bot)
    double maia_weight = 0.0; // ranker: v *= 1 - w + w * p_maia / max p_maia (belief-averaged Maia policy)
    int maia_worlds = 32;     // sampled boards sent to Maia
    // Evaluator mix over our top candidates: value = shares of Stockfish, Maia-2's value head and
    // Lc0, each on the board after our move, belief-weighted; Stockfish gets 1 - maia - lc0.
    double maia_value = 0.0, lc0_value = 0.0;
    double sf_soft = 0.0;     // >0: soft candidate set; Stockfish also scores undeepened moves whose
                              // phase-1 value is within sf_soft * ln 20 of the best (weight exp(-gap/T) >= 5%)
    int hist_merge = 1;       // history model: 1 keep boards reached by different moves apart; 0 merge by board (first
                              // path's move); 2 merge by board, keep the most likely path's previous move
    int abort_fast = 0;       // 1: stop the remaining moves / replies of a board as soon as the search times out
    int small_belief = 0;     // 1: accept deepening / Stockfish that covered every board of a 1-3 board belief
    int om_adapt = 0;         // 1: online opponent adaptation over model temperatures (Bayesian model averaging); 2: fixed equal mixture
    int lc0_nodes = 1;        // Lc0 nodes per position (1: its value head)
    int eval_worlds = 16;     // sampled boards for the Maia / Lc0 evaluators
    // Strategy-fusion gap (docs/PLAN_INFO_SEEKING.md): sel -= fusion_k * (fused - grouped) on the top fg_top moves, where
    // at our NEXT decision the fused value lets every sampled world pick its own reply and the grouped value makes worlds
    // that give us the same observation share one move. Off at 0.
    double fusion_k = 0.0, fg_time = 0.3;
    int fg_worlds = 32, fg_top = 6, fg_depth = 1;
    double vos_k = 0.0;       // value of seeing: v *= 1 + k*(0.02*revealed enemies - 0.01*hidden king-line squares)
    int white_book = 0;       // 1: as White open d4 or c4 (50/50; arena data: d4 about +2.9 pts over c4, adjusted)
    double queen_k = 0.0;     // queen hidden-risk: v *= 1 - k * P(queen capturable) * (900 - captured value) / 900
    double threat_k = 0.0;    // two-move safety: risk' = 1-(1-risk)(1-k*ht), ht = P(opponent's reply attacks our king unseen)
    int threat_worlds = 32;   // sampled boards used for ht  // calibrated risk = sigmoid(a * logit(risk) + b) for risk > 0
    double sf_tail = 0.0;   // >0: the worst-board part uses the belief-weighted mean of the worst sf_tail
                            // fraction of boards (CVaR) instead of the single worst board
    double sf_worst = 0.0;  // Stockfish value = (1-a) * belief-weighted mean + a * worst sampled board (StrangeFish: a = 0.1)
    double sf_time = 1.5;   // Stockfish phase stops at this multiple of the move budget
    int sf_min_worlds = 3;
    int sf_policy_extra = 0;
    int rm_top = 0;        // >1: mixed-strategy root over our top M moves
    int rm_worlds = 24;    // sampled boards in the root game
    int rm_min_worlds = 4;
    int rm_iters = 300;
    double rm_time = 1.2;  // root-game phase stops at this multiple of the move budget
    int rm_mix = 0;        // 1: sample the equilibrium mixed strategy; 0: argmax of its values  // policy's best K moves outside our top M also go to Stockfish
    double scale = 700.0;
    unsigned seed = 1;
    bool verbose = true;
};

class Agent {
   public:
    Agent(int color, Config cfg) : us(color), them(color ^ 1), cfg(cfg), rng(cfg.seed) {
        tables::init();
        Board start;
        start.set_start();
        particles.push_back({start, 1.0});
        static const int init_count[6] = {8, 2, 2, 2, 1, 1};
        for (int t = 0; t < 6; t++) opp_total[t] = init_count[t];
        for (int s = 0; s < 64; s++) {
            last_seen[s] = start.sq[s] >= 0 && start.sq[s] / 6 == them ? start.sq[s] % 6 : -1;
            seen_at[s] = 0;
            mem_t[s] = -1, mem_ply[s] = 0;  // proposer memory: only what was actually seen (om_dump --mem)
        }
    }

    void observe(const std::string &view) {
        pending.push_back(view);
        for (char ch : view) hist_hash = (hist_hash ^ (uint8_t)ch) * 1099511628211ULL;  // actor history only (exporter)
    }
    // --export-decisions (hybrid-RL Gate 1, review 158; opt-in sidecar, play unchanged): one JSON line per decision
    // with c9's final deterministic candidate scores. history_key hashes only our own observations and moves.
    FILE *export_f = nullptr;
    double tr_pre = 0, tr_p1 = 0, tr_budget = 0;  // trace timing: work before phase 1, phase-1 seconds, budget
    FILE *table_f = nullptr;  // handoff 164 fixed-table export (probe line M only)
    FILE *sfx_f = nullptr;    // handoff 166 Stockfish decomposition export (probe line X only)
    int sfx_B = 64;
    std::vector<std::pair<size_t, double>> pre_cover;  // sampled worlds before coverage_order (diagnostic)
    uint64_t table_seed[2] = {0, 0};
    int table_draws = 64;
    FILE *trace_f = nullptr;  // candidate-admission trace (handoff 163; probe line C only)
    uint64_t hist_hash = 1469598103934665603ULL;
    int book_hits = 0;
    double last_remaining = 0;
    int export_oracle = 0;

    // DIAGNOSTIC ONLY (--oracle-diagnostic 1, local ceiling test, Oct 20 17:30): the true board for the
    // next decision, supplied by tools/oracle_wrap.py. Never in the arena bundle or any adopted command.
    bool oracle_set = false;
    int oracle_mode = 1, oracle_king_hit = 0, oracle_king_miss = 0;
    // Mode 3, revealed squares (Oct 20 22:00): -1 off, 0 the piece's square, 1 it and its neighbours.
    int reveal_king = 1, reveal_queen = -1;
    // When mode 3 reveals (Oct 20 22:45): our decisions reveal_from..reveal_to, every reveal_every-th from reveal_from.
    int reveal_every = 1, reveal_from = 1, reveal_to = 1 << 30, reveal_ring = 0;
    long reveal_skipped = 0, reveal_kept = 0, reveal_small = 0;  // particles after conditioning; decisions left below deepen_min_worlds
    long reveal_full = 0, reveal_partial = 0, reveal_squares = 0;
    // reveal_mask: engine/reveal.hpp
    Board oracle_board;
    void set_oracle(const Board &b, int mode) {
        oracle_board = b, oracle_set = true, oracle_mode = mode;
        if (explain) fprintf(stderr, "oracle halfmove %d\n", b.halfmove);  // tools/test_oracle_input.py
    }

    double world_temp_now() const {
        const auto &c = cfg.world_temp_curve;
        if (c.size() != 4) return cfg.world_temp;
        return c[1] + (c[0] - c[1]) / (1.0 + std::exp((decisions + 1 - c[2]) / c[3]));
    }

    Move choose(double remaining) {
        clock_left = remaining;
        last_remaining = remaining;
        double t0 = now_s();
        sfp_deadline = t0 + std::min(cfg.sf_prior_ms / 1000.0, 0.05 * remaining);
        for (auto &v : pending) process(v);
        pending.clear();
        if (oracle_set && oracle_mode == 2) {  // king-only oracle: condition the belief on the true enemy king square
            int ks = oracle_board.king_sq(them);
            std::vector<Particle> kept;
            for (auto &p : particles)
                if (p.b.king_sq(them) == ks) kept.push_back(p);
            if (kept.empty()) oracle_king_miss++;  // no particle has it: belief left unchanged
            else oracle_king_hit++, particles.swap(kept), normalize();
            FILE *cf = fopen(("/tmp/oracle_king_counts_" + std::to_string(getpid())).c_str(), "w");
            if (cf) fprintf(cf, "%d %d\n", oracle_king_hit, oracle_king_miss), fclose(cf);
            oracle_set = false;
        }
        if (oracle_set && oracle_mode == 3) {  // revealed squares: condition on their true contents (piece or empty)
            int dn = decisions + 1;  // this decision's number
            if (dn < reveal_from || dn > reveal_to || (dn - reveal_from) % reveal_every != 0) {
                reveal_skipped++, oracle_set = false;
                FILE *cf = fopen(("/tmp/oracle_reveal_counts_" + std::to_string(getpid())).c_str(), "w");
                if (cf) fprintf(cf, "%ld %ld %ld %ld %ld %ld\n", reveal_full, reveal_partial, reveal_squares, reveal_skipped, reveal_kept, reveal_small), fclose(cf);
            }
        }
        if (oracle_set && oracle_mode == 3) {
            U64 mask = reveal_mask(oracle_board, them, reveal_king, reveal_queen, reveal_ring);
            int nsq = popcount(mask), best = -1;
            std::vector<int> agree(particles.size(), 0);
            for (size_t i = 0; i < particles.size(); i++) {
                for (U64 x = mask; x; x &= x - 1) {
                    int s = __builtin_ctzll(x);
                    agree[i] += particles[i].b.sq[s] == oracle_board.sq[s];
                }
                best = std::max(best, agree[i]);
            }
            // No particle matching every revealed square: keep those matching the most (a full miss would otherwise
            // leave the belief unchanged and hide the effect). The full-match rate is logged with the counts.
            std::vector<Particle> kept;
            for (size_t i = 0; i < particles.size(); i++)
                if (agree[i] == best) kept.push_back(particles[i]);
            (best == nsq ? reveal_full : reveal_partial)++, reveal_squares += nsq;
            if (!kept.empty()) particles.swap(kept), normalize();
            reveal_kept += (long)particles.size(), reveal_small += (int)particles.size() < cfg.deepen_min_worlds;
            FILE *cf = fopen(("/tmp/oracle_reveal_counts_" + std::to_string(getpid())).c_str(), "w");
            if (cf) fprintf(cf, "%ld %ld %ld %ld %ld %ld\n", reveal_full, reveal_partial, reveal_squares, reveal_skipped, reveal_kept, reveal_small), fclose(cf);
            oracle_set = false;
        }
        if (oracle_set) {  // the belief becomes the true board (diagnostic ceiling)
            // As max_worlds equal copies, not one particle: the search's work (worlds x candidates, deepening, its
            // time use) scales with the sampled boards, and one particle cut it to ~1/128 (0.04 s/move vs 2.85 s in
            // the first oracle run). Same algorithm and budget; only the belief is replaced.
            int k = std::max(1, cfg.max_worlds);
            particles.assign(k, Particle{oracle_board, 1.0 / k});
            oracle_set = false;
        }
        double t_belief = now_s() - t0;
        double budget = time_budget(remaining) - t_belief;
        dec_risk = false;
        // Belief-sharpness diagnostic (--world-temp t, Oct 20 22:45): the decision sees weights w^t, renormalised;
        // the filter's own weights are restored right after, so later updates are unchanged.
        std::vector<double> saved_w;
        double wt = world_temp_now();
        if (wt != 1.0) {
            saved_w.reserve(particles.size());
            for (auto &p : particles) saved_w.push_back(p.w), p.w = std::pow(p.w, wt);
            normalize();
        }
        // --def-prior q (Greek Gift EDA, Oct 23): when a top bot checks with a piece next to our king that has no visible
        // defender, the piece is truly defended 48-60% of the time; our local opponents do it 38-43%, so the filter
        // under-expects it and our king takes defended checkers (19% of those replies fail; Greek Gift 4-7%). For each
        // enemy piece that checks our king from an adjacent square and is the same on (almost) every board, the boards
        // where the king's capture of it leaves the king attacked get at least mass q for this decision only.
        if (cfg.def_prior > 0 && !particles.empty() && particles[0].b.king_sq(us) >= 0) {
            const Board &b0 = particles[0].b;
            int ks = b0.king_sq(us);
            for (U64 a = b0.attackers(ks, them); a; a &= a - 1) {
                int s = __builtin_ctzll(a);
                if (std::abs(file_of(s) - file_of(ks)) > 1 || std::abs(s / 8 - ks / 8) > 1) continue;
                int pc = b0.sq[s];
                double same = 0, tot = 0, def = 0;
                std::vector<char> isdef(particles.size(), 0);
                for (size_t i = 0; i < particles.size(); i++) {
                    const Board &w = particles[i].b;
                    tot += particles[i].w;
                    if (w.sq[s] != pc || w.king_sq(us) != ks) continue;
                    same += particles[i].w;
                    Board c = w;
                    c.side = us;
                    c.make(mk(ks, s));
                    if (c.king_exposed(us)) isdef[i] = 1, def += particles[i].w;
                }
                if (tot <= 0 || same < 0.99 * tot) continue;  // not a visible checker
                double d = def / tot, q = cfg.def_prior;
                if (d <= 0 || d >= q) continue;
                if (saved_w.empty()) {
                    saved_w.reserve(particles.size());
                    for (auto &p : particles) saved_w.push_back(p.w);
                }
                double f = q * (1 - d) / (d * (1 - q));
                for (size_t i = 0; i < particles.size(); i++)
                    if (isdef[i]) particles[i].w *= f;
                normalize();
                if (cfg.verbose) fprintf(stderr, "def-prior: checker on %d defended %.3f -> %.2f\n", s, d, q);
            }
        }
        // Book move when our whole own history (hist_hash) is a book state and the move is ours to play (our moves are
        // the same on every board). Skipping decide() also turns CFR tree reuse off for the next decision.
        Move m = 0;
        if (!g_book.empty() && !particles.empty()) {
            auto it = g_book.find(hist_hash);
            if (it != g_book.end()) {
                Board b = particles[0].b;
                b.side = us;
                std::vector<Move> mv;
                b.gen_moves(mv);
                if (std::find(mv.begin(), mv.end(), it->second) != mv.end()) m = it->second, book_hits++;
                if (cfg.verbose) fprintf(stderr, "book %s%s\n", move_uci(it->second).c_str(), m ? "" : " (not available)");
            }
        }
        // The budget already excludes the belief update, so deadlines inside decide() are
        // measured from now (passing t0 charged the belief time twice).
        if (!m) m = decide(std::max(budget, 0.05), now_s());
        for (size_t i = 0; i < saved_w.size(); i++) particles[i].w = saved_w[i];
        if (risk_log) log_risk(m);
        our_moves.push_back(m);
        for (char ch : move_uci(m)) hist_hash = (hist_hash ^ (uint8_t)ch) * 1099511628211ULL;
        hist_hash = (hist_hash ^ 0x2F) * 1099511628211ULL;
        last_move = m;
        if (mpromo(m)) own_promos[mpromo(m)]++;
        moved = true;
        decisions++;
        if (cfg.verbose)
            fprintf(stderr, "d%d particles=%zu regen=%d belief=%.3fs total=%.3fs worlds=%d deep=%d sf=%d cand=%d nodes=%d rm=%d maia=%d lc0=%d over=%.3f p1=%s dp=%s bl=%s ro=%s sfx=%d move=%s", decisions,
                    particles.size(), regen_count, t_belief, now_s() - t0, last_worlds, last_deep, last_sf, last_cand, last_sf_nodes, last_rm, last_maia, last_lc0, last_over, last_p1.c_str(), last_dp.c_str(), last_bl.c_str(), last_ro.c_str(), last_sfx, move_uci(m).c_str());
        if (cfg.verbose && !om_post.empty()) {
            fprintf(stderr, " om_post=");
            for (double x : om_post) fprintf(stderr, "%.2f,", x);
        }
        if (cfg.verbose) fprintf(stderr, "\n");
        return m;
    }

    // Diagnostic only (offline replays): compare beliefs with the true board, then
    // play the recorded move. Never used in games.
    void diagnose(const std::string &truth, Move forced) {
        sfp_deadline = now_s() + cfg.sf_prior_ms / 1000.0;
        for (auto &v : pending) process(v);
        pending.clear();
        own_rights = particles[0].b.castle;  // same state update as decide() in live play
        double mass = 0, exposed = 0;
        size_t found = 0;
        for (auto &p : particles) {
            if (p.b.board_string() == truth) mass += p.w, found++;
            Board c = p.b;
            c.make(forced);
            if (c.king_exposed(us)) exposed += p.w;
        }
        Board tb;
        tb.from_strings(truth, us, 0, -1);
        // The truth string carries no en passant square: a diagonal pawn move to an empty
        // square can only be en passant, so set it for the label to remove the captured pawn.
        if (tb.sq[mfrom(forced)] % 6 == PAWN && tb.sq[mfrom(forced)] / 6 == us && tb.sq[mto(forced)] < 0 &&
            file_of(mfrom(forced)) != file_of(mto(forced)))
            tb.from_strings(truth, us, 0, mto(forced));
        Board tc = tb;
        tc.make(forced);
        printf("{\"d\":%d,\"n\":%zu,\"regen\":%d,\"regen_fallback\":%d,\"lost\":%d,\"rej_illegal\":%ld,\"rej_king\":%ld,\"rej_obs\":%ld,\"found\":%zu,\"mass\":%.4f,\"p_exposed_after\":%.4f,\"true_exposed_after\":%d,\"sfp\":%ld,\"sfp_mass\":%.4f,\"cap\":%d,\"oms_mass\":%.4f,\"bin\":%d}\n",
               decisions + 1, particles.size(), regen_count, regen_fallback, (int)belief_lost, rej_illegal, rej_king, rej_obs, found, mass, exposed, (int)tc.king_exposed(us), sfp_scored,
               sfp_updates ? sfp_mass_sum / sfp_updates : 0.0, cap_events, oms_updates ? oms_mass_sum / oms_updates : 0.0, om_bin);
        if (explain && tc.king_exposed(us)) {
            Move pick = decide(1.0, now_s());
            std::vector<int> order(ex_moves.size());
            for (size_t i = 0; i < order.size(); i++) order[i] = (int)i;
            std::sort(order.begin(), order.end(), [&](int a, int b) { return ex_mean[a] > ex_mean[b]; });
            printf("  EXPLAIN worlds=%d pick=%s forced=%s\n", last_worlds, move_uci(pick).c_str(), move_uci(forced).c_str());
            for (size_t r = 0; r < order.size(); r++) {
                int i = order[r];
                if (r < 40 || ex_moves[i] == forced)
                    printf("   #%zu %s %s phase1=%.3f mean=%.3f imm_loss=%.3f risk=%.3f final=%s\n", r + 1, move_uci(ex_moves[i]).c_str(),
                           ex_eval[i] == 2 ? "kept" : ex_eval[i] == 1 ? "evaluated-then-pruned" : "never-evaluated", ex_mean1[i], ex_mean[i], ex_imm[i], ex_risk[i],
                           i < (int)ex_sel.size() && ex_sel[i] > -1e8 ? std::to_string(ex_sel[i]).c_str() : "not-eligible");
            }
        }
        if (dump) {  // behaviour-cloning sample: our features, legal moves, the move actually played
            Board ref = particles[0].b;
            ref.side = us;
            Move mv[256];
            int n = ref.gen_moves(mv);
            std::vector<float> f;
            policy_features(f);
            fprintf(dump, "{\"d\":%d,\"us\":%d,\"f\":[", decisions + 1, us);
            bool first = true;
            for (int i = 0; i < N_POLICY_FEATURES; i++)
                if (f[i] != 0.0f) fprintf(dump, "%s[%d,%.4g]", first ? "" : ",", i, f[i]), first = false;
            // Evaluation only (review 139): exact marginals over every particle, the projection's stride
            // and the share of belief weight it visits. Play still uses policy_features() unchanged.
            Obs o(prev_view);
            auto x = exact_enemy_marginals(particles, us, ~o.vis);
            size_t step = std::max<size_t>(1, particles.size() / 20000);
            double all = 0, vis = 0;
            for (size_t k = 0; k < particles.size(); k++) all += particles[k].w, vis += k % step ? 0 : particles[k].w;
            fprintf(dump, "],\"np\":%zu,\"step\":%zu,\"ret\":%.9g,\"x\":[", particles.size(), step, all > 0 ? vis / all : 0.0);
            first = true;
            for (int i = 0; i < 384; i++)
                if (x[i] != 0.0) fprintf(dump, "%s[%d,%.9g]", first ? "" : ",", 768 + i, x[i]), first = false;
            fprintf(dump, "],\"m\":[");
            for (int i = 0; i < n; i++) fprintf(dump, "%s[\"%s\",-1,-1]", i ? "," : "", move_uci(mv[i]).c_str());
            fprintf(dump, "]");
            if (cfg.risk_dump) {
                // Belief-safety gate (Oct 23; two thirds of the pick's losses are failed checks): per legal move,
                // P(the move is unavailable or leaves our king capturable) under the decision-time belief (the learned
                // correction when loaded, then weights^T for T = 1, 1.5, 2, 3), next to the truth on the real board;
                // "pk": the same for our king being attacked now. Labels only; play is unchanged.
                const double TS[4] = {1.0, 1.5, 2.0, 3.0};
                std::vector<double> sw(particles.size());
                for (size_t k = 0; k < particles.size(); k++) sw[k] = particles[k].w;
                if (g_lb) lb_apply();
                Board tt = tb;
                tt.castle = ref.castle;  // our castling rights are ours to know; the truth string carries none
                tt.side = us;
                std::vector<double> r(4 * n, 0.0);
                double z[4] = {0, 0, 0, 0}, pk[4] = {0, 0, 0, 0};
                size_t st = std::max<size_t>(1, particles.size() / 5000);
                for (size_t k = 0; k < particles.size(); k += st) {
                    Board w = particles[k].b;
                    w.side = us;
                    double ww[4];
                    for (int j = 0; j < 4; j++) ww[j] = std::pow(particles[k].w, TS[j]), z[j] += ww[j];
                    int ks = w.king_sq(us);
                    if (ks >= 0 && w.attackers(ks, them))
                        for (int j = 0; j < 4; j++) pk[j] += ww[j];
                    for (int i = 0; i < n; i++) {
                        bool bad = !own_move_ok(w, mv[i]);
                        if (!bad) {
                            Board c = w;
                            c.make(mv[i]);
                            bad = c.king_exposed(us);
                        }
                        if (bad)
                            for (int j = 0; j < 4; j++) r[4 * i + j] += ww[j];
                    }
                }
                for (size_t k = 0; k < particles.size(); k++) particles[k].w = sw[k];
                int tks = tt.king_sq(us);
                fprintf(dump, ",\"pk\":[%d", tks >= 0 && tt.attackers(tks, them) ? 1 : 0);
                for (int j = 0; j < 4; j++) fprintf(dump, ",%.6g", z[j] > 0 ? pk[j] / z[j] : 0.0);
                fprintf(dump, "],\"rk\":[");
                for (int i = 0; i < n; i++) {
                    bool bad = !own_move_ok(tt, mv[i]);
                    if (!bad) {
                        Board c = tt;
                        c.make(mv[i]);
                        bad = c.king_exposed(us);
                    }
                    fprintf(dump, "%s[%d", i ? "," : "", (int)bad);
                    for (int j = 0; j < 4; j++) fprintf(dump, ",%.6g", z[j] > 0 ? r[4 * i + j] / z[j] : 0.0);
                    fprintf(dump, "]");
                }
                fprintf(dump, "],\"regen\":%d,\"oms\":%.4f", regen_count, oms_updates ? oms_mass_sum / oms_updates : 0.0);
            }
            if (cfg.temp_dump) {
                // World-temp calibration by game phase (Oct 25 11:15: should the temperature vary through the
                // game?). The decision-time belief (the learned correction when loaded, then weights^T) for each T in
                // TG against the true board. Per T: ESS share, entropy, then log-loss SUMS (probabilities clamped to
                // 1e-4): hidden squares truly holding an enemy piece (P of that exact piece), hidden empty squares, the
                // enemy king's true square, all hidden squares at once (clamp 1e-6), each of our non-king pieces
                // attacked now (binary), each legal move leaving our king capturable (binary, as risk_dump), and each
                // move legal on the true board whose moved piece then stands attacked (binary, P over the boards where
                // the move is legal). Counts follow so the analysis can average. Then (agent_v104_td) the same three binary
                // sums over the true positives only (att, rk, ra) and how many positives have P_T < 1/128. Labels only;
                // play is unchanged. --temp-dump 2 (agent_v108_td; Oct 25 review: mode 1 tempers the corrected weights,
                // (w r(w))^T, while play corrects the tempered ones, lb(w^T), so only T = 1 matched play): per T the
                // weights w^T, normalised, then the learned correction, as choose() and decide() do.
                const double TG[9] = {0.5, 0.6, 0.75, 0.875, 1.0, 1.125, 1.25, 1.5, 2.0};
                const int NT = 9;
                std::vector<double> sw(particles.size());
                for (size_t k = 0; k < particles.size(); k++) sw[k] = particles[k].w;
                if (g_lb && cfg.temp_dump != 2) lb_apply();
                Board tt = tb;
                tt.castle = ref.castle;
                tt.side = us;
                U64 hid = ~o.vis;
                int nh = popcount(hid), nocc = 0, nemp = 0;
                for (U64 h = hid; h; h &= h - 1) (tt.sq[__builtin_ctzll(h)] >= 0 ? nocc : nemp)++;
                int tks = tt.king_sq(them);
                bool khid = tks >= 0 && (hid >> tks & 1);
                std::vector<int> ours;
                for (int s = 0; s < 64; s++)
                    if (tt.sq[s] >= 0 && tt.sq[s] / 6 == us && tt.sq[s] % 6 != KING) ours.push_back(s);
                std::vector<int> mok(n), mrk(n), mra(n, -1);  // truth: legal, king capturable, moved piece attacked
                for (int i = 0; i < n; i++) {
                    mok[i] = own_move_ok(tt, mv[i]);
                    Board c = tt;
                    if (mok[i]) c.make(mv[i]);
                    mrk[i] = !mok[i] || c.king_exposed(us);
                    if (mok[i] && !mrk[i]) mra[i] = c.attackers(mto(mv[i]), them) != 0;
                }
                size_t st = std::max<size_t>(1, particles.size() / 5000);
                double lwmax = -1e300;
                for (size_t k = 0; k < particles.size(); k += st)
                    if (particles[k].w > 0) lwmax = std::max(lwmax, std::log(particles[k].w));
                std::vector<double> l2;  // mode 2: per sampled particle and T, log of the play-order weight minus its max
                if (cfg.temp_dump == 2) {
                    size_t ns = (particles.size() + st - 1) / st;
                    l2.assign(ns * NT, -INFINITY);
                    for (int j = 0; j < NT; j++) {
                        for (size_t k = 0; k < particles.size(); k++) particles[k].w = sw[k] > 0 ? std::pow(sw[k], TG[j]) : 0.0;
                        normalize();
                        if (g_lb) lb_apply();
                        double mx = -1e300;
                        for (size_t k = 0, i = 0; k < particles.size(); k += st, i++)
                            if (particles[k].w > 0) l2[i * NT + j] = std::log(particles[k].w), mx = std::max(mx, l2[i * NT + j]);
                        for (size_t i = 0; i < ns; i++) l2[i * NT + j] -= mx;
                    }
                    for (size_t k = 0; k < particles.size(); k++) particles[k].w = sw[k];
                }
                std::vector<double> Z(NT, 0), Z2(NT, 0), ZL(NT, 0), ex(NT, 0), msq(NT * 64, 0), att(NT * ours.size(), 0),
                    rk(NT * n, 0), ra(NT * n, 0), raz(NT * n, 0);
                for (size_t k = 0, i2 = 0; k < particles.size(); k += st, i2++) {
                    if (particles[k].w <= 0) continue;
                    const Board &b = particles[k].b;
                    double lw = std::log(particles[k].w) - lwmax, ww[NT];
                    for (int j = 0; j < NT; j++) {
                        double lj = cfg.temp_dump == 2 ? l2[i2 * NT + j] : TG[j] * lw;
                        ww[j] = std::exp(lj), Z[j] += ww[j], Z2[j] += ww[j] * ww[j];
                        if (ww[j] > 0) ZL[j] += ww[j] * lj;
                    }
                    int match = 0;
                    for (U64 h = hid; h; h &= h - 1) {
                        int s = __builtin_ctzll(h);
                        if (b.sq[s] == tt.sq[s]) {
                            match++;
                            for (int j = 0; j < NT; j++) msq[j * 64 + s] += ww[j];
                        }
                    }
                    if (match == nh)
                        for (int j = 0; j < NT; j++) ex[j] += ww[j];
                    for (size_t a = 0; a < ours.size(); a++)
                        if (b.attackers(ours[a], them))
                            for (int j = 0; j < NT; j++) att[j * ours.size() + a] += ww[j];
                    Board w = b;
                    w.side = us;
                    for (int i = 0; i < n; i++) {
                        bool ok = own_move_ok(w, mv[i]), kx = !ok, ax = false;
                        if (ok) {
                            Board c = w;
                            c.make(mv[i]);
                            kx = c.king_exposed(us);
                            ax = !kx && c.attackers(mto(mv[i]), them);
                        }
                        for (int j = 0; j < NT; j++) {
                            if (kx) rk[j * n + i] += ww[j];
                            if (ok && !kx) raz[j * n + i] += ww[j], ra[j * n + i] += ax ? ww[j] : 0;
                        }
                    }
                }
                for (size_t k = 0; k < particles.size(); k++) particles[k].w = sw[k];
                auto ll = [](double p, double lo) { return std::log(std::max(lo, std::min(1.0, p))); };
                auto bll = [&](int y, double p) { return y ? ll(p, 1e-4) : ll(1 - p, 1e-4); };
                int natt = 0, nra = 0, nrk = 0, pra = 0, prk = 0;
                for (int s : ours) natt += tt.attackers(s, them) != 0;
                for (int i = 0; i < n; i++) nrk++, prk += mrk[i], nra += mra[i] >= 0, pra += mra[i] == 1;
                fprintf(dump, ",\"tc\":{\"nh\":%d,\"nocc\":%d,\"nemp\":%d,\"khid\":%d,\"nown\":%zu,\"natt\":%d,\"nrk\":%d,\"prk\":%d,"
                              "\"nra\":%d,\"pra\":%d,\"ns\":%zu,\"T\":[",
                        nh, nocc, nemp, (int)khid, ours.size(), natt, nrk, prk, nra, pra, (particles.size() + st - 1) / st);
                for (int j = 0; j < NT; j++) {
                    double z = Z[j], ess = z * z / std::max(1e-300, Z2[j]) / (double)((particles.size() + st - 1) / st);
                    double ent = z > 0 ? std::log(z) - ZL[j] / z : 0, lo = 0, le = 0, lk = 0, la = 0, lr = 0, lm = 0;
                    for (U64 h = hid; h; h &= h - 1) {
                        int s = __builtin_ctzll(h);
                        (tt.sq[s] >= 0 ? lo : le) += ll(msq[j * 64 + s] / z, 1e-4);
                    }
                    if (khid) lk = ll(msq[j * 64 + tks] / z, 1e-4);
                    // Oct 25 review: the arena losses are misses (truly bad, predicted safe), ~4% of the units, so the
                    // positives' share of each binary sum is kept apart, and the positives whose P_T is below 1/128 are
                    // counted: such dangers likely get no board in CFR's 128-board draw.
                    double lap = 0, lrp = 0, lmp = 0;
                    int cat = 0, crk = 0, cra = 0;
                    for (size_t a = 0; a < ours.size(); a++) {
                        bool y = tt.attackers(ours[a], them) != 0;
                        double p = att[j * ours.size() + a] / z, v = bll(y, p);
                        la += v;
                        if (y) lap += v, cat += p < 1.0 / 128;
                    }
                    for (int i = 0; i < n; i++) {
                        double p = rk[j * n + i] / z, v = bll(mrk[i], p);
                        lr += v;
                        if (mrk[i]) lrp += v, crk += p < 1.0 / 128;
                        if (mra[i] >= 0) {
                            double q = raz[j * n + i] > 0 ? ra[j * n + i] / raz[j * n + i] : 0.0, u = bll(mra[i], q);
                            lm += u;
                            if (mra[i] == 1) lmp += u, cra += q < 1.0 / 128;
                        }
                    }
                    fprintf(dump, "%s[%g,%.5f,%.4f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%.5f,%d,%d,%d]", j ? "," : "", TG[j], ess,
                            ent, lo, le, lk, ll(ex[j] / z, 1e-6), la, lr, lm, lap, lrp, lmp, cat, crk, cra);
                }
                fprintf(dump, "]}");
            }
            fprintf(dump, ",\"pick\":\"%s\"}\n", move_uci(forced).c_str());
        }
        last_move = forced;
        if (mpromo(forced)) own_promos[mpromo(forced)]++;
        moved = true;
        decisions++;
    }
    // ---- Arm 1 probe (offline only, --probe 1): never reached from the live protocol ----
    // Our recorded move in a replayed prefix: the same bookkeeping as diagnose(), without a true board or decide().
    void advance_recorded_move(Move m) {
        sfp_deadline = now_s() + cfg.sf_prior_ms / 1000.0;  // same allowance as diagnose() (review 148)
        for (auto &v : pending) process(v);
        pending.clear();
        own_rights = particles[0].b.castle;
        last_move = m;
        {  // the repetition history, as in choose() (Oct 24: probe replays of drawn games need it for --cfr-rep)
            Board c = particles[0].b;
            c.side = us;
            c.make(m);
            own_history[own_key(c)]++;
        }
        for (char ch : move_uci(m)) hist_hash = (hist_hash ^ (uint8_t)ch) * 1099511628211ULL;  // as in choose() (--book)
        hist_hash = (hist_hash ^ 0x2F) * 1099511628211ULL;
        if (mpromo(m)) own_promos[mpromo(m)]++;
        moved = true;
        decisions++;
    }
    // Observation-aware vs separate-board values for two root moves on the current belief (one JSON line).
    // roots empty = the static top two (weighted static value after the move; ties: lower immediate risk, then
    // UCI order). Uses a private RNG; the belief, history and the agent's RNG are left unchanged.
    void probe_observations(uint64_t seed, std::vector<Move> roots, size_t worlds = 0, int leaf_depth = 0, int cap_mult = 1) {
        sfp_deadline = now_s() + cfg.sf_prior_ms / 1000.0;
        for (auto &v : pending) process(v);
        pending.clear();
        obs_search::Limits lim;
        lim.seed = seed;
        if (worlds > 0) {  // sensitivity runs: more boards, with the work caps scaled to match
            lim.max_entries = 20000 * std::max<size_t>(1, worlds / 8);
            lim.max_seconds = 0.2 * std::max<size_t>(1, worlds / 8);
            lim.worlds = worlds;
        }
        lim.max_entries *= std::max(1, cap_mult), lim.max_seconds *= std::max(1, cap_mult);  // S line: completeness reruns
        if (leaf_depth > 0) lim.max_seconds *= 50;  // search leaves: diagnostic only, far beyond a live budget
        std::vector<obs_search::World> bel;
        for (auto &p : particles) bel.push_back({p.b, p.w, p.last});
        auto t0 = now_s();
        auto W = obs_search::sample_worlds(bel, lim);
        int root_ply = 2 * decisions + (us == BLACK ? 1 : 0);
        Board ref = particles[0].b;
        ref.side = us;
        Move mv[256];
        int n = ref.gen_moves(mv);
        bool auto_roots = roots.empty();
        if (auto_roots) {
            std::vector<std::tuple<double, double, std::string, Move>> sc;
            for (int i = 0; i < n; i++) {
                double v = 0, risk = 0;
                for (auto &w : W) {
                    Board b = w.board;
                    b.side = us;
                    if (!own_move_ok(b, mv[i])) { risk += w.weight; continue; }
                    b.make(mv[i]);
                    if (b.king_exposed(us)) { risk += w.weight; continue; }
                    v += w.weight * to_prob(-evaluate(b));
                }
                sc.push_back({-v, risk, move_uci(mv[i]), mv[i]});
            }
            std::sort(sc.begin(), sc.end());
            for (size_t k = 0; k < sc.size() && k < 2; k++) roots.push_back(std::get<3>(sc[k]));
        }
        // Digest of the reconstructed weighted belief, so probe variants can show they start from the same one.
        uint64_t dig = 1469598103934665603ULL;
        for (auto &p : particles) {
            dig = (dig ^ p.b.hash) * 1099511628211ULL;
            dig = (dig ^ (uint64_t)std::llround(p.w * 1e12)) * 1099511628211ULL;
        }
        printf("{\"probe\":%d,\"leaf_depth\":%d,\"seed\":%llu,\"belief_seed\":%llu,\"belief_digest\":\"%016llx\",\"auto\":%d,\"particles\":%zu,\"sampled\":%zu", decisions + 1, leaf_depth,
               (unsigned long long)seed, (unsigned long long)cfg.seed, (unsigned long long)dig, (int)auto_roots, particles.size(), W.size());
        if (!g_om || roots.size() != 2) {
            printf(",\"complete\":false,\"reason\":\"%s\"}\n", !g_om ? "no opponent model (--om)" : "need two root moves");
            fflush(stdout);
            return;
        }
        std::vector<obs_search::RootResult> res;
        bool complete = true;
        std::string reason;
        size_t calls = 0, entries = 0;
        for (Move a : roots) {  // one call per root: the opponent model sees our promotion count after a
            int promos[6];
            for (int k = 0; k < 6; k++) promos[k] = own_promos[k];
            if (mpromo(a)) promos[mpromo(a)]++;
            obs_search::ReplyProbs rp = [&](const Board &c, int ply, Move prev, const Move *rv, int rn, double *out) {
                if (rn <= 0) return false;
                g_om->probs(c, ply, promos, rv, rn, out, prev);
                return true;
            };
            // leaf_depth > 0: negamax to that depth after our continuation (its own moves still see the board)
            obs_search::Leaf leaf = [&](const Board &e) {
                if (leaf_depth <= 0) return to_prob(-evaluate(e));
                long nodes = 0;
                return to_prob(-negamax(e, leaf_depth, -INF, INF, 3, nodes));
            };
            obs_search::Limits l2 = lim;
            l2.max_seconds = lim.max_seconds - (now_s() - t0);  // one deadline and one entry cap for the whole comparison
            if (entries >= lim.max_entries) { complete = false, reason = "entry cap"; break; }
            l2.max_entries = lim.max_entries - entries;
            auto r = obs_search::probe(bel, {a}, us, root_ply, rp, leaf, l2);
            calls += r.model_calls, entries += r.entries;
            if (!r.complete) { complete = false, reason = r.reason; break; }
            res.push_back(r.roots[0]);
        }
        double el = now_s() - t0;
        printf(",\"complete\":%s,\"reason\":\"%s\",\"elapsed\":%.4f,\"model_calls\":%zu,\"entries\":%zu",
               complete ? "true" : "false", reason.c_str(), el, calls, entries);
        if (complete) {
            printf(",\"roots\":[");
            for (size_t k = 0; k < res.size(); k++) {
                auto &r = res[k];
                printf("%s{\"move\":\"%s\",\"grouped\":%.6f,\"oracle\":%.6f,\"gap\":%.6f,\"groups\":%zu,\"branches\":%zu,"
                       "\"singletons\":%zu,\"terminal_mass\":%.6f,\"illegal_mass\":%.6f,\"entries\":%zu,\"fixed\":%.6f}",
                       k ? "," : "", move_uci(r.root).c_str(), r.values.grouped, r.values.oracle, r.values.oracle - r.values.grouped,
                       r.values.groups, r.values.branches, r.singleton_groups, r.terminal_mass, r.illegal_mass, r.entries, r.values.fixed);
            }
            bool sep_first = res[0].values.oracle >= res[1].values.oracle, grp_first = res[0].values.grouped >= res[1].values.grouped;
            printf("],\"rank_change\":%s", sep_first != grp_first ? "true" : "false");
        }
        printf("}\n");
        fflush(stdout);
    }
    // World-list statistics (coverage diagnosis, Oct 21; offline, --probe 1 only): for orders 0 (shuffle), 1 (coverage)
    // and 2 (heaviest first), one sample_worlds(max_worlds) each: distinct worlds, strata (enemy king sq + queen
    // bitboard), singleton strata, and per prefix length the number of strata touched, the belief mass of the touched
    // strata and the L1 distance between the prefix's stratum weight shares and the full list's. One JSON line.
    void probe_worlds() {
        sfp_deadline = now_s() + cfg.sf_prior_ms / 1000.0;
        for (auto &v : pending) process(v);
        pending.clear();
        int saved = cfg.world_order;
        printf("{\"worlds_probe\":%d,\"particles\":%zu,\"orders\":[", decisions + 1, particles.size());
        for (int o = 0; o <= 2; o++) {
            cfg.world_order = o;
            auto W = sample_worlds(cfg.max_worlds);
            std::map<std::pair<int, U64>, double> M;
            std::vector<std::pair<int, U64>> key;
            double tot = 0;
            for (auto &x : W) {
                const Board &b = particles[x.first].b;
                key.push_back({b.king_sq(them), b.pcs[them][QUEEN]});
                M[key.back()] += x.second, tot += x.second;
            }
            int single = 0;
            std::map<std::pair<int, U64>, int> cnt;
            for (auto &k : key) cnt[k]++;
            for (auto &kv : cnt) single += kv.second == 1;
            printf("%s{\"order\":%d,\"distinct\":%zu,\"strata\":%zu,\"singleton_strata\":%d,\"top_w\":%.6g,\"prefix\":[", o ? "," : "", o, W.size(), M.size(), single,
                   W.empty() ? 0.0 : W[0].second / tot);
            int lens[] = {5, 10, 20, 40};
            for (int li = 0; li < 4; li++) {
                int L = std::min<int>(lens[li], W.size());
                std::map<std::pair<int, U64>, double> P;
                double pw = 0;
                for (int i = 0; i < L; i++) P[key[i]] += W[i].second, pw += W[i].second;
                double cm = 0, l1 = 0;
                for (auto &kv : P) cm += M[kv.first];
                for (auto &kv : M) l1 += std::abs((P.count(kv.first) ? P[kv.first] : 0.0) / std::max(pw, 1e-12) - kv.second / tot);
                printf("%s{\"len\":%d,\"strata\":%zu,\"mass\":%.6g,\"l1\":%.6g,\"weight\":%.6g}", li ? "," : "", L, P.size(), cm / tot, l1, pw / tot);
            }
            printf("]}");
        }
        printf("]}\n");
        fflush(stdout);
        cfg.world_order = saved;
    }
    // Repeat-decision stability (coverage diagnosis): n ordinary decide() calls on the same reconstructed state,
    // each with its own RNG draws, own_history restored between calls; the trace of each is printed.
    void drain_pending() {
        sfp_deadline = now_s() + cfg.sf_prior_ms / 1000.0;
        for (auto &v : pending) process(v);
        pending.clear();
    }
    // Plan A parity: network input and output for the current state, then the corrected king marginal over the
    // reweighted particles (on fog squares it must equal q_net's king column, renormalized).
    void probe_lb() {
        drain_pending();
        std::vector<float> f;
        policy_features(f);
        Obs o(prev_view);
        auto x = exact_enemy_marginals(particles, us, ~o.vis);
        for (int i = 0; i < 384; i++) f[768 + i] = (float)x[i];
        double q[64 * 7];
        g_lb->probs(f, q);
        auto saved = particles;
        lb_apply();
        auto y = exact_enemy_marginals(particles, us, ~o.vis);
        particles = saved;
        printf("{\"lbq\":[");
        for (int i = 0; i < 448; i++) printf("%s%.9g", i ? "," : "", q[i]);
        printf("],\"f\":[");
        bool first = true;
        for (int i = 0; i < 1224; i++)
            if (f[i] != 0.0f) printf("%s[%d,%.9g]", first ? "" : ",", i, f[i]), first = false;
        printf("],\"king_after\":[");
        for (int ms = 0; ms < 64; ms++) printf("%s%.9g", ms ? "," : "", y[5 * 64 + ms]);
        printf("]}\n");
    }
    void probe_oracle(const std::string &board64, int n) {
        drain_pending();
        Board t;
        int castle = particles.empty() ? 0 : particles[0].b.castle;
        if (!t.from_strings(board64, us, castle, -1)) { fprintf(stderr, "probe_oracle: bad board\n"); return; }
        Move last = particles.empty() ? 0 : particles[0].last;
        particles.assign(128, Particle{t, 1.0 / 128, last});
        probe_repeat(std::max(1, n), 1.0);
    }
    void probe_repeat(int n, double budget) {
        drain_pending();
        // As choose(): the decision sees weights w^world_temp, the filter's own weights restored after (Oct 25 review:
        // before agent_v100_qs every probe decided at temperature 1, unlike play).
        std::vector<double> saved_w;
        double wt = world_temp_now();
        if (wt != 1.0) {
            saved_w.reserve(particles.size());
            for (auto &p : particles) saved_w.push_back(p.w), p.w = std::pow(p.w, wt);
            normalize();
        }
        auto hist = own_history;
        trace_f = stdout;
        for (int r = 0; r < n; r++) {
            decide(budget, now_s());
            own_history = hist;
        }
        trace_f = nullptr;
        for (size_t i = 0; i < saved_w.size(); i++) particles[i].w = saved_w[i];
    }
    // Systematic posterior-proportional pool of k draws with a seeded offset, merged with multiplicity weights c/k;
    // the whole belief with its normalized weights when it has <= k particles (handoff 164 table export).
    std::vector<std::pair<size_t, double>> systematic_pool(uint64_t sd, int k) {
        double tot = 0;
        for (auto &p : particles) tot += p.w;
        std::vector<std::pair<size_t, double>> pick;
        if (particles.size() <= (size_t)k) {
            for (size_t i = 0; i < particles.size(); i++) pick.push_back({i, particles[i].w / tot});
            return pick;
        }
        uint64_t z = sd + 0x9E3779B97F4A7C15ULL;
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL, z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL, z ^= z >> 31;
        double u = (z >> 11) * (1.0 / 9007199254740992.0), c = 0;
        size_t i = 0;
        for (int j = 0; j < k; j++) {
            double t = (j + u) / k * tot;
            while (i + 1 < particles.size() && c + particles[i].w < t) c += particles[i].w, i++;
            if (!pick.empty() && pick.back().first == i) pick.back().second += 1.0 / k;
            else pick.push_back({i, 1.0 / k});
        }
        return pick;
    }
    // Candidate-admission probe (handoff 163; offline, --probe 1 only). Prints two frozen belief samples (A: discovery,
    // B: validation; 16 systematic posterior-proportional draws each from independent seeded offsets, merged with
    // multiplicity weights c/16; the full belief with its normalized weights when it has <= 16 particles), then runs
    // one ordinary decide() with the given budget and the trace on. The process ends after this; nothing is played.
    void probe_admission(double budget, uint64_t seed_a, uint64_t seed_b) {
        sfp_deadline = now_s() + cfg.sf_prior_ms / 1000.0;
        for (auto &v : pending) process(v);
        pending.clear();
        double tot = 0;
        for (auto &p : particles) tot += p.w;
        auto dump = [&](const char *name, uint64_t sd) {
            uint64_t z = sd + 0x9E3779B97F4A7C15ULL;  // splitmix64 -> offset in [0, 1)
            z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL, z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL, z ^= z >> 31;
            double u = (z >> 11) * (1.0 / 9007199254740992.0);
            std::vector<std::pair<size_t, double>> pick;
            if (particles.size() <= 16) {
                for (size_t i = 0; i < particles.size(); i++) pick.push_back({i, particles[i].w / tot});
            } else {
                double c = 0;
                size_t i = 0;
                for (int k = 0; k < 16; k++) {
                    double t = (k + u) / 16.0 * tot;
                    while (i + 1 < particles.size() && c + particles[i].w < t) c += particles[i].w, i++;
                    if (!pick.empty() && pick.back().first == i) pick.back().second += 1.0 / 16;
                    else pick.push_back({i, 1.0 / 16});
                }
            }
            printf("{\"sample\":\"%s\",\"seed\":%llu,\"offset\":%.17g,\"exact\":%s,\"particles\":%zu,\"worlds\":[", name,
                   (unsigned long long)sd, u, particles.size() <= 16 ? "true" : "false", particles.size());
            for (size_t k = 0; k < pick.size(); k++) {
                const Board &b = particles[pick[k].first].b;
                printf("%s{\"board\":\"%s\",\"side\":%d,\"castle\":%d,\"ep\":%d,\"hm\":%d,\"w\":%.17g}", k ? "," : "",
                       b.board_string().c_str(), us, b.castle, b.ep, b.halfmove, pick[k].second);
            }
            printf("]}\n");
        };
        dump("A", seed_a);
        dump("B", seed_b);
        fflush(stdout);
        trace_f = stdout;
        double t0 = now_s();
        Move m = decide(budget, t0);
        trace_f = nullptr;
        printf("{\"decided\":\"%s\",\"seconds\":%.4f}\n", move_uci(m).c_str(), now_s() - t0);
        fflush(stdout);
    }
    // Shared-action scouting table (review 161, step 3; offline, --probe 1 only). On the same frozen weighted
    // sample probe_observations draws (same seed and board count), for every root move: terminal-loss mass (our king
    // left capturable), unavailable mass, P(a currently hidden enemy queen becomes visible right after the move),
    // E[newly visible squares of the enemy king zone] and the weighted static value; one JSON line. A terminal branch
    // keeps its mass and earns no observation credit. Roots chosen from these belief aggregates only: static best,
    // and the scouting root = highest P(see queen) among roots whose loss + unavailable mass is no larger than the
    // static best's (ties: static value, then UCI). Then probe_observations on {static best, scout} for B, G, U.
    void probe_scout(uint64_t seed, size_t worlds, int cap_mult = 1) {
        sfp_deadline = now_s() + cfg.sf_prior_ms / 1000.0;
        for (auto &v : pending) process(v);
        pending.clear();
        obs_search::Limits lim;
        lim.seed = seed;
        if (worlds > 0) lim.worlds = worlds;
        std::vector<obs_search::World> bel;
        for (auto &p : particles) bel.push_back({p.b, p.w, p.last});
        auto W = obs_search::sample_worlds(bel, lim);
        double wt = 0;
        for (auto &w : W) wt += w.weight;
        Board ref = particles[0].b;
        ref.side = us;
        Move mv[256];
        int n = ref.gen_moves(mv);
        struct Row { Move m; double loss = 0, unavail = 0, see_q = 0, zone_new = 0, value = 0; };
        std::vector<Row> rows;
        for (int i = 0; i < n; i++) {
            Row r;
            r.m = mv[i];
            for (auto &w : W) {
                double p = w.weight / wt;
                Board b = w.board;
                b.side = us;
                std::string pre = b.observation(us);
                if (!own_move_ok(b, mv[i])) { r.unavail += p; continue; }
                b.make(mv[i]);
                if (b.king_exposed(us)) { r.loss += p; continue; }
                std::string post = b.observation(us);
                U64 q = w.board.pcs[us ^ 1][QUEEN];
                bool see = false;
                while (q) { int sq = lsb(q); q &= q - 1; if (pre[sq] == '?' && post[sq] != '?') see = true; }
                r.see_q += see ? p : 0;
                int k = w.board.king_sq(us ^ 1);
                if (k >= 0)
                    for (int df = -1; df <= 1; df++)
                        for (int dr = -1; dr <= 1; dr++) {
                            int f = k % 8 + df, rk = k / 8 + dr;
                            if (f < 0 || f > 7 || rk < 0 || rk > 7) continue;
                            int sq = rk * 8 + f;
                            r.zone_new += (pre[sq] == '?' && post[sq] != '?') ? p : 0;
                        }
                r.value += p * to_prob(-evaluate(b));
            }
            rows.push_back(r);
        }
        if (rows.empty()) { printf("{\"scout\":%d,\"complete\":false,\"reason\":\"no root move\"}\n", decisions + 1); fflush(stdout); return; }
        auto by_static = [](const Row &a, const Row &b) {
            if (a.value != b.value) return a.value > b.value;
            if (a.loss + a.unavail != b.loss + b.unavail) return a.loss + a.unavail < b.loss + b.unavail;
            return move_uci(a.m) < move_uci(b.m);
        };
        std::vector<Row> st = rows;
        std::sort(st.begin(), st.end(), by_static);
        const Row &best = st[0];
        const Row *scout = &best;
        for (auto &r : st)
            if (r.loss + r.unavail <= best.loss + best.unavail + 1e-12 && r.see_q > scout->see_q + 1e-12) scout = &r;
        printf("{\"scout\":%d,\"seed\":%llu,\"sampled\":%zu,\"particles\":%zu,\"static_best\":\"%s\",\"scout_root\":\"%s\",\"same\":%s,\"roots\":[",
               decisions + 1, (unsigned long long)seed, W.size(), particles.size(), move_uci(best.m).c_str(), move_uci(scout->m).c_str(),
               scout == &best ? "true" : "false");
        for (size_t k = 0; k < st.size(); k++)
            printf("%s{\"move\":\"%s\",\"loss\":%.6f,\"unavailable\":%.6f,\"see_queen\":%.6f,\"zone_new\":%.6f,\"static\":%.6f}", k ? "," : "",
                   move_uci(st[k].m).c_str(), st[k].loss, st[k].unavail, st[k].see_q, st[k].zone_new, st[k].value);
        printf("]}\n");
        fflush(stdout);
        if (scout != &best) probe_observations(seed, {best.m, scout->m}, worlds, 0, cap_mult);
    }
    // Shared-table oracle probe (review 156 DESIGN Stage 1; offline, --probe 1 only). One table Q(state, move) is
    // built once over the union of B (8 canonical systematic draws from the belief), K (8 draws from the belief
    // conditioned on the true enemy king square) and O (the true state); each arm only re-weights it. Roots come from
    // B before the truth is read. Q = f(-negamax(child, 1)) with the built-in evaluator, no Stockfish, no check
    // extension, no learned eval; f(v) = logistic(v / 300), 1 / 0 near +-WIN. Unavailable move or own king left
    // capturable = 0, enemy king captured = 1. The belief, history and the agent's RNG are left unchanged.
    void probe_oracle(uint64_t seed_b, uint64_t seed_k, int order, Board truth) {
        using namespace oracle_probe;
        sfp_deadline = now_s() + cfg.sf_prior_ms / 1000.0;
        for (auto &v : pending) process(v);
        pending.clear();
        auto digest = [&] {
            uint64_t d = 1469598103934665603ULL;
            for (auto &p : particles) d = (d ^ p.b.hash) * 1099511628211ULL, d = (d ^ (uint64_t)std::llround(p.w * 1e12)) * 1099511628211ULL;
            return d;
        };
        uint64_t dig0 = digest();
        double t0 = now_s();
        auto key = [&](const Board &b) {
            StateKey k;
            k.placement = b.board_string(), k.side = us, k.castle = b.castle, k.ep = b.ep, k.halfmove = b.halfmove;
            return k;
        };
        auto offset = [](uint64_t s) {  // splitmix64 -> [0, 1/8): private, never the agent's RNG
            s += 0x9E3779B97F4A7C15ULL;
            s = (s ^ (s >> 30)) * 0xBF58476D1CE4E5B9ULL, s = (s ^ (s >> 27)) * 0x94D049BB133111EBULL, s ^= s >> 31;
            return (double)(s >> 11) / 9007199254740992.0 / 8;
        };
        auto f = [](int v) { return v >= WIN - 1000 ? 1.0 : v <= -WIN + 1000 ? 0.0 : 1.0 / (1.0 + std::exp(-v / 300.0)); };
        std::map<StateKey, Board> rep;
        std::vector<std::pair<StateKey, double>> rows;
        for (auto &p : particles) {
            Board b = p.b;
            b.side = us;
            auto k = key(b);
            rep.emplace(k, b), rows.push_back({k, p.w});
        }
        Dist Bf = normalized(rows), B8 = systematic(Bf, 8, offset(seed_b));
        // Roots from B only (decide()'s rule: the first canonical board's moves plus every en passant capture any board allows).
        Board ref = rep.at(Bf.begin()->first);
        Move mv[256];
        int n = ref.gen_moves(mv);
        {
            U64 eps = 0;
            for (auto &[k, w] : Bf) if (k.ep >= 0) eps |= bit(k.ep);
            while (eps) {
                Board e = ref;
                e.ep = pop_lsb(eps);
                Move em[256];
                int en = e.gen_moves(em);
                for (int j = 0; j < en && n < 256; j++)
                    if (std::find(mv, mv + n, em[j]) == mv + n) mv[n++] = em[j];
            }
        }
        const learned::Weights *saved_learned = g_learned;
        int saved_ext = g_check_ext;
        double saved_deadline = g_deadline;
        bool saved_abort = g_abort;
        g_learned = nullptr, g_check_ext = 0;
        // outcome of our move m on board s: 0 unavailable, 1 enemy king captured, 2 own king capturable, 3 ordinary (child)
        auto outcome = [&](const Board &s, Move m, Board &c) {
            if (!own_move_ok(s, m)) return 0;
            c = s;
            c.make(m);
            if (!c.pcs[them][KING]) return 1;
            return c.king_exposed(us) ? 2 : 3;
        };
        std::vector<std::tuple<double, double, std::string, Move>> sc;
        for (int i = 0; i < n; i++) {
            double v = 0, risk = 0;
            for (auto &[k, w] : B8) {
                Board c;
                int o = outcome(rep.at(k), mv[i], c);
                if (o == 1) v += w;
                else if (o == 0 || o == 2) risk += w;
                else v += w * f(-evaluate(c));
            }
            sc.push_back({-v, risk, move_uci(mv[i]), mv[i]});
        }
        std::sort(sc.begin(), sc.end());
        std::vector<Move> cand;
        std::vector<std::string> names;
        for (size_t i = 0; i < sc.size() && i < 4; i++) cand.push_back(std::get<3>(sc[i])), names.push_back(std::get<2>(sc[i]));
        // Truth enters only here, after the roots are fixed.
        truth.side = us;
        StateKey tk = key(truth);
        rep.emplace(tk, truth);
        char ek = them == WHITE ? 'K' : 'k';
        auto Kc = condition_king(Bf, ek, truth.king_sq(them));
        Dist K8 = Kc.supported ? systematic(Kc.weights, 8, offset(seed_k)) : Dist{};
        Dist O = {{tk, 1.0}};
        long calls = 0, nodes = 0;
        bool complete = !cand.empty();
        Table q;
        g_deadline = now_s() + 60.0, g_abort = false;
        if (complete) {
            std::vector<Dist> arms = order ? std::vector<Dist>{O, K8, B8} : std::vector<Dist>{B8, K8, O};
            q = build_table(arms, (int)cand.size(), [&](const StateKey &k, int a, double &v) {
                Board c;
                int o = outcome(rep.at(k), cand[a], c);
                if (o != 3) return v = o == 1 ? 1.0 : 0.0, true;
                long nd = 0;
                int r = negamax(c, 1, -INF, INF, 1, nd);
                nodes += nd;
                if (g_abort) return false;
                return v = f(-r), true;
            }, &complete, &calls);
        }
        double el = now_s() - t0;
        g_learned = saved_learned, g_check_ext = saved_ext, g_deadline = saved_deadline, g_abort = saved_abort;
        uint64_t dig1 = digest();
        double ess = 0, mass_true = Bf.count(tk) ? Bf.at(tk) : 0.0, place_mass = 0;
        for (auto &[k, w] : Bf) ess += w * w, place_mass += k.placement == tk.placement ? w : 0.0;
        uint64_t th = 1469598103934665603ULL;
        for (auto &[kv, v] : q) {
            for (char ch : kv.first.placement) th = (th ^ (uint8_t)ch) * 1099511628211ULL;
            th = (th ^ (uint64_t)(kv.first.castle * 131 + kv.first.ep * 7 + kv.first.halfmove * 65537 + kv.second)) * 1099511628211ULL;
            th = (th ^ (uint64_t)std::llround(v * 1e12)) * 1099511628211ULL;
        }
        printf("{\"oracle_probe\":1,\"d\":%d,\"order\":%d,\"seed_b\":%llu,\"seed_k\":%llu,\"belief_seed\":%llu,\"digest_before\":\"%016llx\","
               "\"digest_after\":\"%016llx\",\"particles\":%zu,\"distinct_states\":%zu,\"ess\":%.3f,\"b8_states\":%zu,\"true_in_b\":%s,"
               "\"true_mass\":%.6g,\"placement_mass\":%.6g,\"king_z\":%.6g,\"king_supported\":%s,\"k8_states\":%zu,\"n_roots\":%d,"
               "\"candidates\":[",
               decisions + 1, order, (unsigned long long)seed_b, (unsigned long long)seed_k, (unsigned long long)cfg.seed,
               (unsigned long long)dig0, (unsigned long long)dig1, particles.size(), Bf.size(), 1.0 / ess, B8.size(),
               Bf.count(tk) ? "true" : "false", mass_true, place_mass, Kc.z, Kc.supported ? "true" : "false", K8.size(), n);
        for (size_t i = 0; i < names.size(); i++) printf("%s\"%s\"", i ? "," : "", names[i].c_str());
        printf("],\"complete\":%s,\"table_entries\":%zu,\"evaluator_calls\":%ld,\"nodes\":%ld,\"table_hash\":\"%016llx\",\"elapsed\":%.3f",
               complete ? "true" : "false", q.size(), calls, nodes, (unsigned long long)th, el);
        if (complete) {
            long before = calls;
            std::vector<std::pair<const char *, const Dist *>> arms = {{"B", &B8}, {"O", &O}};
            if (Kc.supported) arms.insert(arms.begin() + 1, {"K", &K8});
            printf(",\"arms\":{");
            int aB = -1;
            for (size_t j = 0; j < arms.size(); j++) {
                std::vector<double> s;
                int a = oracle_probe::choose(*arms[j].second, names, q, &s);
                if (j == 0) aB = a;
                Board c;
                int o = outcome(truth, cand[a], c);
                printf("%s\"%s\":{\"move\":\"%s\",\"scores\":[", j ? "," : "", arms[j].first, names[a].c_str());
                for (size_t i = 0; i < s.size(); i++) printf("%s%.6f", i ? "," : "", s[i]);
                printf("],\"true_available\":%s,\"true_captures_king\":%s,\"true_exposes_king\":%s,\"model_regret_vs_b\":%.6f}",
                       o ? "true" : "false", o == 1 ? "true" : "false", o == 2 ? "true" : "false", q.at({tk, a}) - q.at({tk, aB}));
            }
            printf("},\"reducer_calls\":%ld", calls - before);
        }
        printf("}\n");
        fflush(stdout);
    }
    // Live telemetry row for the move actually sent (after exploration/sampling chose it).
    void log_risk(Move m) {
        int ply = 2 * decisions + (us == WHITE ? 0 : 1);  // zero-based pre-move ply
        int idx = -1;
        for (size_t i = 0; i < dec_moves.size(); i++)
            if (dec_moves[i] == m) idx = (int)i;
        fprintf(risk_log, "{\"ply\":%d,\"side\":\"%s\",\"move\":\"%s\",\"particles\":%zu,\"examined\":%zu,", ply,
                us == WHITE ? "white" : "black", move_uci(m).c_str(), particles.size(), dec_examined);
        if (dec_risk && idx >= 0)
            fprintf(risk_log, "\"risk_status\":\"computed\",\"raw_risk\":%.17g,\"mapped_risk\":%.17g,\"risk_a\":%.17g,\"risk_b\":%.17g,",
                    dec_raw[idx], dec_mapped[idx], cfg.risk_a, cfg.risk_b);
        if (dec_risk && idx >= 0) {
            if (dec_threat[idx] >= 0) fprintf(risk_log, "\"threat\":%.17g,\"threat_k\":%.17g}\n", dec_threat[idx], cfg.threat_k);
            else fprintf(risk_log, "\"threat\":null,\"threat_k\":%.17g}\n", cfg.threat_k);
        }
        else
            fprintf(risk_log, "\"risk_status\":\"unavailable\",\"raw_risk\":null,\"mapped_risk\":null,\"reason\":\"%s\"}\n",
                    !cfg.exact_risk ? "risk disabled" : idx < 0 ? "move not in risk list" : "no particle weight");
        fflush(risk_log);
    }
    bool explain = false;
    FILE *dump = nullptr;  // --dump: one JSON line per decision (policy-net training data)
    FILE *risk_log = nullptr;  // --risk-log: one JSON line per move sent (live king-risk telemetry)
    // King risk of the last decision, kept for the telemetry (not used for play).
    std::vector<Move> dec_moves;
    std::vector<double> dec_raw, dec_mapped, dec_threat;  // dec_threat: -1 = not computed
    bool dec_risk = false;
    size_t dec_examined = 0;

    // Policy-net input from information we legitimately hold: our pieces, visible enemy
    // pieces, the belief's enemy marginals on unseen squares, fog, castling rights, enemy
    // inventory and game progress. Squares are mirrored for Black, so we are always "White".
    // Layout must match tools/policy_train.py and policy_net.hpp (N_POLICY_FEATURES).
    void policy_features(std::vector<float> &f) {
        f.assign(N_POLICY_FEATURES, 0.0f);
        Obs o(prev_view);
        auto m = [&](int s) { return us == WHITE ? s : s ^ 56; };
        for (int t = 0; t < 6; t++) {
            U64 x = o.pc[us][t];
            while (x) f[t * 64 + m(pop_lsb(x))] = 1.0f;
            x = o.pc[them][t];
            while (x) f[384 + t * 64 + m(pop_lsb(x))] = 1.0f;
        }
        U64 fog = ~o.vis;
        double tot = 0;
        size_t step = std::max<size_t>(1, particles.size() / 20000);
        for (size_t k = 0; k < particles.size(); k += step) {
            const Board &b = particles[k].b;
            double w = particles[k].w;
            tot += w;
            for (int t = 0; t < 6; t++) {
                U64 x = b.pcs[them][t] & fog;
                while (x) f[768 + t * 64 + m(pop_lsb(x))] += (float)w;
            }
        }
        if (tot > 0)
            for (int i = 768; i < 1152; i++) f[i] /= (float)tot;
        U64 x = fog;
        while (x) f[1152 + m(pop_lsb(x))] = 1.0f;
        int r = particles.empty() ? 0 : particles[0].b.castle;
        f[1216] = (r & (us == WHITE ? 1 : 4)) ? 1.0f : 0.0f;
        f[1217] = (r & (us == WHITE ? 2 : 8)) ? 1.0f : 0.0f;
        f[1218] = std::min(decisions, 150) / 150.0f;
        static const float init_count[6] = {8, 2, 2, 2, 1, 1};
        for (int t = 0; t < 5; t++) f[1219 + t] = opp_total[t] / init_count[t];
    }

   private:
    int search_depth = 4;
    double clock_left = 180.0;  // our clock at the current decision (for --time-ext's floor)
    long time_exts = 0;         // --time-ext extensions taken (diagnostic)
    std::unordered_map<U64, int> own_history;
    U64 own_key(const Board &b) const {
        U64 h = 0;
        for (int t = 0; t < 6; t++) {
            U64 x = b.pcs[us][t];
            while (x) h ^= tables::zobrist[us][t][pop_lsb(x)];
        }
        return h;
    }
    std::vector<Move> ex_moves;
    std::vector<double> ex_mean, ex_imm, ex_sel, ex_risk;  // ex_sel: final score (-1e9 = not eligible)
    std::vector<char> ex_eval;  // 0 never evaluated, 1 evaluated in phase 1 then pruned, 2 kept for the final choice
    std::vector<double> ex_mean1;  // phase-1 mean (searched value before pruning), -1 if never evaluated
    int us, them;
    Config cfg;
    std::mt19937_64 rng;
    std::vector<Particle> particles;
    std::vector<std::string> pending;
    std::vector<Move> our_moves;
    Move last_move = 0;
    int own_promos[6] = {0};  // our promotions by type (the opponent model assumes it has not seen them)
    bool moved = false;   // our move not yet followed by its observation
    int nobs = 0;         // observations processed
    int last_sfx = 0;  // boards skipped: no candidate legal in orthodox chess
    long sfp_scored = 0;  // parents that got the Stockfish prior component (diagnostics)
    double sfp_mass_sum = 0;  // sum over belief updates of the parent mass that got it (diagnostics)
    int sfp_updates = 0;
    double oms_mass_sum = 0;  // sum over belief updates of the mass share of model-scored parents (diagnostics)
    int oms_updates = 0, om_bin = 0;  // om_bin: --om-class-phase bin of the last update
    double sfp_deadline = 0;  // absolute end of this belief update's Stockfish allowance (now_s clock)
    int regen_fallback = 0, opp_lost_rights = 0, cap_events = 0;  // cap_events: expansions over the particle cap (diagnose)
    bool belief_lost = false;  // the particles hold an emergency board that does not match the view
    long rej_illegal = 0, rej_king = 0, rej_obs = 0;  // own-move filter rejections by reason (diagnostics)
    int decisions = 0, regen_count = 0, last_worlds = 0, last_deep = 0, last_sf = 0, last_rm = 0, last_maia = 0, last_lc0 = 0, last_cand = 0, last_sf_nodes = 0, last_fg = 0;  // last_fg: fusion gap applied (1), deadline (-1), off (0)
    std::string last_p1, last_dp, last_bl, last_ro;
    double last_over = 0;  // diagnostics: phase-1 and post-deepening best moves
    std::vector<double> om_post;  // online adaptation: posterior over the expert temperatures in expand()
    std::vector<char> sf_cand;  // moves sent to Stockfish this decision
    int opp_total[6];
    int last_seen[64];
    int seen_at[64];
    int mem_t[64], mem_ply[64];  // proposer memory, om_dump --mem semantics (starts unknown, unlike last_seen)
    int captured[6] = {0, 0, 0, 0, 0, 0};  // enemy pieces we captured, by type (the proposer's count schema)
    int prop_injected = 0;
    std::string prev_view;

    double uniform() { return std::uniform_real_distribution<double>(0.0, 1.0)(rng); }

    double time_budget(double remaining) {
        // Spend a share of the bank plus most of the increment, never risking the clock.
        double b = remaining / cfg.time_div + cfg.time_add;
        b = std::min(b, remaining * 0.25);
        b = std::min(b, cfg.time_cap);
        return std::max(0.05, b * cfg.time_frac * (decisions < cfg.time_open ? cfg.time_open_frac : 1.0));
    }

    // ---- belief update -------------------------------------------------
    void process(const std::string &view) {
        Obs o(view);
        int ply = nobs;  // position index of this observation
        nobs++;
        bool first = ply == 0;
        // Track captures we made and opponent promotions for regeneration.
        if (!first && moved) {
            int to = mto(last_move);
            if (!prev_view.empty()) {
                int code = piece_code(prev_view[to]);
                if (code >= 0 && code / 6 == them) opp_total[code % 6]--, captured[code % 6]++;
                else if (code < 0 && prev_view[mfrom(last_move)] == (us == WHITE ? 'P' : 'p') &&
                         file_of(to) != file_of(mfrom(last_move)))
                    opp_total[PAWN]--, captured[PAWN]++;  // en passant
            }
        }
        for (int t = 0; t < 6; t++) {
            int vis = popcount(o.pc[them][t]);
            if (vis > opp_total[t]) {
                if (t != PAWN) opp_total[PAWN] -= vis - opp_total[t];
                opp_total[t] = vis;
            }
        }
        opp_lost_rights |= lost_rights_seen(o, them);
        for (int s = 0; s < 64; s++)
            if (o.vis & bit(s)) {
                int code = piece_code(view[s]);
                last_seen[s] = code >= 0 && code / 6 == them ? code % 6 : -1;
                seen_at[s] = ply;
                mem_t[s] = last_seen[s], mem_ply[s] = ply;
            }

        if (belief_lost) {  // the last recovery could not match the view: rebuild, never filter from it
            particles.clear();
            belief_lost = false;
        }
        if (first) {
            filter(o);
        } else if (moved) {
            std::vector<Particle> kept;
            for (auto &p : particles) {
                if (!own_move_ok(p.b, last_move)) { rej_illegal++; continue; }  // review 141
                p.b.make(last_move);
                if (p.b.king_exposed(us)) rej_king++;
                else if (!compatible(p.b, o, us)) rej_obs++;
                else kept.push_back(p);
            }
            particles.swap(kept);
            moved = false;
        } else {
            expand(o, ply);
            if (!particles.empty() && g_prop && cfg.prop_mix > 0) {  // rejuvenation with proposed boards
                double W = 0;
                for (auto &p : particles) W += p.w;
                auto add = regenerate(o, ply % 2 == 0 ? WHITE : BLACK, ply, true);
                double A = 0;
                for (auto &p : add) A += p.w;
                if (A > 0 && W > 0)
                    for (auto &p : add) p.w *= cfg.prop_mix / (1 - cfg.prop_mix) * W / A, particles.push_back(p), prop_injected++;
            }
        }
        if (particles.empty()) regenerate(o, ply % 2 == 0 ? WHITE : BLACK, ply);
        normalize();
        prev_view = view;
    }

    void filter(const Obs &o) {
        std::vector<Particle> kept;
        for (auto &p : particles)
            if (compatible(p.b, o, us)) kept.push_back(p);
        particles.swap(kept);
    }

    double move_prior(const Board &b, Move m, signed char *att = nullptr) const {
        if (cfg.prior == 1) return heuristic_move_prior(b, m, cfg.prior_temp, cfg.prior_eps, att);
        double w = 1.0;
        int victim = b.sq[mto(m)];
        if (victim >= 0) w += 2.0 + PIECE_VALUE[victim % 6] / 150.0;
        if (mpromo(m)) w += mpromo(m) == QUEEN ? 3.0 : -0.8;
        return w;
    }

    double heuristic_prior(const Board &b, Move m) const { return heuristic_move_prior(b, m, cfg.prior_temp, cfg.prior_eps); }

    void expand(const Obs &o, int ply) {
        std::unordered_map<U64, size_t> index;
        std::vector<Particle> children;
        std::vector<double> top_w;  // --hist-merge 2: weight of the heaviest path into each child
        Move mv[256];
        // The opponent's move was at game ply 2d-1 (we are White) or 2d (Black), d = our moves so far.
        int oply = us == WHITE ? 2 * decisions - 1 : 2 * decisions;
        bool om_hist = g_om && g_om->net.nf == N_OM_HIST_FEATURES && cfg.hist_merge == 1;
        size_t om_cap = std::max(cfg.om_max, 1), om_step = (particles.size() + om_cap - 1) / om_cap;  // at most om_max parents
        // Online adaptation: K opponent-model temperatures as experts. The prior is their
        // posterior-weighted mixture (Bayesian model averaging); each expert's evidence is the
        // probability it gave to the moves consistent with what we then observed.
        static const double OM_TEMPS[] = {0.7, 1.0, 1.5, 2.5};
        const int K = 4;
        bool adapt = g_om && cfg.om_adapt;
        if (adapt && om_post.empty()) om_post.assign(K, 1.0 / K);
        double ev[K] = {0, 0, 0, 0};
        std::vector<Board> kids(256);
        bool use_cm = !cfg.om_cm.empty() || !cfg.om_cmh.empty();
        om_bin = std::max(oply, 0) / 2;  // the opponent's move number (0-based), as in the fit (ply // 2)
        om_bin = om_bin < 10 ? 0 : om_bin < 20 ? 1 : om_bin < 30 ? 2 : om_bin < 45 ? 3 : 4;
        const double *cm_m = !cfg.om_cphase.empty() ? cfg.om_cphase.data() + 4 * om_bin : cfg.om_cm.empty() ? nullptr : cfg.om_cm.data();
        const double *cm_h = cfg.om_cmh.empty() ? nullptr : cfg.om_cmh.data();
        double cm_curve[4];
        if (!cfg.om_hcurve.empty()) {
            const std::vector<double> &hc = cfg.om_hcurve;
            double u = std::min(std::max(oply, 0) / 2, 80) / hc[2];
            cm_curve[0] = cfg.om_cm[0], cm_curve[2] = cfg.om_cm[2], cm_curve[3] = cfg.om_cm[3];
            cm_curve[1] = std::exp(hc[0] + hc[1] * std::pow(u * std::exp(1 - u), hc[3]));
            cm_m = cm_curve;
        }
        bool use_thr = !cfg.om_thr.empty();
        bool use_grd = !cfg.om_grd.empty();
        bool use_kz = !cfg.om_kz.empty();
        bool use_tt = g_om && (!cfg.om_terms_sf.empty() || !cfg.om_terms_nosf.empty());
        double hview = 1.0;  // --om-hchk-view: this update's factor on hidden checks
        if (!cfg.om_hview.empty() && !particles.empty()) {
            const Board &b0 = particles[0].b;  // every parent shows the old observation
            bool same = b0.visible_mask(us) == o.vis;
            for (int t = 0; t < 6 && same; t++)
                same = b0.pcs[us][t] == o.pc[us][t] && (b0.pcs[them][t] & o.vis) == o.pc[them][t];
            hview = same ? cfg.om_hview[0] : cfg.om_hview[1];
        }
        std::vector<char> om_sel;  // --om-heavy: the parents the model scores
        if (cfg.om_heavy && g_om && particles.size() > om_cap) {
            std::vector<double> wsh;
            wsh.reserve(particles.size());
            for (auto &p : particles) wsh.push_back(p.w);
            om_sel.assign(particles.size(), 0);
            for (size_t i : top_k_indices(wsh, (int)om_cap)) om_sel[i] = 1;
        }
        double oms_mass = 0, live_mass = 0;  // diagnostics: mass of model-scored parents / of parents with a consistent child
        // Stockfish component: the sf_prior_parents heaviest parents (exact top-K, review 137), scored
        // heaviest first within the update's shared allowance (review 138: in board order, a lighter
        // parent could use up the allowance before a heavier one). Parents with no observation-consistent
        // child are skipped (they are dropped anyway); so are boards where our king is capturable (them to
        // move: not a valid chess position). Scores are cached for the expansion loop below.
        bool use_sfp = cfg.sf_prior_weight > 0 && g_sf && g_sf->ok && cfg.sf_prior_parents > 0 && !particles.empty();
        const long sfp_at_start = sfp_scored;  // --sf-prior-quad debug: the first scored parent of this update
        std::vector<char> sf_sel(particles.size(), 0), sf_have(particles.size(), 0);
        std::vector<std::vector<std::pair<std::string, int>>> sf_cache(use_sfp ? particles.size() : 0);
        double sfp_mass = 0, all_mass = 0, t_sfp = now_s();
        int sfp_tried = 0, sfp_fail = 0;
        if (use_sfp) {
            std::vector<double> ws;
            ws.reserve(particles.size());
            for (auto &p : particles) ws.push_back(p.w), all_mass += p.w;
            for (size_t i : top_k_indices(ws, cfg.sf_prior_parents)) {
                int left_ms = (int)((sfp_deadline - now_s()) * 1000);
                if (left_ms < 20 || !g_sf->ok) break;
                const Board &pb = particles[i].b;
                if (pb.king_exposed(us)) continue;
                int n = pb.gen_moves(mv);
                bool any = false;
                for (int j = 0; j < n && !any; j++) {
                    Board c = pb;
                    c.make(mv[j]);
                    any = !c.king_exposed(them) && compatible(c, o, us);
                }
                if (!any) continue;
                sf_sel[i] = 1, sfp_tried++;
                if (g_sf->score_all_cp(pb, cfg.sf_prior_depth, left_ms, sf_cache[i]) && !sf_cache[i].empty())
                    sf_have[i] = 1, sfp_mass += particles[i].w;
                else
                    sfp_fail++;
            }
        }
        for (size_t pk = 0; pk < particles.size(); pk++) {
            Particle &p = particles[pk];
            int n = p.b.gen_moves(mv);
            // Children consistent with the observation first: a parent with none needs no priors
            // (its model and heuristic evaluations were wasted). Priors still normalize over all n moves.
            int kidx[256], nk = 0;
            char chk[256], cls[256], hpt[256];
            U64 hang = 0;  // --om-class-grd: the mover's pieces we attack that it does not defend, on the parent board
            if (use_cm && use_grd)
                for (U64 x = p.b.occ[them]; x;) {
                    int s = pop_lsb(x);
                    if (p.b.attackers(s, us) != 0 && p.b.attackers(s, them) == 0) hang |= bit(s);
                }
            U64 kzone = 0;  // --om-class-kz: squares next to our king the mover does not attack yet, on the parent board
            if (use_cm && use_kz) {
                int ks0 = p.b.king_sq(us);
                if (ks0 >= 0)
                    for (U64 x = tables::king[ks0]; x;) {
                        int s = pop_lsb(x);
                        if (p.b.attackers(s, them) == 0) kzone |= bit(s);
                    }
            }
            // --om-terms: the parent's term context (tools/rx_nov19_feat.py: hang, Z) and whether it will be model-scored
            bool tt_par = use_tt && ((om_sel.empty() ? pk % om_step == 0 : om_sel[pk]) || sf_sel[pk]);
            unsigned char tb[256];
            U64 hangT = 0, zoneT = 0;
            if (tt_par) {
                for (U64 x = p.b.occ[them]; x;) {
                    int s = pop_lsb(x);
                    if (p.b.attackers(s, us) != 0 && p.b.attackers(s, them) == 0) hangT |= bit(s);
                }
                int ks0 = p.b.king_sq(us);
                if (ks0 >= 0)
                    for (U64 x = tables::king[ks0]; x;) {
                        int s = pop_lsb(x);
                        if (p.b.attackers(s, them) == 0) zoneT |= bit(s);
                    }
            }
            for (int i = 0; i < n; i++) {
                Board &c = kids[nk];
                c = p.b;
                c.make(mv[i]);
                if (tt_par) {  // --om-terms bits: 1 thr_m_u, 2 grd_e_u, 4 dpush_u, 8 castle_u, 16 pN_u, 32 kzone_u, 64 thr_r_u, 128 chk_hid_u
                    int to = mto(mv[i]), fr = mfrom(mv[i]), pt = p.b.sq[fr] % 6;
                    unsigned char t = 0;
                    if (!(c.visible_mask(us) & bit(to))) {
                        int ks = c.king_sq(us);
                        U64 chks = ks >= 0 ? c.attackers(ks, them) : 0;
                        bool capt = p.b.sq[to] >= 0 || (pt == PAWN && file_of(fr) != file_of(to));
                        if (!capt && !chks) {
                            U64 attC = piece_attacks(c.sq[to], to, c.all());
                            U64 newa = attC & ~piece_attacks(p.b.sq[fr], fr, p.b.all());
                            if (newa & (p.b.pcs[us][KNIGHT] | p.b.pcs[us][BISHOP])) t |= 1;
                            if (attC & hangT & ~bit(fr) & ~bit(to)) t |= 2;
                            if (c.sq[to] % 6 != KING && (attC & zoneT)) t |= 32;
                            if (newa & p.b.pcs[us][ROOK]) t |= 64;
                        }
                        if (pt == PAWN && std::abs(to - fr) == 16) t |= 4;
                        if (pt == KING && std::abs(to - fr) == 2) t |= 8;
                        if (pt == KNIGHT) t |= 16;
                        for (U64 x = chks; x;)
                            if (c.attackers(pop_lsb(x), us) == 0) { t |= 128; break; }
                    }
                    tb[i] = t;
                    static const bool tt_dbg = getenv("FOW_TT_DEBUG") != nullptr;  // parity check vs tools/rx_nov19_feat.py
                    if (tt_dbg && pk == 0) fprintf(stderr, "TT %s %s %d\n", board_fen(p.b).c_str(), move_uci(mv[i]).c_str(), (int)t);
                }
                if (cfg.om_check_boost != 1.0) {
                    int ks = c.king_sq(us);
                    chk[i] = ks >= 0 && c.attackers(ks, them) != 0;
                }
                if (use_cm) {  // move class for --om-class-mult: 1 visible check, 2 hidden check, 3 onto an attacked square, 4 capture
                    int ks = c.king_sq(us), to = mto(mv[i]), fr = mfrom(mv[i]);
                    U64 chks = ks >= 0 ? c.attackers(ks, them) : 0;
                    if (chks) {
                        int first = -1;  // the first hidden checker in square order
                        bool to_hid = false;
                        for (U64 x = chks; x;) {
                            int s = pop_lsb(x);
                            if (c.attackers(s, us) == 0) {
                                if (first < 0) first = s;
                                to_hid |= s == to;
                            }
                        }
                        cls[i] = first >= 0 ? 2 : 1;
                        // --om-hchk-piece: the checking piece is the moved one if it is a hidden checker, else the first
                        if (first >= 0) hpt[i] = c.sq[to_hid ? to : first] % 6;
                    } else if (p.b.sq[to] >= 0 || (p.b.sq[fr] >= 0 && p.b.sq[fr] % 6 == PAWN && file_of(fr) != file_of(to)))
                        cls[i] = 4;
                    else
                        cls[i] = c.attackers(to, us) != 0 ? 3 : 0;
                    if (cls[i] == 0 && hang && (piece_attacks(c.sq[to], to, c.all()) & hang & ~bit(fr) & ~bit(to)))
                        cls[i] = 6;  // class 6: the moved piece now defends a hanging piece of the mover
                    if (cls[i] == 0 && kzone && c.sq[to] % 6 != KING && (piece_attacks(c.sq[to], to, c.all()) & kzone))
                        cls[i] = 7;  // class 7: the moved piece now attacks a square next to our king
                    if (cls[i] == 0 && use_thr) {  // class 5: the moved piece newly attacks one of our N/B/R/Q
                        const Board &pb = p.b;
                        U64 vic = pb.pcs[us][KNIGHT] | pb.pcs[us][BISHOP] | pb.pcs[us][ROOK] | pb.pcs[us][QUEEN];
                        U64 before = piece_attacks(pb.sq[fr], fr, pb.all()) & vic;
                        if (piece_attacks(c.sq[to], to, c.all()) & vic & ~before) cls[i] = 5;
                    }
                    static const bool cls_dbg = getenv("FOW_CLS_DEBUG") != nullptr;  // unit check vs tools/rx_v3_spot.py
                    if (cls_dbg && pk == 0) fprintf(stderr, "CLS %s %s %d\n", board_fen(p.b).c_str(), move_uci(mv[i]).c_str(), cls[i]);
                }
                if (c.king_exposed(them)) continue;  // they would have lost already
                if (!compatible(c, o, us)) continue;
                kidx[nk++] = i;
            }
            if (nk == 0) continue;
            double total = 0;
            double pri[256], prik[4][256];
            bool scored = false;
            signed char att[64];
            std::fill(att, att + 64, (signed char)-1);
            for (int i = 0; i < n; i++) total += (pri[i] = move_prior(p.b, mv[i], att));
            // Each parent's prior is normalized on its own, so scoring only some parents with
            // the model does not bias the weights between parents.
            bool om_scored = g_om && ((om_sel.empty() ? pk % om_step == 0 : om_sel[pk]) || sf_sel[pk]) && total > 0;
            live_mass += p.w, oms_mass += om_scored ? p.w : 0;
            if (om_scored) {  // SF-selected parents get the model too
                double np[256];
                if (adapt) {
                    double raw[256];
                    int share[256];
                    g_om->scores(p.b, std::max(oply, 0), own_promos, mv, n, raw, share, p.last);
                    for (int i = 0; i < n; i++) pri[i] /= total;
                    for (int k = 0; k < K; k++) {
                        OppModel::softmax(raw, share, n, OM_TEMPS[k], np);
                        for (int i = 0; i < n; i++) prik[k][i] = (1 - cfg.om_weight) * pri[i] + cfg.om_weight * np[i];
                    }
                    for (int i = 0; i < n; i++) {
                        pri[i] = 0;
                        for (int k = 0; k < K; k++) pri[i] += om_post[k] * prik[k][i];
                    }
                    scored = true;
                } else {
                    g_om->probs(p.b, std::max(oply, 0), own_promos, mv, n, np, p.last);
                    for (int i = 0; i < n; i++) pri[i] = (1 - cfg.om_weight) * pri[i] / total + cfg.om_weight * np[i];
                }
                total = 1.0;
            }
            // Stockfish component on the heaviest parents; skipped where our king is capturable (them to
            // move): not a valid chess position for Stockfish.
            // Parents not scored in time keep the existing prior.
            if (sf_have[pk] && total > 0) {
                const auto &sfcp = sf_cache[pk];
                {
                    int lo = sfcp[0].second;
                    for (auto &e : sfcp) lo = std::min(lo, e.second);
                    double v[256], mx = -1e300, z = 0;
                    for (int i = 0; i < n; i++) {
                        std::string u = move_uci(mv[i]);
                        double c = lo - cfg.sf_prior_pen;
                        for (auto &e : sfcp)
                            if (e.first == u) { c = e.second; break; }
                        v[i] = c / cfg.sf_prior_temp, mx = std::max(mx, v[i]);
                    }
                    for (int i = 0; i < n; i++) z += (v[i] = std::exp(v[i] - mx));
                    double t2 = 0, mlp = -1e300, mls = -1e300;
                    if (!cfg.sf_q2.empty())
                        for (int i = 0; i < n; i++)
                            mlp = std::max(mlp, std::log(std::max(pri[i] / total, 1e-300))), mls = std::max(mls, std::log(std::max(v[i] / z, 1e-300)));
                    for (int i = 0; i < n; i++) {
                        double p0 = pri[i] / total, s = v[i] / z;
                        pri[i] = (1 - cfg.sf_prior_weight) * pri[i] / total + cfg.sf_prior_weight * v[i] / z;  // live's exact expression
                        if (!cfg.sf_quad.empty()) {
                            double r = std::clamp(std::log(std::max(s, 1e-300) / std::max(p0, 1e-300)), -8.0, 4.0);
                            pri[i] *= std::exp(cfg.sf_quad[2 * om_bin] * r + cfg.sf_quad[2 * om_bin + 1] * r * r);
                            static const bool sfq_dbg = getenv("FOW_SFQ_DEBUG") != nullptr;  // parity check vs tools/rx_sfmix_fit.py
                            if (sfq_dbg && sfp_scored == sfp_at_start)
                                fprintf(stderr, "SFQ %d %d %s %.9g %.9g %.9g\n", oply, om_bin, move_uci(mv[i]).c_str(), p0, s, pri[i]);
                        }
                        if (!cfg.sf_q2.empty()) {
                            const double *c = cfg.sf_q2.data() + 7 * om_bin;
                            double r = std::clamp(std::log(std::max(s, 1e-300) / std::max(p0, 1e-300)), -8.0, 4.0);
                            double ls = std::clamp(std::log(std::max(s, 1e-300)) - mls, -12.0, 0.0);
                            double lm = std::clamp(std::log(std::max(p0, 1e-300)) - mlp, -12.0, 0.0);
                            double eta = c[0] * ls + c[1] * lm + c[2] * ls * ls + c[3] * lm * lm + c[4] * ls * lm + c[5] * r + c[6] * r * r;
                            pri[i] *= std::exp(eta);
                            static const bool q2_dbg = getenv("FOW_SFQ_DEBUG") != nullptr;
                            if (q2_dbg && sfp_scored == sfp_at_start)
                                fprintf(stderr, "SQ2 %d %d %s %.12g %.12g %.12g %.12g %.12g\n", oply, om_bin, move_uci(mv[i]).c_str(), p0, s, mlp, mls, pri[i]);
                        }
                        t2 += pri[i];
                    }
                    total = cfg.sf_quad.empty() && cfg.sf_q2.empty() ? 1.0 : t2;
                    sfp_scored++;
                }
            }
            // --om-check-boost k (king-risk gate, Oct 23: the belief under-states small king risks): the prior of each
            // opponent move that leaves our king attacked is multiplied by k, renormalized over all of its moves.
            double cb = 1.0;
            if (cfg.om_check_boost != 1.0 && total > 0) {
                double z = 0;
                for (int i = 0; i < n; i++) z += pri[i] / total * (chk[i] ? cfg.om_check_boost : 1.0);
                cb = z > 0 ? 1.0 / z : 1.0;
            }
            // --om-class-mult(-h): the final prior (after the model and Stockfish mixes) x the class multiplier,
            // renormalized over all of this parent's moves.
            const double *cmv = om_scored ? cm_m : cm_h;
            if (use_cm && cmv && total > 0) {
                double z = 0;
                for (int i = 0; i < n; i++) {
                    double m = cls[i] == 7 ? (om_scored ? cfg.om_kz[om_bin] : 1.0)
                             : cls[i] == 6 ? (om_scored ? cfg.om_grd[om_bin] : 1.0)
                             : cls[i] == 5 ? (om_scored ? cfg.om_thr[om_bin] : 1.0) : cls[i] ? cmv[cls[i] - 1] : 1.0;
                    if (cls[i] == 2 && om_scored && !cfg.om_hpc.empty())  // hidden check: by checking piece (queen by phase)
                        m = hpt[i] == QUEEN && !cfg.om_hqph.empty() ? cfg.om_hqph[om_bin] : cfg.om_hpc[hpt[i]];
                    if (cls[i] == 2 && om_scored) m *= hview;
                    z += (pri[i] *= m);
                }
                total = z;
            }
            if (tt_par && om_scored && total > 0) {  // --om-terms-sf / --om-terms-nosf
                const std::vector<double> &T = sf_have[pk] ? cfg.om_terms_sf : cfg.om_terms_nosf;
                if (!T.empty()) {
                    double z = 0;
                    for (int i = 0; i < n; i++) {
                        double m = 1.0;
                        for (int k = 0; k < 8; k++)
                            if (tb[i] >> k & 1) m *= T[5 * k + om_bin];
                        z += (pri[i] *= m);
                    }
                    total = z;
                }
            }
            for (int j = 0; j < nk; j++) {
                int i = kidx[j];
                const Board &c = kids[j];
                double w = p.w * pri[i] / total * (cfg.om_check_boost != 1.0 ? (chk[i] ? cfg.om_check_boost : 1.0) * cb : 1.0);
                // Evidence is a sum over all parents: heuristic-only parents add the same amount to
                // every expert, which dilutes the differences (it does not cancel).
                if (adapt)
                    for (int k = 0; k < K; k++) ev[k] += p.w * (scored ? prik[k][i] : pri[i] / total);
                // A history-aware opponent model reads each board's previous opponent move, so
                // boards reached by different moves stay separate hypotheses.
                U64 key = om_hist ? c.hash ^ (0x9E3779B97F4A7C15ULL * (mv[i] + 1)) : c.hash;
                auto it = index.find(key);
                if (it != index.end()) {
                    children[it->second].w += w;
                    // Merged by board only: keep the previous move of the most likely path.
                    if (cfg.hist_merge == 2 && w > top_w[it->second]) top_w[it->second] = w, children[it->second].last = mv[i];
                } else {
                    index.emplace(key, children.size());
                    children.push_back({c, w, mv[i]});
                    top_w.push_back(w);
                }
            }
        }
        if (g_om && live_mass > 0) oms_mass_sum += oms_mass / live_mass, oms_updates++;
        if (use_sfp && all_mass > 0) {
            sfp_mass_sum += sfp_mass / all_mass, sfp_updates++;  // share of the whole belief's mass
            if (cfg.sf_prior_log)
                fprintf(stderr, "sfp-update {\"parents\":%zu,\"selected\":%d,\"scored\":%d,\"failed\":%d,\"mass\":%.4f,\"ms\":%.1f}\n",
                        particles.size(), sfp_tried, sfp_tried - sfp_fail, sfp_fail, sfp_mass / all_mass, (now_s() - t_sfp) * 1000);
        }
        if (adapt && cfg.om_adapt == 1) {  // 2: fixed equal mixture (control, no learning)
            double z = 0;
            for (int k = 0; k < K; k++) z += om_post[k] * ev[k];
            if (z > 0) {  // no consistent move (belief lost, regenerated): keep the posterior
                double t = 0;
                for (int k = 0; k < K; k++) t += (om_post[k] = std::max(om_post[k] * ev[k] / z, 0.02));  // floor: opponents change
                for (int k = 0; k < K; k++) om_post[k] /= t;
            }
        }
        if ((int)children.size() > cfg.cap) cap_events++;
        if ((int)children.size() > cfg.cap && cfg.cap_mode == 2) {
            // Proposer-guided resampling (diffusion Task 3): q mixes sqrt(w) * p_prop^0.5 with a defensive 10% of w,
            // and each draw carries w / (cap q), so the kept set stays unbiased (cap_resample.hpp, its tests).
            std::vector<double> qp(64 * 7), w(children.size()), lp(children.size(), 0.0);
            proposer_q(o, ply, qp.data());
            U64 hid = ~o.vis;
            for (size_t i = 0; i < children.size(); i++) {
                w[i] = children[i].w;
                U64 x = hid;
                while (x) {
                    int s = pop_lsb(x), pc = children[i].b.sq[s];
                    int code = pc >= 0 && pc / 6 == them ? pc % 6 + 1 : 0;  // 0 empty (or ours), 1..6 enemy pawn..king
                    lp[i] += std::log(std::max(qp[(us == WHITE ? s : s ^ 56) * 7 + code], 1e-12));
                }
            }
            std::vector<Particle> kept;
            kept.reserve(cfg.cap);
            for (auto [i, x] : guided_resample(w, lp, cfg.cap, cfg.cap_beta, cfg.cap_gamma, cfg.cap_defense, uniform()))
                kept.push_back({children[i].b, x, children[i].last});
            children.swap(kept);
        } else if ((int)children.size() > cfg.cap && cfg.cap_mode == 1) {
            // Systematic resampling: cap evenly spaced draws over the cumulative weights; a board keeps
            // weight = number of draws that hit it, so the kept set represents the full belief without
            // bias. (The old reservoir below kept heavy boards with probability ~1 but gave every kept
            // board weight 1, flattening the belief towards unlikely boards.)
            double tot = 0;
            for (auto &c : children) tot += c.w;
            std::vector<Particle> kept;
            kept.reserve(cfg.cap);
            if (tot > 0) {
                double step = tot / cfg.cap, u = uniform() * step, cum = 0;
                for (auto &c : children) {
                    cum += c.w;
                    int hits = 0;
                    while (u < cum) hits++, u += step;
                    if (hits) kept.push_back({c.b, (double)hits, c.last});
                }
            }
            children.swap(kept);
        } else if ((int)children.size() > cfg.cap) {
            // Weighted reservoir sampling (Efraimidis-Spirakis); keep inverse-inclusion weights flat.
            std::vector<std::pair<double, size_t>> keys;
            keys.reserve(children.size());
            for (size_t i = 0; i < children.size(); i++)
                keys.push_back({std::log(std::max(uniform(), 1e-300)) / std::max(children[i].w, 1e-300), i});
            std::nth_element(keys.begin(), keys.begin() + cfg.cap, keys.end(),
                             [](auto &a, auto &b) { return a.first > b.first; });
            std::vector<Particle> kept;
            kept.reserve(cfg.cap);
            for (int i = 0; i < cfg.cap; i++) kept.push_back({children[keys[i].second].b, 1.0, children[keys[i].second].last});
            children.swap(kept);
        }
        particles.swap(children);
    }

    void normalize() {
        double total = 0;
        for (auto &p : particles) total += p.w;
        if (total <= 0) return;
        for (auto &p : particles) p.w /= total;
    }

    // Rebuild hypotheses from the current view, inventory and stale sightings.
    // inject: return up to cfg.prop_draws proposer draws without touching the belief (no fallback).
    std::vector<Particle> regenerate(const Obs &o, int to_move, int ply, bool inject = false) {
        if (!inject) regen_count++;
        bool use_prop = g_prop && (inject || cfg.prop_regen);
        std::vector<double> q(64 * 7, 0.0);
        if (use_prop) proposer_q(o, ply, q.data());
        int max_accept = inject ? cfg.prop_draws : 2000, max_attempts = 10 * max_accept;
        U64 hidden = ~o.vis;
        int need[6];
        for (int t = 0; t < 6; t++) need[t] = std::max(0, opp_total[t] - popcount(o.pc[them][t]));
        // Squares that must hold an enemy piece: hidden squares directly ahead of our pawns.
        U64 forced = 0;
        U64 x = o.pc[us][PAWN];
        int fwd = us == WHITE ? 8 : -8;
        while (x) {
            int s = pop_lsb(x);
            int t1 = s + fwd;
            if (t1 >= 0 && t1 < 64 && (hidden & bit(t1))) forced |= bit(t1);
        }
        std::vector<int> hsq;
        for (int s = 0; s < 64; s++)
            if (hidden & bit(s)) hsq.push_back(s);
        auto weight = [&](int t, int s) {
            if (t == PAWN && (rank_of(s) == 0 || rank_of(s) == 7)) return 0.0;
            if (use_prop) return 1e-4 + q[(us == WHITE ? s : s ^ 56) * 7 + t + 1];
            double w = 0.02;
            for (int q = 0; q < 64; q++) {
                if (last_seen[q] != t) continue;
                if (o.vis & bit(q)) continue;  // that sighting is now known not to be there
                int d = std::max(std::abs(file_of(q) - file_of(s)), std::abs(rank_of(q) - rank_of(s)));
                double age = ply - seen_at[q];
                double spread = 0.6 + 0.35 * std::sqrt(age);
                w += std::exp(-d / spread);
            }
            return w;
        };
        std::unordered_map<U64, size_t> index;
        std::vector<Particle> out;
        // Opponent to move right after our double pawn push: that en passant square is known.
        int known_ep = -1;
        if (to_move == them && last_move && (o.pc[us][PAWN] & bit(mto(last_move))) &&
            std::abs(mto(last_move) - mfrom(last_move)) == 16)
            known_ep = (mto(last_move) + mfrom(last_move)) / 2;
        // Pass 0 follows the inventory; pass 1 (only if pass 0 found nothing) may put an extra pawn or
        // knight on a forced square the inventory cannot fill (it is a point estimate). Each pass has a
        // fixed budget of 2000 accepted draws or 20000 attempts; a board drawn k times gets weight k.
        for (int pass = 0; pass < 2 && out.empty(); pass++) {
        int attempts = 0, accepted = 0;
        while (accepted < max_accept && attempts < max_attempts) {
            attempts++;
            Board b;
            b.clear();
            for (int s = 0; s < 64; s++) {
                int code = piece_code(o.s[s]);
                if (code >= 0) b.put(s, code / 6, code % 6);
            }
            int left[6];
            for (int t = 0; t < 6; t++) left[t] = need[t];
            bool ok = true;
            U64 f = forced;
            while (f && ok) {
                int s = pop_lsb(f);
                double tw[6], tot = 0;
                for (int t = 0; t < 6; t++) tot += (tw[t] = left[t] > 0 ? left[t] * weight(t, s) : 0.0);
                if (tot <= 0 && pass == 1) { b.put(s, them, weight(PAWN, s) > 0 ? PAWN : KNIGHT); continue; }
                if (tot <= 0) { ok = false; break; }
                double r = uniform() * tot;
                int t = 0;
                while (t < 5 && r >= tw[t]) r -= tw[t++];
                b.put(s, them, t);
                left[t]--;
            }
            for (int t = KING; t >= PAWN && ok; t--) {
                for (int k = 0; k < left[t]; k++) {
                    double tot = 0;
                    std::vector<double> ws(hsq.size());
                    for (size_t i = 0; i < hsq.size(); i++)
                        tot += (ws[i] = b.sq[hsq[i]] >= 0 ? 0.0 : weight(t, hsq[i]));
                    if (tot <= 0) { ok = false; break; }
                    double r = uniform() * tot;
                    size_t i = 0;
                    while (i + 1 < hsq.size() && r >= ws[i]) r -= ws[i++];
                    b.put(hsq[i], them, t);
                }
            }
            if (!ok || !b.pcs[them][KING]) continue;
            b.side = to_move;
            int r0 = them == WHITE ? 0 : 56;
            int cr = 0;
            if (b.sq[r0 + 4] == them * 6 + KING) {  // unless a right was seen to be lost (review 140)
                if (b.sq[r0 + 7] == them * 6 + ROOK) cr |= them == WHITE ? 1 : 4;
                if (b.sq[r0] == them * 6 + ROOK) cr |= them == WHITE ? 2 : 8;
                cr &= ~opp_lost_rights;
            }
            // Our own rights: keep from any earlier particle knowledge (approximate by board).
            int r1 = us == WHITE ? 0 : 56;
            if (b.sq[r1 + 4] == us * 6 + KING && own_castle_ok) {
                if (b.sq[r1 + 7] == us * 6 + ROOK && own_rights & (us == WHITE ? 1 : 4)) cr |= us == WHITE ? 1 : 4;
                if (b.sq[r1] == us * 6 + ROOK && own_rights & (us == WHITE ? 2 : 8)) cr |= us == WHITE ? 2 : 8;
            }
            b.castle = cr;
            b.ep = -1;
            if (to_move == us ? b.king_exposed(them) : b.king_exposed(us)) continue;
            // En passant can be part of the view, or left open by it (review 140/141): keep every
            // compatible state, splitting this draw's weight equally between them.
            auto eps = ep_alternatives(b, o, us, known_ep);
            if (eps.empty()) continue;
            accepted++;
            for (int e : eps) {
                b.ep = e;
                b.hash = b.compute_hash();
                add_draw(index, out, b, 1.0 / eps.size());
            }
        }
        }
        if (inject) return out;
        if (out.empty()) {
            // Last resort: visible pieces only plus a king guess so search can run.
            Board b;
            b.clear();
            for (int s = 0; s < 64; s++) {
                int code = piece_code(o.s[s]);
                if (code >= 0) b.put(s, code / 6, code % 6);
            }
            if (!b.pcs[them][KING]) {
                double best = -1;
                int bs = hsq.empty() ? 0 : hsq[0];
                for (int s : hsq) {
                    double w = weight(KING, s);
                    if (w > best) best = w, bs = s;
                }
                if (!hsq.empty()) b.put(bs, them, KING);
            }
            U64 f = forced;  // squares ahead of our pawns must hold something, or the view would differ
            while (f) {
                int s = pop_lsb(f);
                if (b.sq[s] < 0) b.put(s, them, weight(PAWN, s) > 0 ? PAWN : KNIGHT);
            }
            b.side = to_move;
            b.castle = 0;
            b.ep = -1;
            regen_fallback++;
            auto eps = ep_alternatives(b, o, us, known_ep);
            b.ep = eps.empty() ? -1 : eps[0];
            b.hash = b.compute_hash();
            if (eps.empty()) {  // review 140/141: kept only so a move can be chosen, never filtered from
                belief_lost = true;
                fprintf(stderr, "belief-fallback inconsistent with the observation (ply %d): rebuilt next update\n", ply);
            }
            out.push_back({b, 1.0});
        }
        particles.swap(out);
        return {};
    }

    // Proposer input (tools/proposer.py): policy features without the belief block, plus the remembered
    // sightings of squares now in fog, exp(-age/8). Built from our observations only.
    void proposer_q(const Obs &o, int ply, double *q) {
        std::vector<float> f(g_prop->nf, 0.0f);
        auto m = [&](int s) { return us == WHITE ? s : s ^ 56; };
        for (int t = 0; t < 6; t++) {
            U64 x = o.pc[us][t];
            while (x) f[t * 64 + m(pop_lsb(x))] = 1.0f;
            x = o.pc[them][t];
            while (x) f[384 + t * 64 + m(pop_lsb(x))] = 1.0f;
        }
        U64 x = ~o.vis;
        while (x) {
            int s = pop_lsb(x);
            f[1152 + m(s)] = 1.0f;
            if (mem_t[s] >= 0) f[N_POLICY_FEATURES + mem_t[s] * 64 + m(s)] = (float)std::exp(-(ply - mem_ply[s]) / 8.0);
        }
        int r = particles.empty() ? own_rights : particles[0].b.castle;
        f[1216] = (r & (us == WHITE ? 1 : 4)) ? 1.0f : 0.0f;
        f[1217] = (r & (us == WHITE ? 2 : 8)) ? 1.0f : 0.0f;
        f[1218] = std::min(ply / 2, 150) / 150.0f;  // om_features: game ply / 2 (review fog-diffusion 150)
        // om_features' count schema (training): starting count minus what we captured; an enemy promotion stays a
        // pawn. Equal to popcount(type) - promotions(type), +promotions for pawns, in every capture case.
        static const float init_count[6] = {8, 2, 2, 2, 1, 1};
        for (int t = 0; t < 5; t++) f[1219 + t] = std::max(0.0f, init_count[t] - captured[t]) / init_count[t];
        g_prop->probs(f, q);
    }

    int own_rights = 15;
    bool own_castle_ok = true;

    // ---- decision ------------------------------------------------------
    double to_prob(int v) const {
        if (v >= WIN - 1000) return 1.0;
        if (v <= -WIN + 1000) return 0.0;
        return 1.0 / (1.0 + std::exp(-v / cfg.scale));
    }

    // Opponent to move in c (after our root move). Returns our expected score when the
    // opponent picks its best reply, discounting replies that attack our king from a
    // square we cannot see: in reality we may not notice the threat and dodge it.
    double reply_value(const Board &c, long &nodes) {
        Move mv[256];
        int n = c.gen_moves(mv);
        double best = 1.0;
        bool any = false;
        for (int i = 0; i < n; i++) {
            if (cfg.abort_fast && g_abort) break;  // the interrupted board is discarded anyway
            Board d = c;
            d.make(mv[i]);
            if (d.king_exposed(them)) continue;
            any = true;
            int k = d.king_sq(us);
            U64 att = d.attackers(k, them);
            double discount = (att && !(att & d.visible_mask(us))) ? 1.0 - cfg.blind_defense : 1.0;
            double t = std::min(best / discount, 1.0);
            if (t <= 0) continue;
            int beta = t >= 1.0 ? INF : (int)std::ceil(cfg.scale * std::log(t / (1.0 - t))) + 1;
            beta = std::max(std::min(beta, INF), -WIN + 1000);
            int v = negamax(d, search_depth - 2, -INF, beta, 2, nodes);
            double p = to_prob(v) * discount;
            if (p < best) best = p;
        }
        if (!any) return 1.0;
        if (!g_om || cfg.om_reply <= 0) return best;
        // The opponent does not see the whole board: score its 3 most likely replies under the
        // opponent model exactly; the rest of its probability mass keeps the worst case.
        double pr[256];
        // c is the position after our move: game ply 2d+1 (we are White) or 2d+2 (Black).
        g_om->probs(c, us == WHITE ? 2 * decisions + 1 : 2 * decisions + 2, own_promos, mv, n, pr);
        int top[3] = {-1, -1, -1};
        for (int i = 0; i < n; i++)
            for (int k = 0; k < 3; k++)
                if (top[k] < 0 || pr[i] > pr[top[k]]) {
                    for (int j = 2; j > k; j--) top[j] = top[j - 1];
                    top[k] = i;
                    break;
                }
        double ev = 0, mass = 0;
        for (int k = 0; k < 3 && top[k] >= 0; k++) {
            Board d = c;
            d.make(mv[top[k]]);
            double p = 1.0;  // a reply that leaves its own king capturable loses for them
            if (!d.king_exposed(them)) {
                int kq = d.king_sq(us);
                U64 att = d.attackers(kq, them);
                double discount = (att && !(att & d.visible_mask(us))) ? 1.0 - cfg.blind_defense : 1.0;
                p = to_prob(negamax(d, search_depth - 2, -INF, INF, 2, nodes)) * discount;
            }
            ev += pr[top[k]] * p, mass += pr[top[k]];
        }
        ev += (1 - mass) * best;
        return (1 - cfg.om_reply) * best + cfg.om_reply * ev;
    }

    // Worlds to search, each with an estimator weight, so that the weighted average of
    // per-world values estimates the posterior expectation. Few hypotheses: use all of them
    // with their posterior weights (most probable first, in case time runs out). Many:
    // systematic resampling with replacement; duplicates merge into a count weight.
    std::vector<std::pair<size_t, double>> sample_worlds(int k) {
        std::vector<std::pair<size_t, double>> out;
        if (!cfg.weighted_worlds) {  // legacy: weighted draw without replacement, equal weights
            std::vector<std::pair<double, size_t>> keys;
            for (size_t i = 0; i < particles.size(); i++)
                keys.push_back({std::log(std::max(uniform(), 1e-300)) / std::max(particles[i].w, 1e-300), i});
            size_t m = std::min<size_t>(k, keys.size());
            std::partial_sort(keys.begin(), keys.begin() + m, keys.end(),
                              [](auto &a, auto &b) { return a.first > b.first; });
            for (size_t i = 0; i < m; i++) out.push_back({keys[i].second, 1.0});
            return out;
        }
        if ((int)particles.size() <= k) {
            for (size_t i = 0; i < particles.size(); i++) out.push_back({i, particles[i].w});
            std::sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.second > b.second; });
            pre_cover = out;  // handoff 166 diagnostic: the list before coverage (here heaviest first)
            return cfg.world_order == 1 || cfg.world_order == 3 ? coverage(out) : out;
        }
        double total = 0;
        for (auto &p : particles) total += p.w;
        double step = total / k, u = uniform() * step, acc = 0;
        std::unordered_map<size_t, double> count;
        size_t j = 0;
        for (int s = 0; s < k; s++) {
            double target = u + s * step;
            while (j + 1 < particles.size() && acc + particles[j].w < target) acc += particles[j++].w;
            count[j] += 1.0;
        }
        for (auto &kv : count) out.push_back(kv);
        std::shuffle(out.begin(), out.end(), rng);  // a time cut-off then keeps a random subset
        if (cfg.world_order == 2 || cfg.world_order == 3)  // 2: heaviest (most-drawn) first; 3: coverage, heaviest first within a stratum
            std::stable_sort(out.begin(), out.end(), [](auto &a, auto &b) { return a.second > b.second; });
        pre_cover = out;  // handoff 166 diagnostic: the list before coverage
        return cfg.world_order == 1 || cfg.world_order == 3 ? coverage(out) : out;
    }
    // --world-order 1: same worlds, same weights; reordered so that any prefix the clock allows holds each
    // stratum (--world-key; default enemy king square + queen squares) approximately in proportion to its mass. Within a stratum the incoming
    // order (shuffled, or heaviest first) is kept.
    std::vector<std::pair<size_t, double>> coverage(const std::vector<std::pair<size_t, double>> &in) {
        std::vector<std::pair<int, U64>> keys;
        std::vector<double> w;
        for (auto &x : in) {
            const Board &b = particles[x.first].b;
            int k = b.king_sq(them);
            U64 q = b.pcs[them][QUEEN], qk = 0;
            for (U64 t = q; t; t &= t - 1) {  // queen quadrant(s): 4x4 boxes, one bit each
                int sq = __builtin_ctzll(t);
                qk |= 1ULL << ((sq / 8 >= 4) * 2 + (sq % 8 >= 4));
            }
            if (cfg.world_key == 1) keys.push_back({k, 0});
            else if (cfg.world_key == 2) keys.push_back({k, qk});
            else if (cfg.world_key == 3) keys.push_back({k < 0 ? -1 : (k / 8 / 3) * 3 + (k % 8) / 3, qk});
            else keys.push_back({k, q});
            w.push_back(x.second);
        }
        std::vector<std::pair<size_t, double>> out;
        for (size_t i : world_order::coverage_order(keys, w)) out.push_back(in[i]);
        return out;
    }

    // POMCP-style root search (Silver & Veness 2010; observation-keyed like single-observer ISMCTS, Cowling et al. 2012).
    // Each simulation draws one hidden board from the particle belief (by weight), then walks a tree whose nodes are our
    // decision points keyed by what WE observe: our move, then the opponent's reply sampled from the learned opponent
    // model on that board (its own view: a chance node, not a clairvoyant minimizer), then our observation of the result.
    // UCB1 picks our moves; a new node is evaluated once by Stockfish (expected score, side to move = us) and expanded.
    // A move unavailable on the sampled board scores 0 (the referee's illegal-move loss), a king capture 1, a move that
    // leaves our king capturable 0. The move played is the most visited root move.
    struct MCNode {
        std::vector<Move> mv;
        std::vector<int> n;
        std::vector<double> w;
        std::vector<double> risk;  // root with --mc-risk: exact risk; n/w then count safe simulations only
        std::unordered_map<uint64_t, int> kids;  // (move index, observation) -> node
        int visits = 0;
    };
    std::vector<MCNode> mc_tree;
    struct MCOpp {  // opponent decision point (--mc-opp 1): per move (n, our value sum, times available)
        std::unordered_map<Move, std::array<double, 3>> st;
    };
    std::unordered_map<uint64_t, MCOpp> mc_opp_nodes;  // keyed by (our node, our move index)
    std::unordered_map<U64, double> mc_leaf;  // board hash -> leaf value (per decision)
    long mc_sf_calls = 0;

    double mc_leaf_value(const Board &d) {
        auto it = mc_leaf.find(d.hash);
        if (it != mc_leaf.end()) return it->second;
        double v = -1.0;
        if (g_sf && g_sf->ok) v = g_sf->score_position(d, cfg.mc_nodes, 2000), mc_sf_calls++;
        if (v < 0) {  // no Stockfish: our own quiescence value
            long nodes = 0;
            v = to_prob(qsearch(d, -INF, INF, 0, 0, nodes));
        }
        mc_leaf[d.hash] = v;
        return v;
    }

    int mc_new_node(const Board &b) {
        MCNode nd;
        Move m[256];
        int k = b.gen_moves(m);
        nd.mv.assign(m, m + k);
        nd.n.assign(k, 0), nd.w.assign(k, 0.0);
        mc_tree.push_back(std::move(nd));
        return (int)mc_tree.size() - 1;
    }

    // One simulation from node `node` on board b (side to move = us). Returns our expected score.
    double mc_simulate(int node, const Board &b, int depth, int ply, Move opp_prev) {
        int k = (int)mc_tree[node].mv.size();
        if (k == 0) return 0.5;
        int pick = -1;
        double best = -1e18, lnN = std::log((double)mc_tree[node].visits + 1.0);
        for (int i = 0; i < k; i++) {
            const MCNode &N = mc_tree[node];
            double q = N.n[i] ? N.w[i] / N.n[i] : 0.0;
            if (!N.risk.empty()) {
                if (N.risk[i] >= 1.0) continue;  // never safe: certain loss
                q *= 1.0 - N.risk[i];
            }
            double u = N.n[i] == 0 ? 1e9 + uniform() : q + cfg.mc_c * std::sqrt(lnN / N.n[i]);
            if (u > best) best = u, pick = i;
        }
        if (pick < 0) return 0.0;
        Move m = mc_tree[node].mv[pick];
        bool root_risk = !mc_tree[node].risk.empty();
        double v;
        std::array<double, 3> *ost = nullptr;  // --mc-opp 1: the chosen opponent move's (n, value sum, availability)
        int ek = b.king_sq(them);
        if (root_risk && (!own_move_ok(b, m) || [&] { Board c = b; c.make(m); return mto(m) != ek && c.king_exposed(us); }())) {
            mc_tree[node].visits++;  // unsafe here: covered by the exact risk, not a sample (no move statistics)
            return 0.0;
        }
        if (!own_move_ok(b, m)) v = 0.0;          // not available on this board: illegal-move loss
        else if (mto(m) == ek) v = 1.0;            // we capture the king
        else {
            Board c = b;
            c.make(m);                             // now them to move
            if (c.king_exposed(us)) v = 0.0;       // they see the attacker's target and capture our king
            else {
                Move om[256];
                int on = c.gen_moves(om);
                if (on == 0) v = 0.5;
                else {
                    int j = 0;
                    MCOpp *opn = nullptr;
                    if (cfg.mc_opp == 1) {  // ISMCTS: the opponent picks by PUCT on its own value (1 - ours), prior =
                        // the opponent model, counts over determinizations where the move is available
                        opn = &mc_opp_nodes[(uint64_t)node * 1024 + pick];
                        double pr[256], tot = 0;
                        if (g_om) g_om->probs(c, ply, own_promos, om, on, pr, opp_prev);
                        else
                            for (int q = 0; q < on; q++) pr[q] = heuristic_move_prior(c, om[q], 100.0, 1e-3);
                        for (int q = 0; q < on; q++) tot += pr[q];
                        double bu = -1e18;
                        for (int q = 0; q < on; q++) {
                            auto &a = opn->st[om[q]];
                            a[2] += 1;  // available in this determinization
                            double qv = a[0] > 0 ? 1.0 - a[1] / a[0] : 0.5;
                            double u = qv + 2.0 * cfg.mc_c * (pr[q] / tot) * std::sqrt(a[2]) / (1.0 + a[0]) + 1e-9 * uniform();
                            if (u > bu) bu = u, j = q;
                        }
                        ost = &opn->st[om[j]];
                    } else {
                        double pr[256], tot = 0;
                        if (g_om) g_om->probs(c, ply, own_promos, om, on, pr, opp_prev);
                        else
                            for (int q = 0; q < on; q++) pr[q] = heuristic_move_prior(c, om[q], 100.0, 1e-3);
                        for (int q = 0; q < on; q++) tot += pr[q];
                        double r = uniform() * tot, acc = 0;
                        for (; j < on - 1; j++) {
                            acc += pr[j];
                            if (acc >= r) break;
                        }
                    }
                    Board d = c;
                    d.make(om[j]);                 // us to move
                    if (d.king_exposed(them)) v = 1.0;  // their move left the king en prise: our piece sees it
                    else if (d.king_sq(us) < 0) v = 0.0;
                    else {
                        uint64_t key = (uint64_t)pick * 0x9E3779B97F4A7C15ULL ^ std::hash<std::string>{}(d.observation(us));
                        auto it = mc_tree[node].kids.find(key);
                        if (it == mc_tree[node].kids.end()) {
                            int child = mc_new_node(d);
                            mc_tree[node].kids[key] = child;
                            v = mc_leaf_value(d);
                        } else if (depth + 1 >= cfg.mc_depth) {
                            v = mc_leaf_value(d);
                        } else {
                            v = mc_simulate(it->second, d, depth + 1, ply + 2, om[j]);
                        }
                    }
                }
            }
        }
        if (ost) (*ost)[0] += 1, (*ost)[1] += v;  // the opponent node's statistics (ISMCTS)
        MCNode &N = mc_tree[node];
        N.n[pick]++, N.w[pick] += v, N.visits++;
        return v;
    }

    Move pomcp(double budget, double t0, const Board &ref, const Move *mv, int n) {
        mc_tree.clear(), mc_leaf.clear(), mc_opp_nodes.clear(), mc_sf_calls = 0;
        MCNode root;
        root.mv.assign(mv, mv + n);
        root.n.assign(n, 0), root.w.assign(n, 0.0);
        if (cfg.mc_risk) {
            root.risk.assign(n, 0.0);
            double rw = 0;
            size_t step = std::max<size_t>(1, particles.size() / 30000);
            for (size_t k = 0; k < particles.size(); k += step) {
                Board w = particles[k].b;
                w.side = us;
                int ek = w.king_sq(them);
                rw += particles[k].w;
                for (int i = 0; i < n; i++) {
                    if (!own_move_ok(w, mv[i])) { root.risk[i] += particles[k].w; continue; }
                    if (mto(mv[i]) == ek) continue;
                    Board c = w;
                    c.make(mv[i]);
                    if (c.king_exposed(us)) root.risk[i] += particles[k].w;
                }
            }
            for (auto &r : root.risk) r = rw > 0 ? r / rw : 0.0;
        }
        mc_tree.push_back(std::move(root));
        std::vector<double> cum(particles.size());
        double tot = 0;
        for (size_t i = 0; i < particles.size(); i++) tot += particles[i].w, cum[i] = tot;
        double stop = t0 + budget * cfg.mc_frac;
        int ply0 = us == WHITE ? 2 * decisions + 1 : 2 * decisions + 2;  // game ply after our move (them to move)
        long sims = 0;
        do {
            size_t pi = std::lower_bound(cum.begin(), cum.end(), uniform() * tot) - cum.begin();
            if (pi >= particles.size()) pi = particles.size() - 1;
            Board b = particles[pi].b;
            b.side = us;
            b.hash = b.compute_hash();
            mc_simulate(0, b, 0, ply0, particles[pi].last);
            sims++;
        } while (now_s() < stop);
        const MCNode &R = mc_tree[0];
        int best = 0;
        for (int i = 1; i < n; i++)
            if (R.n[i] > R.n[best] || (R.n[i] == R.n[best] && R.w[i] * R.n[best] > R.w[best] * R.n[i])) best = i;
        if (cfg.verbose)
            fprintf(stderr, "pomcp: %ld sims, %ld sf leaves, %zu nodes, best %s n=%d q=%.3f\n", sims, mc_sf_calls, mc_tree.size(),
                    move_uci(mv[best]).c_str(), R.n[best], (R.n[best] ? R.w[best] / R.n[best] : 0.0) * (R.risk.empty() ? 1.0 : 1.0 - R.risk[best]));
        last_p1 = last_dp = last_bl = last_ro = move_uci(mv[best]);
        Board c = ref;
        c.make(mv[best]);
        own_history[own_key(c)]++;
        return mv[best];
    }

    // ---- CFR subgame search (--search cfr; docs/PLAN_INFO_SEEKING.md section 6, Oct 22) ----------------------------
    // An Obscuro-style imperfect-information subgame (Zhang & Sandholm, ICLR 2026), simplified:
    //  - root: chance over cfr_worlds boards drawn from our particle filter by weight (Obscuro: uniform over all
    //    consistent positions); every root board is in our single root information set.
    //  - information sets: each node belongs to the player to move's set, keyed by that player's observations and own
    //    actions since the root (and the move list). Our next decisions are therefore per observation, not per board,
    //    so a move that reveals the board is worth more than one that leaves us blind. The opponent's root set is its
    //    current observation of the board (a knowledge-limited approximation of its history), so it cannot see our
    //    hidden pieces either.
    //  - solve: CFR+ (regret matching+, alternating updates, linear averaging) interleaved with one-sided tree growth
    //    (Obscuro's one-sided GT-CFR: the exploring player mixes its current support with a PUCT pick, the other plays
    //    its current strategy). New leaves: our shallow search (negamax depth cfr_leaf_depth), as Obscuro uses
    //    Stockfish at depth 1. A new information set starts on its best child.
    //  - move: argmax of the root's average strategy (purified).
    // Values are our win probability in [0, 1]; the opponent maximizes 1 - value.
    struct CNode {
        Board b;
        int iset = -1;            // -1: terminal or unexpanded leaf
        std::vector<int> kids;    // aligned with the information set's actions; empty = not expanded
        double v = 0.5;           // leaf / terminal value for us
        bool term = false;
        U64 ku = 0, kt = 0;       // observation-sequence keys of us / them
        Move mv = 0;              // the move into this node
        std::vector<float> om;    // --cfr-om-p: opponent-model probabilities of the opponent's actions here
    };
    struct CIset {
        int player = 0;
        std::vector<Move> acts;
        std::vector<double> reg, cur, ssum, racc, qacc, na, s1, s2;  // s1, s2: sums of visited action values (--cfr-var)
        double qw = 0, n = 0;
        bool touched = false;
        std::vector<double> pri, psum;  // --cfr-prior: PUCT prior (scaled so uniform = 1); root: running sum
        double pcnt = 0;
    };
    std::vector<CNode> cn;
    std::vector<CIset> ci;
    std::unordered_map<U64, int> ci_index;
    std::vector<double> cfr_wk;  // root chance probabilities (cn[1 + k])
    long cfr_nodes = 0;

    static U64 cmix(U64 a, U64 b) {
        U64 z = a ^ (b + 0x9E3779B97F4A7C15ULL + (a << 6) + (a >> 2));
        z = (z ^ (z >> 30)) * 0xBF58476D1CE4E5B9ULL, z = (z ^ (z >> 27)) * 0x94D049BB133111EBULL;
        return z ^ (z >> 31);
    }
    double cfr_prob(int v) const { return cfg.cfr_scale > 0 ? 1.0 / (1.0 + std::exp(-v / cfg.cfr_scale)) : to_prob(v); }
    double cfr_leaf(const Board &c) {  // our value at a non-terminal node (side to move c.side)
        long nd = 0;
        int v = negamax(c, cfg.cfr_leaf_depth, -INF, INF, 1, nd);
        cfr_nodes += nd;
        return c.side == us ? cfr_prob(v) : cfr_prob(-v);
    }
    // Terminal test for the side to move: it captures the exposed enemy king (wins), or has no move (stalemate loses).
    bool cfr_terminal(const Board &c, double &v) {
        int s = c.side;
        if (c.king_sq(s) < 0) { v = s == us ? 0.0 : 1.0; return true; }  // the mover captured s's king
        if (c.king_sq(s ^ 1) < 0) { v = s == us ? 1.0 : 0.0; return true; }
        if (c.king_exposed(s ^ 1)) { v = s == us ? 1.0 : 0.0; return true; }
        return false;
    }
    int cfr_new_child(const CNode &p, Move m, int mover) {
        CNode c;
        c.b = p.b;
        c.b.make(m);
        c.mv = m;
        c.ku = cmix(cmix(p.ku, mover == us ? (U64)m + 1 : 0), std::hash<std::string>{}(c.b.observation(us)));
        c.kt = cmix(cmix(p.kt, mover == them ? (U64)m + 1 : 0), std::hash<std::string>{}(c.b.observation(them)));
        double tv;
        if (cfr_terminal(c.b, tv)) c.term = true, c.v = tv;
        else {
            Move mm[256];
            if (c.b.gen_moves(mm) == 0) c.term = true, c.v = c.b.side == us ? 0.0 : 1.0;
            else if (cfg.cfr_sf && g_sf && g_sf->ok) {  // Stockfish fills it (cfr_sf_fill); a quiescence value until then
                long nd = 0;
                int v = qsearch(c.b, -INF, INF, 0, 0, nd);
                c.v = c.b.side == us ? cfr_prob(v) : cfr_prob(-v);
            } else c.v = cfr_leaf(c.b);
        }
        cn.push_back(std::move(c));
        return (int)cn.size() - 1;
    }
    int cfr_iset_for(int h, const std::vector<Move> &acts, U64 key) {
        auto it = ci_index.find(key);
        if (it != ci_index.end()) return it->second;
        CIset I;
        I.player = cn[h].b.side;
        I.acts = acts;
        size_t k = acts.size();
        I.reg.assign(k, 0), I.cur.assign(k, 0), I.ssum.assign(k, 0), I.racc.assign(k, 0), I.qacc.assign(k, 0), I.na.assign(k, 0);
        I.s1.assign(k, 1.0), I.s2.assign(k, 1.0);  // two prior samples, 0 and 1 (Obscuro: -1 and +1)
        ci.push_back(std::move(I));
        ci_index[key] = (int)ci.size() - 1;
        return (int)ci.size() - 1;
    }
    // --cfr-sf: Obscuro's leaf evaluation. One Stockfish MultiPV search to depth cfr_sf_depth on the parent scores
    // all its children in a call; children Stockfish does not list (Fog-of-War-only moves) keep our own value.
    long cfr_sf_calls = 0;
    void cfr_sf_fill(int h) {
        if (!cfg.cfr_sf || !g_sf || !g_sf->ok) return;
        const Board &pb = cn[h].b;
        if (pb.king_exposed(pb.side ^ 1)) return;
        std::vector<std::pair<std::string, int>> out;
        if (!g_sf->score_all_cp(pb, cfg.cfr_sf_depth, 300, out)) return;
        cfr_sf_calls++;
        int mover = pb.side;
        for (int c : cn[h].kids) {
            CNode &K = cn[c];
            if (K.term) continue;
            std::string u = move_uci(K.mv);
            for (auto &e : out)
                if (e.first == u) {
                    double pm = cfr_prob(e.second);
                    K.v = mover == us ? pm : 1.0 - pm;
                    double lw = cfg.cfr_le_w_late >= 0 && decisions >= cfg.cfr_le_switch ? cfg.cfr_le_w_late : cfg.cfr_le_w;
                    if ((g_cfr_mlp || g_cfr_le) && lw > 0) {  // --cfr-le / --cfr-le-mlp: blend in the learned FoW eval
                        double l = g_cfr_mlp ? g_cfr_mlp->logit_white(K.b) : learned::eval_white<false>(K.b, g_cfr_le, nullptr);
                        double pw = 1.0 / (1.0 + std::exp(-l));
                        K.v = (1.0 - lw) * K.v + lw * (us == WHITE ? pw : 1.0 - pw);
                    }
                    break;
                }
        }
    }
    // --cfr-om-p: the probability the opponent plays action a at node N (a mix of its CFR strategy and our model).
    double cfr_peff(const CNode &N, const CIset &I, size_t a) const {
        if (N.om.empty()) return I.cur[a];
        return (1.0 - cfg.cfr_om_p) * I.cur[a] + cfg.cfr_om_p * N.om[a];
    }
    void cfr_om_fill(int h) {
        if (cfg.cfr_om_p <= 0 || !g_om || cn[h].b.side != them || cn[h].iset < 0) return;
        const CIset &I = ci[cn[h].iset];
        double pr[256];
        g_om->probs(cn[h].b, us == WHITE ? 2 * decisions + 1 : 2 * decisions + 2, own_promos, I.acts.data(), (int)I.acts.size(), pr);
        double t = 0;
        for (size_t a = 0; a < I.acts.size(); a++) t += pr[a];
        if (t <= 0) return;
        cn[h].om.resize(I.acts.size());
        for (size_t a = 0; a < I.acts.size(); a++) cn[h].om[a] = (float)(pr[a] / t);
    }
    // --cfr-prior: softmax over the children's values for the mover; a new set takes it, the root averages its boards.
    void cfr_prior_fill(int h, int I, bool fresh) {
        if (cfg.cfr_prior <= 0) return;
        const auto &kids = cn[h].kids;
        size_t k = kids.size();
        int s = cn[h].b.side;
        std::vector<double> P(k);
        double mx = -1e18, t = 0;
        for (size_t a = 0; a < k; a++) mx = std::max(mx, P[a] = (s == us ? cn[kids[a]].v : 1.0 - cn[kids[a]].v) / cfg.cfr_prior);
        for (size_t a = 0; a < k; a++) t += P[a] = std::exp(P[a] - mx);
        CIset &J = ci[I];
        if (!fresh) return;
        if (J.psum.size() != k) J.psum.assign(k, 0.0), J.pcnt = 0;
        for (size_t a = 0; a < k; a++) J.psum[a] += P[a] / t;
        J.pcnt += 1;
        J.pri.resize(k);
        for (size_t a = 0; a < k; a++) J.pri[a] = k * J.psum[a] / J.pcnt;
    }
    // Expand node h: children for its information set's actions (a move missing on this board is the mover's loss).
    void cfr_expand(int h) {
        int s = cn[h].b.side;
        Move mm[256];
        int k = cn[h].b.gen_moves(mm);
        std::vector<Move> acts(mm, mm + k);
        std::sort(acts.begin(), acts.end());
        U64 mh = 0;
        for (Move m : acts) mh = cmix(mh, m);
        U64 key = cmix(cmix(s == us ? cn[h].ku : cn[h].kt, (U64)s + 7), mh);
        bool fresh = ci_index.find(key) == ci_index.end();
        int I = cfr_iset_for(h, acts, key);
        std::vector<int> kids;
        for (Move m : ci[I].acts) {
            int c = cfr_new_child(cn[h], m, s);
            kids.push_back(c);
        }
        cn[h].kids = kids;
        cn[h].iset = I;
        cfr_sf_fill(h);
        cfr_prior_fill(h, I, fresh);
        cfr_om_fill(h);
        if (fresh) {  // start on the best child for the mover
            int b = 0;
            for (size_t a = 1; a < kids.size(); a++) {
                double va = cn[kids[a]].v, vb = cn[kids[b]].v;
                if (s == us ? va > vb : va < vb) b = (int)a;
            }
            ci[I].cur[b] = 1.0;
        }
    }
    // CFR walk for player i: returns our value of node h under current strategies; accumulates regrets at i's sets.
    double cfr_walk(int h, int i, double pi_i, double pi_o, double t) {
        CNode &N = cn[h];
        if (N.term || N.kids.empty()) return N.v;
        CIset &I = ci[N.iset];
        size_t k = I.acts.size();
        const std::vector<int> kids = N.kids;
        int iset = N.iset;
        if (ci[iset].player == i) {
            double va[256], v = 0, ve = 0;
            bool mixed = !cn[h].om.empty();
            for (size_t a = 0; a < k; a++) {
                double p = ci[iset].cur[a], pe = mixed ? cfr_peff(cn[h], ci[iset], a) : p;
                va[a] = cfr_walk(kids[a], i, pi_i * pe, pi_o, t);
                v += p * va[a], ve += pe * va[a];
            }
            CIset &J = ci[iset];
            double sgn = i == us ? 1.0 : -1.0;
            for (size_t a = 0; a < k; a++) {
                J.racc[a] += pi_o * sgn * (va[a] - v);
                J.ssum[a] += t * pi_i * J.cur[a];
                J.qacc[a] += pi_o * (i == us ? va[a] : 1.0 - va[a]);
            }
            J.qw += pi_o;
            J.touched = true;
            return mixed ? ve : v;
        }
        double v = 0;
        for (size_t a = 0; a < k; a++) {
            double p = cfr_peff(cn[h], ci[iset], a);
            if (p <= 0) continue;
            v += p * cfr_walk(kids[a], i, pi_i, pi_o * p, t);
        }
        return v;
    }
    // Root reach weights per root node for this walk (the safety gadget changes them; default the chance weights).
    std::vector<double> cfr_rw, cfr_rv;  // cfr_rv: root node values from the last walk
    void cfr_iteration(int i, double t) {
        for (auto &I : ci)
            if (I.player == i) std::fill(I.qacc.begin(), I.qacc.end(), 0.0), I.qw = 0;
        cfr_rv.assign(cfr_wk.size(), 0.5);
        for (size_t k = 0; k < cfr_wk.size(); k++) {
            double w = cfr_rw.size() == cfr_wk.size() ? cfr_rw[k] : cfr_wk[k];
            cfr_rv[k] = cfr_walk(1 + (int)k, i, 1.0, w, t);
        }
        for (auto &I : ci) {
            if (!I.touched) continue;
            I.touched = false;
            double tot = 0;
            size_t k = I.acts.size();
            std::vector<double> pred(k, 0.0), inst(I.racc);
            for (size_t a = 0; a < k; a++) {
                I.reg[a] = std::max(0.0, I.reg[a] + I.racc[a]);  // regret matching+
                I.racc[a] = 0;
            }
            if (cfg.cfr_r0 > 0) {  // --cfr-r0 (smooth PRM+, Farina et al. 2023): regrets projected onto sum >= R0 * reach
                double rs = 0;
                for (double x : I.reg) rs += x;
                double r0 = cfg.cfr_r0 * I.qw;  // relative to this iteration's counterfactual reach (max regret per step)
                if (rs < r0)
                    for (size_t a = 0; a < k; a++) I.reg[a] += (r0 - rs) / k;
            }
            for (size_t a = 0; a < k; a++) {
                // --cfr-pcfr (Obscuro: predictive CFR+, Farina et al. 2021): the next strategy uses the regrets plus a
                // prediction of the next instantaneous regret, the last one.
                pred[a] = cfg.cfr_pcfr ? std::max(0.0, I.reg[a] + inst[a]) : I.reg[a];
                tot += pred[a];
            }
            if (tot > 0)
                for (size_t a = 0; a < I.acts.size(); a++) I.cur[a] = pred[a] / tot;
        }
    }
    // One-sided expansion step for exploring player i: walk down from a root board drawn by its probability.
    void cfr_expand_step(int i) {
        double r = uniform(), acc = 0;
        size_t k = 0;
        for (; k + 1 < cfr_wk.size(); k++) {
            acc += cfr_wk[k];
            if (acc >= r) break;
        }
        int h = 1 + (int)k;
        for (int depth = 0; depth < 64; depth++) {
            CNode &N = cn[h];
            if (N.term) return;
            if (N.kids.empty()) { cfr_expand(h); return; }
            CIset &I = ci[N.iset];
            size_t m = I.acts.size();
            int a = 0;
            if (I.player == i) {
                if (uniform() < 0.5) {  // uniform over the current support
                    int cnt = 0;
                    for (size_t b = 0; b < m; b++)
                        if (I.cur[b] > 0 && uniform() * ++cnt < 1.0) a = (int)b;
                } else {  // PUCT on the last iteration's action values
                    double best = -1e18;
                    for (size_t b = 0; b < m; b++) {
                        double q = I.qw > 0 ? I.qacc[b] / I.qw : 0.5;
                        // --cfr-var (Obscuro): the bonus scales with the empirical standard deviation of the action's
                        // value over previous expansion visits (two prior samples, 0 and 1, keep it positive), C = 1.
                        double c = cfg.cfr_c;
                        if (cfg.cfr_var) {
                            double cnt = I.n + 2.0, mu = I.s1[b] / cnt;
                            c = std::sqrt(std::max(1e-6, I.s2[b] / cnt - mu * mu));
                        }
                        double pb = I.pri.size() == m ? I.pri[b] : 1.0;
                        double u = q + c * pb * std::sqrt(I.n + 1.0) / (1.0 + I.na[b]) + 1e-9 * uniform();
                        if (u > best) best = u, a = (int)b;
                    }
                }
                if (cfg.cfr_var)
                    for (size_t b = 0; b < m; b++) {
                        double q = I.qw > 0 ? I.qacc[b] / I.qw : 0.5;
                        I.s1[b] += q, I.s2[b] += q * q;
                    }
                I.n += 1, I.na[a] += 1;
            } else {
                double rr = uniform(), ac = 0;
                for (size_t b = 0; b < m; b++) {
                    ac += cfr_peff(cn[h], I, b);
                    if (ac >= rr) { a = (int)b; break; }
                }
            }
            h = cn[h].kids[a];
        }
    }
    // --cfr-reuse (Obscuro keeps its tree between moves): the previous decision's tree, kept after the move.
    std::vector<CNode> old_cn;
    std::vector<CIset> old_ci;
    std::vector<double> old_wk;
    size_t old_K = 0;
    int old_best = -1, old_decision = -1;
    double old_vstar = -1;  // our expected value at the previous root under its final strategies (Obscuro's v*)
    std::vector<double> old_val;  // memo: old node values under the old final strategies (-1 = not computed)
    double tree_value(const std::vector<CNode> &T, const std::vector<CIset> &S, int h, std::vector<double> &memo) {
        if (memo[h] >= 0) return memo[h];
        const CNode &N = T[h];
        double v = N.v;
        if (!N.term && !N.kids.empty() && N.iset >= 0) {
            const CIset &I = S[N.iset];
            v = 0;
            for (size_t a = 0; a < N.kids.size(); a++)
                if (I.cur[a] > 0) v += I.cur[a] * tree_value(T, S, N.kids[a], memo);
        }
        return memo[h] = v;
    }
    struct ROld { int g; double w; int ci; int r; };  // old node, old reach, old opponent set above it, reply index
    double old_gift(int ciset, int r) {  // the opponent's mistake at its old reply (Obscuro's gift, one level)
        const CIset &I = old_ci[ciset];
        if (I.qw <= 0) return 0.0;
        double best = 0;
        for (size_t b = 0; b < I.acts.size(); b++) best = std::max(best, I.qacc[b] / I.qw);
        return std::max(0.0, best - I.qacc[r] / I.qw);
    }
    long cfr_copied = 0;
    static U64 pieces_key(const Board &b) {
        U64 h = 0;
        for (int c = 0; c < 2; c++)
            for (int t = 0; t < 6; t++) h = cmix(h, b.pcs[c][t]);
        return h;
    }
    // Copy the old subtree below old node o into the new node h (already in cn, keys set): its information set
    // gets the old set's regrets and current strategy when it is new here (warm start); children recursively.
    void cfr_copy_into(int h, int o) {
        const CNode &O = old_cn[o];
        if (O.term || O.kids.empty() || O.iset < 0 || (int)cn.size() >= cfg.cfr_max_nodes) return;
        const CIset &OI = old_ci[O.iset];
        int s = cn[h].b.side;
        U64 mh = 0;
        for (Move m : OI.acts) mh = cmix(mh, m);
        U64 key = cmix(cmix(s == us ? cn[h].ku : cn[h].kt, (U64)s + 7), mh);
        bool fresh = ci_index.find(key) == ci_index.end();
        int I = cfr_iset_for(h, OI.acts, key);
        if (fresh) ci[I].cur = OI.cur, ci[I].reg = OI.reg, ci[I].pri = OI.pri, ci[I].psum = OI.psum, ci[I].pcnt = OI.pcnt;
        std::vector<int> kids;
        for (size_t a = 0; a < OI.acts.size(); a++) kids.push_back(cfr_copy(O.kids[a], cn[h], OI.acts[a], s));
        cn[h].kids = kids;
        cn[h].iset = I;
        cfr_om_fill(h);
    }
    int cfr_copy(int o, const CNode &parent, Move m, int mover) {
        CNode c;
        const CNode &O = old_cn[o];
        c.b = O.b, c.mv = O.mv, c.term = O.term, c.v = O.v;
        c.ku = cmix(cmix(parent.ku, mover == us ? (U64)m + 1 : 0), O.term ? 0 : std::hash<std::string>{}(c.b.observation(us)));
        c.kt = cmix(cmix(parent.kt, mover == them ? (U64)m + 1 : 0), O.term ? 0 : std::hash<std::string>{}(c.b.observation(them)));
        cn.push_back(std::move(c));
        int h = (int)cn.size() - 1;
        cfr_copied++;
        cfr_copy_into(h, o);
        return h;
    }
    Move cfr_search(double budget, double t0, const Board &ref, const Move *mv, int n) {
        cn.clear(), ci.clear(), ci_index.clear(), cfr_wk.clear(), cfr_nodes = 0, cfr_sf_calls = 0;
        cn.reserve(std::min(cfg.cfr_max_nodes + 4096, 2000000));
        // Root boards: systematic draw by weight, duplicates merged.
        auto pool = systematic_pool((uint64_t)(uniform() * 9007199254740992.0), cfg.cfr_worlds);
        cn.push_back(CNode{});  // 0: unused chance root
        std::vector<Move> root_acts(mv, mv + n);
        CIset R;
        R.player = us;
        R.acts = root_acts;
        R.reg.assign(n, 0), R.cur.assign(n, 1.0 / n), R.ssum.assign(n, 0), R.racc.assign(n, 0), R.qacc.assign(n, 0), R.na.assign(n, 0);
        R.s1.assign(n, 1.0), R.s2.assign(n, 1.0);
        ci.push_back(R);
        for (auto &pw : pool) {
            CNode r;
            r.b = particles[pw.first].b;
            r.b.side = us;
            r.b.hash = r.b.compute_hash();
            r.ku = 1;
            r.kt = std::hash<std::string>{}(r.b.observation(them));
            cn.push_back(std::move(r));
            cfr_wk.push_back(pw.second);
        }
        // Tree reuse: old grandchildren (after an old root board, an old root action, an opponent reply) indexed by
        // their pieces. Under our actual move and consistent with our new view: warm starts for the same new boards.
        // Under our OTHER root actions: positions the opponent may not tell from ours (KLUSS order-2 nodes).
        std::unordered_map<U64, ROld> reuse_at;
        std::vector<ROld> reuse_decoys;
        cfr_copied = 0;
        bool reuse = cfg.cfr_reuse && !old_cn.empty() && old_decision + 1 == decisions && old_best >= 0;
        if (reuse) {
            old_val.assign(old_cn.size(), -1.0);
            Obs o(prev_view);
            // Every old root: the real ones (our infoset), and the old copies, so copies carry over several moves.
            for (size_t k = 0; k < old_wk.size(); k++) {
                const CNode &R0 = old_cn[1 + k];
                if (R0.kids.empty() || R0.iset < 0) continue;
                const CIset &OR = old_ci[R0.iset];
                for (size_t a = 0; a < R0.kids.size(); a++) {
                    const CNode &C = old_cn[R0.kids[a]];
                    if (C.term || C.kids.empty() || C.iset < 0) continue;
                    const CIset &CI = old_ci[C.iset];
                    for (size_t r = 0; r < C.kids.size(); r++) {
                        int g = C.kids[r];
                        if (old_cn[g].term) continue;
                        Board gb = old_cn[g].b;
                        if (k < old_K && (int)a == old_best) {
                            if (compatible(gb, o, us)) reuse_at.emplace(pieces_key(gb), ROld{g, 0.0, C.iset, (int)r});
                        } else if (cfg.cfr_reuse_dw > 0 && OR.cur[a] > 0 && CI.cur[r] > 0) {
                            reuse_decoys.push_back(ROld{g, old_wk[k] * OR.cur[a] * CI.cur[r], C.iset, (int)r});
                        }
                    }
                }
            }
        }
        if (cfg.cfr_uniform)  // --cfr-uniform (Obscuro): every distinct sampled board equally likely, no filter weights
            for (double &x : cfr_wk) x = 1.0;
        const size_t K = cfr_wk.size();  // real root boards: cn[1 .. K]
        // --cfr-decoys D (KLUSS-style, approximate): the opponent does not know where our unseen pieces are. Per real
        // board, up to D copies with one of our pieces the opponent cannot see moved (by one of its own moves) to
        // another square the opponent cannot see. Our play there is optimized separately (its own information sets);
        // the opponent's information set joins a copy with the real board whenever its view is the same, so its
        // strategy cannot rely on our true position. Copy weight: cfr_decoy_w * p_k / D.
        for (size_t k = 0; k < K && cfg.cfr_decoys > 0; k++) {
            const Board &w = cn[1 + k].b;
            U64 ov = w.visible_mask(them);
            Move om[256];
            int on = w.gen_moves(om);
            std::vector<Move> cand;
            for (int j = 0; j < on; j++) {
                int f = mfrom(om[j]), t = mto(om[j]);
                if ((ov & bit(f)) || (ov & bit(t)) || w.sq[t] >= 0 || mpromo(om[j])) continue;
                if (w.sq[f] % 6 == KING && std::abs(file_of(f) - file_of(t)) == 2) continue;  // no castling relocations
                cand.push_back(om[j]);
            }
            for (int d = 0; d < cfg.cfr_decoys && !cand.empty(); d++) {
                size_t pick = (size_t)(uniform() * cand.size()) % cand.size();
                Move m = cand[pick];
                cand.erase(cand.begin() + pick);
                CNode r;
                r.b = w;
                int f = mfrom(m), t = mto(m), pc = w.sq[f];
                r.b.remove(f);
                r.b.put(t, pc / 6, pc % 6);
                r.b.side = us;
                r.b.ep = -1;
                r.b.hash = r.b.compute_hash();
                if (r.b.king_exposed(us)) continue;  // the opponent would see an attacked king: not a lookalike
                r.ku = cmix(2 + k, (U64)m);
                r.kt = std::hash<std::string>{}(r.b.observation(them));
                cn.push_back(std::move(r));
                cfr_wk.push_back(cfg.cfr_decoy_w * cfr_wk[k] / cfg.cfr_decoys);
            }
        }
        std::vector<int> reuse_src(cfr_wk.size() + 1, -1);  // per root index (1-based): old node to copy below it
        std::vector<ROld> reuse_info(cfr_wk.size() + 1, ROld{-1, 0, -1, -1});
        if (!reuse_decoys.empty()) {
            // Only copies the opponent cannot tell from some real board (same view of the board for it). Total weight
            // cfr_reuse_dw relative to the real boards' total of 1, split by old reach.
            std::unordered_map<U64, int> real_kt;
            for (size_t k = 0; k < K; k++) real_kt[cn[1 + k].kt] = 1;
            std::sort(reuse_decoys.begin(), reuse_decoys.end(), [](auto &x, auto &y) { return x.w > y.w; });
            double realw = 0, dz = 0;
            for (size_t k = 0; k < K; k++) realw += cfr_wk[k];
            std::vector<ROld> keep;
            for (auto &d : reuse_decoys) {
                if ((int)keep.size() >= cfg.cfr_reuse_max) break;
                Board b = old_cn[d.g].b;
                b.side = us;
                if (!real_kt.count(std::hash<std::string>{}(b.observation(them)))) continue;
                keep.push_back(d), dz += d.w;
            }
            for (auto &d : keep) {
                CNode r;
                r.b = old_cn[d.g].b;
                r.ku = cmix(5, (U64)d.g);
                r.kt = std::hash<std::string>{}(r.b.observation(them));
                cn.push_back(std::move(r));
                cfr_wk.push_back(cfg.cfr_reuse_dw * realw * d.w / dz);
                reuse_src.push_back(d.g);
                reuse_info.push_back(d);
            }
        }
        reuse_src.resize(cfr_wk.size() + 1, -1);
        reuse_info.resize(cfr_wk.size() + 1, ROld{-1, 0, -1, -1});
        double wt = 0;
        for (double x : cfr_wk) wt += x;
        for (double &x : cfr_wk) x /= wt;
        for (size_t k = K; k < cfr_wk.size(); k++) {
            int h = 1 + (int)k;
            if (reuse_src[h] >= 0 && !old_cn[reuse_src[h]].kids.empty()) cfr_copy_into(h, reuse_src[h]);
            if (cn[h].kids.empty()) cfr_expand(h);
        }
        if (cfg.verbose && cfr_wk.size() > K) {  // how many copies the opponent cannot tell from their real board
            int same = 0;
            for (size_t k = K; k < cfr_wk.size(); k++)
                for (size_t j = 0; j < K; j++)
                    if (cn[1 + j].kt == cn[1 + k].kt) { same++; break; }
            fprintf(stderr, "cfr decoys: %zu real, %zu copies, %d look the same to the opponent\n", K, cfr_wk.size() - K, same);
        }
        for (size_t k = 0; k < K; k++) {  // expand every real root board for the root set's actions
            int h = 1 + (int)k;
            std::vector<int> kids;
            for (int a = 0; a < n; a++) {
                if (!own_move_ok(cn[h].b, mv[a])) {  // not available on this board: the referee's illegal-move loss
                    CNode c;
                    c.term = true, c.v = 0.0;
                    cn.push_back(c);
                    kids.push_back((int)cn.size() - 1);
                } else {
                    int oc = -1;
                    if (reuse) {
                        auto it = reuse_at.find(pieces_key(cn[h].b));
                        if (it != reuse_at.end() && old_cn[it->second.g].iset >= 0) {
                            const CIset &OI = old_ci[old_cn[it->second.g].iset];
                            for (size_t j = 0; j < OI.acts.size(); j++)
                                if (OI.acts[j] == mv[a]) { oc = old_cn[it->second.g].kids[j]; break; }
                        }
                    }
                    kids.push_back(oc >= 0 ? cfr_copy(oc, cn[h], mv[a], us) : cfr_new_child(cn[h], mv[a], us));
                }
            }
            cn[h].kids = kids;
            cn[h].iset = 0;
            cfr_sf_fill(h);
        }
        {  // start the root set on the move with the best expected leaf value
            int b = 0;
            double bv = -1, wt = 0;
            std::vector<double> rv(n, 0.0);
            for (size_t k = 0; k < K; k++) wt += cfr_wk[k];
            for (int a = 0; a < n; a++) {
                double v = 0;
                for (size_t k = 0; k < K; k++) v += cfr_wk[k] * cn[cn[1 + k].kids[a]].v;
                rv[a] = wt > 0 ? v / wt : 0.5;
                if (v > bv) bv = v, b = a;
            }
            std::fill(ci[0].cur.begin(), ci[0].cur.end(), 0.0);
            ci[0].cur[b] = 1.0;
            if (cfg.cfr_prior > 0) {  // --cfr-prior at the root: softmax of the belief-weighted child values
                double t = 0;
                ci[0].pri.assign(n, 0.0);
                for (int a = 0; a < n; a++) t += ci[0].pri[a] = std::exp((rv[a] - bv / std::max(wt, 1e-12)) / cfg.cfr_prior);
                for (int a = 0; a < n; a++) ci[0].pri[a] *= n / t;
            }
        }
        // --cfr-gadget (Obscuro's safe subgame solving: Resolve and Maxmargin, Burch et al. 2014, Moravcik et al. 2016;
        // Obscuro appendix C.1-C.3). Root boards are grouped into the opponent's information sets J (same view of the
        // board for it). Each J has an alternate value for the opponent: what it got under the previous decision's
        // strategies (reused positions; minus its gift, the value its old reply gave up) or, for new positions,
        // 1 - min(our leaf value, v*). Resolve: per J the opponent chooses to enter the subgame or take its alternate
        // value; the chance prior over J is Obscuro's 1/2 (P(J) + 1/m) (P = our belief mass in J, where Obscuro uses
        // the opponent's blueprint reach). Maxmargin: the opponent chooses J to maximize its margin over the alternate
        // value. Mixed as in Obscuro: p_max = max_J P(enter J); weight of J = p_max a(J) enter(J) + (1 - p_max) mm(J).
        // Active only with a previous tree (--cfr-reuse) and from the second decision on.
        const size_t NR = cfr_wk.size();
        bool gadget = cfg.cfr_gadget && reuse && old_vstar >= 0;
        std::vector<int> jof(NR, 0);
        std::vector<double> PJ, altJ, alphaJ, en, rin, rout, mm, mmr;
        double pmax = 1.0;
        if (gadget) {
            std::unordered_map<U64, int> jix;
            for (size_t k = 0; k < NR; k++) {
                auto it = jix.find(cn[1 + k].kt);
                if (it == jix.end()) jix[cn[1 + k].kt] = (int)PJ.size(), jof[k] = (int)PJ.size(), PJ.push_back(0), altJ.push_back(0);
                else jof[k] = it->second;
            }
            for (size_t k = 0; k < NR; k++) {
                int h = 1 + (int)k;
                ROld ri = reuse_info[h];
                if (ri.g < 0 && k < K) {
                    auto it = reuse_at.find(pieces_key(cn[h].b));
                    if (it != reuse_at.end()) ri = it->second;
                }
                double alt;
                if (ri.g >= 0) alt = (1.0 - tree_value(old_cn, old_ci, ri.g, old_val)) - (ri.ci >= 0 ? old_gift(ri.ci, ri.r) : 0.0);
                else alt = 1.0 - std::min(cfr_leaf(cn[h].b), old_vstar);
                PJ[jof[k]] += cfr_wk[k], altJ[jof[k]] += cfr_wk[k] * alt;
            }
            size_t m = PJ.size();
            for (size_t j = 0; j < m; j++) altJ[j] /= std::max(1e-12, PJ[j]), alphaJ.push_back(0.5 * (PJ[j] + 1.0 / m));
            en.assign(m, 1.0), rin.assign(m, 0.0), rout.assign(m, 0.0), mm.assign(m, 1.0 / m), mmr.assign(m, 0.0);
        }
        auto gadget_weights = [&](bool ours) {
            cfr_rw.assign(NR, 0.0);
            for (size_t k = 0; k < NR; k++) {
                int j = jof[k];
                double wj = ours ? pmax * alphaJ[j] * en[j] + (1.0 - pmax) * mm[j] : pmax * alphaJ[j] + (1.0 - pmax) * mm[j];
                cfr_rw[k] = wj * cfr_wk[k] / std::max(1e-12, PJ[j]);
            }
        };
        double cfrac = cfg.cfr_frac - (cfg.cfr_verify > 0 && cfg.cfr_sf && g_sf && g_sf->ok ? cfg.cfr_verify_share : 0.0);
        double stop = t0 + budget * cfrac, half = t0 + budget * cfrac * 0.5;
        long iters = 0;
        std::vector<char> stable;  // root actions in the current strategy's support at every iteration since half time
        int ext_left = cfg.time_ext > 0 ? cfg.time_ext_n : 0;
        for (;;) {
        while (now_s() < stop) {
            if ((int)cn.size() < cfg.cfr_max_nodes)
                for (int e = 0; e < cfg.cfr_expand; e++) cfr_expand_step(e % 2 == 0 ? us : them);
            iters++;
            if (gadget) {
                pmax = *std::max_element(en.begin(), en.end());
                gadget_weights(true);
            } else cfr_rw.clear();
            cfr_iteration(us, (double)iters);
            if (gadget) {
                size_t m = PJ.size();
                std::vector<double> uJ(m, 0.0);  // opponent's value of entering J under the current strategies
                for (size_t k = 0; k < NR; k++) uJ[jof[k]] += cfr_wk[k] * (1.0 - cfr_rv[k]);
                double mbar = 0;
                for (size_t j = 0; j < m; j++) uJ[j] /= std::max(1e-12, PJ[j]), mbar += mm[j] * (uJ[j] - altJ[j]);
                double mtot = 0;
                for (size_t j = 0; j < m; j++) {
                    double ue = en[j] * uJ[j] + (1.0 - en[j]) * altJ[j];  // Resolve: enter vs exit, regret matching+
                    rin[j] = std::max(0.0, rin[j] + uJ[j] - ue), rout[j] = std::max(0.0, rout[j] + altJ[j] - ue);
                    if (rin[j] + rout[j] > 0) en[j] = rin[j] / (rin[j] + rout[j]);
                    mmr[j] = std::max(0.0, mmr[j] + (uJ[j] - altJ[j]) - mbar);  // Maxmargin: choose J
                    mtot += mmr[j];
                }
                if (mtot > 0)
                    for (size_t j = 0; j < m; j++) mm[j] = mmr[j] / mtot;
                gadget_weights(false);
            }
            cfr_iteration(them, (double)iters);
            if (now_s() >= half) {
                if (stable.empty())
                    for (int a = 0; a < n; a++) stable.push_back(ci[0].cur[a] > 0);
                else
                    for (int a = 0; a < n; a++) stable[a] = stable[a] && ci[0].cur[a] > 0;
            }
        }
        // --time-ext F: unstable-search extension (Baier & Winands 2016 for MCTS: keep searching while the move about
        // to be played is not the best-valued one). Unstable: the picked strategy's top move differs from the highest
        // action value (or, with --time-ext-eps e, the top two action values are within e). Each extension adds
        // F x this move's CFR budget, at most --time-ext-n per move, never taking the clock below --time-floor.
        if (ext_left <= 0 || ci[0].qw <= 0) break;
        {
            const CIset &R0 = ci[0];
            const std::vector<double> &pv = cfg.cfr_pick == 0 ? R0.ssum : R0.cur;
            int bp = 0, q1 = 0, q2 = -1;
            for (int a = 1; a < n; a++) if (pv[a] > pv[bp]) bp = a;
            for (int a = 1; a < n; a++) if (R0.qacc[a] > R0.qacc[q1]) q1 = a;
            for (int a = 0; a < n; a++) if (a != q1 && (q2 < 0 || R0.qacc[a] > R0.qacc[q2])) q2 = a;
            bool unstable = cfg.time_ext_eps > 0 ? (q2 >= 0 && (R0.qacc[q1] - R0.qacc[q2]) / R0.qw < cfg.time_ext_eps) : bp != q1;
            double ext = budget * cfrac * cfg.time_ext;
            if (!unstable || clock_left - (now_s() - t0) - ext < cfg.time_floor) break;
            stop = now_s() + ext, ext_left--, time_exts++;
        }
        }
        const CIset &RI = ci[0];
        int best = 0;
        // --cfr-pick: 0 argmax of the average strategy; 1 argmax of the last iterate (Obscuro plays the last iterate);
        // 2 Obscuro's purification: the last iterate restricted to its top action plus at most two other actions that
        // stayed in the support since half time (mass of the rest moved to the top action), then sampled.
        const std::vector<double> &pick = cfg.cfr_pick == 0 ? RI.ssum : RI.cur;
        for (int a = 1; a < n; a++)
            if (pick[a] > pick[best]) best = a;
        // Obscuro mixes only when its solve is safe (Resolve's opponent enters nowhere); without the gadget, always.
        if (cfg.cfr_pick == 2 && !stable.empty() && (!gadget || pmax <= 1e-9)) {
            std::vector<int> ord;
            for (int a = 0; a < n; a++)
                if (a != best && stable[a] && RI.cur[a] > 0) ord.push_back(a);
            std::sort(ord.begin(), ord.end(), [&](int x, int y) { return RI.cur[x] > RI.cur[y]; });
            if (ord.size() > 2) ord.resize(2);
            double tot = RI.cur[best];
            for (int a : ord) tot += RI.cur[a];
            double r = uniform() * 1.0, acc = 1.0 - (tot - RI.cur[best]);  // the top action keeps every other mass
            if (r >= acc)
                for (int a : ord) {
                    acc += RI.cur[a];
                    if (r < acc) { best = a; break; }
                }
        }
        // --cfr-verify D (ZS21 / Obscuro clones: depth-1 leaves misrank forcing lines): the moves whose action value is
        // within eps of the chosen move's (at most 4) are re-scored by Stockfish depth D on the heaviest real root boards,
        // belief-weighted; a move unavailable on a board scores 0 there. The best re-scored move is played.
        if (cfg.cfr_verify > 0 && cfg.cfr_sf && g_sf && g_sf->ok && RI.qw > 0) {
            double qb = RI.qacc[best] / RI.qw;
            std::vector<int> cand;
            for (int a = 0; a < n; a++)
                if (RI.qacc[a] / RI.qw >= qb - cfg.cfr_verify_eps) cand.push_back(a);
            std::sort(cand.begin(), cand.end(), [&](int x, int y) { return x == best || (y != best && RI.qacc[x] > RI.qacc[y]); });
            if (cand.size() > 4) cand.resize(4);  // the chosen move first, then the highest action values
            if (cand.size() >= 2) {
                std::vector<size_t> ord;
                for (size_t k = 0; k < K; k++) ord.push_back(k);
                std::sort(ord.begin(), ord.end(), [&](size_t x, size_t y) { return cfr_wk[x] > cfr_wk[y]; });
                if ((int)ord.size() > cfg.cfr_verify_boards) ord.resize(cfg.cfr_verify_boards);
                double vend = t0 + budget * cfg.cfr_frac;
                std::vector<double> vs(cand.size(), 0.0);
                double ws = 0;
                for (size_t j = 0; j < ord.size(); j++) {
                    size_t k = ord[j];
                    int left = (int)((vend - now_s()) * 1000);
                    if (left < 20) break;
                    const Board &w = cn[1 + k].b;
                    std::vector<std::pair<std::string, int>> out;
                    if (!g_sf->score_all_cp(w, cfg.cfr_verify, std::max(20, left / (int)(ord.size() - j)), out)) break;
                    for (size_t c = 0; c < cand.size(); c++) {
                        int a = cand[c];
                        double v = cn[cn[1 + k].kids[a]].v;  // the CFR child value if Stockfish does not list the move
                        if (!own_move_ok(w, mv[a])) v = 0.0;
                        else {
                            std::string u = move_uci(mv[a]);
                            for (auto &e : out)
                                if (e.first == u) { v = to_prob(e.second); break; }
                        }
                        vs[c] += cfr_wk[k] * v;
                    }
                    ws += cfr_wk[k];
                }
                if (ws > 0) {
                    size_t bc = 0;  // cand[0] is the chosen move; another must beat it by the margin
                    for (size_t c = 1; c < cand.size(); c++)
                        if (vs[c] > vs[bc] && (bc != 0 || vs[c] > vs[0] + cfg.cfr_verify_margin * ws)) bc = c;
                    if (cfg.verbose && cand[bc] != best) fprintf(stderr, "cfr verify: %s -> %s (%.3f vs %.3f)\n", move_uci(mv[best]).c_str(), move_uci(mv[cand[bc]]).c_str(), vs[0] / ws, vs[bc] / ws);
                    best = cand[bc];
                }
            }
        }
        // --cfr-mix-eps: mild randomized play. Sample among the moves in the picked strategy's support whose action value
        // (Q, win probability) is within eps of the chosen move's, proportional to the picked strategy.
        if (cfg.cfr_mix_eps > 0 && cfg.cfr_pick != 2 && RI.qw > 0) {
            double qb = RI.qacc[best] / RI.qw, tot = 0;
            std::vector<double> w(n, 0.0);
            for (int a = 0; a < n; a++)
                if (pick[a] > 0 && RI.qacc[a] / RI.qw >= qb - cfg.cfr_mix_eps) w[a] = pick[a], tot += pick[a];
            if (tot > 0) {
                double r = uniform() * tot;
                for (int a = 0; a < n; a++)
                    if (w[a] > 0 && (r -= w[a]) < 0) {
                        if (cfg.verbose && a != best) fprintf(stderr, "cfr mix: %s -> %s (q %.3f vs %.3f)\n", move_uci(mv[best]).c_str(), move_uci(mv[a]).c_str(), qb, RI.qacc[a] / RI.qw);
                        best = a;
                        break;
                    }
            }
        }
        // c10's root layers, which the CFR path otherwise skips (it sees only its sampled boards).
        // --cfr-safe tau: exact risk that the move is unavailable or leaves our king capturable, over up to 30,000
        // particles (as c10). If the chosen move's risk exceeds the lowest by more than tau, play the move with the best
        // action value among those within tau of the lowest.
        auto qv = [&](int a) { return RI.qw > 0 ? RI.qacc[a] / RI.qw : pick[a]; };
        std::vector<double> risk;   // per root move, over up to 30,000 particles (--cfr-safe, --cfr-rcal-b, --cfr-qsafe/qpen)
        std::vector<double> qrisk;  // the same particles: our queen left en prise to a piece on a square we cannot see now
        bool use_q = cfg.cfr_qsafe >= 0 || cfg.cfr_qpen > 0 || cfg.cfr_ppen > 0;
        // Queen en prise on board c after our move m (from w): attacked from a fog square by a pawn, knight, bishop or
        // rook, or by anything while undefended; weighted by the share of the queen the move's own capture does not
        // pay for. Attackers on squares we see are on every sampled board, so the search already prices them.
        U64 fog = use_q ? ~Obs(prev_view).vis : 0;
        // A queen this move creates by promotion puts only the pawn at stake; en passant gains a pawn (Oct 25 review).
        auto qloss = [&](const Board &w, const Board &c, Move m) {
            int victim = w.sq[mto(m)];
            int gain = victim >= 0 ? (victim / 6 == them ? PIECE_VALUE[victim % 6] : 0) : (w.is_capture(m) ? PIECE_VALUE[PAWN] : 0);
            double worst = 0;
            for (U64 q = c.pcs[us][QUEEN]; q;) {
                int s = pop_lsb(q);
                U64 hid = c.attackers(s, them) & fog;
                if (!hid) continue;
                bool cheap = false;
                for (U64 x = hid; x;) cheap |= c.sq[pop_lsb(x)] % 6 < QUEEN;
                if (!cheap && c.attackers(s, us)) continue;
                int stake = mpromo(m) == QUEEN && s == mto(m) ? PIECE_VALUE[PAWN] : PIECE_VALUE[QUEEN];
                worst = std::max(worst, std::max(0, stake - gain) / (double)PIECE_VALUE[QUEEN]);
            }
            // --cfr-ppen (Oct 25: every piece, not only the queen; 14 of v3's last 15 losses moved a piece onto a
            // square an unseen piece covered): the moved piece's net loss by static exchange on its square, them first,
            // when a piece on a fog square attacks it. A queen made by promotion stakes the pawn; king moves carry none.
            if (cfg.cfr_ppen > 0) {
                int s = mto(m), p = c.sq[s] % 6;
                if (p != KING && (c.attackers(s, them) & fog)) {
                    int v0 = mpromo(m) ? PIECE_VALUE[PAWN] : PIECE_VALUE[p];
                    worst = std::max(worst, std::max(0, see_on(c, s, them, v0) - gain) / (double)PIECE_VALUE[QUEEN]);
                }
            }
            return worst;
        };
        if (cfg.cfr_safe >= 0 || cfg.cfr_rcal_b > 0 || use_q) {
            risk.assign(n, 0.0);
            if (use_q) qrisk.assign(n, 0.0);
            double rw = 0;
            size_t step = std::max<size_t>(1, particles.size() / 30000);
            for (size_t k = 0; k < particles.size(); k += step) {
                Board w = particles[k].b;
                w.side = us;
                double wt = particles[k].w;
                int ek = w.king_sq(them);
                rw += wt;
                for (int i = 0; i < n; i++) {
                    if (!own_move_ok(w, mv[i])) { risk[i] += wt; continue; }
                    if (ek >= 0 && mto(mv[i]) == ek) continue;  // takes their king: won, no risk (Oct 25 review)
                    Board c = w;
                    c.make(mv[i]);
                    if (c.king_exposed(us)) risk[i] += wt;
                    else if (use_q) qrisk[i] += wt * qloss(w, c, mv[i]);
                }
            }
            if (rw > 0) {
                for (double &x : risk) x /= rw;
                for (double &x : qrisk) x /= rw;
            } else
                risk.clear(), qrisk.clear();
        }
        if (cfg.cfr_safe >= 0 && !risk.empty()) {
            double rmin = 1e9;
            for (int i = 0; i < n; i++) rmin = std::min(rmin, risk[i]);
            if (risk[best] > rmin + cfg.cfr_safe) {
                int b2 = -1;
                for (int i = 0; i < n; i++)
                    if (risk[i] <= rmin + cfg.cfr_safe && (b2 < 0 || qv(i) > qv(b2))) b2 = i;
                if (cfg.verbose) fprintf(stderr, "cfr safe: %s (risk %.3f) -> %s (risk %.3f)\n", move_uci(mv[best]).c_str(), risk[best], move_uci(mv[b2]).c_str(), risk[b2]);
                best = b2;
            }
        }
        // --cfr-qsafe tau / --cfr-qpen k (Oct 25: queen safety from the full belief; our queen moved onto a square
        // an unseen piece covers is the largest arena loss class, and those guards are often missing from the search's
        // sampled boards). Only moves whose king risk is no worse than the current choice's are candidates.
        // qsafe: as --cfr-safe, the best action value among moves within tau of the lowest queen risk.
        // qpen: the move maximising action value - k x queen risk among those with less queen risk than the choice.
        // The repetition re-pick below then only picks among moves that pass this layer (qok).
        std::vector<char> qok;
        if (!qrisk.empty()) {
            static const bool q_dbg = getenv("FOW_QDEBUG") != nullptr;  // tools/rx_qsafe_probe.py
            if (q_dbg) {
                fprintf(stderr, "QB %s\n", move_uci(mv[best]).c_str());
                for (int i = 0; i < n; i++) fprintf(stderr, "QR %s %.6f %.6f %.6f\n", move_uci(mv[i]).c_str(), qrisk[i], qv(i), risk[i]);
            }
            double rb = risk[best];
            int b2 = best;
            double qcap;
            if (cfg.cfr_qsafe >= 0) {
                double qmin = 1e9;
                for (int i = 0; i < n; i++)
                    if (risk[i] <= rb) qmin = std::min(qmin, qrisk[i]);
                qcap = qmin + cfg.cfr_qsafe;
                if (qrisk[best] > qcap) {
                    b2 = -1;
                    for (int i = 0; i < n; i++)
                        if (risk[i] <= rb && qrisk[i] <= qcap && (b2 < 0 || qv(i) > qv(b2))) b2 = i;
                }
            } else {
                double kq = cfg.cfr_ppen > 0 ? cfg.cfr_ppen : cfg.cfr_qpen;
                auto s = [&](int i) { return qv(i) - kq * qrisk[i]; };
                for (int i = 0; i < n; i++)
                    if (risk[i] <= rb && qrisk[i] < qrisk[best] && s(i) > s(b2)) b2 = i;
                qcap = qrisk[b2];
            }
            if (b2 != best) {
                if (cfg.verbose) fprintf(stderr, "cfr queen: %s (qrisk %.3f, q %.3f) -> %s (qrisk %.3f, q %.3f)\n", move_uci(mv[best]).c_str(), qrisk[best], qv(best), move_uci(mv[b2]).c_str(), qrisk[b2], qv(b2));
                best = b2;
            }
            qok.assign(n, 0);
            for (int i = 0; i < n; i++) qok[i] = risk[i] <= rb && qrisk[i] <= qcap;
        }
        // --cfr-rcal-b b (--cfr-rcal-a a): the belief under-states small king risks 3-30x (Oct 23 king-risk gate on dev4:
        // moves it calls 0.4% risky lose 6.4% of the time; zero risk is truly zero). With a move's all-particle risk r
        // recalibrated as f(r) = sigmoid(a + b logit r) (Platt, fit on dev4 dumps at world-temp 1.5), its action value
        // becomes q (1 - f(r)) / (1 - r). Only a risk penalty moves the choice: the chosen move is replaced by the best
        // re-scored move among those with a smaller penalty, when that one re-scores higher.
        if (cfg.cfr_rcal_b > 0 && !risk.empty() && RI.qw > 0) {
            auto f = [&](double r) {
                if (r <= 0 || r >= 1) return r <= 0 ? 0.0 : 1.0;
                return 1.0 / (1.0 + std::exp(-(cfg.cfr_rcal_a + cfg.cfr_rcal_b * std::log(r / (1 - r)))));
            };
            auto adj = [&](int a) { return risk[a] >= 1 ? 0.0 : qv(a) * (1 - f(risk[a])) / (1 - risk[a]); };
            double pb = qv(best) - adj(best);
            int b2 = best;
            for (int a = 0; a < n; a++)
                if (qv(a) - adj(a) < pb && adj(a) > adj(b2)) b2 = a;
            if (b2 != best) {
                if (cfg.verbose) fprintf(stderr, "cfr rcal: %s (risk %.4f, q %.3f -> %.3f) -> %s (risk %.4f, q %.3f -> %.3f)\n", move_uci(mv[best]).c_str(), risk[best], qv(best), adj(best), move_uci(mv[b2]).c_str(), risk[b2], qv(b2), adj(b2));
                best = b2;
            }
        }
        // --cfr-rep: if the chosen move repeats our own configuration, pull repeated moves' action values toward a draw
        // (c10's rule, weight min(0.9, rep_weight * count)) and play the best of the moves in the picked support.
        // --cfr-rep 2 (Oct 24: a +0.87 position vs HYPOTHERMIA drawn by threefold, every supported move repeated): when
        // the chosen move repeats, the re-pick also considers moves outside the support whose action value is within
        // --cfr-rep-eps of the chosen move's. (A first version also let a repeating move replace a non-repeating choice
        // when behind; it repeated our own configuration on 13% of moves vs v1's 2% and scored ~0.38 vs v1: removed.)
        if (cfg.cfr_rep && RI.qw > 0) {
            auto adjq = [&](int a) {
                Board c = ref;
                c.make(mv[a]);
                auto it = own_history.find(own_key(c));
                if (it == own_history.end()) return qv(a);
                double w = std::min(0.9, cfg.rep_weight * it->second);
                return 0.5 * w + qv(a) * (1 - w);
            };
            if (cfg.cfr_rep == 2) {
                bool rep_best = adjq(best) != qv(best);
                double qb = qv(best);
                int b2 = best;
                for (int a = 0; a < n; a++)
                    if (rep_best && (qok.empty() || qok[a]) && qv(a) >= qb - cfg.cfr_rep_eps && adjq(a) > adjq(b2)) b2 = a;
                if (cfg.verbose && b2 != best) fprintf(stderr, "cfr rep2: %s (q %.3f, adj %.3f) -> %s (q %.3f, adj %.3f)\n", move_uci(mv[best]).c_str(), qb, adjq(best), move_uci(mv[b2]).c_str(), qv(b2), adjq(b2));
                best = b2;
            } else if (adjq(best) != qv(best)) {
                int b2 = best;
                for (int a = 0; a < n; a++)
                    if (pick[a] > 0 && (qok.empty() || qok[a]) && adjq(a) > adjq(b2)) b2 = a;
                if (cfg.verbose && b2 != best) fprintf(stderr, "cfr rep: %s -> %s\n", move_uci(mv[best]).c_str(), move_uci(mv[b2]).c_str());
                best = b2;
            }
        }
        if (cfg.verbose)
            fprintf(stderr, "cfr: %ld iters, %zu nodes, %zu isets, %ld leaf nodes searched, %ld sf calls, %ld nodes reused, %zu roots, gadget %d (%zu J, pmax %.2f), best %s p=%.3f\n", iters, cn.size(), ci.size(), cfr_nodes, cfr_sf_calls, cfr_copied, cfr_wk.size(), (int)gadget, PJ.size(), pmax,
                    move_uci(mv[best]).c_str(), [&] { double s = 0; for (double x : RI.ssum) s += x; return s > 0 ? RI.ssum[best] / s : 0.0; }());
        if (trace_f) {
            double s = 0;
            for (double x : RI.ssum) s += x;
            fprintf(trace_f, "{\"trace\":%d,\"n\":%d,\"search\":\"cfr\",\"iters\":%ld,\"nodes\":%zu,\"isets\":%zu,\"chosen\":\"%s\",\"budget_s\":%.4f,\"total_s\":%.4f,\"moves\":[",
                    decisions + 1, n, iters, cn.size(), ci.size(), move_uci(mv[best]).c_str(), budget, now_s() - t0);
            for (int a = 0; a < n; a++)
                fprintf(trace_f, "%s{\"uci\":\"%s\",\"p1\":%.9g,\"evaluated\":true,\"eligible\":true,\"sel\":%.9g,\"fgap\":-1}", a ? "," : "", move_uci(mv[a]).c_str(),
                        RI.qw > 0 ? RI.qacc[a] / RI.qw : -1.0, s > 0 ? RI.ssum[a] / s : 0.0);
            fprintf(trace_f, "]}\n");
            fflush(trace_f);
        }
        last_p1 = last_dp = last_bl = last_ro = move_uci(mv[best]);
        Board c = ref;
        c.make(mv[best]);
        own_history[own_key(c)]++;
        if (cfg.cfr_reuse) {
            std::vector<double> memo(cn.size(), -1.0);
            double vs = 0, ws = 0;
            for (size_t k = 0; k < K; k++) vs += cfr_wk[k] * tree_value(cn, ci, 1 + (int)k, memo), ws += cfr_wk[k];
            old_vstar = ws > 0 ? vs / ws : -1;
            old_cn = std::move(cn), old_ci = std::move(ci), old_wk = cfr_wk;
            old_K = K, old_best = best, old_decision = decisions;
            cn.clear(), ci.clear(), ci_index.clear();
        } else cn.clear(), cn.shrink_to_fit(), ci.clear(), ci_index.clear();
        return mv[best];
    }

    // Plan A (--lb): reweight the particles toward the learned king/queen marginals for this decision only. For one
    // enemy king, w_p *= q_net(king square of p) / q_filter(that square) moves the king marginal exactly to q_net's;
    // queens use the same per-square ratio (approximate when several queens are hidden). Exponents --lb-king/--lb-queen.
    double lb_king_shift = 0;  // diagnostic: total variation between filter and corrected king marginals
    void lb_apply() {
        std::vector<float> f;
        policy_features(f);
        Obs o(prev_view);
        auto x = exact_enemy_marginals(particles, us, ~o.vis);
        for (int i = 0; i < 384; i++) f[768 + i] = (float)x[i];
        double q[64 * 7];
        g_lb->probs(f, q);
        lb_king_shift = 0;
        for (int ms = 0; ms < 64; ms++)
            if (f[1152 + ms] == 1.0f) lb_king_shift += 0.5 * std::abs(q[ms * 7 + 6] - x[5 * 64 + ms]);
        double before = 0, after = 0;
        for (auto &p : particles) {
            before += p.w;
            double r = 1.0;
            auto factor = [&](int sq, int t, double beta) {
                int ms = us == WHITE ? sq : sq ^ 56;
                if (beta <= 0 || f[1152 + ms] != 1.0f || x[t * 64 + ms] <= 0) return;
                r *= std::pow(q[ms * 7 + t + 1] / x[t * 64 + ms], beta);
            };
            int ks = p.b.king_sq(them);
            if (ks >= 0) factor(ks, KING, cfg.lb_king);
            for (U64 qb = p.b.pcs[them][QUEEN]; qb;) factor(pop_lsb(qb), QUEEN, cfg.lb_queen);
            // --lb-other: the model's knight, bishop and rook marginals too (the belief's largest errors in decisive
            // decisions are knights 2.2x and bishops 1.6x; docs/RETRO_CATALOGUE_OCT22.md D03). Per-square ratios,
            // clamped, since several pieces multiply.
            if (cfg.lb_other > 0)
                for (int t : {KNIGHT, BISHOP, ROOK})
                    for (U64 bb = p.b.pcs[them][t]; bb;) {
                        int sq = pop_lsb(bb), ms = us == WHITE ? sq : sq ^ 56;
                        if (f[1152 + ms] != 1.0f || x[t * 64 + ms] <= 0) continue;
                        double ratio = std::min(10.0, std::max(0.1, q[ms * 7 + t + 1] / x[t * 64 + ms]));
                        r *= std::pow(ratio, cfg.lb_other);
                    }
            p.w *= r;
            after += p.w;
        }
        if (after > 0)
            for (auto &p : particles) p.w *= before / after;
    }

    Move decide(double budget, double t0) {
        if (!g_lb || particles.empty()) return decide_core(budget, t0);
        std::vector<double> saved(particles.size());
        for (size_t k = 0; k < particles.size(); k++) saved[k] = particles[k].w;
        lb_apply();
        Move m = decide_core(budget, t0);
        for (size_t k = 0; k < particles.size(); k++) particles[k].w = saved[k];
        return m;
    }

    Move decide_core(double budget, double t0) {
        last_p1 = last_dp = last_bl = last_ro = "-";
        last_sfx = 0;
        // A Stockfish that failed earlier (logged on stderr) gets a fresh process, at most 3 per game,
        // using at most half of this move's remaining time (deferred to a later move if that is < 100 ms).
        if (g_sf && !g_sf->ok && g_sf->restarts < 3) {
            int limit = std::min(3000, (int)((t0 + budget - now_s()) * 500));
            if (limit >= 100) g_sf->restart(limit);
        }
        if (cfg.white_book && us == WHITE && decisions == 0) return uniform() < 0.5 ? parse_uci("d2d4") : parse_uci("c2c4");
        // Our move set is determined by our observation up to hidden rule state (review 142): boards can
        // differ in en passant, so candidates are the first board's moves plus every en passant capture some
        // board allows. Per board, a move it does not allow scores as the referee's illegal-move loss.
        Board ref = particles[0].b;
        ref.side = us;
        Move mv[256];
        int n = ref.gen_moves(mv);
        {
            U64 eps = 0;
            for (auto &p : particles)
                if (p.b.ep >= 0) eps |= bit(p.b.ep);
            while (eps) {
                Board e = ref;
                e.ep = pop_lsb(eps);
                Move em[256];
                int en = e.gen_moves(em);
                for (int j = 0; j < en && n < 256; j++)
                    if (std::find(mv, mv + n, em[j]) == mv + n) mv[n++] = em[j];
            }
        }
        if (n == 0) return mk(0, 0);
        auto avail = [&](const Board &w, int i) { return own_move_ok(w, mv[i]); };
        const int move_no = decisions + 1;
        const double hcv = cfg.hc_phase[0] < 0 ? cfg.hidden_check : cfg.hc_phase[move_no <= 8 ? 0 : move_no <= 20 ? 1 : 2];
        own_rights = ref.castle;
        if (cfg.search_mode == 1) return pomcp(budget, t0, ref, mv, n);
        if (cfg.search_mode == 2) return cfr_search(budget, t0, ref, mv, n);
        std::vector<double> sum(n, 0.0), wsum(n, 0.0), imm(n, 0.0);
        std::vector<char> deepened(n, 0);  // exporter: candidate value from the deepened pass
        // Probability that each move leaves our king capturable: every particle up to 30,000,
        // otherwise an evenly spaced subset of about 30,000 (e.g. every third of 100,000).
        std::vector<double> risk(n, 0.0), qrisk(n, 0.0);  // qrisk: our queen capturable after the move
        std::vector<double> qpen(n, 0.0);  // queen hidden-risk penalty (--queen-k)
        dec_risk = false;
        dec_moves.assign(mv, mv + n);
        dec_threat.assign(n, -1.0);
        dec_examined = 0;
        if (cfg.exact_risk) {
            double rw = 0;
            size_t step = std::max<size_t>(1, particles.size() / 30000);
            for (size_t k = 0; k < particles.size(); k += step) {
                Board w = particles[k].b;
                w.side = us;
                double wt = particles[k].w;
                rw += wt;
                dec_examined++;
                for (int i = 0; i < n; i++) {
                    if (!avail(w, i)) {  // illegal on this board: the referee scores it as a loss
                        risk[i] += wt;
                        continue;
                    }
                    Board c = w;
                    c.make(mv[i]);
                    if (c.king_exposed(us)) {
                        risk[i] += wt;
                        continue;
                    }
                    if (cfg.queen_k > 0) {
                        U64 q = c.pcs[us][QUEEN];
                        while (q)
                            if (c.attackers(pop_lsb(q), them)) {
                                qrisk[i] += wt;
                                break;
                            }
                    }
                }
            }
            if (rw > 0)
                for (int i = 0; i < n; i++) risk[i] /= rw, qrisk[i] /= rw;
            // Queen hidden-risk as a penalty in expected-score units, scaled by the material at
            // stake: a queen trade costs nothing, a queen grabbing a pawn risks almost all of it.
            // (Our search and Stockfish see a hidden defender only on boards that contain it.)
            if (cfg.queen_k > 0)
                for (int i = 0; i < n; i++) {
                    int victim = ref.sq[mto(mv[i])];
                    int gain = victim >= 0 && victim / 6 == them ? PIECE_VALUE[victim % 6] : 0;
                    qpen[i] = cfg.queen_k * qrisk[i] * std::max(0, 900 - gain) / 900.0;
                }
            // Measured in our games: a nonzero belief risk is far below the real frequency
            // (an opponent creates hidden attacks more often than the prior expects), while
            // zero stays reliable. Recalibrate on the log-odds scale, keeping zero at zero.
            dec_raw = risk;
            dec_risk = rw > 0;
            if (cfg.risk_a != 1.0 || cfg.risk_b != 0.0)
                for (int i = 0; i < n; i++) {
                    if (risk[i] <= 0) continue;
                    double r = std::min(risk[i], 1.0 - 1e-9);
                    risk[i] = 1.0 / (1.0 + std::exp(-(cfg.risk_a * std::log(r / (1 - r)) + cfg.risk_b)));
                }
            dec_mapped = risk;
        }
        // Survival tie-break for every ranking (review 143 cases): among moves of equal value (typically all
        // 0 in a lost position), prefer those that keep our king alive; 1e-4 never outweighs a real gap.
        auto surv = [&](int i) {
            double r = cfg.exact_risk ? risk[i] : (wsum[i] > 0 ? imm[i] / wsum[i] : 1.0);
            return 1e-4 * (1.0 - std::min(1.0, std::max(0.0, r)));
        };
        std::vector<std::pair<size_t, double>> worlds = sample_worlds(cfg.max_worlds);
        // --world-scope (mechanism test of the coverage order): 1 = coverage for phases 1-2 only, the Stockfish loop on a
        // shuffled copy; 2 = phases 1-2 on a shuffled copy, coverage only for the Stockfish loop. Same worlds and weights.
        std::vector<std::pair<size_t, double>> worlds_sf_alt;
        if (cfg.world_order == 1 && cfg.world_scope != 0) {
            std::vector<std::pair<size_t, double>> shuf = worlds;
            std::shuffle(shuf.begin(), shuf.end(), rng);
            if (cfg.world_scope == 1) worlds_sf_alt = shuf;
            else worlds_sf_alt = worlds, worlds = shuf;
        }
        // Maia (human-move policy) over belief samples. Sent now and read later, so Maia
        // works in its own process while we search.
        if (cfg.maia_play) {  // Maia never captures a king (illegal in orthodox chess): we do
            int ek = ref.king_sq(them);
            if (ek >= 0 && ((ref.visible_mask(us) >> ek) & 1))
                for (int i = 0; i < n; i++)
                    if (mto(mv[i]) == ek) return mv[i];
        }
        std::vector<double> maia_w;
        bool maia_sent = false;
        if (g_maia && g_maia->ok && (cfg.maia_play || cfg.maia_weight > 0)) {
            std::vector<Board> mb;
            for (size_t wi = 0; wi < worlds.size() && (int)mb.size() < cfg.maia_worlds; wi++) {
                Board w = particles[worlds[wi].first].b;
                w.side = us;
                int ek = w.king_sq(them);
                if (ek < 0 || w.attackers(ek, us)) continue;  // we capture the king: not an orthodox position
                mb.push_back(w);
                maia_w.push_back(worlds[wi].second);
            }
            maia_sent = g_maia->request(mb, std::vector<Move>(mv, mv + n));
        }
        auto maia_probs = [&](int wait_ms) {  // belief-weighted mean probability per move; -1: none
            std::vector<double> p(n, -1.0);
            if (!maia_sent) return p;
            maia_sent = false;
            auto r = g_maia->collect(wait_ms);
            if (r.empty()) return p;
            double tw = 0;
            std::fill(p.begin(), p.end(), 0.0);
            for (size_t k = 0; k < r.size(); k++) {
                tw += maia_w[k];
                for (int i = 0; i < n; i++) p[i] += maia_w[k] * r[k][i];
            }
            for (auto &x : p) x = tw > 0 ? x / tw : 0.0;
            return p;
        };
        if (cfg.maia_play && maia_sent) {
            // Maia's orthodox policy is already 0 on boards where a move leaves our king
            // capturable, so the belief average includes survival. No usable mass (e.g. checkmate
            // in orthodox chess, where Fog of War still allows an escape): use our own search.
            std::vector<double> p = maia_probs(std::max(200, (int)(budget * 1000)));
            double mass = 0;
            for (double x : p) mass += std::max(x, 0.0);
            if (mass > 1e-9) {
                int best = 0;
                double bs = -1;
                for (int i = 0; i < n; i++) {
                    double sc = p[i] + 1e-12 * uniform();
                    if (sc > bs) bs = sc, best = i;
                }
                return mv[best];
            }
        }
        // Two-move safety. Risk above only covers immediate capture. Here: probability that the
        // opponent's reply (weighted by the opponent model, or the heuristic prior without one)
        // attacks our king from a square we would not see, so we may not dodge in time. It is
        // folded into the risk used everywhere, so it also reaches the Stockfish half.
        // Value of seeing: on sampled boards, (a) how many squares from which an enemy piece
        // could attack our king (rays to the first blocker, knight squares; only piece types
        // the enemy still has) stay hidden after the move, and (b) how many currently hidden
        // enemy pieces the move brings into view. Applied as a multiplicative bonus at the end.
        std::vector<double> vos(n, 0.0);
        if (cfg.vos_k > 0 && !worlds.empty()) {
            U64 now_vis = Obs(prev_view).vis;
            bool sliders_r = opp_total[ROOK] + opp_total[QUEEN] > 0, sliders_b = opp_total[BISHOP] + opp_total[QUEEN] > 0;
            bool knights = opp_total[KNIGHT] > 0;
            double tw = 0;
            std::vector<double> rev(n, 0.0), hid(n, 0.0);
            for (size_t wi = 0; wi < worlds.size() && wi < 16; wi++) {
                Board w = particles[worlds[wi].first].b;
                w.side = us;
                double ww = worlds[wi].second;
                tw += ww;
                for (int i = 0; i < n; i++) {
                    Board c = w;
                    c.make(mv[i]);
                    int k = c.king_sq(us);
                    if (k < 0) continue;
                    U64 vis = c.visible_mask(us), occ = c.all(), lines = 0;
                    if (sliders_r) lines |= rook_att(k, occ);
                    if (sliders_b) lines |= bishop_att(k, occ);
                    if (knights) lines |= tables::knight[k];
                    lines &= ~c.occ[us];
                    hid[i] += ww * popcount(lines & ~vis);
                    rev[i] += ww * popcount(c.occ[them] & vis & ~now_vis);
                }
            }
            if (tw > 0)
                for (int i = 0; i < n; i++)
                    vos[i] = std::clamp(cfg.vos_k * (0.02 * rev[i] / tw - 0.01 * hid[i] / tw), -0.5, 0.5);
        }
        if (cfg.threat_k > 0 && !worlds.empty()) {
            std::vector<double> ht(n, 0.0), tw(n, 0.0);  // per move: over boards where it survives
            int oply = us == WHITE ? 2 * decisions + 1 : 2 * decisions + 2;  // position after our move
            for (size_t wi = 0; wi < worlds.size() && (int)wi < cfg.threat_worlds; wi++) {
                if (now_s() - t0 > 0.15 * budget) break;  // at most 15% of the move's budget
                Board w = particles[worlds[wi].first].b;
                w.side = us;
                double ww = worlds[wi].second;
                for (int i = 0; i < n; i++) {
                    Board c = w;
                    c.make(mv[i]);
                    if (c.king_exposed(us)) continue;  // immediate capture: already in risk
                    tw[i] += ww;  // threat is conditional on surviving this move
                    int promos[6];
                    for (int t = 0; t < 6; t++) promos[t] = own_promos[t];
                    if (mpromo(mv[i])) promos[mpromo(mv[i])]++;  // this move's promotion counts too
                    Move rv[256];
                    int rn = c.gen_moves(rv);
                    double pr[256], tot = 0;
                    if (g_om) {
                        g_om->probs(c, oply, promos, rv, rn, pr);
                        tot = 1.0;
                    } else {
                        for (int r = 0; r < rn; r++) tot += (pr[r] = move_prior(c, rv[r]));
                    }
                    double h = 0;
                    for (int r = 0; r < rn; r++) {
                        Board d = c;
                        d.make(rv[r]);
                        if (d.king_exposed(them)) continue;  // their reply hangs their own king
                        int k = d.king_sq(us);
                        U64 att = d.attackers(k, them);
                        if (att && !(att & d.visible_mask(us))) h += pr[r];
                    }
                    ht[i] += ww * h / tot;
                }
            }
            // P(survive two moves) = P(survive now) * (1 - k * P(unseen attack | survive now)).
            for (int i = 0; i < n; i++)
                if (tw[i] > 0) dec_threat[i] = ht[i] / tw[i];
            for (int i = 0; i < n; i++)
                if (tw[i] > 0) risk[i] = 1.0 - (1.0 - risk[i]) * (1.0 - cfg.threat_k * ht[i] / tw[i]);
        }
        // Policy prior: log pi over our moves; optionally search only its top K plus captures.
        std::vector<double> logpi(n, 0.0);
        std::vector<char> active(n, 1);
        if (g_policy) {
            std::vector<float> f, lg;
            policy_features(f);
            std::vector<int> idx(n);
            for (int i = 0; i < n; i++) {
                int a = mfrom(mv[i]), b = mto(mv[i]);
                if (us == BLACK) a ^= 56, b ^= 56;
                idx[i] = a * 64 + b;
            }
            g_policy->forward(f, idx, lg);
            // Promotion variants share one from-to group: normalise over unique groups (as in
            // training); every variant gets its group's probability.
            double mx = *std::max_element(lg.begin(), lg.end()), z = 0;
            for (int i = 0; i < n; i++) {
                bool dup = false;
                for (int j = 0; j < i && !dup; j++) dup = idx[j] == idx[i];
                if (!dup) z += std::exp(lg[i] - mx);
            }
            for (int i = 0; i < n; i++) logpi[i] = lg[i] - mx - std::log(z);
            if (cfg.policy_top > 0 && n > cfg.policy_top) {
                std::vector<int> ord(n);
                for (int i = 0; i < n; i++) ord[i] = i;
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return logpi[a] > logpi[b]; });
                // Captures (en passant included) always stay: move destinations are visible,
                // so every hypothesis agrees on them.
                for (int r = cfg.policy_top; r < n; r++)
                    if (!ref.is_capture(mv[ord[r]])) active[ord[r]] = 0;
            }
        }
        int used = 0;
        long nodes = 0;
        double t_start = now_s();
        // Hard stop: a world whose search is interrupted is discarded entirely.
        g_abort = false;
        g_deadline = t0 + std::max(budget * 1.25, 0.05);
        std::vector<double> wsc(n), wim(n);
        // Monotone depth schedule: deeper once the game has thinned out.
        int base_depth = cfg.depth + (cfg.late_extra > 0 && decisions >= cfg.late_move ? cfg.late_extra : 0);
        search_depth = base_depth;
        double phase1 = cfg.deepen_top > 0 ? budget * cfg.deepen_share : budget;
        tr_pre = t_start - t0, tr_budget = budget, tr_p1 = 0;
        auto world_move = [&](const Board &w, int i, double &p_out, double &imm_out) {
            Board c = w;
            imm_out = 0.0;
            if (!avail(w, i)) {  // illegal on this board: a loss, like an exposed king
                p_out = 0.0;
                imm_out = 1.0;
                return;
            }
            c.make(mv[i]);
            if (c.king_exposed(us)) {
                p_out = 0.0;
                imm_out = 1.0;
                return;
            }
            double p = cfg.blind_defense > 0 ? reply_value(c, nodes) : to_prob(-negamax(c, search_depth - 1, -INF, INF, 1, nodes));
            int ek = c.king_sq(them);
            if (ek >= 0) {
                U64 att = c.attackers(ek, us);
                if (att && !(att & c.visible_mask(them))) p = hcv + (1 - hcv) * p;
            }
            p_out = p;
        };
        if (table_f) {  // handoff 164: phase-1 evaluator on every root move x every board of two frozen pools
            // The export takes seconds: suspend the hard deadline (an aborted search would return a cut-off value
            // for every later cell) and restore it, with a fresh abort flag, before the ordinary decision goes on.
            double saved_deadline = g_deadline;
            g_deadline = now_s() + 1e6, g_abort = false;
            long aborted_cells = 0;
            fprintf(table_f, "{\"table\":%d,\"n\":%d,\"depth\":%d,\"particles\":%zu,\"moves\":[", decisions + 1, n, search_depth, particles.size());
            for (int i = 0; i < n; i++)
                fprintf(table_f, "%s{\"uci\":\"%s\",\"active\":%d,\"risk\":%.12g,\"surv\":%.12g}", i ? "," : "", move_uci(mv[i]).c_str(), (int)active[i], risk[i], surv(i));
            fprintf(table_f, "],\"pools\":[");
            for (int pi = 0; pi < 2; pi++) {
                auto pool = systematic_pool(table_seed[pi], table_draws);
                fprintf(table_f, "%s{\"seed\":%llu,\"exact\":%d,\"worlds\":[", pi ? "," : "", (unsigned long long)table_seed[pi], (int)(particles.size() <= (size_t)table_draws));
                for (size_t k = 0; k < pool.size(); k++) {
                    Board w = particles[pool[k].first].b;
                    w.side = us;
                    double tw0 = now_s();
                    long n0 = nodes;
                    fprintf(table_f, "%s{\"w\":%.17g,\"king\":%d,\"queens\":\"%llx\",\"hash\":\"%016llx\",\"v\":[", k ? "," : "", pool[k].second,
                            w.king_sq(them), (unsigned long long)w.pcs[them][QUEEN], (unsigned long long)w.hash);
                    for (int i = 0; i < n; i++) {
                        double pv = 0, im = 1;
                        if (active[i]) world_move(w, i, pv, im);
                        if (g_abort) aborted_cells++, g_abort = false;
                        fprintf(table_f, "%s[%.9g,%d]", i ? "," : "", pv, (int)im);
                    }
                    fprintf(table_f, "],\"seconds\":%.5f,\"nodes\":%ld}", now_s() - tw0, nodes - n0);
                }
                fprintf(table_f, "]}");
            }
            fprintf(table_f, "],\"aborted_cells\":%ld}\n", aborted_cells);
            fflush(table_f);
            g_deadline = saved_deadline, g_abort = false;
            t_start = now_s();  // the decision's own phase-1 clock starts after the export
        }
        for (size_t wi = 0; wi < worlds.size(); wi++) {
            Board w = particles[worlds[wi].first].b;
            w.side = us;
            for (int i = 0; i < n; i++) {
                if (cfg.abort_fast && g_abort) break;
                if (!active[i]) continue;
                Board c = w;
                double p;
                wim[i] = 0.0;
                bool ok = avail(w, i);  // a board where the move is illegal keeps its weight: a loss
                if (ok) c.make(mv[i]);
                if (!ok || c.king_exposed(us)) {
                    p = 0.0;
                    wim[i] = 1.0;
                } else {
                    p = cfg.blind_defense > 0 ? reply_value(c, nodes) : to_prob(-negamax(c, search_depth - 1, -INF, INF, 1, nodes));
                    int ek = c.king_sq(them);
                    if (ek >= 0) {
                        U64 att = c.attackers(ek, us);
                        if (att && !(att & c.visible_mask(them))) p = hcv + (1 - hcv) * p;
                    }
                }
                wsc[i] = p;
            }
            if (g_abort) break;
            double ww = worlds[wi].second;
            for (int i = 0; i < n; i++) {
                if (!active[i]) continue;
                sum[i] += ww * wsc[i];
                wsum[i] += ww;
                imm[i] += ww * wim[i];
            }
            used++;
            double elapsed = now_s() - t_start;
            tr_p1 = elapsed;
            if (used >= cfg.min_worlds && elapsed * (used + 1) / used > phase1) break;
            if (now_s() - t0 > budget * 1.5 && used >= 2) break;
        }
        std::vector<double> v1(n, -1.0);  // phase-1 values, logged for policy training
        if (dump)
            for (int i = 0; i < n; i++)
                if (wsum[i] > 0) {
                    double alive = wsum[i] - imm[i];
                    v1[i] = cfg.exact_risk ? (1.0 - risk[i]) * (alive > 0 ? sum[i] / alive : 0.0) : sum[i] / wsum[i];
                }
        std::vector<double> sum1 = sum, wsum1 = wsum, imm1 = imm;  // phase-1 values (soft candidates)
        // Phase 2: re-search the most promising moves one ply deeper on the same worlds
        // with the remaining time; choose among them if enough worlds complete.
        last_deep = 0;
        // --small-belief: with only 1-3 boards in the belief, the minimum board counts would switch
        // deepening and Stockfish off although every board was evaluated; accept complete coverage.
        if (cfg.deepen_top > 0 && used >= (cfg.small_belief ? std::min<int>(2, (int)worlds.size()) : 2) && used >= 1 && !g_abort) {
            std::vector<std::pair<double, int>> rank;
            for (int i = 0; i < n; i++) {
                if (wsum[i] <= 0) continue;
                double alive = wsum[i] - imm[i];
                double v = cfg.exact_risk ? (1.0 - risk[i]) * (alive > 0 ? sum[i] / alive : 0.0) : sum[i] / wsum[i];
                rank.push_back({v + surv(i), i});
            }
            std::sort(rank.rbegin(), rank.rend());
            int m = std::min<int>(cfg.deepen_top, rank.size());
            std::vector<double> dsum(m, 0), dw(m, 0), dimm(m, 0), dsc(m), dim(m);
            search_depth = base_depth + 1;
            int dused = 0;
            double t2 = now_s();
            for (size_t wi = 0; wi < worlds.size() && m > 1; wi++) {
                Board w = particles[worlds[wi].first].b;
                w.side = us;
                for (int r = 0; r < m && !(cfg.abort_fast && g_abort); r++) world_move(w, rank[r].second, dsc[r], dim[r]);
                if (g_abort) break;
                double ww = worlds[wi].second;
                for (int r = 0; r < m; r++) dsum[r] += ww * dsc[r], dw[r] += ww, dimm[r] += ww * dim[r];
                dused++;
                double el = now_s() - t2, left = t0 + budget - t2;
                if (el * (dused + 1) / dused > left) break;
            }
            search_depth = base_depth;
            // Small-belief exception only for a belief smaller than the minimum whose every board
            // completed both phases (not for an early first-pass stop on a large belief).
            bool small_ok = cfg.small_belief && (int)worlds.size() < cfg.deepen_min_worlds && used == (int)worlds.size() && dused == used;
            if (dused >= cfg.deepen_min_worlds || small_ok) {
                last_deep = dused;
                std::vector<char> keep(n, 0);
                for (int r = 0; r < m; r++) {
                    int i = rank[r].second;
                    keep[i] = 1, deepened[i] = 1;
                    sum[i] = dsum[r], wsum[i] = dw[r], imm[i] = dimm[r];
                }
                for (int i = 0; i < n; i++)
                    if (!keep[i]) wsum[i] = 0;  // only deepened candidates remain eligible
            }
        }
        last_over = g_abort ? now_s() - g_deadline : 0.0;  // diagnostics: time past the search deadline
        g_abort = false;
        g_deadline = 1e18;
        // Phase 3: Stockfish over belief samples. For our best M moves, Stockfish scores each
        // sampled full board (one MultiPV search per board); scores are belief-weighted.
        {  // diagnostics: which move each stage alone would pick (logged with --verbose)
            auto best_of = [&](const std::vector<double> &S, const std::vector<double> &W, const std::vector<double> &I) {
                int b = -1;
                double bv = -1;
                for (int i = 0; i < n; i++) {
                    if (W[i] <= 0) continue;
                    double alive = W[i] - I[i], v = (1.0 - risk[i]) * (alive > 0 ? S[i] / alive : 0.0);
                    if (v > bv) bv = v, b = i;
                }
                return b < 0 ? std::string("-") : move_uci(mv[b]);
            };
            last_p1 = best_of(sum1, wsum1, imm1);
            last_dp = best_of(sum, wsum, imm);
        }
        if (!worlds_sf_alt.empty()) worlds = worlds_sf_alt;  // --world-scope: the Stockfish loop's own order
        std::vector<double> sfsum(n, 0.0), sfw(n, 0.0), sfmin(n, 1.0);
        std::vector<double> mvsum(n, 0.0), mvw(n, 0.0), lcsum(n, 0.0), lcw(n, 0.0);  // Maia / Lc0 values
        std::vector<std::vector<double>> sf_world(worlds.size());  // per world, per move (-1 = none)
        bool sf_ran = false;
        std::vector<int> soft_idx;  // undeepened moves made eligible by the soft candidate set
        last_sf = 0, last_maia = 0, last_lc0 = 0, last_cand = 0;
        bool use_sf = g_sf && g_sf->ok && cfg.maia_value + cfg.lc0_value < 1.0;
        bool use_maia = g_maia && g_maia->ok && cfg.maia_value > 0 && !maia_sent;  // one request at a time
        bool use_lc0 = g_lc0 && g_lc0->ok && cfg.lc0_value > 0;
        if ((use_sf || use_maia || use_lc0) && cfg.sf_top > 0 && used > 0) {
            std::vector<std::pair<double, int>> rank;
            for (int i = 0; i < n; i++) {
                if (wsum[i] <= 0) continue;
                double alive = wsum[i] - imm[i];
                rank.push_back({(1.0 - risk[i]) * (alive > 0 ? sum[i] / alive : 0.0) + surv(i), i});
            }
            std::sort(rank.rbegin(), rank.rend());
            std::vector<Move> cand;
            std::vector<int> ci;
            sf_cand.assign(n, 0);
            for (int r = 0; r < (int)rank.size() && r < cfg.sf_top; r++)
                cand.push_back(mv[rank[r].second]), ci.push_back(rank[r].second), sf_cand[rank[r].second] = 1;
            // Soft candidate set: instead of a hard cutoff at the deepened moves, also let
            // Stockfish score moves close to the best by phase-1 value (up to --sf-top in all);
            // they become eligible again with their phase-1 values.
            if (cfg.sf_soft > 0) {
                auto v1of = [&](int i) {
                    double alive = wsum1[i] - imm1[i];
                    return (1.0 - risk[i]) * (alive > 0 ? sum1[i] / alive : 0.0);
                };
                double best1 = -1;
                std::vector<std::pair<double, int>> r1;
                for (int i = 0; i < n; i++) {
                    if (wsum1[i] <= 0) continue;
                    best1 = std::max(best1, v1of(i));
                    if (!sf_cand[i]) r1.push_back({v1of(i), i});
                }
                std::sort(r1.rbegin(), r1.rend());
                for (auto &pr : r1) {
                    if ((int)cand.size() >= cfg.sf_top || pr.first < best1 - cfg.sf_soft * std::log(20.0)) break;
                    int i = pr.second;
                    cand.push_back(mv[i]), ci.push_back(i), sf_cand[i] = 1;
                    sum[i] = sum1[i], wsum[i] = wsum1[i], imm[i] = imm1[i], deepened[i] = 0;
                    soft_idx.push_back(i);
                }
            }
            last_cand = (int)cand.size();
            // The policy proposes extra candidates our evaluator may undervalue; Stockfish
            // verifies them, so a wrong proposal costs only Stockfish time.
            if (g_policy && cfg.sf_policy_extra > 0) {
                std::vector<int> ord;
                for (int i = 0; i < n; i++)
                    if (wsum[i] > 0 && !sf_cand[i]) ord.push_back(i);
                std::sort(ord.begin(), ord.end(), [&](int a, int b) { return logpi[a] > logpi[b]; });
                for (int r = 0; r < (int)ord.size() && r < cfg.sf_policy_extra; r++)
                    cand.push_back(mv[ord[r]]), ci.push_back(ord[r]), sf_cand[ord[r]] = 1;
            }
            // Maia and Lc0 score the board after each candidate (the opponent to move there).
            std::vector<Board> kids;
            std::vector<std::pair<double, int>> kid_at;  // (world weight, move index)
            std::vector<size_t> kid_world;               // index into worlds
            if ((use_maia || use_lc0) && cand.size() > 1)
                for (size_t wi = 0, nw = 0; wi < worlds.size() && (int)nw < cfg.eval_worlds; wi++) {
                    Board w = particles[worlds[wi].first].b;
                    w.side = us;
                    int ek = w.king_sq(them);
                    if (ek < 0 || w.attackers(ek, us)) continue;  // we capture the king: not orthodox
                    nw++;
                    for (size_t j = 0; j < cand.size(); j++) {
                        Board c = w;
                        c.make(cand[j]);
                        if (c.king_exposed(us)) continue;  // covered by risk
                        kids.push_back(c);
                        kid_at.push_back({worlds[wi].second, ci[j]});
                        kid_world.push_back(wi);
                    }
                }
            bool maia_eval_sent = use_maia && !kids.empty() && g_maia->request(kids, {});
            size_t lk = 0;  // next board for Lc0
            auto lc0_upto = [&](size_t wi) {  // Lc0 scores the boards of worlds up to wi
                for (; use_lc0 && lk < kids.size() && kid_world[lk] <= wi; lk++) {
                    int left = (int)((t0 + budget * cfg.sf_time - now_s()) * 1000);
                    if (left <= 0) { lk = kids.size(); break; }
                    double sc = g_lc0->score_position(kids[lk], cfg.lc0_nodes, std::min(3000, left + 300));
                    if (sc < 0) { lk = kids.size(); break; }
                    lcsum[kid_at[lk].second] += kid_at[lk].first * (1.0 - sc), lcw[kid_at[lk].second] += kid_at[lk].first;
                    last_lc0++;
                }
            };
            int sf_nodes = cfg.sf_nodes;
            if (cfg.sf_total > 0) {  // few boards (sure belief): search each deeper; many: shallower
                int nb = 0;
                for (auto &wp : worlds) {
                    const Board &w = particles[wp.first].b;
                    int ek = w.king_sq(them);
                    nb += ek >= 0 && !w.attackers(ek, us);
                }
                sf_nodes = (int)std::clamp(cfg.sf_total / std::max(nb, 1), 5000.0, 40000.0);
            }
            last_sf_nodes = sf_nodes;
            if (sfx_f && use_sf && cand.size() > 1) {
                // Handoff 166: frozen context at the entry to the Stockfish loop. S = the list before coverage, C = the
                // live (coverage) list; the first sfx_B Stockfish-eligible entries of each, scored once each (union),
                // with a reset engine, the same candidate subset and node limit, no live deadline. Offline reduction:
                // tools/sf_decomposition.py. The live decision after this export is not a valid timed decision.
                auto elig = [&](const Board &w0, std::vector<Move> &oc, std::vector<size_t> &oj) {
                    Board w = w0;
                    w.side = us;
                    int ek = w.king_sq(them);
                    if (ek < 0 || w.attackers(ek, us)) return 1;  // king capture: not orthodox
                    for (size_t j = 0; j < cand.size(); j++) {
                        int f = mfrom(cand[j]), t = mto(cand[j]);
                        if (w.sq[f] % 6 == KING && std::abs(t - f) == 2 && (w.attacked(f, them) || w.attacked((f + t) / 2, them)))
                            continue;
                        if (!own_move_ok(w, cand[j])) continue;
                        Board c = w;
                        c.make(cand[j]);
                        if (!c.king_exposed(us)) oc.push_back(cand[j]), oj.push_back(j);
                    }
                    return oc.empty() ? 2 : 0;
                };
                const auto &S = pre_cover.empty() ? worlds : pre_cover;
                std::map<size_t, std::pair<int, int>> rank_sc;  // particle -> (rank among eligible in S, in C); -1 = beyond B
                std::map<size_t, double> wt;
                auto walk = [&](const std::vector<std::pair<size_t, double>> &L, bool isC, int &skipped) {
                    int r = 0;
                    for (auto &e : L) {
                        if (r >= sfx_B) break;
                        std::vector<Move> oc;
                        std::vector<size_t> oj;
                        if (elig(particles[e.first].b, oc, oj)) { skipped++; continue; }
                        auto &p = rank_sc.try_emplace(e.first, std::make_pair(-1, -1)).first->second;
                        (isC ? p.second : p.first) = r++;
                        wt[e.first] = e.second;
                    }
                };
                int skS = 0, skC = 0;
                walk(S, false, skS), walk(worlds, true, skC);
                int mt = g_sf->movetime_ms;
                g_sf->movetime_ms = 2000;  // node-limited request; 2 s only as a safety cap
                fprintf(sfx_f, "{\"sfx\":%d,\"n\":%d,\"B\":%d,\"sf_nodes\":%d,\"alpha\":%.17g,\"lambda\":%.17g,\"sf_min_worlds\":%d,"
                               "\"small_belief\":%d,\"pool\":%zu,\"particles\":%zu,\"S_kind\":\"%s\",\"skipped_S\":%d,\"skipped_C\":%d,"
                               "\"off\":[%g,%g,%g,%d,%d,%g],\"cand\":[",
                        decisions + 1, n, sfx_B, sf_nodes, cfg.sf_worst, cfg.sf_weight, cfg.sf_min_worlds, (int)cfg.small_belief,
                        worlds.size(), particles.size(), pre_cover.empty() ? "same" : ((int)particles.size() <= cfg.max_worlds ? "heavy" : "shuffle"),
                        skS, skC, cfg.maia_value, cfg.lc0_value, cfg.sf_soft, cfg.sf_policy_extra, cfg.rm_top, cfg.sf_tail);
                for (size_t j = 0; j < cand.size(); j++) {
                    int i = ci[j];
                    double alive = wsum[i] - imm[i];
                    double u = wsum[i] > 0 ? sum[i] / wsum[i] : 0;
                    if (cfg.exact_risk && wsum[i] > 0) u = (1.0 - risk[i]) * (alive > 0 ? sum[i] / alive : 0.0);
                    fprintf(sfx_f, "%s{\"i\":%d,\"uci\":\"%s\",\"u\":%.17g,\"risk\":%.17g}", j ? "," : "", i, move_uci(mv[i]).c_str(), u, risk[i]);
                }
                fprintf(sfx_f, "],\"worlds\":[");
                bool first = true;
                for (auto &kv : rank_sc) {
                    std::vector<Move> oc;
                    std::vector<size_t> oj;
                    Board w = particles[kv.first].b;
                    elig(w, oc, oj);
                    w.side = us;
                    g_sf->newgame(2000);
                    auto tw = std::chrono::steady_clock::now();
                    std::vector<double> ro = g_sf->score_moves(w, oc, sf_nodes, 2500);
                    int ms = SFBridge::ms_since(tw);
                    fprintf(sfx_f, "%s{\"p\":%zu,\"w\":%.17g,\"rS\":%d,\"rC\":%d,\"king\":%d,\"queens\":\"%llx\",\"ok\":%d,\"timeouts\":%d,\"ms\":%d,\"s\":[",
                            first ? "" : ",", kv.first, wt[kv.first], kv.second.first, kv.second.second, w.king_sq(them),
                            (unsigned long long)w.pcs[them][QUEEN], (int)g_sf->ok, g_sf->timeouts, ms);
                    first = false;
                    std::vector<double> r(cand.size(), -2.0);  // -2 = structurally unsupported on this board
                    std::vector<int> b(cand.size(), 0);
                    for (size_t k = 0; k < oj.size(); k++) r[oj[k]] = ro[k], b[oj[k]] = g_sf->last_bound[k];
                    for (size_t j = 0; j < cand.size(); j++) fprintf(sfx_f, "%s[%.17g,%d]", j ? "," : "", r[j], b[j]);
                    fprintf(sfx_f, "]}");
                    if (!g_sf->ok) break;
                }
                fprintf(sfx_f, "]}\n");
                fflush(sfx_f);
                g_sf->movetime_ms = mt;
            }
            for (size_t wi = 0; wi < worlds.size() && cand.size() > 1 && use_sf; wi++) {
                if (now_s() - t0 > budget * cfg.sf_time) break;
                Board w = particles[worlds[wi].first].b;
                w.side = us;
                int ek = w.king_sq(them);
                if (ek < 0 || w.attackers(ek, us)) continue;  // we capture the king: not an orthodox position
                // Only moves legal in orthodox chess: if none is (each leaves our king attacked on this
                // board), Stockfish would ignore searchmoves, search every move and return nothing we
                // use, and the board would still count as scored. Skip it instead.
                std::vector<Move> oc;
                std::vector<size_t> oj;
                for (size_t j = 0; j < cand.size(); j++) {
                    int f = mfrom(cand[j]), t = mto(cand[j]);
                    // Orthodox castling also needs the king not in check and the crossed square safe.
                    if (w.sq[f] % 6 == KING && std::abs(t - f) == 2 &&
                        (w.attacked(f, them) || w.attacked((f + t) / 2, them)))
                        continue;
                    if (!own_move_ok(w, cand[j])) continue;  // not available on this board (review 142)
                    Board c = w;
                    c.make(cand[j]);
                    if (!c.king_exposed(us)) oc.push_back(cand[j]), oj.push_back(j);
                }
                if (oc.empty()) { last_sfx++; continue; }
                int wait_ms = (int)((t0 + budget * cfg.sf_time - now_s()) * 1000) + 300;
                std::vector<double> ro = g_sf->score_moves(w, oc, sf_nodes, std::max(wait_ms, 50));
                std::vector<double> r(cand.size(), -1.0);
                for (size_t k = 0; k < oj.size(); k++) r[oj[k]] = ro[k];
                if (!g_sf->ok) break;  // failed or timed out: drop this board's partial scores
                double ww = worlds[wi].second;
                sf_world[wi].assign(n, -1.0);
                for (size_t j = 0; j < r.size(); j++)
                    if (r[j] >= 0) sfsum[ci[j]] += ww * r[j], sfw[ci[j]] += ww, sf_world[wi][ci[j]] = r[j], sfmin[ci[j]] = std::min(sfmin[ci[j]], r[j]);
                last_sf++;
                lc0_upto(wi);
            }
            lc0_upto(worlds.size());  // the rest (all of it when Stockfish is off)
            if (maia_eval_sent) {
                auto r = g_maia->collect(std::max(100, (int)((t0 + budget * cfg.sf_time - now_s()) * 1000) + 200));
                for (size_t k = 0; k < r.size(); k++)
                    mvsum[kid_at[k].second] += kid_at[k].first * (1.0 - r[k].back()), mvw[kid_at[k].second] += kid_at[k].first;
                last_maia = (int)r.size();
            }
            bool other = false;
            for (int i = 0; i < n; i++) other |= mvw[i] > 0 || lcw[i] > 0;
            int smin = cfg.sf_min_worlds;
            if (cfg.small_belief) {  // all eligible boards scored, even if fewer than the minimum exist
                int nel = 0;
                for (auto &wp : worlds) {
                    const Board &w = particles[wp.first].b;
                    int ek = w.king_sq(them);
                    nel += ek >= 0 && !w.attackers(ek, us);
                }
                // whole small belief covered (a board with no orthodox-legal candidate cannot be scored)
                if (nel > 0 && nel < smin && last_sf + last_sfx == nel && last_sf > 0) smin = last_sf;
            }
            sf_ran = last_sf >= smin || other;
            // Without evaluator scores the soft candidates would compete on shallow phase-1
            // values against deepened ones: keep only the deepened moves eligible then.
            // Same for an added move no evaluator scored (e.g. legal only in Fog of War):
            // the deepened candidates keep their own value in that case, as before.
            for (int i : soft_idx)
                if (!sf_ran || (sfw[i] <= 0 && mvw[i] <= 0 && lcw[i] <= 0)) wsum[i] = 0;
        }
        // Evaluator value of move i: shares of Stockfish, Maia and Lc0 among those that scored it.
        auto has_eval = [&](int i) { return sfw[i] > 0 || mvw[i] > 0 || lcw[i] > 0; };
        if (cfg.sf_tail > 0)  // replace the single worst board by the mean of the worst tail
            for (int i = 0; i < n; i++) {
                if (sfw[i] <= 0) continue;
                std::vector<std::pair<double, double>> vw;  // (value, weight)
                for (size_t wi = 0; wi < sf_world.size(); wi++)
                    if (!sf_world[wi].empty() && sf_world[wi][i] >= 0) vw.push_back({sf_world[wi][i], worlds[wi].second});
                std::sort(vw.begin(), vw.end());
                double need = cfg.sf_tail * sfw[i], got = 0, acc = 0;
                for (auto &x : vw) {
                    double take = std::min(x.second, need - got);
                    if (take <= 0) break;
                    acc += take * x.first, got += take;
                }
                if (got > 0) sfmin[i] = acc / got;
            }
        auto sf_value = [&](int i) {
            double acc = 0, tot = 0, s_sf = 1.0 - cfg.maia_value - cfg.lc0_value;
            if (sfw[i] > 0 && s_sf > 0) acc += s_sf * ((1 - cfg.sf_worst) * sfsum[i] / sfw[i] + cfg.sf_worst * sfmin[i]), tot += s_sf;
            if (mvw[i] > 0) acc += cfg.maia_value * mvsum[i] / mvw[i], tot += cfg.maia_value;
            if (lcw[i] > 0) acc += cfg.lc0_value * lcsum[i] / lcw[i], tot += cfg.lc0_value;
            return tot > 0 ? acc / tot : 0.0;
        };
        // Phase 4: mixed-strategy root. A small two-player game over our top M moves and the
        // opponent's replies on the sampled boards. The opponent cannot tell apart boards that
        // look the same from its side, so it uses one reply distribution per observation
        // (information set; current view only, its memory is ignored). Solved by regret
        // matching+; gives a mixed strategy for us and each move's value against the
        // opponent's average strategy.
        std::vector<double> rm_val(n, -1.0), rm_prob(n, 0.0);
        bool rm_ran = false;
        last_rm = 0;
        if (cfg.rm_top > 1 && used > 0) {
            std::vector<std::pair<double, int>> rank;
            for (int i = 0; i < n; i++) {
                if (wsum[i] <= 0 || (sf_ran && !sf_cand[i])) continue;  // same candidate set as Stockfish
                double alive = wsum[i] - imm[i];
                double v = (1.0 - risk[i]) * (alive > 0 ? sum[i] / alive : 0.0);
                if (sf_ran && has_eval(i)) v = (1 - cfg.sf_weight) * v + cfg.sf_weight * (1.0 - risk[i]) * sf_value(i);
                rank.push_back({v + surv(i), i});
            }
            std::sort(rank.rbegin(), rank.rend());
            int M = std::min<int>(cfg.rm_top, rank.size());
            struct Cell {
                int iset = -1;      // opponent information set; -1: fixed value
                bool exposed = false;  // our move leaves our king capturable on this board
                double fixed = 0;   // value when there is no reply choice
                std::vector<std::pair<int, double>> rep;  // (reply id within iset, value)
            };
            std::vector<std::vector<Cell>> cells;
            std::vector<double> wk;
            std::unordered_map<std::string, int> iset_id;
            std::vector<std::unordered_map<Move, int>> iset_moves;
            g_abort = false;
            g_deadline = t0 + budget * cfg.rm_time;
            for (size_t wi = 0; wi < worlds.size() && (int)wk.size() < cfg.rm_worlds && M > 1; wi++) {
                if (now_s() - t0 > budget * cfg.rm_time) break;
                Board w = particles[worlds[wi].first].b;
                w.side = us;
                std::vector<Cell> row(M);
                for (int m = 0; m < M && !g_abort; m++) {
                    int i = rank[m].second;
                    Board c = w;
                    Cell &cell = row[m];
                    if (!avail(w, i)) { cell.exposed = true; continue; }  // illegal here: fixed value 0
                    c.make(mv[i]);
                    if (c.king_exposed(us)) { cell.exposed = true; continue; }  // fixed value 0
                    int ek = c.king_sq(them);
                    U64 chk = ek >= 0 ? c.attackers(ek, us) : 0;
                    bool hidden_chk = chk && !(chk & c.visible_mask(them));
                    double sfv = sf_world[wi].empty() ? -1.0 : sf_world[wi][i];
                    std::string key = c.observation(them);
                    auto it = iset_id.find(key);
                    int id = it != iset_id.end() ? it->second : (int)iset_moves.size();
                    if (it == iset_id.end()) iset_id[key] = id, iset_moves.emplace_back();
                    Move rmv[256];
                    int rn = c.gen_moves(rmv);
                    for (int j = 0; j < rn && !g_abort; j++) {
                        Board d = c;
                        d.make(rmv[j]);
                        double v;
                        // A reply that exposes the opponent's own king on this board is still a
                        // move it may choose (it cannot see which board is real); here it loses.
                        if (d.king_exposed(them)) {
                            v = 1.0;
                        } else {
                        int k = d.king_sq(us);
                        U64 att = d.attackers(k, them);
                        double discount = (att && !(att & d.visible_mask(us))) ? 1.0 - cfg.blind_defense : 1.0;
                        v = to_prob(negamax(d, search_depth - 2, -INF, INF, 2, nodes)) * discount;
                        if (hidden_chk) v = hcv + (1 - hcv) * v;
                        if (sfv >= 0) v = (1 - cfg.sf_weight) * v + cfg.sf_weight * sfv;
                        }
                        auto &im = iset_moves[id];
                        auto mi = im.find(rmv[j]);
                        int rid = mi != im.end() ? mi->second : (int)im.size();
                        if (mi == im.end()) im[rmv[j]] = rid;
                        cell.rep.push_back({rid, v});
                    }
                    if (cell.rep.empty()) cell.fixed = 1.0;  // no legal reply at all: we win
                    else cell.iset = id;
                }
                if (g_abort) break;
                cells.push_back(row);
                wk.push_back(worlds[wi].second);
            }
            g_abort = false;
            g_deadline = 1e18;
            last_rm = (int)wk.size();
            if (last_rm >= cfg.rm_min_worlds) {
                int K = last_rm, S = (int)iset_moves.size();
                // Payoff of move m = exact all-particle survival probability (1 - risk) times
                // its value on the sampled boards where our king survives it. The same per-cell
                // weights enter both players' updates, so scores and the mixed strategy agree.
                std::vector<std::vector<double>> cw(K, std::vector<double>(M, 0.0));
                for (int m = 0; m < M; m++) {
                    double wa = 0;
                    for (int k = 0; k < K; k++)
                        if (!cells[k][m].exposed) wa += wk[k];
                    for (int k = 0; k < K; k++)
                        if (!cells[k][m].exposed && wa > 0) cw[k][m] = wk[k] * (1.0 - risk[rank[m].second]) / wa;
                }
                // A reply the opponent picks where it is unavailable on this board counts as
                // the opponent's best available reply there (conservative for us).
                std::vector<std::vector<std::vector<double>>> V(K, std::vector<std::vector<double>>(M));
                for (int k = 0; k < K; k++)
                    for (int m = 0; m < M; m++) {
                        Cell &cl = cells[k][m];
                        if (cl.iset < 0) continue;
                        double lo = 1.0;
                        for (auto &pr : cl.rep) lo = std::min(lo, pr.second);
                        V[k][m].assign(iset_moves[cl.iset].size(), lo);
                        for (auto &pr : cl.rep) V[k][m][pr.first] = pr.second;
                    }
                std::vector<double> Rx(M, 0), xs(M, 0), x(M), u(M);
                std::vector<std::vector<double>> Ry(S), ys(S), y(S);
                for (int t = 0; t < S; t++) {
                    size_t a = iset_moves[t].size();
                    Ry[t].assign(a, 0), ys[t].assign(a, 0), y[t].assign(a, 1.0 / a);
                }
                auto rm_strategy = [](const std::vector<double> &R, std::vector<double> &out) {
                    double z = 0;
                    for (double r : R) z += r;
                    for (size_t a = 0; a < R.size(); a++) out[a] = z > 0 ? R[a] / z : 1.0 / R.size();
                };
                auto cell_val = [&](int k, int m, const std::vector<std::vector<double>> &ystrat) {
                    const Cell &cl = cells[k][m];
                    if (cl.iset < 0) return cl.fixed;
                    double v = 0;
                    const auto &yy = ystrat[cl.iset];
                    for (size_t a = 0; a < yy.size(); a++) v += yy[a] * V[k][m][a];
                    return v;
                };
                std::vector<std::vector<double>> cost(S);
                for (int it = 1; it <= cfg.rm_iters; it++) {
                    rm_strategy(Rx, x);
                    for (int t = 0; t < S; t++) rm_strategy(Ry[t], y[t]);
                    double ev = 0;  // our side: each move's value against the current replies
                    for (int m = 0; m < M; m++) {
                        u[m] = 0;
                        for (int k = 0; k < K; k++) u[m] += cw[k][m] * cell_val(k, m, y);
                        ev += x[m] * u[m];
                    }
                    for (int m = 0; m < M; m++) Rx[m] = std::max(0.0, Rx[m] + u[m] - ev), xs[m] += it * x[m];
                    for (int t = 0; t < S; t++) cost[t].assign(y[t].size(), 0.0);  // opponent minimises
                    for (int k = 0; k < K; k++)
                        for (int m = 0; m < M; m++) {
                            const Cell &cl = cells[k][m];
                            if (cl.iset < 0) continue;
                            for (size_t a = 0; a < V[k][m].size(); a++) cost[cl.iset][a] += cw[k][m] * x[m] * V[k][m][a];
                        }
                    for (int t = 0; t < S; t++) {
                        double e = 0;
                        for (size_t a = 0; a < y[t].size(); a++) e += y[t][a] * cost[t][a];
                        for (size_t a = 0; a < y[t].size(); a++)
                            Ry[t][a] = std::max(0.0, Ry[t][a] + e - cost[t][a]), ys[t][a] += it * y[t][a];
                    }
                }
                double xz = 0;
                for (double v : xs) xz += v;
                for (int t = 0; t < S; t++) {
                    double z = 0;
                    for (double v : ys[t]) z += v;
                    for (auto &v : ys[t]) v = z > 0 ? v / z : 1.0 / ys[t].size();
                }
                for (int m = 0; m < M; m++) {
                    double v = 0;  // already includes survival: (1 - risk) * conditional value
                    for (int k = 0; k < K; k++) v += cw[k][m] * cell_val(k, m, ys);
                    rm_val[rank[m].second] = v;
                    rm_prob[rank[m].second] = xz > 0 ? xs[m] / xz : 0;
                }
                rm_ran = true;
            }
        }
        bool no_world = used == 0;  // exporter: depth 0
        if (used == 0) {
            // Not even one world finished: fall back to immediate safety across all sampled worlds.
            for (size_t wi = 0; wi < worlds.size() && wi < 16; wi++) {
                Board w = particles[worlds[wi].first].b;
                w.side = us;
                for (int i = 0; i < n; i++) {
                    Board c = w;
                    if (!avail(w, i)) { wsum[i] += 1.0; continue; }  // illegal here: scores 0
                    c.make(mv[i]);
                    sum[i] += c.king_exposed(us) ? 0.0 : 0.5 + 0.0001 * evaluate(c) * -1;
                    wsum[i] += 1.0;
                }
            }
        }
        last_worlds = used;
        ex_moves.assign(mv, mv + n);
        ex_mean.assign(n, 0.0);
        ex_imm.assign(n, 0.0);
        for (int i = 0; i < n; i++)
            if (wsum[i] > 0) ex_mean[i] = sum[i] / wsum[i], ex_imm[i] = imm[i] / wsum[i];
        ex_eval.assign(n, 0);
        ex_sel.assign(n, -1e9);
        ex_risk.assign(risk.begin(), risk.end());
        ex_mean1.assign(n, -1.0);
        for (int i = 0; i < n; i++) {
            ex_eval[i] = wsum[i] > 0 ? 2 : wsum1[i] > 0 ? 1 : 0;
            if (wsum1[i] > 0) ex_mean1[i] = sum1[i] / wsum1[i];
        }
        std::vector<double> maia_p = maia_probs(std::max(100, std::min(3000, (int)((t0 + budget * cfg.sf_time - now_s()) * 1000))));
        double maia_max = 0;
        for (int i = 0; i < n; i++)
            if (wsum[i] > 0) maia_max = std::max(maia_max, maia_p[i]);
        int best = 0, blend_i = -1;
        double bv = -1e18, blend_v = -1e18;
        std::vector<U64> keys(n);
        std::vector<double> adj(n, 0.0), sel(n, -1e9), sel_alt(n, -1e9);  // sel_alt: other repetition rule (diagnostic)
        for (int i = 0; i < n; i++) {
            double v = wsum[i] > 0 ? sum[i] / wsum[i] : 0;
            if (cfg.exact_risk && wsum[i] > 0) {
                double alive = wsum[i] - imm[i];
                double cond = alive > 0 ? sum[i] / alive : 0.0;
                v = (1.0 - risk[i]) * cond;
            }
            if (sf_ran && has_eval(i)) v = (1 - cfg.sf_weight) * v + cfg.sf_weight * (1.0 - risk[i]) * sf_value(i);
            v *= 1.0 - qpen[i];  // multiplicative: a move that loses the king (v = 0) stays lowest
            v *= 1.0 + vos[i];
            if (maia_max > 0 && maia_p[i] >= 0) v *= 1.0 - cfg.maia_weight + cfg.maia_weight * maia_p[i] / maia_max;
            // Mixed-strategy root: the move's value against the opponent's equilibrium replies.
            // Equilibrium value; survival probability is already inside the solved payoffs.
            if (rm_ran && rm_val[i] >= 0) v = rm_val[i];
            // Diagnostics: deterministic choice after the evaluator blend, before repetition,
            // policy and exploration adjustments.
            if (wsum[i] > 0 && (rm_ran ? rm_val[i] >= 0 : (!sf_ran || sf_cand[i])) && v > blend_v) blend_v = v, blend_i = i;
            // Repeating our own configuration risks a repetition draw: pull toward 0.5.
            Board c = ref;
            c.make(mv[i]);
            keys[i] = own_key(c);
            auto it = own_history.find(keys[i]);
            double v_alt = v;
            if (it != own_history.end()) {
                // A repetition draw needs our king to survive: the target is 0.5 * (1 - risk), so a
                // move that loses the king for certain (v = 0) stays at 0. The old rule pulled every
                // repeated move toward 0.5 and could lift a certain king loss above a surviving move.
                double w = std::min(0.9, cfg.rep_weight * it->second);
                double tgt_new = 0.5 * (1.0 - std::min(1.0, std::max(0.0, risk[i])));
                v_alt = (cfg.rep_survival ? 0.5 : tgt_new) * w + v * (1 - w);
                v = (cfg.rep_survival ? tgt_new : 0.5) * w + v * (1 - w);
            }
            adj[i] = v;
            // Policy as a magnet: score = Q + lambda * log pi (one mirror-descent-style step).
            // log pi is floored, so the prior can shift a move by at most lambda * |floor|.
            // With Stockfish, our top-M candidates stay eligible (the rest ranked below them).
            // A candidate Stockfish could not score (legal only in Fog of War, e.g. castling
            // through an attacked square) keeps our own value instead of being dropped.
            bool eligible = rm_ran ? rm_val[i] >= 0 : (!sf_ran || sf_cand[i]);
            if (wsum[i] > 0 && eligible) sel[i] = v + cfg.policy_lambda * std::max(logpi[i], cfg.policy_floor),
                                         sel_alt[i] = v_alt + cfg.policy_lambda * std::max(logpi[i], cfg.policy_floor);
            // Survival tie-break (review 143 cases): when every move scores 0 (lost against an opponent
            // who sees our pieces), prefer moves that do not lose the king at once; the real opponent
            // may not find the win. 1e-4 is far above the random tie noise and below real value gaps.
            if (sel[i] > -1e8) sel[i] += surv(i);
            v = sel[i] + 1e-6 * uniform();
            if (v > bv) bv = v, best = i;
            if (explain) ex_sel[i] = sel[i];
        }
        std::vector<double> fgap(n, -1.0);
        if (cfg.fusion_k > 0 && !worlds.empty()) {
            // Strategy-fusion gap (Oct 22, docs/PLAN_INFO_SEEKING.md). PIMC scores each move as if, after it, we would
            // know which sampled world is true, so information has no value to it. Here, per candidate move and sampled
            // world: our move, one opponent reply drawn from the opponent model, then our next move. fused = sum_w p_w
            // max_a V(w, a); grouped = sum over our possible observations o of max_a sum_{w: obs = o} p_w V(w, a). The
            // gap is what the move's value assumes we will learn but won't. All candidates or none (deadline).
            std::vector<int> cand;
            for (int i = 0; i < n; i++)
                if (sel[i] > -1e8) cand.push_back(i);
            std::sort(cand.begin(), cand.end(), [&](int a, int b) { return sel[a] > sel[b]; });
            if ((int)cand.size() > cfg.fg_top) cand.resize(cfg.fg_top);
            size_t W = std::min((size_t)cfg.fg_worlds, worlds.size());
            double saved_deadline = g_deadline;
            g_deadline = now_s() + std::max(0.02, cfg.fg_time * budget);
            g_abort = false;
            int ply0 = us == WHITE ? 2 * decisions + 1 : 2 * decisions + 2;
            std::vector<double> gap(n, -1.0);
            for (int i : cand) {
                std::unordered_map<std::string, std::unordered_map<Move, double>> grp;
                double fused = 0, fixed = 0, tw = 0;
                for (size_t k = 0; k < W && !g_abort; k++) {
                    Board w = particles[worlds[k].first].b;
                    w.side = us;
                    double p = worlds[k].second;
                    tw += p;
                    if (!avail(w, i)) continue;  // illegal-move loss: 0 whatever we do next
                    Board c = w;
                    c.make(mv[i]);
                    if (c.king_sq(them) < 0) { fused += p, fixed += p; continue; }
                    if (c.king_exposed(us)) continue;
                    Move om[256];
                    int on = c.gen_moves(om);
                    if (on == 0) { fused += 0.5 * p, fixed += 0.5 * p; continue; }
                    double pr[256], tot = 0;
                    if (g_om) g_om->probs(c, ply0, own_promos, om, on, pr, particles[worlds[k].first].last);
                    else
                        for (int q = 0; q < on; q++) pr[q] = heuristic_move_prior(c, om[q], 100.0, 1e-3);
                    for (int q = 0; q < on; q++) tot += pr[q];
                    int j = 0;
                    double r = uniform() * tot, acc = 0;
                    for (; j < on - 1; j++) {
                        acc += pr[j];
                        if (acc >= r) break;
                    }
                    Board d = c;
                    d.make(om[j]);
                    if (d.king_sq(us) < 0) continue;
                    if (d.king_exposed(them)) { fused += p, fixed += p; continue; }  // our piece sees and takes the king
                    auto &g = grp[d.observation(us)];
                    Move am[256];
                    int an = d.gen_moves(am);
                    double bw = 0;
                    for (int a = 0; a < an && !g_abort; a++) {
                        Board e = d;
                        e.make(am[a]);
                        double v = e.king_sq(them) < 0 ? 1.0 : e.king_exposed(us) ? 0.0 : to_prob(-negamax(e, cfg.fg_depth, -INF, INF, 3, nodes));
                        g[am[a]] += p * v;
                        bw = std::max(bw, v);
                    }
                    fused += p * bw;
                }
                if (g_abort) break;
                double grouped = fixed;
                for (auto &kv : grp) {
                    double b = 0;
                    for (auto &mvv : kv.second) b = std::max(b, mvv.second);
                    grouped += b;
                }
                gap[i] = tw > 0 ? std::max(0.0, fused - grouped) / tw : 0.0;
            }
            bool done = !g_abort;
            g_deadline = saved_deadline, g_abort = false;
            last_fg = done ? 1 : -1;
            if (done) {
                fgap = gap;
                bv = -1e18;
                for (int i = 0; i < n; i++) {
                    if (sel[i] <= -1e8) continue;
                    if (fgap[i] >= 0) sel[i] -= cfg.fusion_k * fgap[i];
                    double v = sel[i] + 1e-6 * uniform();
                    if (v > bv) bv = v, best = i;
                }
            }
        }
        if (sfx_f) {  // handoff 166: the frozen affine transform after the evaluator blend, per root move
            fprintf(sfx_f, "{\"sfx_final\":%d,\"rm_ran\":%d,\"maia_max\":%g,\"exact_risk\":%d,\"rep_survival\":%d,\"moves\":[",
                    decisions + 1, (int)rm_ran, maia_max, cfg.exact_risk, cfg.rep_survival);
            for (int i = 0; i < n; i++) {
                auto it = own_history.find(keys[i]);
                double w = it != own_history.end() ? std::min(0.9, cfg.rep_weight * it->second) : 0.0;
                double tgt = cfg.rep_survival ? 0.5 * (1.0 - std::min(1.0, std::max(0.0, risk[i]))) : 0.5;
                fprintf(sfx_f, "%s{\"i\":%d,\"uci\":\"%s\",\"wsum\":%.17g,\"qpen\":%.17g,\"vos\":%.17g,\"rep_w\":%.17g,\"rep_tgt\":%.17g,"
                               "\"pol\":%.17g,\"surv\":%.17g,\"sel\":%.17g,\"live_sf\":[%d,%d,%.17g,%.17g,%.17g],\"u\":%.17g,\"risk\":%.17g}",
                        i ? "," : "", i, move_uci(mv[i]).c_str(), wsum[i], qpen[i], vos[i], w, tgt,
                        cfg.policy_lambda * std::max(logpi[i], cfg.policy_floor), surv(i), sel[i],
                        (int)sf_ran, (int)has_eval(i), sfsum[i], sfw[i], sfmin[i],
                        wsum[i] > 0 ? (cfg.exact_risk ? (1.0 - risk[i]) * (wsum[i] - imm[i] > 0 ? sum[i] / (wsum[i] - imm[i]) : 0.0) : sum[i] / wsum[i]) : 0.0,
                        risk[i]);
            }
            fprintf(sfx_f, "]}\n");
            fflush(sfx_f);
        }
        last_bl = blend_i < 0 ? std::string("-") : move_uci(mv[blend_i]);
        {
            int ra = (int)(std::max_element(sel_alt.begin(), sel_alt.end()) - sel_alt.begin());
            last_ro = sel_alt[ra] > -1e8 ? move_uci(mv[ra]) : std::string("-");
        }
        bool exploring = decisions < cfg.explore_plies;
        if (rm_ran && cfg.rm_mix && !exploring) {
            // Play the equilibrium mixed strategy (moves under 5% dropped as solver noise).
            double tot = 0;
            for (int i = 0; i < n; i++)
                if (rm_prob[i] >= 0.05 && sel[i] > -1e8) tot += rm_prob[i];
            double r = uniform() * tot;
            for (int i = 0; i < n && tot > 0; i++) {
                if (rm_prob[i] < 0.05 || sel[i] <= -1e8) continue;
                if (r < rm_prob[i]) { best = i; break; }
                r -= rm_prob[i];
            }
        } else if (exploring || cfg.mix_temp > 0) {
            // Sample among near-best moves (softmax on score): opening diversity, or a mixed
            // strategy for the whole game when --mix-temp is set.
            const std::vector<double> &sc = sel;
            double temp = exploring ? cfg.explore_temp : cfg.mix_temp;
            double margin = exploring ? cfg.explore_margin : cfg.mix_margin;
            double tot = 0;
            std::vector<double> pw(n, 0.0);
            for (int i = 0; i < n; i++)
                if (sc[i] >= bv - margin) tot += (pw[i] = std::exp((sc[i] - bv) / temp));
            double r = uniform() * tot;
            for (int i = 0; i < n; i++) {
                if (pw[i] <= 0) continue;
                if (r < pw[i]) { best = i; break; }
                r -= pw[i];
            }
        }
        if (trace_f) {  // handoff 163: every root move's stage (phase-1 rank value, deepened, Stockfish, final eligibility)
            fprintf(trace_f, "{\"trace\":%d,\"n\":%d,\"worlds_used\":%d,\"deep_accepted\":%s,\"deep_worlds\":%d,\"sf_ran\":%s,\"sf_boards\":%d,"
                             "\"cand\":%d,\"deepen_top\":%d,\"sf_top\":%d,\"chosen\":\"%s\",\"pre_s\":%.4f,\"p1_s\":%.4f,\"budget_s\":%.4f,\"total_s\":%.4f,\"moves\":[",
                    decisions + 1, n, used, last_deep > 0 ? "true" : "false", last_deep, sf_ran ? "true" : "false", last_sf, last_cand,
                    cfg.deepen_top, cfg.sf_top, move_uci(mv[best]).c_str(), tr_pre, tr_p1, tr_budget, now_s() - t0);
            for (int i = 0; i < n; i++) {
                double alive = wsum1[i] - imm1[i];
                double p1 = wsum1[i] <= 0 ? -1.0 : (cfg.exact_risk ? (1.0 - risk[i]) * (alive > 0 ? sum1[i] / alive : 0.0) : sum1[i] / wsum1[i]) + surv(i);
                fprintf(trace_f, "%s{\"uci\":\"%s\",\"p1\":%.12g,\"evaluated\":%s,\"deepened\":%s,\"sf\":%s,\"eligible\":%s,\"sel\":%.12g,\"risk\":%.9g,\"fgap\":%.9g}",
                        i ? "," : "", move_uci(mv[i]).c_str(), p1, wsum1[i] > 0 ? "true" : "false", deepened[i] ? "true" : "false",
                        (sf_cand.size() == (size_t)n && sf_cand[i]) ? "true" : "false", sel[i] > -1e8 ? "true" : "false", sel[i] > -1e8 ? sel[i] : -1.0, risk[i], fgap[i]);
            }
            fprintf(trace_f, "]}\n");
            fflush(trace_f);
        }
        if (export_f) {  // final deterministic scores (sel) after their last change; chosen = the move sent
            double wmax = 0;
            int greedy = -1;
            for (int i = 0; i < n; i++)
                if (sel[i] > -1e8) {
                    wmax = std::max(wmax, wsum[i]);
                    if (greedy < 0 || sel[i] > sel[greedy]) greedy = i;
                }
            fprintf(export_f, "{\"d\":%d,\"ply\":%d,\"side\":\"%s\",\"view\":\"%s\",\"clock\":%.3f,\"history_key\":\"%016llx\","
                              "\"oracle\":%d,\"score_kind\":\"c9_sel_v1\",\"exploring\":%s,\"sampled\":%s,\"candidates\":[",
                    decisions + 1, 2 * decisions + (us == BLACK ? 1 : 0), us == WHITE ? "white" : "black", prev_view.c_str(),
                    last_remaining, (unsigned long long)hist_hash, export_oracle, exploring ? "true" : "false",
                    (exploring || cfg.mix_temp > 0 || (rm_ran && cfg.rm_mix)) ? "true" : "false");
            bool first = true;
            for (int i = 0; i < n; i++) {
                if (sel[i] <= -1e8) continue;
                fprintf(export_f, "%s{\"uci\":\"%s\",\"score\":%.9g,\"risk\":%.9g,\"coverage\":%.9g,\"depth\":%d}", first ? "" : ",",
                        move_uci(mv[i]).c_str(), sel[i], risk[i], wmax > 0 ? wsum[i] / wmax : 0.0, no_world ? 0 : deepened[i] ? 2 : 1);
                first = false;
            }
            fprintf(export_f, "],\"baseline\":\"%s\",\"chosen\":\"%s\"}\n", greedy >= 0 ? move_uci(mv[greedy]).c_str() : "",
                    move_uci(mv[best]).c_str());
            fflush(export_f);
        }
        own_history[keys[best]]++;
        if (dump && used > 0) {
            std::vector<float> f;
            policy_features(f);
            fprintf(dump, "{\"d\":%d,\"us\":%d,\"f\":[", decisions + 1, us);
            bool first = true;
            for (int i = 0; i < N_POLICY_FEATURES; i++)
                if (f[i] != 0.0f) fprintf(dump, "%s[%d,%.4g]", first ? "" : ",", i, f[i]), first = false;
            fprintf(dump, "],\"m\":[");
            for (int i = 0; i < n; i++)
                fprintf(dump, "%s[\"%s\",%.4f,%.4f]", i ? "," : "", move_uci(mv[i]).c_str(), v1[i], wsum[i] > 0 ? adj[i] : -1.0);
            fprintf(dump, "],\"pick\":\"%s\",\"worlds\":%d,\"deep\":%d}\n", move_uci(mv[best]).c_str(), used, last_deep);
            fflush(dump);
        }
        return mv[best];
    }
};

int main(int argc, char **argv) {
    Config cfg;
    // Without --seed, draw a fresh seed: a fixed default would replay the same "random"
    // choices in every arena game against the same opponent. Local matches pass --seed.
    cfg.seed = std::random_device{}() ^ (unsigned)std::chrono::steady_clock::now().time_since_epoch().count();
    bool replay = false, explain = false, probe_mode = false;
    std::string export_path;
    std::string lb_path, book_path;
    std::string cfr_le_path, cfr_mlp_path, weights_path, dump_path, policy_path, sf_path, sf_net, om_path, risk_log_path, maia_cmd, lc0_path, lc0_net, prop_path;
    int oracle_diag = 0;  // diagnostic ceiling test only (tools/oracle_wrap.py)
    int reveal_king = 1, reveal_queen = -1, reveal_every = 1, reveal_from = 1, reveal_to = 1 << 30, reveal_ring = 0;  // --oracle-diagnostic 3
    int maia_elo = 1900;
    double om_temp = 1.0;
    double eval_mult = 1.0;
    for (int i = 1; i + 1 < argc; i += 2) {
        std::string k = argv[i];
        double v = atof(argv[i + 1]);
        if (k == "--seed") cfg.seed = (unsigned)v;
        else if (k == "--particles") cfg.cap = (int)v;
        else if (k == "--cap-mode") cfg.cap_mode = (int)v;
        else if (k == "--cap-beta") cfg.cap_beta = v;
        else if (k == "--cap-gamma") cfg.cap_gamma = v;
        else if (k == "--cap-defense") cfg.cap_defense = v;
        else if (k == "--depth") cfg.depth = (int)v;
        else if (k == "--search") {
            std::string sv = argv[i + 1];
            if (sv == "pomcp") cfg.search_mode = 1;
            else if (sv == "cfr") cfg.search_mode = 2;
            else if (sv == "default") cfg.search_mode = 0;
            else { fprintf(stderr, "--search: default or pomcp\n"); return 2; }
        }
        else if (k == "--mc-depth") cfg.mc_depth = (int)v;
        else if (k == "--mc-c") cfg.mc_c = v;
        else if (k == "--mc-nodes") cfg.mc_nodes = (int)v;
        else if (k == "--mc-frac") cfg.mc_frac = v;
        else if (k == "--mc-opp") cfg.mc_opp = (int)v;
        else if (k == "--mc-risk") cfg.mc_risk = (int)v;
        else if (k == "--worlds") cfg.max_worlds = (int)v;
        else if (k == "--min-worlds") cfg.min_worlds = (int)v;
        else if (k == "--time-frac") cfg.time_frac = v;
        else if (k == "--time-div") cfg.time_div = v;
        else if (k == "--time-add") cfg.time_add = v;
        else if (k == "--time-cap") cfg.time_cap = v;
        else if (k == "--time-open") cfg.time_open = (int)v;
        else if (k == "--time-open-frac") cfg.time_open_frac = v;
        else if (k == "--time-ext") cfg.time_ext = v;
        else if (k == "--time-ext-n") cfg.time_ext_n = (int)v;
        else if (k == "--time-ext-eps") cfg.time_ext_eps = v;
        else if (k == "--time-floor") cfg.time_floor = v;
        else if (k == "--hidden-check") cfg.hidden_check = v;
        else if (k == "--hidden-check-phase") {
            double a, b, c;
            if (sscanf(argv[i + 1], "%lf,%lf,%lf", &a, &b, &c) != 3 || a < 0 || a > 1 || b < 0 || b > 1 || c < 0 || c > 1) {
                fprintf(stderr, "--hidden-check-phase needs three values in [0,1]: a,b,c\n");
                return 2;
            }
            cfg.hc_phase[0] = a, cfg.hc_phase[1] = b, cfg.hc_phase[2] = c;
        }
        else if (k == "--scale") cfg.scale = v;
        else if (k == "--blind-defense") cfg.blind_defense = v;
        else if (k == "--prior") cfg.prior = (int)v;
        else if (k == "--rep-weight") cfg.rep_weight = v;
        else if (k == "--rep-survival") cfg.rep_survival = (int)v;
        else if (k == "--explore") cfg.explore_plies = (int)v;
        else if (k == "--exact-risk") cfg.exact_risk = (int)v;
        else if (k == "--weighted-worlds") cfg.weighted_worlds = (int)v;
        else if (k == "--deepen") cfg.deepen_top = (int)v;
        else if (k == "--late-move") cfg.late_move = (int)v;
        else if (k == "--late-extra") cfg.late_extra = (int)v;
        else if (k == "--om-temp") om_temp = v;
        else if (k == "--check-ext") g_check_ext = (int)v;
        else if (k == "--deepen-share") cfg.deepen_share = v;
        else if (k == "--deepen-min") cfg.deepen_min_worlds = (int)v;
        else if (k == "--explore-margin") cfg.explore_margin = v;
        else if (k == "--explore-temp") cfg.explore_temp = v;
        else if (k == "--weights") weights_path = argv[i + 1];
        else if (k == "--cfr-le") cfr_le_path = argv[i + 1];
        else if (k == "--cfr-le-mlp") cfr_mlp_path = argv[i + 1];
        else if (k == "--dump") dump_path = argv[i + 1];
        else if (k == "--risk-log") risk_log_path = argv[i + 1];
        else if (k == "--export-decisions") export_path = argv[i + 1];
        else if (k == "--policy") policy_path = argv[i + 1];
        else if (k == "--om") om_path = argv[i + 1];
        else if (k == "--proposer") prop_path = argv[i + 1];
        else if (k == "--lb") lb_path = argv[i + 1];
        else if (k == "--book") book_path = argv[i + 1];
        else if (k == "--lb-king") cfg.lb_king = v;
        else if (k == "--lb-queen") cfg.lb_queen = v;
        else if (k == "--lb-other") cfg.lb_other = v;
        else if (k == "--risk-dump") cfg.risk_dump = (int)v;
        else if (k == "--temp-dump") cfg.temp_dump = (int)v;
        else if (k == "--cfr-rcal-a") cfg.cfr_rcal_a = v;
        else if (k == "--cfr-rcal-b") cfg.cfr_rcal_b = v;
        else if (k == "--om-check-boost") cfg.om_check_boost = v;
        else if (k == "--om-class-mult" || k == "--om-class-mult-h" || k == "--om-class-phase" || k == "--om-hchk-piece" ||
                 k == "--om-hchk-qphase" || k == "--om-class-thr" || k == "--om-class-grd" || k == "--om-class-kz" || k == "--om-hchk-view" || k == "--om-hid-curve" || k == "--world-temp-curve") {
            std::vector<double> &dst = k == "--om-class-mult" ? cfg.om_cm : k == "--om-class-mult-h" ? cfg.om_cmh
                                     : k == "--om-class-phase" ? cfg.om_cphase : k == "--om-hchk-piece" ? cfg.om_hpc
                                     : k == "--om-hchk-qphase" ? cfg.om_hqph : k == "--om-class-thr" ? cfg.om_thr : k == "--om-class-grd" ? cfg.om_grd : k == "--om-class-kz" ? cfg.om_kz : k == "--om-hchk-view" ? cfg.om_hview
                                     : k == "--world-temp-curve" ? cfg.world_temp_curve : cfg.om_hcurve;
            size_t want = k == "--om-hchk-view" ? 2 : k == "--om-class-phase" ? 20 : k == "--om-hchk-piece" ? 6 : k == "--om-hchk-qphase" || k == "--om-class-thr" || k == "--om-class-grd" || k == "--om-class-kz" ? 5 : 4;
            dst.clear();
            std::stringstream ss(argv[i + 1]);
            std::string tok;
            while (std::getline(ss, tok, ',')) dst.push_back(std::stod(tok));
            if (dst.size() != want || std::any_of(dst.begin(), dst.end(), [](double x) { return !(x > 0) || !std::isfinite(x); })) {
                fprintf(stderr, "%s needs %zu comma-separated positive values\n", k.c_str(), want);
                exit(2);
            }
        }
        else if (k == "--om-terms-sf" || k == "--om-terms-nosf") {
            std::vector<double> &dst = k == "--om-terms-sf" ? cfg.om_terms_sf : cfg.om_terms_nosf;
            dst.clear();
            std::stringstream ss(argv[i + 1]);
            std::string tok;
            while (std::getline(ss, tok, ',')) dst.push_back(std::stod(tok));
            if (dst.size() != 40 || std::any_of(dst.begin(), dst.end(), [](double x) { return !(x > 0) || !std::isfinite(x); })) {
                fprintf(stderr, "%s needs 40 comma-separated positive values (8 terms x 5 phase bins, term-major)\n", k.c_str());
                exit(2);
            }
        }
        else if (k == "--sf-prior-q2") {
            cfg.sf_q2.clear();
            std::stringstream ss(argv[i + 1]);
            std::string tok;
            while (std::getline(ss, tok, ',')) cfg.sf_q2.push_back(std::stod(tok));
            if (cfg.sf_q2.size() != 35 || std::any_of(cfg.sf_q2.begin(), cfg.sf_q2.end(), [](double x) { return !std::isfinite(x); })) {
                fprintf(stderr, "--sf-prior-q2 needs 35 comma-separated finite values (7 per phase bin, bin-major)\n");
                exit(2);
            }
        }
        else if (k == "--sf-prior-quad") {
            cfg.sf_quad.clear();
            std::stringstream ss(argv[i + 1]);
            std::string tok;
            while (std::getline(ss, tok, ',')) cfg.sf_quad.push_back(std::stod(tok));
            if (cfg.sf_quad.size() != 10 || std::any_of(cfg.sf_quad.begin(), cfg.sf_quad.end(), [](double x) { return !std::isfinite(x); })) {
                fprintf(stderr, "--sf-prior-quad needs 10 comma-separated finite values (a,b per phase bin)\n");
                exit(2);
            }
        }
        else if (k == "--om-heavy") cfg.om_heavy = (int)v;
        else if (k == "--oracle-diagnostic") oracle_diag = (int)v;
        else if (k == "--reveal-king") reveal_king = (int)v;
        else if (k == "--reveal-queen") reveal_queen = (int)v;
        else if (k == "--reveal-every") reveal_every = std::max(1, (int)v);
        else if (k == "--reveal-from") reveal_from = (int)v;
        else if (k == "--reveal-to") reveal_to = (int)v;
        else if (k == "--reveal-king-ring") reveal_ring = (int)v;
        else if (k == "--world-order") cfg.world_order = (int)v;
        else if (k == "--world-key") cfg.world_key = (int)v;
        else if (k == "--world-scope") cfg.world_scope = (int)v;
        else if (k == "--world-temp") cfg.world_temp = v;
        else if (k == "--def-prior") cfg.def_prior = v;
        else if (k == "--prop-regen") cfg.prop_regen = (int)v;
        else if (k == "--prop-mix") cfg.prop_mix = v;
        else if (k == "--prop-draws") cfg.prop_draws = (int)v;
        else if (k == "--policy-top") cfg.policy_top = (int)v;
        else if (k == "--policy-lambda") cfg.policy_lambda = v;
        else if (k == "--policy-floor") cfg.policy_floor = v;
        else if (k == "--mix-temp") cfg.mix_temp = v;
        else if (k == "--mix-margin") cfg.mix_margin = v;
        else if (k == "--sf") sf_path = argv[i + 1];
        else if (k == "--sf-net") sf_net = argv[i + 1];
        else if (k == "--sf-top") cfg.sf_top = (int)v;
        else if (k == "--sf-nodes") cfg.sf_nodes = (int)v;
        else if (k == "--sf-total") cfg.sf_total = v;
        else if (k == "--sf-tail") cfg.sf_tail = v;
        else if (k == "--small-belief") cfg.small_belief = (int)v;
        else if (k == "--abort-fast") cfg.abort_fast = (int)v;
        else if (k == "--sf-weight") cfg.sf_weight = v;
        else if (k == "--sf-worst") cfg.sf_worst = v;
        else if (k == "--risk-a") cfg.risk_a = v;
        else if (k == "--risk-b") cfg.risk_b = v;
        else if (k == "--threat-k") cfg.threat_k = v;
        else if (k == "--queen-k") cfg.queen_k = v;
        else if (k == "--white-book") cfg.white_book = (int)v;
        else if (k == "--vos-k") cfg.vos_k = v;
        else if (k == "--fusion-k") cfg.fusion_k = v;
        else if (k == "--cfr-worlds") cfg.cfr_worlds = (int)v;
        else if (k == "--cfr-leaf-depth") cfg.cfr_leaf_depth = (int)v;
        else if (k == "--cfr-max-nodes") cfg.cfr_max_nodes = (int)v;
        else if (k == "--cfr-expand") cfg.cfr_expand = (int)v;
        else if (k == "--cfr-frac") cfg.cfr_frac = v;
        else if (k == "--cfr-c") cfg.cfr_c = v;
        else if (k == "--cfr-sf") cfg.cfr_sf = (int)v;
        else if (k == "--cfr-decoys") cfg.cfr_decoys = (int)v;
        else if (k == "--cfr-pick") cfg.cfr_pick = (int)v;
        else if (k == "--cfr-mix-eps") cfg.cfr_mix_eps = v;
        else if (k == "--cfr-safe") cfg.cfr_safe = v;
        else if (k == "--cfr-qsafe") cfg.cfr_qsafe = v;
        else if (k == "--cfr-qpen") cfg.cfr_qpen = v;
        else if (k == "--cfr-ppen") cfg.cfr_ppen = v;
        else if (k == "--cfr-rep") cfg.cfr_rep = (int)v;
        else if (k == "--cfr-rep-eps") cfg.cfr_rep_eps = v;
        else if (k == "--cfr-prior") cfg.cfr_prior = v;
        else if (k == "--cfr-om-p") cfg.cfr_om_p = v;
        else if (k == "--cfr-r0") cfg.cfr_r0 = v;
        else if (k == "--cfr-verify") cfg.cfr_verify = (int)v;
        else if (k == "--cfr-verify-eps") cfg.cfr_verify_eps = v;
        else if (k == "--cfr-verify-boards") cfg.cfr_verify_boards = (int)v;
        else if (k == "--cfr-verify-share") cfg.cfr_verify_share = v;
        else if (k == "--cfr-verify-margin") cfg.cfr_verify_margin = v;
        else if (k == "--cfr-le-w") cfg.cfr_le_w = v;
        else if (k == "--cfr-le-w-late") cfg.cfr_le_w_late = v;
        else if (k == "--cfr-le-switch") cfg.cfr_le_switch = (int)v;
        else if (k == "--cfr-scale") cfg.cfr_scale = v;
        else if (k == "--cfr-reuse") cfg.cfr_reuse = (int)v;
        else if (k == "--cfr-gadget") cfg.cfr_gadget = (int)v;
        else if (k == "--cfr-pcfr") cfg.cfr_pcfr = (int)v;
        else if (k == "--cfr-var") cfg.cfr_var = (int)v;
        else if (k == "--cfr-uniform") cfg.cfr_uniform = (int)v;
        else if (k == "--cfr-reuse-max") cfg.cfr_reuse_max = (int)v;
        else if (k == "--cfr-reuse-dw") cfg.cfr_reuse_dw = v;
        else if (k == "--cfr-decoy-w") cfg.cfr_decoy_w = v;
        else if (k == "--cfr-sf-depth") cfg.cfr_sf_depth = (int)v;
        else if (k == "--fg-time") cfg.fg_time = v;
        else if (k == "--fg-worlds") cfg.fg_worlds = (int)v;
        else if (k == "--fg-top") cfg.fg_top = (int)v;
        else if (k == "--fg-depth") cfg.fg_depth = (int)v;
        else if (k == "--maia") maia_cmd = argv[i + 1];
        else if (k == "--maia-elo") maia_elo = (int)v;
        else if (k == "--maia-play") cfg.maia_play = (int)v;
        else if (k == "--maia-weight") cfg.maia_weight = v;
        else if (k == "--maia-worlds") cfg.maia_worlds = (int)v;
        else if (k == "--maia-value") cfg.maia_value = v;
        else if (k == "--lc0") lc0_path = argv[i + 1];
        else if (k == "--lc0-net") lc0_net = argv[i + 1];
        else if (k == "--lc0-value") cfg.lc0_value = v;
        else if (k == "--lc0-nodes") cfg.lc0_nodes = (int)v;
        else if (k == "--eval-worlds") cfg.eval_worlds = (int)v;
        else if (k == "--sf-soft") cfg.sf_soft = v;
        else if (k == "--om-adapt") cfg.om_adapt = (int)v;
        else if (k == "--hist-merge") cfg.hist_merge = (int)v;
        else if (k == "--threat-worlds") cfg.threat_worlds = (int)v;
        else if (k == "--sf-time") cfg.sf_time = v;
        else if (k == "--sf-min-worlds") cfg.sf_min_worlds = (int)v;
        else if (k == "--sf-policy-extra") cfg.sf_policy_extra = (int)v;
        else if (k == "--rm-top") cfg.rm_top = (int)v;
        else if (k == "--rm-worlds") cfg.rm_worlds = (int)v;
        else if (k == "--rm-min-worlds") cfg.rm_min_worlds = (int)v;
        else if (k == "--rm-iters") cfg.rm_iters = (int)v;
        else if (k == "--rm-time") cfg.rm_time = v;
        else if (k == "--rm-mix") cfg.rm_mix = (int)v;
        else if (k == "--eval-mult") eval_mult = v;
        else if (k == "--prior-temp") cfg.prior_temp = v;
        else if (k == "--prior-eps") cfg.prior_eps = v;
        else if (k == "--om-weight") cfg.om_weight = v;
        else if (k == "--om-max") cfg.om_max = (int)v;
        else if (k == "--sf-prior-weight") cfg.sf_prior_weight = v;
        else if (k == "--sf-prior-temp") cfg.sf_prior_temp = v;
        else if (k == "--sf-prior-pen") cfg.sf_prior_pen = v;
        else if (k == "--sf-prior-parents") cfg.sf_prior_parents = (int)v;
        else if (k == "--sf-prior-depth") cfg.sf_prior_depth = (int)v;
        else if (k == "--sf-prior-ms") cfg.sf_prior_ms = v;
        else if (k == "--sf-prior-log") cfg.sf_prior_log = (int)v;
        else if (k == "--om-reply") cfg.om_reply = v;
        else if (k == "--verbose") cfg.verbose = v != 0;
        else if (k == "--replay") replay = v != 0;
        else if (k == "--explain") explain = v != 0;
        else if (k == "--probe") probe_mode = v != 0;
    }
    static SFBridge SF;
    if (!sf_path.empty()) {
        // If Stockfish cannot start (missing binary, unsupported CPU instructions), play on
        // with our own evaluation rather than forfeiting.
        if (SF.start(sf_path, sf_net)) g_sf = &SF;
        else fprintf(stderr, "stockfish unavailable (%s): continuing without it\n", sf_path.c_str());
    }
    static MaiaBridge MAIA;
    if (!maia_cmd.empty()) {  // --maia: path to tools/maia_server.sh
        if (MAIA.start(maia_cmd + " --elo " + std::to_string(maia_elo))) g_maia = &MAIA;
        else fprintf(stderr, "maia unavailable (%s): continuing without it\n", maia_cmd.c_str());
    }
    static SFBridge LC0;
    if (!lc0_path.empty()) {
        if (LC0.start(lc0_path, lc0_net, "WeightsFile")) g_lc0 = &LC0;
        else fprintf(stderr, "lc0 unavailable (%s): continuing without it\n", lc0_path.c_str());
    }
    static OppModel OM;
    static ProposerNet PROP;
    if (!prop_path.empty()) {
        if (!PROP.load(prop_path.c_str()) || PROP.nf != N_POLICY_FEATURES + 384) {
            fprintf(stderr, "failed to load proposer %s\n", prop_path.c_str());
            return 2;
        }
        g_prop = &PROP;
    }
    static BeliefResidual LB;
    if (!lb_path.empty()) {
        if (!LB.load(lb_path.c_str())) {
            fprintf(stderr, "failed to load learned belief %s\n", lb_path.c_str());
            return 2;
        }
        g_lb = &LB;
    }
    if (!book_path.empty()) {
        FILE *bf = fopen(book_path.c_str(), "r");
        if (!bf) { fprintf(stderr, "failed to open book %s\n", book_path.c_str()); return 2; }
        unsigned long long h;
        char mv[8];
        while (fscanf(bf, "%llx %7s %*[^\n]", &h, mv) == 2) g_book[h] = parse_uci(mv);
        fclose(bf);
        if (g_book.empty()) { fprintf(stderr, "empty book %s\n", book_path.c_str()); return 2; }
    }
    if ((cfg.prop_regen || cfg.prop_mix > 0 || cfg.cap_mode == 2) && !g_prop) { fprintf(stderr, "--prop-regen/--prop-mix/--cap-mode 2 need --proposer\n"); return 2; }
    if (cfg.cap_mode == 2 && !(cfg.cap_defense > 0 && cfg.cap_defense <= 1)) { fprintf(stderr, "--cap-defense must be in (0, 1]\n"); return 2; }
    if (!(cfg.prop_mix >= 0 && cfg.prop_mix < 1) || cfg.prop_draws < 1) { fprintf(stderr, "bad --prop-mix or --prop-draws\n"); return 2; }
    if (!om_path.empty()) {
        if (!OM.load(om_path.c_str())) {
            fprintf(stderr, "failed to load opponent model %s\n", om_path.c_str());
            return 1;
        }
        if (!(om_temp > 0 && std::isfinite(om_temp))) {
            fprintf(stderr, "--om-temp must be positive and finite\n");
            return 1;
        }
        OM.temp = om_temp;
        g_om = &OM;
    }
    if (!(cfg.sf_prior_weight >= 0 && cfg.sf_prior_weight <= 1 && cfg.sf_prior_temp > 0 && std::isfinite(cfg.sf_prior_temp) &&
          cfg.sf_prior_pen >= 0 && std::isfinite(cfg.sf_prior_pen) && cfg.sf_prior_parents >= 0 &&
          cfg.sf_prior_depth >= 1 && cfg.sf_prior_depth <= 30 && cfg.sf_prior_ms >= 0 && std::isfinite(cfg.sf_prior_ms))) {
        fprintf(stderr, "--sf-prior-*: weight in [0,1], positive finite temp, finite pen >= 0, depth 1..30, parents/ms >= 0\n");
        return 1;
    }
    if (!cfg.om_cphase.empty() && (cfg.om_cm.empty() || cfg.om_check_boost != 1.0)) {
        fprintf(stderr, "--om-class-phase needs --om-class-mult and no --om-check-boost\n");
        return 1;
    }
    if ((!cfg.om_hpc.empty() && cfg.om_cm.empty()) || (!cfg.om_hqph.empty() && cfg.om_hpc.empty())) {
        fprintf(stderr, "--om-hchk-piece needs --om-class-mult; --om-hchk-qphase needs --om-hchk-piece\n");
        return 1;
    }
    if ((!cfg.om_thr.empty() || !cfg.om_grd.empty() || !cfg.om_kz.empty() || !cfg.om_hview.empty() || !cfg.om_hcurve.empty()) && (cfg.om_cm.empty() || cfg.om_check_boost != 1.0)) {
        fprintf(stderr, "--om-class-thr, --om-class-grd, --om-class-kz, --om-hchk-view and --om-hid-curve need --om-class-mult and no --om-check-boost\n");
        return 1;
    }
    if (!cfg.om_hcurve.empty() && (!cfg.om_cphase.empty() || !cfg.om_hpc.empty())) {
        fprintf(stderr, "--om-hid-curve cannot be combined with --om-class-phase or --om-hchk-piece\n");
        return 1;
    }
    if (!cfg.sf_quad.empty() && !cfg.sf_q2.empty()) {  // --sf-prior-q2 contains the quadratic in r (c6, c7)
        fprintf(stderr, "--sf-prior-quad and --sf-prior-q2 are exclusive\n");
        exit(2);
    }
    if (cfg.sf_prior_weight > 0 && cfg.om_adapt) {  // adaptation's evidence would omit the Stockfish part
        fprintf(stderr, "--sf-prior-weight and --om-adapt cannot be combined\n");
        return 1;
    }
    if (!(cfg.prior_temp > 0 && std::isfinite(cfg.prior_temp))) {
        fprintf(stderr, "--prior-temp must be positive and finite\n");
        return 1;
    }
    static PolicyNet P;
    if (!policy_path.empty()) {
        if (!P.load(policy_path.c_str())) {
            fprintf(stderr, "failed to load policy %s\n", policy_path.c_str());
            return 1;
        }
        if (P.nf != N_POLICY_FEATURES) {  // a history-model file (1352 inputs) would read past our features
            fprintf(stderr, "policy %s has %d inputs, expected %d\n", policy_path.c_str(), P.nf, N_POLICY_FEATURES);
            return 1;
        }
        g_policy = &P;
    }
    static learned::Weights W;
    if (!weights_path.empty()) {
        if (!learned::load(W, weights_path.c_str())) {
            fprintf(stderr, "failed to load weights %s\n", weights_path.c_str());
            return 1;
        }
        g_learned = &W;
        g_learned_scale = (float)(cfg.scale * eval_mult);
    }
    static learned::Weights LE;
    if (!cfr_le_path.empty()) {
        if (!learned::load(LE, cfr_le_path.c_str())) {
            fprintf(stderr, "failed to load weights %s\n", cfr_le_path.c_str());
            return 1;
        }
        g_cfr_le = &LE;
    }
    static learned::Mlp LM;
    if (!cfr_mlp_path.empty()) {
        if (!LM.load(cfr_mlp_path.c_str())) {
            fprintf(stderr, "failed to load mlp %s\n", cfr_mlp_path.c_str());
            return 1;
        }
        g_cfr_mlp = &LM;
    }
    std::string line;
    if (!std::getline(std::cin, line)) return 0;
    if (!std::getline(std::cin, line)) return 0;
    int color = (line.size() && (line[0] == 'b' || line[0] == 'B')) ? BLACK : WHITE;
    Agent agent(color, cfg);
    agent.explain = explain;
    agent.reveal_king = reveal_king, agent.reveal_queen = reveal_queen;
    agent.reveal_every = reveal_every, agent.reveal_from = reveal_from, agent.reveal_to = reveal_to, agent.reveal_ring = reveal_ring;
    if (!dump_path.empty()) {
        dump_path += color == WHITE ? "_w.jsonl" : "_b.jsonl";
        agent.dump = fopen(dump_path.c_str(), "w");
    }
    if (!export_path.empty()) {  // sidecar, like --risk-log; header line: the full command, for the engine manifest
        export_path += color == WHITE ? "_w.jsonl" : "_b.jsonl";
        agent.export_f = fopen(export_path.c_str(), "w");
        agent.export_oracle = oracle_diag;
        if (agent.export_f) {
            fprintf(agent.export_f, "{\"header\":1,\"oracle\":%d,\"argv\":[", oracle_diag);
            for (int a = 0; a < argc; a++) {
                std::string s = argv[a], e;
                for (char ch : s) e += ch == '"' || ch == '\\' ? std::string("\\") + ch : std::string(1, ch);
                fprintf(agent.export_f, "%s\"%s\"", a ? "," : "", e.c_str());
            }
            fprintf(agent.export_f, "]}\n");
        }
    }
    if (!risk_log_path.empty()) {  // sidecar file: stdout stays the referee protocol
        risk_log_path += color == WHITE ? "_w.jsonl" : "_b.jsonl";
        agent.risk_log = fopen(risk_log_path.c_str(), "w");
    }
    if (probe_mode) {  // arm 1 offline probe: O <view>, A <our recorded move>, P <seed> <root1> <root2> | P <seed> auto
        while (std::getline(std::cin, line)) {
            while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
            if (line.rfind("O ", 0) == 0 && line.size() == 66) agent.observe(line.substr(2));
            else if (line.rfind("A ", 0) == 0) agent.advance_recorded_move(parse_uci(line.substr(2)));
            else if (line.rfind("P ", 0) == 0) {
                std::istringstream is(line.substr(2));
                unsigned long long sd;
                std::string r1, r2;
                if (!(is >> sd >> r1)) { fprintf(stderr, "malformed P line: %s\n", line.c_str()); return 2; }
                std::vector<Move> roots;
                if (r1 != "auto") {
                    if (!(is >> r2)) { fprintf(stderr, "P needs two root moves or auto\n"); return 2; }
                    roots = {parse_uci(r1), parse_uci(r2)};
                }
                size_t nw = 0;  // optional trailing board count (default 8) and leaf search depth (default 0: static)
                int ld = 0;
                is >> nw >> ld;
                agent.probe_observations(sd, roots, nw, ld);
            } else if (line == "W") {  // coverage diagnosis: world-list statistics for orders 0, 1, 2
                agent.probe_worlds();
            } else if (line.rfind("R ", 0) == 0) {  // coverage diagnosis: R <n> <budget_s> repeated decisions
                std::istringstream is(line.substr(2));
                int nr;
                double bud;
                if (!(is >> nr >> bud) || nr < 1 || !(bud > 0)) { fprintf(stderr, "malformed R line: %s\n", line.c_str()); return 2; }
                agent.probe_repeat(nr, bud);
            } else if (line.rfind("Z ", 0) == 0) {  // Plan A oracle decision: Z <board64> <n>: the belief replaced by
                // 128 equal copies of the true board (as the full-board oracle runs), then n traced decisions
                agent.probe_oracle(line.substr(2, 64), atoi(line.c_str() + 67));
            } else if (line == "L" && g_lb) {  // Plan A parity probe
                agent.probe_lb();
            } else if (line.rfind("X ", 0) == 0) {  // handoff 166 Stockfish decomposition: X <B>
                std::istringstream is(line.substr(2));
                int bb;
                if (!(is >> bb) || bb < 1) { fprintf(stderr, "malformed X line: %s\n", line.c_str()); return 2; }
                agent.sfx_B = bb;
                agent.sfx_f = stdout;
                agent.probe_repeat(1, 1.0);
                agent.sfx_f = nullptr;
            } else if (line.rfind("M ", 0) == 0) {  // handoff 164 table: M <seed_a> <seed_b> <draws>
                std::istringstream is(line.substr(2));
                unsigned long long sa, sb;
                int dr;
                if (!(is >> sa >> sb >> dr) || dr < 1) { fprintf(stderr, "malformed M line: %s\n", line.c_str()); return 2; }
                agent.table_seed[0] = sa, agent.table_seed[1] = sb, agent.table_draws = dr;
                agent.table_f = stdout;
                agent.probe_repeat(1, 1.0);
                agent.table_f = nullptr;
            } else if (line.rfind("C ", 0) == 0) {  // handoff 163 admission probe: C <budget_s> <seed_a> <seed_b>
                std::istringstream is(line.substr(2));
                double bud;
                unsigned long long sa, sb;
                if (!(is >> bud >> sa >> sb) || !(bud > 0)) { fprintf(stderr, "malformed C line: %s\n", line.c_str()); return 2; }
                agent.probe_admission(bud, sa, sb);
            } else if (line.rfind("S ", 0) == 0) {  // review 161 scouting table: S <seed> [worlds [cap multiplier]]
                std::istringstream is(line.substr(2));
                unsigned long long sd;
                size_t nw = 0;
                int cm = 1;
                if (!(is >> sd)) { fprintf(stderr, "malformed S line: %s\n", line.c_str()); return 2; }
                is >> nw >> cm;
                agent.probe_scout(sd, nw, cm);
            } else if (line.rfind("Q ", 0) == 0) {  // shared-table oracle probe: Q <seed_b> <seed_k> <order> <board64> <side> <castle> <ep> <halfmove>
                std::istringstream is(line.substr(2));
                unsigned long long sb, sk;
                int ord, sd, cs, ep, hm;
                std::string b64;
                Board tb;
                if (!(is >> sb >> sk >> ord >> b64 >> sd >> cs >> ep >> hm) || hm < 0 || hm > 1000 || !tb.from_strings(b64, sd, cs, ep)) {
                    fprintf(stderr, "malformed Q line: %s\n", line.c_str());
                    return 2;
                }
                tb.halfmove = hm;
                agent.probe_oracle(sb, sk, ord, tb);
            } else if (!line.empty()) { fprintf(stderr, "probe mode: unknown line: %s\n", line.c_str()); return 2; }
        }
        return 0;
    }
    if (replay) {
        while (std::getline(std::cin, line)) {
            if (line.rfind("O ", 0) == 0) agent.observe(line.substr(2));
            else if (line.rfind("T ", 0) == 0) agent.diagnose(line.substr(2, 64), parse_uci(line.substr(67)));
        }
        return 0;
    }
    std::cout << "ready" << std::endl;
    while (std::getline(std::cin, line)) {
        while (!line.empty() && (line.back() == '\r' || line.back() == ' ')) line.pop_back();
        if (line.size() == 64) {
            agent.observe(line);
            continue;
        }
        if (oracle_diag && line.rfind("X ", 0) == 0) {  // diagnostic: "X <board64> <side> <castle> <ep> <halfmove>"
            std::istringstream is(line.substr(2));
            std::string b64;
            int sd, cs, ep, hm;
            Board tb;
            if (!(is >> b64 >> sd >> cs >> ep >> hm) || hm < 0 || hm > 1000 || !tb.from_strings(b64, sd, cs, ep)) {
                fprintf(stderr, "bad X line\n");
                return 2;
            }
            tb.halfmove = hm;  // review 155: from_strings clears it; Stockfish and the 50-move rule need the real one
            agent.set_oracle(tb, oracle_diag);
            continue;
        }
        if (line.empty()) continue;
        if (line.rfind("F ", 0) == 0) {  // Nov 19, local tests from real game prefixes (tools/force_wrap.py): play this
            Move fm = parse_uci(line.substr(2));  // recorded move as ours, with probe replays' bookkeeping; never sent by the arena
            agent.advance_recorded_move(fm);
            std::cout << "move " << move_uci(fm) << std::endl;
            continue;
        }
        char *end = nullptr;
        double remaining = strtod(line.c_str(), &end);
        if (end == line.c_str()) continue;
        Move m = agent.choose(remaining);
        std::cout << "move " << move_uci(m) << std::endl;
    }
    return 0;
}
