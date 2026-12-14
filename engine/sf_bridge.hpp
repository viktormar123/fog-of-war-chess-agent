// Stockfish as a leaf evaluator over belief samples ("posterior-weighted Stockfish").
// One persistent Stockfish process; per sampled full board, one MultiPV search restricted
// to our candidate moves returns each move's expected score (from Stockfish's WDL model).
// Stockfish plays orthodox chess on a full board: the caller handles Fog-of-War-only cases
// (king capture, moves that are illegal in orthodox chess) with its own rules.
#pragma once
#include <poll.h>
#include <signal.h>
#include <sys/wait.h>
#include <unistd.h>

#include <chrono>

#include <cstdio>
#include <cstring>
#include <string>
#include <vector>

#include "fow.hpp"

inline std::string board_fen(const Board &b) {
    std::string f;
    for (int r = 7; r >= 0; r--) {
        int empty = 0;
        for (int c = 0; c < 8; c++) {
            int code = b.sq[r * 8 + c];
            if (code < 0) { empty++; continue; }
            if (empty) f += char('0' + empty), empty = 0;
            f += piece_char(code);
        }
        if (empty) f += char('0' + empty);
        if (r) f += '/';
    }
    f += b.side == WHITE ? " w " : " b ";
    std::string cr;
    // Only rights whose king and rook are on their home squares (Stockfish rejects others).
    if (b.sq[4] == KING && b.sq[7] == ROOK && (b.castle & 1)) cr += 'K';
    if (b.sq[4] == KING && b.sq[0] == ROOK && (b.castle & 2)) cr += 'Q';
    if (b.sq[60] == 6 + KING && b.sq[63] == 6 + ROOK && (b.castle & 4)) cr += 'k';
    if (b.sq[60] == 6 + KING && b.sq[56] == 6 + ROOK && (b.castle & 8)) cr += 'q';
    f += cr.empty() ? "-" : cr;
    f += " ";
    if (b.ep >= 0) f += char('a' + b.ep % 8), f += char('1' + b.ep / 8);
    else f += "-";
    f += " " + std::to_string(std::min(b.halfmove, 99)) + " 1";
    return f;
}

class SFBridge {
   public:
    bool ok = false;
    int movetime_ms = 250;
    std::vector<char> last_bound;  // per requested move of the last score_moves: 1 = only a bound line (diagnostic)
    int failures = 0, restarts = 0, timeouts = 0;  // engine health, also reported on stderr (kept in the replay)

    // net: optional NNUE file to load (for builds without an embedded network).
    // net_option: "EvalFile" for Stockfish, "WeightsFile" for Lc0.
    bool start(const std::string &path, const std::string &net = "", const std::string &net_option = "EvalFile",
               int startup_ms = 8000) {
        s_path = path, s_net = net, s_opt = net_option;
        buf.clear();
        multipv = 0;  // a new engine has its own defaults: options are sent again (review 137)
        int in[2], out[2];
        if (pipe(in) || pipe(out)) return false;
        signal(SIGPIPE, SIG_IGN);  // a dead Stockfish must not kill us on write; send() reports it
        pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(in[0], 0), dup2(out[1], 1);
            close(in[1]), close(out[0]);
            execl(path.c_str(), path.c_str(), (char *)nullptr);
            _exit(127);
        }
        close(in[0]), close(out[1]);
        to = in[1], from = out[0];
        // One startup budget for everything (the referee allows 15 s before the clock starts).
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(startup_ms);
        send("uci");
        if (!wait_for("uciok", deadline)) return fail("no uciok");
        send("setoption name Threads value 1");
        send("setoption name Hash value 16");
        send("setoption name UCI_ShowWDL value true");
        if (!net.empty()) send("setoption name " + net_option + " value " + net);
        send("isready");
        if (!wait_for("readyok", deadline)) return fail("no readyok");  // includes loading the network
        return ok = true;
    }

    ~SFBridge() {
        if (pid > 0) kill(pid, SIGKILL);
    }

    // After a failure: start a fresh engine (bounded startup), logged on stderr.
    bool restart(int startup_ms = 3000) {
        if (ok || s_path.empty()) return ok;
        restarts++;
        auto t = std::chrono::steady_clock::now();
        bool r = start(s_path, s_net, s_opt, startup_ms);
        fprintf(stderr, "engine-restart %s: %s after %d ms (limit %d ms)\n", s_path.c_str(), r ? "ok" : "failed",
                ms_since(t), startup_ms);
        return r;
    }
    static int ms_since(std::chrono::steady_clock::time_point t) {
        return (int)std::chrono::duration_cast<std::chrono::milliseconds>(std::chrono::steady_clock::now() - t).count();
    }

    // Diagnostic (handoff 166): clear the search state (ucinewgame) and wait for readyok. Not used in play.
    bool newgame(int max_wait_ms) {
        if (!ok) return false;
        send("ucinewgame");
        send("isready");
        return wait_for("readyok", std::chrono::steady_clock::now() + std::chrono::milliseconds(max_wait_ms));
    }

    // Expected score (side to move) for each requested move; -1 where Stockfish gave none
    // (e.g. a move that is illegal in orthodox chess).
    // max_wait_ms: never wait longer than this for Stockfish (the caller's remaining time).
    std::vector<double> score_moves(const Board &b, const std::vector<Move> &moves, int nodes, int max_wait_ms) {
        std::vector<double> res(moves.size(), -1.0);
        if (!ok || moves.empty()) return res;
        std::string sm;
        for (Move m : moves) sm += " " + move_uci(m);
        send("setoption name MultiPV value " + std::to_string(moves.size()));
        multipv = (int)moves.size();
        send("position fen " + board_fen(b));
        // Bounded twice: node budget, and a wall-clock cap in case the machine is overloaded.
        send("go nodes " + std::to_string(nodes) + " movetime " + std::to_string(movetime_ms) + " searchmoves" + sm);
        std::string ln;
        std::vector<std::string> uci(moves.size());
        for (size_t i = 0; i < moves.size(); i++) uci[i] = move_uci(moves[i]);
        // Exact scores win; a line flagged lowerbound/upperbound (aspiration fail) is only a fallback
        // for a move that never got an exact score.
        std::vector<double> bound(moves.size(), -1.0);
        auto parse = [&](const char *line) {
            const char *w = strstr(line, " wdl "), *pv = strstr(line, " pv ");
            if (!w || !pv) return;
            int W, D, L;
            if (sscanf(w + 5, "%d %d %d", &W, &D, &L) != 3) return;
            char first[8] = {0};
            if (sscanf(pv + 4, "%7s", first) != 1) return;
            bool is_bound = strstr(line, " lowerbound") || strstr(line, " upperbound");
            for (size_t i = 0; i < moves.size(); i++)
                if (uci[i] == first) (is_bound ? bound[i] : res[i]) = (W + 0.5 * D) / 1000.0;  // deepest line wins
        };
        auto done = [&]() {
            last_bound.assign(moves.size(), 0);
            for (size_t i = 0; i < moves.size(); i++)
                if (res[i] < 0) res[i] = bound[i], last_bound[i] = bound[i] >= 0;
            return res;
        };
        // Every read is bounded, and the whole call stays within max_wait_ms: the part after "stop"
        // (up to 500 ms for the engine to answer) is reserved out of the caller's allocation.
        // One absolute end point for the whole call: a reader that resumes late gets no fresh wait.
        auto t_start = std::chrono::steady_clock::now();
        auto end = t_start + std::chrono::milliseconds(max_wait_ms);
        int grace_ms = std::min(500, max_wait_ms / 2);
        auto deadline = t_start + std::chrono::milliseconds(std::min(movetime_ms + 2000, max_wait_ms - grace_ms));
        while (ok && read_line(ln, deadline)) {
            if (!strncmp(ln.c_str(), "bestmove", 8)) return done();
            parse(ln.c_str());
        }
        if (ok) {
            // Out of time (e.g. an overloaded machine): stop the search and keep the engine, using the
            // lines it completed. Only an engine that does not answer "stop" is killed.
            send("stop");
            timeouts++;
            while (ok && read_line(ln, end)) {
                if (!strncmp(ln.c_str(), "bestmove", 8)) {
                    // Logged: before v40 this case killed Stockfish for the rest of the game.
                    fprintf(stderr, "engine-timeout %s: stopped and recovered after %d ms (allocation %d ms)\n",
                            s_path.c_str(), ms_since(t_start), max_wait_ms);
                    return done();
                }
                parse(ln.c_str());
            }
        }
        fail("no bestmove after stop");  // died or hung: callers fall back to our own evaluation
        return done();
    }

    // Centipawn score (side to move) of every orthodox-legal move, from a MultiPV search over all moves
    // to a fixed depth (a node budget leaves most moves unscored). Only exact scores; mate as +-(10000 -
    // 10 * plies). Moves Stockfish does not list (Fog-of-War-only moves) are absent from `out`.
    // Returns false if no bestmove arrived within max_wait_ms (the engine is then stopped, as above).
    bool score_all_cp(const Board &b, int depth, int max_wait_ms, std::vector<std::pair<std::string, int>> &out) {
        out.clear();
        if (!ok) return false;
        if (multipv != 256) send("setoption name MultiPV value 256"), multipv = 256;
        send("position fen " + board_fen(b));
        send("go depth " + std::to_string(depth));
        std::string ln;
        auto parse = [&](const char *line) {
            const char *sc = strstr(line, " score "), *pv = strstr(line, " pv ");
            if (strncmp(line, "info", 4) || !sc || !pv || strstr(line, " lowerbound") || strstr(line, " upperbound")) return;
            char kind[8] = {0}, first[8] = {0};
            int v;
            if (sscanf(sc + 7, "%7s %d", kind, &v) != 2 || sscanf(pv + 4, "%7s", first) != 1) return;
            if (!strcmp(kind, "mate")) v = v > 0 ? 10000 - 10 * v : -10000 - 10 * v;
            for (auto &e : out)
                if (e.first == first) { e.second = v; return; }  // deeper line overwrites
            out.emplace_back(first, v);
        };
        auto t_start = std::chrono::steady_clock::now();
        auto end = t_start + std::chrono::milliseconds(max_wait_ms);
        int grace_ms = std::min(500, max_wait_ms / 2);
        auto deadline = t_start + std::chrono::milliseconds(max_wait_ms - grace_ms);
        while (ok && read_line(ln, deadline)) {
            if (!strncmp(ln.c_str(), "bestmove", 8)) return true;
            parse(ln.c_str());
        }
        if (ok) {
            send("stop");
            timeouts++;
            while (ok && read_line(ln, end))
                if (!strncmp(ln.c_str(), "bestmove", 8)) {
                    // Same record as score_moves: match summaries count these.
                    fprintf(stderr, "engine-timeout %s: stopped and recovered after %d ms (allocation %d ms)\n",
                            s_path.c_str(), ms_since(t_start), max_wait_ms);
                    return false;
                }
        }
        fail("no bestmove after stop (score_all_cp)");
        return false;
    }

    // Expected score for the side to move on this board after a search of `nodes` nodes
    // (nodes = 1: the network's value head for Lc0); -1 if the engine gave none.
    double score_position(const Board &b, int nodes, int max_wait_ms) {
        if (!ok) return -1.0;
        if (multipv != 1) send("setoption name MultiPV value 1"), multipv = 1;
        send("position fen " + board_fen(b));
        send("go nodes " + std::to_string(nodes));
        std::string ln;
        double res = -1.0;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_wait_ms);
        while (ok && read_line(ln, deadline)) {
            const char *line = ln.c_str();
            if (!strncmp(line, "bestmove", 8)) return res;
            const char *w = strstr(line, " wdl ");
            int W, D, L;
            if (w && sscanf(w + 5, "%d %d %d", &W, &D, &L) == 3) res = (W + 0.5 * D) / 1000.0;
        }
        fail("no bestmove (position)");
        return -1.0;
    }

   private:
    int multipv = 0;
    pid_t pid = -1;
    int to = -1, from = -1;
    std::string buf;  // bytes read from Stockfish but not yet returned as lines

    std::string s_path, s_net, s_opt;  // for restart()

    bool fail(const char *why = "write failed") {
        if (ok || pid > 0) fprintf(stderr, "engine-fail %s: %s\n", s_path.c_str(), why), failures++;
        ok = false;
        if (pid > 0) kill(pid, SIGKILL), waitpid(pid, nullptr, 0), pid = -1;
        if (to >= 0) close(to), to = -1;
        if (from >= 0) close(from), from = -1;
        return false;
    }
    void send(const std::string &s) {
        std::string line = s + "\n";
        size_t off = 0;
        while (off < line.size()) {
            ssize_t k = write(to, line.data() + off, line.size() - off);
            if (k <= 0) { fail(); return; }  // EPIPE: Stockfish is gone
            off += k;
        }
    }
    // Next line from Stockfish, waiting at most until the deadline; false on timeout or EOF.
    bool read_line(std::string &ln, std::chrono::steady_clock::time_point deadline) {
        while (true) {
            size_t nl = buf.find('\n');
            if (nl != std::string::npos) {
                ln = buf.substr(0, nl);
                buf.erase(0, nl + 1);
                return true;
            }
            int ms = (int)std::chrono::duration_cast<std::chrono::milliseconds>(deadline - std::chrono::steady_clock::now()).count();
            if (ms <= 0) return false;
            pollfd pf{from, POLLIN, 0};
            if (poll(&pf, 1, ms) <= 0) return false;
            char tmp[4096];
            ssize_t k = read(from, tmp, sizeof tmp);
            if (k <= 0) return false;
            buf.append(tmp, k);
        }
    }
    bool wait_for(const char *tok, std::chrono::steady_clock::time_point deadline) {
        std::string ln;
        while (read_line(ln, deadline))
            if (!strncmp(ln.c_str(), tok, strlen(tok))) return true;
        return false;
    }
};
