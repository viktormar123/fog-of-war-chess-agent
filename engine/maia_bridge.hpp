// Maia-2 (human-move policy network) over belief samples, for local experiments only: it
// runs as a Python process (tools/maia_server.py) and is never shipped in the arena bundle.
// Per sampled full board, Maia's probability for each of our candidate moves.
#pragma once
#include <poll.h>
#include <signal.h>
#include <unistd.h>

#include <chrono>
#include <cmath>
#include <cstdlib>
#include <string>
#include <vector>

#include "sf_bridge.hpp"  // board_fen

class MaiaBridge {
   public:
    bool ok = false;

    bool start(const std::string &cmd) {
        int in[2], out[2];
        if (pipe(in) || pipe(out)) return false;
        signal(SIGPIPE, SIG_IGN);
        pid = fork();
        if (pid < 0) return false;
        if (pid == 0) {
            dup2(in[0], 0), dup2(out[1], 1);
            close(in[1]), close(out[0]);
            execl("/bin/sh", "sh", "-c", cmd.c_str(), (char *)nullptr);
            _exit(127);
        }
        close(in[0]), close(out[1]);
        to = in[1], from = out[0];
        std::string ln;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(12000);  // the referee allows 15 s for all of startup
        while (read_line(ln, deadline))
            if (ln == "ready") return ok = true;
        return fail();
    }

    ~MaiaBridge() {
        if (pid > 0) kill(pid, SIGKILL);
    }

    // Asynchronous: request() sends the boards and returns at once (Maia works in its own
    // process while we search); collect() reads the answer. out[k][j]: Maia's probability of
    // moves[j] on boards[k] (0 where not legal there); the row's last element is Maia's value
    // (side to move's expected score). No moves: value only. Empty on failure or timeout.
    // One request at a time.
    bool request(const std::vector<Board> &boards, const std::vector<Move> &moves) {
        if (!ok || boards.empty() || pending_boards) return false;
        std::string ms;
        for (Move m : moves) ms += (ms.empty() ? "" : " ") + move_uci(m);
        std::string req = std::to_string(boards.size()) + "\n";
        for (const Board &b : boards) req += board_fen(b) + "|" + ms + "\n";
        pending_boards = boards.size(), pending_moves = moves.size();
        return send(req);
    }
    std::vector<std::vector<double>> collect(int max_wait_ms) {
        std::vector<std::vector<double>> res;
        if (!ok || !pending_boards) return res;
        auto deadline = std::chrono::steady_clock::now() + std::chrono::milliseconds(max_wait_ms);
        std::string ln;
        for (size_t k = 0; k < pending_boards; k++) {
            if (!read_line(ln, deadline)) { fail(); return {}; }  // late answers would desync the stream
            std::vector<double> row;
            const char *p = ln.c_str();
            char *e;
            for (size_t j = 0; j <= pending_moves; j++, p = e) {
                row.push_back(strtod(p, &e));
                // short row: never pad missing scores with zeros; probabilities/values lie in [0, 1]
                if (e == p || !std::isfinite(row.back()) || row.back() < 0 || row.back() > 1) { fail(); return {}; }
            }
            while (*p == ' ' || *p == '\t' || *p == '\r') p++;
            if (*p) { fail(); return {}; }  // extra fields: the row does not match the request
            res.push_back(row);
        }
        pending_boards = 0;
        return res;
    }

   private:
    pid_t pid = -1;
    int to = -1, from = -1;
    std::string buf;
    size_t pending_boards = 0, pending_moves = 0;

    bool fail() {
        ok = false;
        if (pid > 0) kill(pid, SIGKILL), pid = -1;
        return false;
    }
    bool send(const std::string &s) {
        size_t off = 0;
        while (off < s.size()) {
            ssize_t k = write(to, s.data() + off, s.size() - off);
            if (k <= 0) return fail();
            off += k;
        }
        return true;
    }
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
};
