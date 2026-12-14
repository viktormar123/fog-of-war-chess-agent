// Small policy/value network distilled from our own search (tools/policy_train.py).
// Plain MLP forward pass; the policy head is evaluated only for the legal moves.
#pragma once
#include <cmath>
#include <cstdio>
#include <vector>

// Input layout (see Agent::policy_features): own pieces 6x64, visible enemy 6x64,
// enemy belief marginals on fog 6x64, fog 64, castling 2, progress 1, inventory 5.
const int N_POLICY_FEATURES = 1224;
// Opponent model with history: the same layout plus the mover's previous move (from 64, to 64).
const int N_OM_HIST_FEATURES = N_POLICY_FEATURES + 128;
const int N_POLICY_MOVES = 64 * 64;  // policy head row = from*64 + to

struct PolicyNet {
    struct Layer {
        int in = 0, out = 0;
        std::vector<float> w, b;  // w is out x in, row-major
    };
    std::vector<Layer> trunk;
    Layer policy, value;
    bool ok = false;
    int nf = 0;  // input size from the file header

    static bool read_layer(FILE *f, Layer &L, int in, int out) {
        L.in = in, L.out = out;
        L.b.resize(out), L.w.resize((size_t)out * in);
        for (auto &v : L.b)
            if (fscanf(f, "%f", &v) != 1 || !std::isfinite(v)) return false;
        for (auto &v : L.w)
            if (fscanf(f, "%f", &v) != 1 || !std::isfinite(v)) return false;
        return true;
    }

    // File: header "NF h1 h2 ... NMOVE", then per layer a bias line and `out` weight rows.
    bool load(const char *path) {
        FILE *f = fopen(path, "r");
        if (!f) return false;
        std::vector<int> dims;
        char line[256];
        if (!fgets(line, sizeof line, f)) return fclose(f), false;
        for (char *p = line; *p;) {
            char *end;
            long v = strtol(p, &end, 10);
            if (end == p) break;
            dims.push_back((int)v), p = end;
        }
        if (dims.size() < 3 || (dims[0] != N_POLICY_FEATURES && dims[0] != N_OM_HIST_FEATURES)) return fclose(f), false;
        // The policy head is indexed by from*64+to, so it must have exactly 4096 rows; hidden widths
        // must be positive and modest (a malformed header must not drive a huge allocation).
        if (dims.back() != N_POLICY_MOVES) return fclose(f), false;
        for (size_t i = 1; i + 1 < dims.size(); i++)
            if (dims[i] < 1 || dims[i] > 4096) return fclose(f), false;
        nf = dims[0];
        int nmove = dims.back();
        dims.pop_back();
        trunk.resize(dims.size() - 1);
        for (size_t i = 0; i + 1 < dims.size(); i++)
            if (!read_layer(f, trunk[i], dims[i], dims[i + 1])) return fclose(f), false;
        bool good = read_layer(f, policy, dims.back(), nmove) && read_layer(f, value, dims.back(), 1);
        float extra;
        if (good && fscanf(f, "%f", &extra) == 1) good = false;  // trailing numbers: wrong header
        fclose(f);
        return ok = good;
    }

    // Returns the value logit; fills logits[j] for each requested policy index.
    float forward(const std::vector<float> &x, const std::vector<int> &moves, std::vector<float> &logits) const {
        std::vector<float> h = x, nh;
        for (const Layer &L : trunk) {
            nh.assign(L.out, 0.0f);
            for (int o = 0; o < L.out; o++) {
                const float *w = &L.w[(size_t)o * L.in];
                float s = L.b[o];
                for (int i = 0; i < L.in; i++) s += w[i] * h[i];
                nh[o] = s > 0 ? s : 0;
            }
            h.swap(nh);
        }
        auto dot = [&](const Layer &L, int o) {
            const float *w = &L.w[(size_t)o * L.in];
            float s = L.b[o];
            for (int i = 0; i < L.in; i++) s += w[i] * h[i];
            return s;
        };
        logits.resize(moves.size());
        for (size_t j = 0; j < moves.size(); j++) logits[j] = dot(policy, moves[j]);
        return dot(value, 0);
    }
};
