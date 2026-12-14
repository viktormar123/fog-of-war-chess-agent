// One-step hidden-board proposer (tools/proposer.py; Oct 20 diffusion trial, PLAN_OCT19 11:40/12:03).
// Per mirrored square, a 7-way distribution: 0 empty, 1..6 enemy pawn..king, from our view features
// (policy layout, belief block zero) plus remembered sightings (indices 1224 + type*64 + square,
// exp(-age/8), om_dump --mem semantics). Used only to propose boards in regeneration; never a move input.
#pragma once
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

struct ProposerNet {
    static constexpr int N_IN = 1224 + 384;  // policy features (N_POLICY_FEATURES) + remembered sightings
    int nf = 0, h1 = 0, h2 = 0, no = 0;
    std::vector<float> W1, b1, W2, b2, W3, b3;  // W1 [nf][h1]; W2 [h2][h1]; W3 [no][h2]

    bool load(const char *path) {
        FILE *f = fopen(path, "r");
        if (!f) return false;
        char tag[32];
        // review fog-diffusion-20261020: validate the schema before allocating; finite values only; nothing after.
        if (fscanf(f, "%31s %d %d %d %d", tag, &nf, &h1, &h2, &no) != 5 || std::string(tag) != "proposer" || no != 64 * 7 ||
            nf != N_IN || h1 < 1 || h1 > 4096 || h2 < 1 || h2 > 4096)
            return fclose(f), nf = h1 = h2 = no = 0, false;
        auto rd = [&](std::vector<float> &v, size_t n) {
            v.resize(n);
            for (auto &x : v)
                if (fscanf(f, "%f", &x) != 1 || !std::isfinite(x)) return false;
            return true;
        };
        bool ok = rd(W1, (size_t)nf * h1) && rd(b1, h1) && rd(W2, (size_t)h2 * h1) && rd(b2, h2) && rd(W3, (size_t)no * h2) && rd(b3, no);
        int c;
        while (ok && (c = fgetc(f)) != EOF) ok = std::isspace(c);  // only whitespace may follow
        fclose(f);
        if (!ok) nf = h1 = h2 = no = 0;
        return ok;
    }

    // f: dense input of size nf (only its nonzeros are read). q[s * 7 + c]: probabilities per mirrored square.
    void probs(const std::vector<float> &f, double *q) const {
        std::vector<float> a(b1), c(b2), o(b3);
        for (int k = 0; k < nf; k++)
            if (f[k] != 0.0f)
                for (int j = 0; j < h1; j++) a[j] += f[k] * W1[(size_t)k * h1 + j];
        for (auto &x : a) x = x > 0 ? x : 0;
        for (int i = 0; i < h2; i++) {
            for (int j = 0; j < h1; j++) c[i] += W2[(size_t)i * h1 + j] * a[j];
            c[i] = c[i] > 0 ? c[i] : 0;
        }
        for (int i = 0; i < no; i++)
            for (int j = 0; j < h2; j++) o[i] += W3[(size_t)i * h2 + j] * c[j];
        for (int s = 0; s < 64; s++) {
            double mx = -1e30, tot = 0;
            for (int t = 0; t < 7; t++) mx = std::max(mx, (double)o[s * 7 + t]);
            for (int t = 0; t < 7; t++) tot += (q[s * 7 + t] = std::exp(o[s * 7 + t] - mx));
            for (int t = 0; t < 7; t++) q[s * 7 + t] /= tot;
        }
    }
};
