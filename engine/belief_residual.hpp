// Plan A learned belief correction (docs/PLAN_A_LEARNED_BELIEF.md; tools/a_train.py, exported with --export).
// Per mirrored square a 7-way distribution (0 empty, 1..6 enemy pawn..king):
//   logits = log(P_filter + 1e-4) + MLP(f),  f = policy features with the belief block (768..1151) = the filter's exact
// enemy marginals. The MLP's last layer was trained as a residual, so a zero correction reproduces the filter.
// Actor-side inputs only; the agent applies it at decision time (Agent::decide), never inside the filter.
#pragma once
#include <cctype>
#include <cmath>
#include <cstdio>
#include <string>
#include <vector>

struct BeliefResidual {
    static constexpr int N_IN = 1224;
    int nf = 0, h1 = 0, h2 = 0, no = 0;
    std::vector<float> W1, b1, W2, b2, W3, b3;  // W1 [nf][h1]; W2 [h2][h1]; W3 [no][h2]

    bool load(const char *path) {
        FILE *f = fopen(path, "r");
        if (!f) return false;
        char tag[32];
        if (fscanf(f, "%31s %d %d %d %d", tag, &nf, &h1, &h2, &no) != 5 || std::string(tag) != "belief_residual" || no != 64 * 7 ||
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
        while (ok && (c = fgetc(f)) != EOF) ok = std::isspace(c);
        fclose(f);
        if (!ok) nf = h1 = h2 = no = 0;
        return ok;
    }

    // f: dense input of size nf. q[s * 7 + c]: corrected probabilities per mirrored square.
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
            double occ = 0, lg[7];
            for (int t = 0; t < 6; t++) occ += f[768 + t * 64 + s];
            double empty = std::min(1.0, std::max(0.0, 1.0 - occ));
            lg[0] = std::log(empty + 1e-4) + o[s * 7];
            for (int t = 0; t < 6; t++) lg[t + 1] = std::log((double)f[768 + t * 64 + s] + 1e-4) + o[s * 7 + t + 1];
            double mx = lg[0], tot = 0;
            for (int t = 1; t < 7; t++) mx = std::max(mx, lg[t]);
            for (int t = 0; t < 7; t++) tot += (q[s * 7 + t] = std::exp(lg[t] - mx));
            for (int t = 0; t < 7; t++) q[s * 7 + t] /= tot;
        }
    }
};
