// Proposal-guided resampling at the particle cap (diffusion Task 3, PLAN_OCT19 20:40; the proposer q was chosen).
// Every loss of the true board happens where expand() resamples over the cap, so the proposal goes there.
// Draw cap systematic samples from
//   q_i = (1 - d) s_i / S + d w_i / W,   s_i = w_i^beta * p_prop(board_i)^gamma,
// and give each draw weight (w_i / W) / (cap q_i). Systematic sampling hits i cap q_i times in expectation,
// so every board's expected kept weight is exactly w_i / W: the kept set is unbiased for the full belief.
// The defensive share d bounds each draw's weight by 1 / (cap d). beta = 1, gamma = 0 gives q = w (cap_mode 1).
#pragma once
#include <algorithm>
#include <cmath>
#include <utility>
#include <vector>

// w: child weights (> 0 somewhere); logp: proposer log-probability of each child's hidden squares; u01 in [0, 1).
// Returns (child index, weight) for every child drawn at least once; weights sum to about 1.
inline std::vector<std::pair<size_t, double>> guided_resample(const std::vector<double> &w, const std::vector<double> &logp, int cap,
                                                              double beta, double gamma, double d, double u01) {
    size_t n = w.size();
    double W = 0, mx = -1e300;
    std::vector<double> ls(n, -1e300);
    for (size_t i = 0; i < n; i++)
        if (w[i] > 0) W += w[i], mx = std::max(mx, ls[i] = beta * std::log(w[i]) + gamma * logp[i]);
    std::vector<std::pair<size_t, double>> kept;
    if (W <= 0) return kept;
    double S = 0;
    std::vector<double> q(n, 0.0);
    for (size_t i = 0; i < n; i++)
        if (w[i] > 0) S += (q[i] = std::exp(ls[i] - mx));
    for (size_t i = 0; i < n; i++) q[i] = (1 - d) * q[i] / S + d * w[i] / W;
    double step = 1.0 / cap, u = u01 * step, cum = 0;
    for (size_t i = 0; i < n; i++) {
        cum += q[i];
        int hits = 0;
        while (u < cum) hits++, u += step;
        if (hits) kept.push_back({i, hits * (w[i] / W) / (cap * q[i])});
    }
    return kept;
}
