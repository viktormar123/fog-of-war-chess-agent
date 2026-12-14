// Indices of the k largest weights, largest first; ties keep the lower index (deterministic).
#pragma once
#include <algorithm>
#include <vector>

inline std::vector<size_t> top_k_indices(const std::vector<double> &w, int k) {
    std::vector<size_t> idx(w.size());
    for (size_t i = 0; i < idx.size(); i++) idx[i] = i;
    size_t kk = std::min(idx.size(), (size_t)std::max(k, 0));
    std::partial_sort(idx.begin(), idx.begin() + kk, idx.end(),
                      [&](size_t a, size_t b) { return w[a] != w[b] ? w[a] > w[b] : a < b; });
    idx.resize(kk);
    return idx;
}
