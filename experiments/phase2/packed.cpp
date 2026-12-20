// Directly consume the packed projection [batch, site, head, 1+D]. The first
// channel is the unbounded key, the remaining D channels are the values.
// Reuse the exact FP64 gate and fit routines in the reference translation unit.
#include "../cvrm/kernel.cpp"
#include <array>
#include <limits>
#include <new>

namespace {
template <int D, bool Fixed>
void run_packed(const float *keys, const float *kv, const int32_t *order, const int32_t *adj, int B,
                int G, int P, int H, int degree, const float *beta, float *out) {
    constexpr int L = 4 + 2 * D;
    constexpr int folds = Fixed ? 1 : 2;
    using Summary = std::array<double, L>;
    // One allocation per call, reused across batches and heads. Fixed mixing
    // needs one aggregate per block, and never computes the validation energy.
    std::vector<Summary> summaries(G * folds);
    for (int b = 0; b < B; b++)
        for (int h = 0; h < H; h++) {
            Summary all{};
            for (int i = 0; i < G * folds; i++) {
                Summary s{};
                const int span = Fixed ? 2 * P : P;
                const int base = b * G * 2 * P;
                s[0] = span;
                for (int j = 0; j < span; j++) {
                    int q = (base + order[i * span + j]) * H + h;
                    double k = keys[q];
                    const float *v = kv + q * (D + 1) + 1;
                    s[1] += k;
                    s[2] += k * k;
                    for (int d = 0; d < D; d++) {
                        const double val = v[d];
                        s[4 + d] += val;
                        s[4 + D + d] += val * k;
                        if constexpr (!Fixed)
                            s[3] += val * val;
                    }
                }
                summaries[i] = s;
                for (int t = 0; t < L; t++)
                    all[t] += s[t];
            }
            for (int i = 0; i < G; i++) {
                Summary local{}, remote{};
                for (int m = 0; m < degree; m++) {
                    int r = adj[i * degree + m];
                    if (r == G)
                        continue;
                    for (int f = 0; f < folds; ++f)
                        for (int t = 0; t < L; t++)
                            local[t] += summaries[folds * r + f][t];
                }
                for (int t = 0; t < L; t++) {
                    remote[t] = all[t] - local[t] - summaries[folds * i][t];
                    if constexpr (!Fixed)
                        remote[t] -= summaries[folds * i + 1][t];
                }
                double left[D * 2], right[D * 2];
                fit(local.data(), D, .1, left);
                fit(remote.data(), D, .1, right);
                for (int f = 0; f < folds; f++) {
                    const int span = Fixed ? 2 * P : P;
                    double x = .5, y = .5;
                    if constexpr (!Fixed) {
                        gate(summaries[2 * i + 1 - f].data(), left, right, D, .075, .02, x, y);
                        x = .5 + beta[h] * (x - .5);
                        y = .5 + beta[h] * (y - .5);
                    }
                    float u[D], slope[D];
                    for (int d = 0; d < D; d++) {
                        u[d] = float(x * left[d] + y * right[d]);
                        slope[d] = float(x * left[D + d] + y * right[D + d]);
                    }
                    for (int j = 0; j < span; j++) {
                        const int q = (b * G * 2 * P + order[i * 2 * P + f * span + j]) * H + h;
                        const float k = keys[q];
                        for (int d = 0; d < D; d++)
                            out[q * D + d] = u[d] + k * slope[d];
                    }
                }
            }
        }
}
} // namespace

extern "C" int packed(const float *keys, const float *kv, const int32_t *order, const int32_t *adj,
                      int B, int G, int P, int H, int D, int degree, const float *beta, float *out) {
    if (!keys || !kv || !order || !adj || !out || B < 1 || G < 3 || P < 1 || H < 1 || degree < 1 ||
        (D != 4 && D != 8 && D != 16))
        return 1;
    // Bounds for scalar offsets. Indices and shapes are checked by the binding.
    int64_t limit = std::numeric_limits<int>::max();
    for (int dim : {B, G, 2, P, H, D + 1}) {
        limit /= dim;
        if (limit < 1)
            return 1;
    }
    if (int64_t(degree) * G > std::numeric_limits<int>::max())
        return 1;
    try {
#define RUN(width)                                                                                      \
    if (D == width) {                                                                                   \
        if (beta)                                                                                       \
            run_packed<width, false>(keys, kv, order, adj, B, G, P, H, degree, beta, out);              \
        else                                                                                            \
            run_packed<width, true>(keys, kv, order, adj, B, G, P, H, degree, nullptr, out);            \
    }
        RUN(4)
        RUN(8)
        RUN(16)
#undef RUN
    } catch (const std::bad_alloc &) {
        return 2;
    }
    return 0;
}
