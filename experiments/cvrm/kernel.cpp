// Inference-only, channels-last scalar-key affine cross-prediction.
// A block summary is (n, sum k, sum k², sum ||v||², sum v, sum k*v).
// All summaries and the 2-by-2 solve accumulate in double precision.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>

namespace {
void fit(const double *s, int d, double ridge, double *line) {
    double n = s[0];
    if (n < .5) {
        std::fill_n(line, 2 * d, 0.);
        return;
    }
    double mean = s[1] / n;
    double denom = std::max(0., s[2] / n - mean * mean) + ridge;
    for (int j = 0; j < d; ++j) {
        double avg = s[4 + j] / n;
        double slope = (s[4 + d + j] / n - mean * avg) / denom;
        line[j] = avg - mean * slope;
        line[d + j] = slope;
    }
}

// Compute dot products entirely in moment space. No per-token predictions.
void gate(const double *s, const double *left, const double *right, int d, double rho, double margin,
          double &x, double &y) {
    double aa = 0, ab = 0, bb = 0, av = 0, bv = 0;
    for (int j = 0; j < d; ++j) {
        const double a = left[j], b = left[d + j], c = right[j], f = right[d + j];
        const double z = s[0] * a + s[1] * b, t = s[1] * a + s[2] * b;
        aa += z * a + t * b;
        ab += z * c + t * f;
        bb += s[0] * c * c + 2 * s[1] * c * f + s[2] * f * f;
        av += a * s[4 + j] + b * s[4 + d + j];
        bv += c * s[4 + j] + f * s[4 + d + j];
    }
    const double r = rho * (s[3] + aa + bb + 1e-6);
    aa += r;
    bb += r;
    av -= margin * s[3];
    bv -= margin * s[3];
    const double det = aa * bb - ab * ab;
    x = (av * bb - bv * ab) / det;
    y = (bv * aa - av * ab) / det;
    if (x < 0 || y < 0) {
        x = std::max(0., av / aa);
        y = std::max(0., bv / bb);
        if (x * av >= y * bv)
            y = 0;
        else
            x = 0;
    }
    if (x + y > 1) {
        x = std::clamp((av - bv + bb - ab) / (aa + bb - 2 * ab), 0., 1.);
        y = 1 - x;
    }
}
} // namespace

// Inputs k [B,N,H], v [B,N,H,D], valid [B,N]; order maps packed to original sites.
// Workspace is reused across all heads and examples. The Python binding validates
// the permutation and disjoint neighbor lists before calling this function.
extern "C" int cvrm(const float *k, const float *v, const uint8_t *valid, const int32_t *order,
                    const int32_t *neighbors, int B, int G, int P, int H, int D, int degree, int mode,
                    double ridge, double rho, double margin, float *out, float *gates) {
    if (mode < 0 || mode > 2 || B < 1 || G < 3 || P < 1 || H < 1 || D < 1 || degree < 1 || ridge <= 0 ||
        rho <= 0 || margin < 0)
        return 1;
    const int L = 4 + 2 * D, N = G * 2 * P;
    std::vector<double> scratch((2 * G + 3) * L + 6 * D);
    auto folds = scratch.data();
    auto total = folds + 2 * G * L;
    auto local = total + L;
    auto distant = local + L;
    auto near_line = distant + L;
    auto far_line = near_line + 2 * D;
    auto blend = far_line + 2 * D;
    for (int b = 0; b < B; ++b)
        for (int h = 0; h < H; ++h) {
            std::fill(folds, total + L, 0.);
            for (int t = 0; t < N; ++t) {
                int pos = b * N + order[t];
                if (!valid[pos])
                    continue;
                int i = pos * H + h;
                auto s = folds + (t / P) * L;
                double key = k[i];
                s[0] += 1;
                s[1] += key;
                s[2] += key * key;
                for (int j = 0; j < D; j++) {
                    double z = v[i * D + j];
                    s[3] += z * z;
                    s[4 + j] += z;
                    s[4 + D + j] += key * z;
                }
            }
            for (int f = 0; f < 2 * G; f++)
                for (int j = 0; j < L; j++)
                    total[j] += folds[f * L + j];
            for (int g = 0; g < G; g++) {
                std::fill_n(local, L, 0.);
                for (int m = 0; m < degree; m++) {
                    int r = neighbors[g * degree + m];
                    if (r == G)
                        continue;
                    auto s = folds + 2 * r * L;
                    for (int j = 0; j < L; j++)
                        local[j] += s[j] + s[L + j];
                }
                auto self = folds + 2 * g * L;
                for (int j = 0; j < L; j++)
                    distant[j] = total[j] - self[j] - self[L + j] - local[j];
                fit(local, D, ridge, near_line);
                fit(distant, D, ridge, far_line);
                for (int f = 0; f < 2; f++) {
                    double x = .5, y = .5;
                    // mode 0 validates on the opposite fold, 1 is fixed mixing, 2 is in-sample.
                    if (mode != 1)
                        gate(self + (mode == 2 ? f : 1 - f) * L, near_line, far_line, D, rho, margin, x,
                             y);
                    if (gates) {
                        int a = ((b * G + g) * 2 + f) * H + h;
                        gates[2 * a] = x;
                        gates[2 * a + 1] = y;
                    }
                    for (int j = 0; j < 2 * D; j++)
                        blend[j] = near_line[j] * x + far_line[j] * y;
                    for (int p = 0; p < P; p++) {
                        int pos = b * N + order[(g * 2 + f) * P + p], i = pos * H + h;
                        if (!valid[pos]) {
                            std::fill_n(out + i * D, D, 0.f);
                            continue;
                        }
                        for (int j = 0; j < D; j++)
                            out[i * D + j] = float(blend[j] + blend[D + j] * k[i]);
                    }
                }
            }
        }
    return 0;
}
