// Development-only matching cache. Inference has no annotation argument.
#include <algorithm>
#include <cmath>
#include <cstdint>
#include <vector>
extern "C" void closest(const int batch, const int *begin, const int *truth,
                        const float *p, const double *boxes, int *id,
                        double *quality) {
  for (int b = 0; b < batch; ++b) {
    for (int i = begin[b]; i < begin[b + 1]; ++i) {
      const double x = p[4 * i], y = p[4 * i + 1], w = 1.0 + p[4 * i + 2],
                   h = 1.0 + p[4 * i + 3];
      double best = 0.;
      int winner = truth[b] == truth[b + 1] ? -1 : truth[b];
      for (int j = truth[b]; j < truth[b + 1]; ++j) {
        const auto t = boxes + 4 * j;
        const double dx = std::min(x + w, t[0] + t[2] + 1.) - std::max(x, t[0]);
        if (dx <= 0.)
          continue;
        const double dy = std::min(y + h, t[1] + t[3] + 1.) - std::max(y, t[1]);
        if (dy <= 0.)
          continue;
        const double inter = dx * dy;
        const double val =
            inter / std::max(1e-12, w * h + (t[2] + 1.) * (t[3] + 1.) - inter);
        if (val > best) {
          best = val;
          winner = j;
        }
      }
      id[i] = winner;
      quality[i] = best;
    }
  }
}

extern "C" void metrics(const int n, const int m, const int *id,
                        const double *quality, const float *p,
                        const uint8_t *valid, double *ap) {
  if (n <= 0 || m <= 0)
    return;
  const auto bounds = std::minmax_element(p, p + n);
  double lo = *bounds.first;
  double span = *bounds.second - lo;
  std::vector<int> group(n);
  for (int i = 0; i < n; ++i) {
    double q = span > 0 ? (p[i] - lo) / span : 1.0;
    int j = std::clamp((int)std::floor((1. - q) * 1000.), 0, 999);
    while (j > 0 && q >= 1. - j / 1000.)
      --j;
    while (j < 999 && q < 1. - (j + 1) / 1000.)
      ++j;
    group[i] = j;
  }
  for (int a = 0; a < 2; ++a) {
    std::vector<int> top(m, 1000);
    int count[3][1000] = {}, tp[3][1000] = {};
    int denom[3] = {};
    const double cut = a ? .75 : .50;
    for (int i = 0; i < n; ++i) {
      int j = id[i];
      if (j < 0)
        continue;
      const bool ok = quality[i] >= cut;
      const int s = group[i];
      if (ok)
        top[j] = std::min(top[j], s);
      for (int k = 0; k < 3; ++k)
        if (!ok || valid[j * 3 + k])
          ++count[k][s];
    }
    for (int j = 0; j < m; ++j)
      for (int k = 0; k < 3; ++k)
        if (valid[j * 3 + k]) {
          ++denom[k];
          if (top[j] < 1000)
            ++tp[k][top[j]];
        }
    for (int k = 0; k < 3; ++k) {
      int c = 0, t = 0;
      double pr[1000];
      for (int s = 0; s < 1000; ++s) {
        c += count[k][s];
        t += tp[k][s];
        pr[s] = double(t) / std::max(1, c);
      }
      double e = 0., v = 0.;
      for (int s = 999; s >= 0; --s) {
        e = std::max(e, pr[s]);
        v += tp[k][s] * e;
      }
      ap[3 * a + k] = v / std::max(1, denom[k]);
    }
  }
}
#include "context.hpp"
extern "C" void compute_context(int groups, const int *offset,
                                const double *rows, double *out) {
  for (int j = 0; j < groups; ++j)
    local_context(rows + 4 * offset[j], offset[j + 1] - offset[j],
                  out + 4 * offset[j]);
}

struct Eligible {
  unsigned char counted[2] = {}, first[2] = {};
};

extern "C" void bootstrap(int n_images, int n_boot, const int *pred_index,
                          const int *gt_index, const float *score,
                          const int *id, const double *quality,
                          const unsigned char *mask,
                          const unsigned short *weights, double *ap) {
  std::vector<Eligible> flag(pred_index[n_images]);
  std::vector<unsigned char> seen(gt_index[n_images], 0);
  std::vector<int> denominator(3 * n_images, 0);
  for (int i = 0; i < n_images; ++i) {
    for (int t = gt_index[i]; t < gt_index[i + 1]; ++t)
      for (int d = 0; d < 3; ++d)
        denominator[3 * i + d] += mask[3 * t + d];
    for (int j = pred_index[i]; j < pred_index[i + 1]; ++j) {
      int g = id[j];
      if (g < 0)
        continue;
      unsigned char usage =
          mask[3 * g] + 2 * mask[3 * g + 1] + 4 * mask[3 * g + 2];
      for (int h = 0; h < 2; ++h) {
        bool hit = quality[j] >= (h ? .75 : .50);
        flag[j].counted[h] = hit ? usage : 7;
        if (hit && !(seen[g] & (1 << h))) {
          flag[j].first[h] = usage;
          seen[g] |= 1 << h;
        }
      }
    }
  }
  for (int b = 0; b < n_boot; ++b) {
    const unsigned short *wt = weights + b * n_images;
    int count[6][1000] = {}, tp[6][1000] = {}, expected[3] = {};
    double low = 1e6, high = -1e6;
    for (int i = 0; i < n_images; ++i) {
      if (!wt[i])
        continue;
      for (int d = 0; d < 3; ++d)
        expected[d] += wt[i] * denominator[3 * i + d];
      if (pred_index[i] == pred_index[i + 1])
        continue;
      high = std::max(high, double(score[pred_index[i]]));
      low = std::min(low, double(score[pred_index[i + 1] - 1]));
    }
    for (int i = 0; i < n_images; ++i) {
      const int w = wt[i];
      if (!w)
        continue;
      for (int j = pred_index[i]; j < pred_index[i + 1]; ++j) {
        const auto &r = flag[j];
        double q = high > low ? (score[j] - low) / (high - low) : 1.;
        int s = std::clamp((int)std::floor((1. - q) * 1000.), 0, 999);
        if (s > 0 && q >= 1. - s / 1000.)
          --s;
        if (s < 999 && q < 1. - (s + 1) / 1000.)
          ++s;
        for (int h = 0; h < 2; ++h) {
          const int c = r.counted[h], t = r.first[h];
          for (int d = 0; d < 3; ++d) {
            if (c & (1 << d))
              count[3 * h + d][s] += w;
            if (t & (1 << d))
              tp[3 * h + d][s] += w;
          }
        }
      }
    }
    for (int k = 0; k < 6; ++k) {
      int c = 0, t = 0;
      double pr[1000];
      for (int s = 0; s < 1000; ++s) {
        c += count[k][s];
        t += tp[k][s];
        pr[s] = double(t) / std::max(1, c);
      }
      double e = 0., v = 0.;
      for (int s = 999; s >= 0; --s) {
        e = std::max(e, pr[s]);
        v += tp[k][s] * e;
      }
      ap[6 * b + k] = v / std::max(1, expected[k % 3]);
    }
  }
}
