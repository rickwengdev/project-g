// Inference only. All association, ranking and geometry depend on this image's
// rows.
#include "context.hpp"
#include <algorithm>
#include <array>
#include <cmath>
#include <cstdint>
#include <limits>
#include <numeric>
#include <vector>

namespace {
constexpr int CAP = 750, GRID = 32;
struct Box {
  double x, y, w, h, pixel, quality, confidence, scale, trust;
  int view, model, stride;
  bool flipped;
  double resize_x, resize_y, ratio_x, ratio_y;
  double right() const { return x + w; }
  double bottom() const { return y + h; }
  double area() const { return w * h; }
  double cx() const { return x + .5 * w; }
  double cy() const { return y + .5 * h; }
};
struct Vote {
  int row;
  double iou, priority;
};
struct Result {
  double x, y, w, h, score;
};
struct Anchor {
  int seed;
  std::vector<Vote> votes;
};

double intersection(const Box &a, const Box &b) {
  const double dx = std::min(a.right(), b.right()) - std::max(a.x, b.x);
  if (dx <= 0)
    return 0;
  const double dy = std::min(a.bottom(), b.bottom()) - std::max(a.y, b.y);
  if (dy <= 0)
    return 0;
  return dx * dy / (a.area() + b.area() - dx * dy);
}

double trust(const float *a, double W, double H) {
  const double cx = a[0] + .5 * a[2], cy = a[1] + .5 * a[3];
  double edge = 5.;
  if (a[9] > 0.01)
    edge = std::min(edge, (cx - a[9]) / a[2]);
  if (a[10] > 0.01)
    edge = std::min(edge, (cy - a[10]) / a[3]);
  if (a[11] < W - .01)
    edge = std::min(edge, (a[11] - cx) / a[2]);
  if (a[12] < H - .01)
    edge = std::min(edge, (a[12] - cy) / a[3]);
  return std::clamp((edge - .20) / .70, .06, 1.);
}

std::vector<Anchor> separate(const std::vector<Box> &a, double extent,
                             double cut, double suppression) {
  std::vector<Anchor> anchors;
  anchors.reserve(std::min(int(a.size()), CAP));
  std::array<std::vector<int>, GRID * GRID> bins;
  auto coord = [extent](double v) {
    return int(std::clamp(GRID * v / extent, 0., double(GRID - 1)));
  };
  std::array<int, CAP> seen;
  seen.fill(-1);
  struct Cell {
    int l, t, r, b;
  };
  std::vector<Cell> bounds;
  bounds.reserve(a.size());
  for (const auto &p : a)
    bounds.push_back(
        {coord(p.x), coord(p.y), coord(p.right()), coord(p.bottom())});
  std::vector<int> primary(a.size(), -1);
  // Seed selection and assignment use separate scans. The strongest proposal
  // to overlap a row is not necessarily its best localization match.
  for (int query = 0; query < 2; ++query) {
    seen.fill(-1);
    for (int i = 0; i < int(a.size()); ++i) {
      const auto s = bounds[i];
      int id = primary[i];
      double best = (id >= 0) ? 1.0 : 0.0;
      bool stop = best == 1.0;
      for (int y = s.t; y <= s.b && !stop; ++y)
        for (int x = s.l; x <= s.r && !stop; ++x) {
          for (int k : bins[y * GRID + x]) {
            if (seen[k] == i)
              continue;
            seen[k] = i;
            const auto &other = a[anchors[k].seed];
            const double overlap = intersection(a[i], other);
            if (!query && overlap > suppression) {
              stop = true;
              break;
            }
            if (overlap > best || (overlap == best && k < id)) {
              id = k;
              best = overlap;
            }
          }
        }
      if (!query) {
        if (stop)
          continue;
        id = int(anchors.size());
        primary[i] = id;
        anchors.push_back({i, {}});
        for (int y = s.t; y <= s.b; ++y)
          for (int x = s.l; x <= s.r; ++x)
            bins[y * GRID + x].push_back(id);
        if (int(anchors.size()) == CAP)
          break;
      } else if (id >= 0 && best >= cut) {
        auto &all = anchors[id].votes;
        const double priority = .5 * (1 + best) * a[i].quality;
        auto it = std::find_if(all.begin(), all.end(), [&](Vote v) {
          return a[v.row].view == a[i].view;
        });
        if (it == all.end())
          all.push_back({i, best, priority});
        else if (priority > it->priority)
          *it = {i, best, priority};
      }
    }
  }
  return anchors;
}

struct Measurement {
  double total = 0, peak = 0, rank = 0, term = 0, raw = 0, support = 0;
  double x = 0, y = 0, logw = 0, logh = 0;
  double mass[2] = {}, center[2] = {}, pitch[2] = {};
  int model = -1;
};

Result combine(const std::vector<Box> &boxes, const Anchor &seed,
               const double *p, int options, double *context) {
  std::vector<Measurement> models;
  models.reserve(seed.votes.size());
  for (const auto &vote : seed.votes) {
    const Box &b = boxes[vote.row];
    auto it =
        std::find_if(models.begin(), models.end(),
                     [&](const Measurement &x) { return x.model == b.model; });
    if (it == models.end()) {
      models.emplace_back();
      it = models.end() - 1;
      it->model = b.model;
    }
    Measurement &m = *it;
    const double sigma = (.030 + 1.12 / std::max(1., b.pixel)) *
                         (1 + std::max(0., b.pixel - 165.) / 430.);
    const double source = b.model == 0 ? p[3] : b.model == 2 ? p[4] : 1.;
    const double mass = options & 64 ? 1.
                                     : source * std::pow(b.quality, p[0]) *
                                           std::pow(vote.iou, p[1]) /
                                           std::pow(sigma, p[2]);
    double x = b.cx(), y = b.cy(), w = b.w, h = b.h;
    const double diameter = std::sqrt(b.area());
    if (b.model >= 0 && b.model < 4) {
      if (!(options & 256)) {
        x += p[32] * b.resize_x;
        y += p[32] * b.resize_y;
        w += p[32] * w * (b.ratio_x - 1.);
        h += p[32] * h * (b.ratio_y - 1.);
      }
      if (!(options & 1))
        x -= p[5] * std::clamp((96. - diameter) / 40., 0., 1.);
      if (!(options & 2))
        y += p[6 + b.model];
      if (!(options & 4)) {
        w += p[10 + b.model] + p[18];
        h += p[14 + b.model] + p[18];
      }
    }
    m.total += mass;
    m.peak = std::max(mass, m.peak);
    m.x += mass * x;
    m.y += mass * y;
    m.logw += mass * std::log(std::max(.4, w));
    m.logh += mass * std::log(std::max(.4, h));
    const int sign = b.flipped ? 1 : 0;
    if (b.trust > .75) {
      m.mass[sign] += mass;
      m.center[sign] += mass * x;
      m.pitch[sign] += mass / b.scale;
    }
    // One source cannot create independent support by repeating itself.
    m.raw = std::max(m.raw, b.quality);
    m.support = std::max(m.support, b.quality * std::min(1., vote.iou / .65));
    double confidence = b.confidence * b.trust;
    if (b.model >= 1 && b.model <= 3) {
      confidence *= p[18 + b.model] * (1 - p[22] * (1 - b.confidence));
      if (b.model == 1 && b.pixel > 176.)
        confidence *= .79;
    }
    if (confidence > m.rank) {
      m.rank = confidence;
      m.term = std::pow(confidence, p[23]) * std::pow(vote.iou, p[24]);
    }
  }
  double x = 0, y = 0, lw = 0, lh = 0, total = 0;
  double top = 0, term = 0, support = 0, raw = 0, signal = 0;
  for (auto &m : models) {
    if (!(options & 128) && m.mass[0] > 0 && m.mass[1] > 0) {
      const double delta = m.center[0] / m.mass[0] - m.center[1] / m.mass[1];
      const double beta =
          delta / (m.pitch[0] / m.mass[0] + m.pitch[1] / m.mass[1]);
      const double adjust = beta * (m.pitch[0] - m.pitch[1]);
      if (std::abs(adjust) <= .16 * m.total * std::exp(m.logw / m.total))
        m.x -= adjust;
    }
    const double f = m.peak / m.total;
    x += f * m.x;
    y += f * m.y;
    lw += f * m.logw;
    lh += f * m.logh;
    total += m.peak;
    if (m.rank > top) {
      top = m.rank;
      term = m.term;
    }
    support += m.term;
    raw = std::max(raw, m.raw);
    signal += m.support;
  }
  x /= total;
  y /= total;
  double w = std::exp(lw / total), h = std::exp(lh / total);
  const double physical = std::sqrt(w * h);
  context[0] = x;
  context[1] = y;
  context[2] = physical;
  context[3] = 1 - (1 - raw) * std::exp(-.73 * std::max(signal - raw, 0.));
  double prob = 1 - (1 - top) * std::exp(-p[25] * std::max(support - term, 0.));
  prob = std::clamp(prob, 1e-6, .999999);
  double evidence = std::log(prob / (1 - prob));
  if (!(options & 32))
    evidence += p[26] * std::log(std::clamp(physical, 8., 80.) / 24.);
  return {x - w * .5, y - h * .5, w, h, (options & 8) ? context[3] : evidence};
}

} // namespace

extern "C" int consensus_v2(const float *rows, int n, double width,
                            double height, const double *p, int options,
                            float *out) {
  if (n < 0 || n > 200000 || !rows || !p || !out || !(width > 0.) ||
      !(height > 0.))
    return -1;
  std::vector<Box> votes;
  votes.reserve(n);
  for (int i = 0; i < n; ++i) {
    const float *r = rows + 14 * i;
    const double x = r[0], y = r[1], w = r[2], h = r[3], conf = r[4], s = r[8];
    const double cx = x + .5 * w, cy = y + .5 * h;
    if (w <= 0 || h <= 0 || conf <= 0 || cx < r[9] || cx >= r[11] ||
        cy < r[10] || cy >= r[12])
      continue;
    const int model = int(r[6]);
    const double pixel = std::sqrt(w * h) * s;
    double weight = model == 2 ? .70 : model == 1 || model == 3 ? .90 : 1.;
    if (model == 1 && pixel > 176.)
      weight *= .79;
    const double border = trust(r, width, height);
    const double sx = s * (double(r[11]) - r[9]);
    const double sy = s * (double(r[12]) - r[10]);
    const double fx = sx / std::max(std::nearbyint(sx), 1.);
    const double fy = sy / std::max(std::nearbyint(sy), 1.);
    votes.push_back({x, y, w, h, pixel, conf * weight * border, conf, s, border,
                     int(r[5]), model, int(r[13]), bool(r[7]),
                     (cx - (r[7] ? r[11] : r[9])) * (fx - 1.),
                     (cy - r[10]) * (fy - 1.), fx, fy});
  }
  if (votes.empty())
    return 0;
  std::sort(votes.begin(), votes.end(), [](const Box &a, const Box &b) {
    if (a.quality != b.quality)
      return a.quality > b.quality;
    if (a.view != b.view)
      return a.view < b.view;
    if (a.x != b.x)
      return a.x < b.x;
    if (a.y != b.y)
      return a.y < b.y;
    if (a.w != b.w)
      return a.w < b.w;
    if (a.h != b.h)
      return a.h < b.h;
    return a.stride < b.stride;
  });
  auto anchors = separate(votes, std::max(width, height), p[30], p[31]);
  const int m = int(anchors.size());
  std::vector<Result> merged;
  merged.reserve(m);
  std::vector<double> xy(m * 4), context(m * 4);
  for (int i = 0; i < m; ++i) {
    if (anchors[i].votes.empty())
      return -2;
    merged.push_back(combine(votes, anchors[i], p, options, xy.data() + 4 * i));
  }
  if (!(options & 8)) {
    if (!(options & 16))
      local_context(xy.data(), m, context.data());
    for (int i = 0; i < m; ++i) {
      const double a =
          merged[i].score + p[27] * context[4 * i] + p[28] * context[4 * i + 3];
      merged[i].score = 1. / (1. + std::exp(-p[29] * a));
    }
  }
  std::stable_sort(
      merged.begin(), merged.end(),
      [](const Result &a, const Result &b) { return a.score > b.score; });
  for (int i = 0; i < m; ++i) {
    const auto &b = merged[i];
    out[5 * i] = float(b.x);
    out[5 * i + 1] = float(b.y);
    out[5 * i + 2] = float(b.w);
    out[5 * i + 3] = float(b.h);
    out[5 * i + 4] = float(b.score);
  }
  return m;
}
