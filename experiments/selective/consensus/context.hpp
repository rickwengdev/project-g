#pragma once
#include <algorithm>
#include <cmath>
#include <vector>
// Input rows are (cx,cy,geometric diameter,confidence).
// Compute exposure to nearby independent candidates in matched scale bands.
inline void local_context(const double *row, int n, double *out) {
  std::vector<int> reliable;
  for (int i = 0; i < n; ++i)
    if (row[4 * i + 3] > .45)
      reliable.push_back(i);
  for (int i = 0; i < n; ++i) {
    const double *p = row + 4 * i;
    double near = 0, global = 0, cover = 0, peak = 0;
    for (int j : reliable) {
      if (j == i)
        continue;
      const double *q = row + 4 * j;
      double minsize = std::min(p[2], q[2]), maxsize = std::max(p[2], q[2]);
      double dx = p[0] - q[0], dy = p[1] - q[1], dd = dx * dx + dy * dy;
      if (minsize < .5 * maxsize) {
        if (p[2] < q[2] && dd < q[2] * q[2] * .32)
          cover = std::max(cover, q[3]);
        continue;
      }
      double d2 = dd / (p[2] * q[2]);
      if (d2 < .5)
        continue;
      double strength = std::min(1., (q[3] - .45) / .35);
      double contrast = (2. * minsize / maxsize - 1.);
      strength *= contrast;
      global += strength;
      if (d2 < 256) {
        near += strength / (1 + d2 / 36.);
        peak = std::max(peak, strength);
      }
    }
    double *z = out + 4 * i;
    z[0] = std::log1p(near);
    z[1] = std::log1p(global);
    z[2] = cover;
    z[3] = peak;
  }
}
